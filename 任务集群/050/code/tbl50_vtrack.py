# -*- coding: utf-8 -*-
"""任务-050 第十二轮：**视频级持续标注**——合格帧当锚，坏帧整帧作废，缺口用锚覆盖，密度不够就二分找。

用户 11-18 的口径（按这个重写，和第六轮 `tbl50_track.py` 的"排序取中位"完全不同）
--------------------------------------------------------------------------
1. 一帧标的球台合不合格，要有**清晰标准**；
2. 不合格的帧**不采用**（不是拿邻居去"修正"它——那些帧千奇百怪、本身完全偏离球台）；
3. 用**离得近的合格帧把缺口覆盖起来**；
4. 合格帧密度不够的地方，用**二分法**找新帧；
5. 最终效果：视频上的球台**一直是被标出来的**。

合格标准（用 101 帧组员真值标定）
--------------------------------
  conf ≥ 0.55 且 in5 ≥ 0.50 且 med ≤ 6
  · conf：检测置信度——实测 4 个"框错台子"的坏帧 conf 只有 0.27–0.52，
    而它们的 in5 高达 0.95–0.98、med 只有 1.3–2.1（自洽地框住了另一张台），只有 conf 能识别；
  · in5：掩膜边界解释率；med：拟合残差。
  在 101 帧上：好帧保留 77/94，坏帧拒掉 6/7（用 18% 的好帧换 86% 的坏帧，被放弃的由覆盖补回来）。

机位
----
合格帧之间用 ORB 单应量四角平均位移：≤3px 视为静止 → 直接复制最近合格帧的四角；
在动 → 按帧号线性插值四角（短缺口够用）。

用法（GPU）：
  /gemini/code/envs/zs10/bin/python tbl50_vtrack.py --videos 1,6,9 --out /tmp/track.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tbl50_zs import canon, fit_from_mask, hold_lock   # noqa: E402

HUMAN = "/gemini/data-1/tbl50_human/labels.json"
VIDEOS = "/gemini/data-1/videos"
CONF_T, IN5_T, MED_T = 0.55, 0.50, 6.0      # 合格标准
MOVE_THR = 3.0                              # 四角平均位移 > 3px 视为机位在动


def read_frames(vp, idxs):
    """顺序读（这台机器 seek ≈1s/次、grab ≈15ms/帧）。返回 ({帧号: BGR}, 总帧数)。"""
    out, cur = {}, 0
    cap = cv2.VideoCapture(vp)
    if not cap.isOpened():
        return out, 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for t in sorted(set(int(x) for x in idxs)):
        if t < 0 or t >= n:
            continue
        while cur < t:
            if not cap.grab():
                break
            cur += 1
        ok, fr = cap.read()
        cur += 1
        if ok:
            out[t] = fr
    cap.release()
    return out, n


def cam_shift(g0, g1):
    orb = cv2.ORB_create(600)
    k0, d0 = orb.detectAndCompute(g0, None)
    k1, d1 = orb.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0) < 20 or len(k1) < 20:
        return None
    ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    ms = sorted(ms, key=lambda m: m.distance)[:200]
    if len(ms) < 12:
        return None
    src = np.float32([k0[m.queryIdx].pt for m in ms]).reshape(-1, 1, 2)
    dst = np.float32([k1[m.trainIdx].pt for m in ms]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return None
    h, w = g0.shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    pr = cv2.perspectiveTransform(c, H).reshape(-1, 2)
    return float(np.mean(np.linalg.norm(pr - c.reshape(-1, 2), axis=1)))


def gray_small(fr):
    """480×270 灰度缩略图：只用来做 ORB，占内存小（40 个锚点约 5MB）。"""
    return cv2.cvtColor(cv2.resize(fr, (480, 270)), cv2.COLOR_BGR2GRAY)


def quad_resid(g0, g1, q0, q1):
    """相邻锚点一致性：把 q0 用 ORB 单应搬到 g1 的空间，和 q1 比，返回 % 台面长边。

    这就是负责人要的那条检查：v0018「锚点框到隔壁台」、v0084「锚点转了 10–15°」
    在覆盖之前就能被这条量出来——同一张台在机位补偿后四角应当几乎重合。
    """
    orb = cv2.ORB_create(600)
    k0, d0 = orb.detectAndCompute(g0, None)
    k1, d1 = orb.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0) < 20 or len(k1) < 20:
        return None
    ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    ms = sorted(ms, key=lambda m: m.distance)[:200]
    if len(ms) < 12:
        return None
    src = np.float32([k0[m.queryIdx].pt for m in ms]).reshape(-1, 1, 2)
    dst = np.float32([k1[m.trainIdx].pt for m in ms]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return None
    s = 480.0 / 960.0
    q = (np.asarray(q0, float).reshape(4, 2) * s).reshape(-1, 1, 2).astype(np.float32)
    w = cv2.perspectiveTransform(q, H).reshape(-1, 2)
    qb = np.asarray(q1, float).reshape(4, 2) * s
    L = max(float(np.linalg.norm(qb[(i + 1) % 4] - qb[i])) for i in range(4))
    return float(np.mean(np.linalg.norm(w - qb, axis=1)) / max(L, 1e-6) * 100.0)


class Tracker(object):
    def __init__(self, model, imgsz, conf, device):
        self.model, self.imgsz, self.conf, self.device = model, imgsz, conf, device

    def predict(self, fr):
        """一帧 → (960 空间四角, 质量 dict)。"""
        res = self.model.predict(fr, conf=self.conf, imgsz=self.imgsz,
                                 verbose=False, device=self.device)[0]
        H, W = res.orig_shape[:2]
        if res.masks is None or len(res.masks) == 0:
            return None, dict(ok=False, conf=0.0, in5=0.0, med=99.0, **{"pass": False})
        # 实例选择：**先看面积**（实测坏帧的面积只有真值的 4%–24%，模型挑了个远处小台子），
        # 掩膜质量只作为门槛（in5/med），不再用"贴得最紧"当选票——小物体反而更贴合。
        best = None
        for k in range(min(4, len(res.masks))):
            mk = res.masks.data[k].cpu().numpy()
            if mk.shape[:2] != (H, W):
                mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
            q, info = fit_from_mask(mk, W, H)
            if q is None:
                continue
            in5, med = float(info.get("in5", 0)), float(info.get("med", 99))
            if in5 < IN5_T or med > MED_T:
                continue
            q960 = canon(q * (960.0 / float(W)))
            ar = abs(0.5 * ((q960[:, 0] * np.roll(q960[:, 1], -1)).sum()
                            - (np.roll(q960[:, 0], -1) * q960[:, 1]).sum()))
            if best is None or ar > best[0]:
                best = (ar, q960, float(res.boxes.conf[k]), in5, med)
        if best is None:
            return None, dict(ok=False, conf=0.0, in5=0.0, med=99.0, **{"pass": False})
        q960 = best[1]
        d = dict(ok=True, conf=best[2], in5=best[3], med=best[4], area=best[0])
        d["pass"] = bool(d["conf"] >= CONF_T and d["in5"] >= IN5_T and d["med"] <= MED_T)
        return q960, d


def run_video(tk, vp, n, per_video, max_gap, depth=3):
    if n <= 0:
        return {}, dict(ok=False, reason="无帧")
    step = max(1, n // per_video)
    grid = list(range(0, n, step))
    frs, _ = read_frames(vp, grid)
    anchors, quals = {}, {}
    ameta, agray = {}, {}          # 每个锚点的质量 + 缩略灰度图（算一致性用）
    for t, fr in frs.items():
        q, d = tk.predict(fr)
        quals[t] = d
        if q is not None and d.get("pass"):
            anchors[t] = q
            ameta[t] = {k: d.get(k) for k in ("conf", "in5", "med", "area")}
            agray[t] = gray_small(fr)

    # ---- 二分补点（批量轮次）----
    # 旧写法每找一帧都从视频第 0 帧顺序扫一遍；v19 有 10067 帧，
    # 40 个缺口 × 每层 7 个中点 → 几十万次 grab，几小时都耗在读盘上。
    # 改成每轮收集全部缺口中点，一次顺序扫描取回，3 轮足够。
    for _ in range(depth):
        ts = sorted(anchors)
        if not ts:
            break
        bounds = [(0, ts[0])] + list(zip(ts, ts[1:])) + [(ts[-1], n - 1)]
        mids = sorted({(a + b) // 2 for a, b in bounds if b - a > max_gap})
        if not mids:
            break
        f2, _ = read_frames(vp, mids)          # 一次顺序扫描取回本轮全部中点
        for m in mids:
            if m in quals or m not in f2:
                continue
            q, info = tk.predict(f2[m])
            quals[m] = info
            if q is not None and info.get("pass"):
                anchors[m] = q
                ameta[m] = {k: info.get(k) for k in ("conf", "in5", "med", "area")}
                agray[m] = gray_small(f2[m])

    ts = sorted(anchors)
    if not ts:
        return {}, dict(ok=False, reason="整段没有合格帧")

    # 相邻锚点一致性（负责人 11-18 第 2 条）：机位补偿后四角应当几乎重合，
    # 不重合说明中间换过台子（v0018）或锚点框歪了（v0084）。只记录，不在这里判。
    cons = []
    for a, b in zip(ts, ts[1:]):
        ga, gb = agray.get(a), agray.get(b)
        r = quad_resid(ga, gb, anchors[a], anchors[b]) if ga is not None and gb is not None else None
        cons.append(dict(a=a, b=b, resid_pct=r))
    # 覆盖：每个帧位取最近锚点；机位在动则线性插值
    keys = sorted(frs.keys())
    frames = {}
    for i in range(n):
        lo = max([t for t in ts if t <= i], default=None)
        hi = min([t for t in ts if t >= i], default=None)
        if lo is None:
            frames[i] = anchors[hi]
            continue
        if hi is None:
            frames[i] = anchors[lo]
            continue
        if lo == hi:
            frames[i] = anchors[lo]
            continue
        moved = False
        if hi - lo > 1:
            a = frs.get(lo, frs.get(keys[0]))
            b = frs.get(hi, frs.get(keys[-1]))
            g0 = cv2.cvtColor(cv2.resize(a, (480, 270)), cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(cv2.resize(b, (480, 270)), cv2.COLOR_BGR2GRAY)
            s = cam_shift(g0, g1)
            moved = (s is not None and s * 2.0 > MOVE_THR)
        if not moved:
            frames[i] = anchors[lo] if (i - lo) <= (hi - i) else anchors[hi]
        else:
            w = (i - lo) / float(hi - lo)
            frames[i] = (1 - w) * anchors[lo] + w * anchors[hi]
    return frames, dict(ok=True, anchors=len(ts), sampled=len(quals), span=n,
                        med_gap=float(np.median(np.diff(ts))) if len(ts) > 1 else 0.0,
                        max_gap=float(np.max(np.diff(ts))) if len(ts) > 1 else 0.0,
                        anchors_meta=[dict(t=t, **{k: ameta.get(t, {}).get(k) for k in
                                                   ("conf", "in5", "med", "area")}) for t in ts],
                        anchor_consistency=cons)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default=HUMAN)
    ap.add_argument("--model", default="/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt")
    ap.add_argument("--out", default="/gemini/data-1/tbl50_human/tracks.json")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--per-video", type=int, default=40, help="每段视频初始采样多少帧")
    ap.add_argument("--max-gap", type=int, default=45, help="合格帧之间允许多大间隔（帧）")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--device", default="0")
    ap.add_argument("--videos", default="", help="只跑这些 video_id（逗号分隔）")
    ap.add_argument("--lock", default="/gemini/code/zoo/gpu_big.lock")
    ap.add_argument("--lock-wait", type=int, default=1800)
    a = ap.parse_args()
    if a.lock and hold_lock(a.lock, a.lock_wait) is None:
        print("等锁超时，退出码 2", flush=True)
        sys.exit(2)
    from ultralytics import YOLO
    tk = Tracker(YOLO(a.model), a.imgsz, a.conf, a.device)
    rows = json.load(open(a.human, encoding="utf-8"))
    vids = sorted({r["video_id"] for r in rows})
    if a.videos:
        want = {int(x) for x in a.videos.split(",") if x.strip()}
        vids = [v for v in vids if v in want]
    out = {}
    if os.path.exists(a.out):                 # 断点续跑：已经算过的视频直接跳过
        try:
            out = json.load(open(a.out, encoding="utf-8"))
            print("续跑：已有 %d 段结果" % len(out), flush=True)
        except Exception:
            out = {}
    for i, v in enumerate(vids):
        if str(v) in out:                     # 已算过
            continue
        vp = os.path.join(VIDEOS, "v%d.mp4" % v)
        if not os.path.exists(vp):
            continue
        cap = cv2.VideoCapture(vp)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        frames, meta = run_video(tk, vp, n, a.per_video, a.max_gap)
        out[str(v)] = dict(frames={str(k): np.asarray(q, float).tolist() for k, q in frames.items()},
                           n=n, **{k: v2 for k, v2 in meta.items() if k != "ok"}, ok=meta.get("ok", False))
        # 每段单独落盘 + 原子替换：2.4 小时的活，中途被抢占不能全丢；
        # 直接写目标文件会让并发读取读到半个 JSON（实测踩过）。
        tmp = a.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, a.out)
        print("  %3d/%d  v%-4d 总帧 %5d  锚 %3d  中位缺口 %4.0f  最大缺口 %4.0f  %s"
              % (i + 1, len(vids), v, n, meta.get("anchors", 0), meta.get("med_gap", 0),
                 meta.get("max_gap", 0), "" if meta.get("ok") else meta.get("reason", "")),
              flush=True)
    # 收尾整份落盘也必须原子替换：22:43 那次全量跑完时，收尾这一句直接 open(...,"w")
    # 把 27MB 从头写，读的人正好撞上就拿到半个 JSON（实测报 Expecting ',' delimiter）。
    # 下一次运行若在 try/except 里读到坏文件会把 out 置 {}，等于 58 段全部重跑。
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, a.out)
    print("TRACK_OK %d 段视频 → %s" % (len(out), a.out))


if __name__ == "__main__":
    main()
