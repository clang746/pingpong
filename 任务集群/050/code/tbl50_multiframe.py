# -*- coding: utf-8 -*-
"""任务-050 第十一轮：**多帧合议**（同一段视频取多帧、先测机位动没动、再取中位）。

为什么这一步
------------
960 微调 + 精配准已经到中位 0.64%、≤5% 95%，但还剩 3 帧错的（lessons__004/006/022），
共同点是**球员几乎挡死台面、或台面贴着画面边缘**。这类单帧本来就看不全，
人眼也是靠前后帧推的——这正是用户 11-17 说的「就算不能时刻看到 4 个点，也可以猜」。

做法（负责人第 4 条：机位会动，先检测再合）
------------------------------------------
1. 在标签帧 f 前后取 K 帧（默认 ±12 帧、步长 4）；
2. **机位检测**：对每帧与 f 做 ORB + 单应，把画面四角投影过去，量四个角的平均位移；
   ≤ 6px 认为机位没动（可以合），否则只信 f 自己那一帧，并标 `moving`；
3. 合议：对 K 个四角取中位（先按到中位的距离剔飞点，阈值 5% 台长）；
4. 顺带产出两个把握度信号：**帧间离散度**（合议前后的 MAD）和**参与帧数**。

另外每帧都做一次"视频对不对得上"的自检：把 f 帧从视频里读出来，和标签图比对，
不一致就整条跳过并标 `video_mismatch`（防止 video_id 映射错）。

用法（GPU）：
  /gemini/code/envs/zs10/bin/python tbl50_multiframe.py --model out_seg960/run/weights/best.pt \
      --out /gemini/data-1/tbl50_human/pred_mf.json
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


def read_frames(vp, idxs):
    """顺序读（seek 在这台机器上极慢，实测 1s/次；顺序 grab 15ms/帧）。"""
    out = {}
    cap = cv2.VideoCapture(vp)
    if not cap.isOpened():
        return out
    cur = 0
    for t in sorted(set(idxs)):
        while cur < t:
            if not cap.grab():
                break
            cur += 1
        ok, fr = cap.read()
        cur += 1
        if ok:
            out[t] = fr
    cap.release()
    return out


def cam_shift(g0, g1):
    """两帧背景的单应 → 画面四角的平均位移 px（960 空间）。返回 (位移, 匹配数)。"""
    orb = cv2.ORB_create(700)
    k0, d0 = orb.detectAndCompute(g0, None)
    k1, d1 = orb.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0) < 20 or len(k1) < 20:
        return None, 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ms = sorted(bf.match(d0, d1), key=lambda m: m.distance)[:250]
    if len(ms) < 15:
        return None, len(ms)
    src = np.float32([k0[m.queryIdx].pt for m in ms]).reshape(-1, 1, 2)
    dst = np.float32([k1[m.trainIdx].pt for m in ms]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return None, len(ms)
    h, w = g0.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    pr = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    return float(np.mean(np.linalg.norm(pr - corners.reshape(-1, 2), axis=1))), len(ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default=HUMAN)
    ap.add_argument("--model", default="/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt")
    ap.add_argument("--out", default="/gemini/data-1/tbl50_human/pred_mf.json")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--span", type=int, default=12, help="前后各取多少帧")
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--move-thr", type=float, default=6.0, help="四角平均位移超过多少 px 算机位在动")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--lock", default="/gemini/code/zoo/gpu_big.lock")
    ap.add_argument("--lock-wait", type=int, default=1800)
    a = ap.parse_args()
    if a.lock and hold_lock(a.lock, a.lock_wait) is None:
        print("等锁超时，退出码 2", flush=True)
        sys.exit(2)
    from ultralytics import YOLO
    model = YOLO(a.model)

    rows = json.load(open(a.human, encoding="utf-8"))
    if a.limit:
        rows = rows[:a.limit]
    base = os.path.dirname(a.human)
    out, diag = {}, []
    for n, r in enumerate(rows):
        vp = os.path.join(VIDEOS, "v%d.mp4" % r["video_id"])
        if not os.path.exists(vp):
            diag.append(dict(frame_id=r["frame_id"], ok=False, reason="无视频"))
            continue
        f0 = int(r["frame_no"])
        idxs = [f0 + d for d in range(-a.span, a.span + 1, a.step)]
        idxs = [max(0, t) for t in idxs]
        frs = read_frames(vp, idxs)
        if f0 not in frs:
            diag.append(dict(frame_id=r["frame_id"], ok=False, reason="读不到该帧"))
            continue
        # 自检：视频里这一帧和标签图是不是同一张
        ref = cv2.imread(os.path.join(base, r["img"]))
        if ref is None:
            diag.append(dict(frame_id=r["frame_id"], ok=False, reason="标签图读不到"))
            continue
        # 标签图有 960×540 也有 960×544（源视频宽高比不同），统一缩到 480×270 再比
        a_ref = cv2.resize(ref, (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32)
        a_got = cv2.resize(frs[f0], (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32)
        diff = float(np.mean(np.abs(a_got - a_ref)))
        if diff > 25:
            diag.append(dict(frame_id=r["frame_id"], ok=False,
                             reason="视频与标签图不一致(差 %.0f)" % diff))
            continue
        # 机位检测：以 f0 为基准
        g0 = cv2.cvtColor(cv2.resize(frs[f0], (480, 270)), cv2.COLOR_BGR2GRAY)
        shifts = []
        for t, fr in frs.items():
            if t == f0:
                continue
            g1 = cv2.cvtColor(cv2.resize(fr, (480, 270)), cv2.COLOR_BGR2GRAY)
            s, nm = cam_shift(g0, g1)
            if s is not None:
                shifts.append(s * 2.0)      # 480 → 960
        moving = bool(shifts) and float(np.median(shifts)) > a.move_thr
        use = [f0] if moving else sorted(frs.keys())
        imgs = [frs[t] for t in use]
        res = model.predict(imgs, conf=a.conf, imgsz=a.imgsz, verbose=False, device=a.device)
        quads, qinfo = [], []
        for rr in res:
            if rr.masks is None or len(rr.masks) == 0:
                continue
            H, W = rr.orig_shape[:2]
            best = None
            for k in range(min(2, len(rr.masks))):
                mk = rr.masks.data[k].cpu().numpy()
                if mk.shape[:2] != (H, W):
                    mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
                q, info = fit_from_mask(mk, W, H)
                if q is None:
                    continue
                sc = float(info.get("in5", 0)) - float(info.get("med", 99)) / 12.0
                if best is None or sc > best[0]:
                    best = (sc, q, float(info.get("in5", 0)), float(info.get("med", 99)))
            if best is not None:
                # 视频是原始分辨率（常见 1920 宽），四角先换算到 960 空间再参与合议/评分
                sc960 = 960.0 / float(rr.orig_shape[1])
                quads.append(best[1] * sc960)
                qinfo.append(dict(q=(best[1] * sc960).tolist(), in5=best[2], med=best[3]))
        if not quads:
            diag.append(dict(frame_id=r["frame_id"], ok=False, reason="全帧都没出四角"))
            continue
        Q = np.array(quads)
        med = np.median(Q, axis=0)
        side = 0.5 * (np.linalg.norm(med[1] - med[0]) + np.linalg.norm(med[2] - med[3]))
        d2 = np.linalg.norm(Q - med, axis=2).mean(1)
        keep = d2 <= max(0.05 * side, 8.0)
        if keep.sum() < max(2, len(Q) // 3):
            keep = np.ones(len(Q), bool)
        med2 = np.median(Q[keep], axis=0)
        spread_all = float(np.median(np.linalg.norm(Q - med, axis=2)))
        spread_in = float(np.median(np.linalg.norm(Q[keep] - med2, axis=2)))
        out[r["frame_id"]] = canon(med2).tolist()
        try:
            i0 = use.index(f0)
            base_q = canon(quads[i0]).tolist()
            base_in5, base_med = qinfo[i0]["in5"], qinfo[i0]["med"]
        except (ValueError, IndexError):
            base_q, base_in5, base_med = None, 0.0, 99.0
        diag.append(dict(frame_id=r["frame_id"], ok=True, n_frame=len(Q), all=qinfo,
                         idx=list(use),
                         n_keep=int(keep.sum()), moving=moving,
                         shift=float(np.median(shifts)) if shifts else None,
                         spread_all=spread_all, spread_in=spread_in,
                         img_diff=diff, base=base_q, base_in5=base_in5, base_med=base_med))
        if n % 10 == 0:
            print("  %3d/%d %-20s 帧 %d/%d 机位%s 抖动 %.1f→%.1fpx"
                  % (n, len(rows), r["frame_id"], int(keep.sum()), len(Q),
                     "动" if moving else "静", spread_all, spread_in), flush=True)
    json.dump(dict(frames=out, diag=diag), open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    nm = sum(1 for d in diag if d.get("moving"))
    print()
    print("MF_OK %d/%d 帧出四角（其中 %d 帧判定机位在动、只用单帧）→ %s"
          % (len(out), len(rows), nm, a.out))


if __name__ == "__main__":
    main()
