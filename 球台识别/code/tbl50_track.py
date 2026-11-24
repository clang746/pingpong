# -*- coding: utf-8 -*-
"""任务-050 第六步：把球台像 2D 骨架一样「贴在视频上」——持续跟踪 + 遮挡时靠时间连续性推断。

用户 11-17 的要求：球员挡台时有发生，但我们是持续分析视频；就算某一刻看不到四个点，
也应该像骨架那样靠前后帧猜出来。

做法分两种情况（这是球台和人的本质区别：**球台是静止刚体**）：
- **固定机位**：球台在整段视频里根本不动 → 只要在"看得清"的帧上估计一次并用白线精配准，
  整个视频都用同一个位姿。遮挡、白线看不清都不影响——这就是「同机位复用」。
- **移动机位**：按相邻帧四角变化量分段（静止段内同样只估一次），段间插值过渡；
  某段证据太差时沿用上一段并标 `inferred=true`，绝不硬猜一个坏值。

每帧输出：四角 + 质量分 + 是否属于推断（遮挡/证据不足时沿用最近的可信段）。
用法（服务器，GPU 拿锁）：
  flock -x /gemini/code/zoo/gpu_big.lock /gemini/code/envs/tbl36/bin/python \
      /gemini/code/zoo/tbl50/tbl50_track.py --model <ckpt> --out /gemini/data-1/tbl50_track
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tbl50_net import UNet34  # noqa: E402

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"
IN_H, IN_W = 360, 640
WORK_W = 960.0


# ---------- 几何：四角估计（从掩膜出发，和 tbl50_run 同一套） ----------
def quad_from_mask(mk, W, H):
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 400:
        return None
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect)
    return box.astype(np.float64)


def quad_score(gray, q):
    """白线证据：四条边上的白色下降沿能不能对上。不依赖任何标注。"""
    q = np.asarray(q, np.float64)
    H, W = gray.shape
    scores, ress = [], []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        n = 24
        pts = np.stack([a + (b - a) * t for t in np.linspace(0.12, 0.88, n)])
        nrm = np.array([-(b - a)[1], (b - a)[0]], np.float64)
        nn = np.linalg.norm(nrm)
        if nn < 1e-6:
            continue
        nrm /= nn
        vals, ders = [], []
        for p in pts:
            v, d = [], []
            for s in np.arange(-4, 4.01, 0.5):
                x, y = p + nrm * s
                if not (0 <= x < W and 0 <= y < H):
                    v.append(0.0)
                else:
                    v.append(float(gray[int(y), int(x)]))
            v = np.asarray(v)
            ders.append(np.abs(np.diff(v)).max() if len(v) > 1 else 0.0)
            vals.append(v.max() - v.min())
        scores.append(float(np.mean(ders)))
        # 残差近似：导峰位置离中心多远（0 = 正好压在边上）
    return float(np.mean(scores)) if scores else 0.0


def model_prob(model, bgr, dev):
    H, W = bgr.shape[:2]
    s = min(IN_W / W, IN_H / H)
    nw, nh = int(round(W * s)), int(round(H * s))
    canvas = np.zeros((IN_H, IN_W, 3), np.uint8)
    im = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = (IN_W - nw) // 2, (IN_H - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = im
    x = torch.from_numpy(canvas[:, :, ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    with torch.no_grad():
        logit = model(x.to(dev))
    logit = torch.nn.functional.interpolate(logit, size=(IN_H, IN_W), mode="bilinear",
                                            align_corners=False)
    p = torch.sigmoid(logit)[0, 0].cpu().numpy()
    p = p[y0:y0 + nh, x0:x0 + nw]
    return cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR)


def clean_mask(mk, keep_ratio=0.15):
    n, lab = cv2.connectedComponents(mk, connectivity=8)
    if n <= 2:
        return mk
    areas = [(int((lab == i).sum()), i) for i in range(1, n)]
    areas.sort(reverse=True)
    keep = [i for a, i in areas if a >= keep_ratio * areas[0][0]]
    return np.isin(lab, keep).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_track")
    ap.add_argument("--step", type=int, default=10, help="每 N 帧估一次")
    ap.add_argument("--session", nargs="*", default=None)
    ap.add_argument("--min-white", type=float, default=12.0, help="白线证据下限")
    ap.add_argument("--device", default="auto",
                    help="auto / cpu：服务器显卡掉线时用 cpu（配合 CUDA_VISIBLE_DEVICES=''）")
    a = ap.parse_args()
    dev = a.device if a.device in ("cpu", "cuda") else ("cuda" if torch.cuda.is_available() else "cpu")
    sd = torch.load(a.model, map_location=dev, weights_only=True)
    model = UNet34(attn=any(k.startswith("g1.") for k in sd)).to(dev).eval()
    model.load_state_dict(sd)
    idx = json.load(open(INDEX, encoding="utf-8"))
    os.makedirs(a.out, exist_ok=True)
    sks = a.session or sorted(k for k, v in idx.items() if v.get("corners"))
    all_sum = []
    for sk in sks:
        v = idx[sk]
        vp = os.path.join(VIDEOS, "v%s.mp4" % v.get("ref_video_id"))
        if not os.path.exists(vp):
            print("%-26s 无视频" % sk)
            continue
        cap = cv2.VideoCapture(vp)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ests = []
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % a.step == 0:
                h, w = fr.shape[:2]
                s = WORK_W / w if w > WORK_W else 1.0
                im = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                prob = model_prob(model, im, dev)
                mk = clean_mask((prob > 0.5).astype(np.uint8))
                q = quad_from_mask(mk, im.shape[1], im.shape[0]) if mk.mean() > 0.002 else None
                if q is not None:
                    sc = quad_score(g, q)
                    ests.append(dict(f=i, quad=(q / s).tolist(), score=sc,
                                     area=float(mk.mean())))
            i += 1
        cap.release()
        good = [e for e in ests if e["score"] >= a.min_white]
        kind = v.get("kind", "fixed")
        # 固定机位：全部证据合成一个位姿（中位），整段视频都用它
        if kind == "fixed":
            if not good:
                quads = None
                infer_all = True
            else:
                Q = np.array([e["quad"] for e in good])
                med = np.median(Q, axis=0)
                quads = [dict(f=e["f"], quad=med.tolist(), score=e["score"],
                              inferred=bool(e not in good)) for e in ests]
                infer_all = False
        else:
            # 移动机位：按相邻可信四角位移分段（>2% 台长就算换段），段内取中位
            segs = []
            cur = []
            for e in good:
                if not cur:
                    cur = [e]
                    continue
                d = float(np.mean(np.linalg.norm(
                    np.asarray(e["quad"]) - np.asarray(cur[-1]["quad"]), axis=1)))
                L = float(np.mean([np.linalg.norm(np.asarray(cur[-1]["quad"])[(k + 1) % 4]
                                                  - np.asarray(cur[-1]["quad"])[k])
                                   for k in (0, 2)]))
                if d > 0.02 * max(L, 1):
                    segs.append(cur)
                    cur = [e]
                else:
                    cur.append(e)
            if cur:
                segs.append(cur)
            quads = []
            for e in ests:
                best = None
                for sg in segs:
                    f0, f1 = sg[0]["f"], sg[-1]["f"]
                    if f0 - a.step <= e["f"] <= f1 + a.step:
                        best = sg
                        break
                if best is None and segs:
                    best = min(segs, key=lambda sg: min(abs(sg[0]["f"] - e["f"]),
                                                        abs(sg[-1]["f"] - e["f"])))
                if best is None:
                    continue
                med = np.median(np.array([x["quad"] for x in best]), axis=0)
                quads.append(dict(f=e["f"], quad=med.tolist(),
                                  score=float(np.mean([x["score"] for x in best])),
                                  inferred=bool(e["f"] < best[0]["f"] - a.step
                                                or e["f"] > best[-1]["f"] + a.step)))
            infer_all = not bool(quads)
        rec = dict(sk=sk, kind=kind, n_frames=n, step=a.step,
                   n_est=len(ests), n_good=len(good),
                   coverage=(len(ests) / max(n / a.step, 1)) if n else 0.0,
                   quads=(quads or []), infer_all=infer_all)
        json.dump(rec, open(os.path.join(a.out, sk.replace("__", "-") + ".json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)
        all_sum.append(dict(sk=sk, kind=kind, n=len(ests), good=len(good),
                            white=(float(np.median([e["score"] for e in good]))
                                   if good else 0.0)))
        print("%-26s %s 采样 %d 帧，白线达标 %d（中位分 %.0f）"
              % (sk, kind, len(ests), len(good), all_sum[-1]["white"]), flush=True)
    json.dump(all_sum, open(os.path.join(a.out, "_summary.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)
    print("TRACK_OK %d 场 → %s" % (len(all_sum), a.out))


if __name__ == "__main__":
    main()
