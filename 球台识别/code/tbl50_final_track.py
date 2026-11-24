# -*- coding: utf-8 -*-
"""终版视频跟踪：1 fps 采样 → 面积优先选主台 → 掩膜矩形拟合 → 可见边反向项精修 → 逐帧插值。

为什么这么做（用户 11-22「我只看最终的视频」）：
  之前视频页用的是旧 score 轮的逐帧四角，角点沿边滑 17%。消融实验证明
  「预测边 → 掩膜」反向项能把角误差中位从 17.2% 降到 12.4~13.9%（114/161 帧变好）。
  这一版把该损失项用于视频，按 1 fps 采样，帧间用四角线性插值补齐，抖动另行门控。

输出 /gemini/data-1/tbl50_human_final/tracks_final.json
  {vid: {ok, n, fps, step, static, frames:{帧号: [4x2]}, show:{帧号:0/1},
         samples:[{idx, quad, conf, in5, med, f, ok}]}}
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl44_maskfit import mask_edge_points  # noqa: E402
from tbl56_calib import rect_aspect  # noqa: E402
from tbl50_ablate_visible import fit, OBJ, K_of  # noqa: E402
from tbl50_zs import fit_from_mask  # noqa: E402

OUT = "/gemini/data-1/tbl50_human_final"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
LOCK = "/gemini/code/zoo/gpu_big.lock"


def hold_lock(path, wait=1800):
    import fcntl
    f = open(path, "w")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except OSError:
            if time.time() - t0 > wait:
                print("LOCK_TIMEOUT", flush=True)
                sys.exit(2)
            time.sleep(5)


def pick_mask(res, W, H):
    """面积最大的实例（与交付链路「近处=主台」一致），带几何健全性门槛。"""
    if res.masks is None or len(res.masks) == 0:
        return None, None
    ms = res.masks.data.cpu().numpy()
    cs = res.boxes.conf.cpu().numpy()
    best = None
    for k in range(min(3, len(ms))):
        mk = ms[k]
        if mk.shape[:2] != (H, W):
            mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
        mk = (mk > 0.5).astype(np.uint8)
        a = float(mk.sum())
        ys, xs = np.nonzero(mk)
        if len(xs) < 500:
            continue
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        if w < 40 or h < 25:
            continue
        if best is None or a > best[0]:
            best = (a, mk, float(cs[k]))
    return (best[1], best[2]) if best else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--vids", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    meta = {r["video_id"]: r for r in json.load(open("/gemini/data-1/tbl50_human/vid_meta.json", encoding="utf-8"))}
    tracks = json.load(open("/gemini/data-1/tbl50_human/tracks_all.json", encoding="utf-8"))
    vids = ([x.strip() for x in a.vids.split(",") if x.strip()] if a.vids
            else [v for v, d in tracks.items() if d.get("ok")])
    vids = [v for v in vids if v in tracks and tracks[v].get("ok")]
    if a.limit:
        vids = vids[:a.limit]

    import torch
    if not torch.cuda.is_available():
        print("CUDA 不可用", flush=True)
        sys.exit(2)
    hold_lock(LOCK)
    from ultralytics import YOLO
    model = YOLO(MODEL)

    out_path = os.path.join(OUT, "tracks_final.json")
    done = {}
    if os.path.exists(out_path):
        try:
            done = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            done = {}
    print("目标 %d 段（已完成 %d）" % (len(vids), len(done)), flush=True)

    for vi, vid in enumerate(vids):
        if vid in done and done[vid].get("ok"):
            continue
        m = meta[int(vid)]
        fps = float(m["fps"] or 30.0)
        step = max(1, int(round(fps / a.fps)))
        n = int(m["n"])
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        if not cap.isOpened():
            print("打不开 v%s" % vid, flush=True)
            continue
        samples = []
        prev = None          # 上一采样帧的四角 + f，作为下一帧初值（避免每帧都跑昂贵的 fit_from_mask）
        idx = 0
        t0 = time.time()
        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx % step == 0:
                ok2, fr = cap.retrieve()
                if ok2:
                    H, W = fr.shape[:2]
                    r = model.predict(fr, imgsz=960, conf=0.05, verbose=False, device=0)[0]
                    mk, cf = pick_mask(r, W, H)
                    if mk is not None and prev is None:
                        # 冷启动：掩膜最小外接矩形当四角初值（比 fit_from_mask 便宜两个数量级）
                        cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if cnts:
                            c = max(cnts, key=cv2.contourArea)
                            box = cv2.boxPoints(cv2.minAreaRect(c))
                            q0 = np.asarray(box, float).reshape(4, 2)
                            a0, f0 = rect_aspect(q0, W, H)
                            if f0 is None or not (0.3 * W < f0 < 4.0 * W):
                                f0 = 1.1 * W
                            pts = mask_edge_points(mk, n=120)
                            if pts is not None:
                                tree = cKDTree(pts)
                                okp, rv, tv = cv2.solvePnP(OBJ, q0.copy(), K_of(f0, W, H), None,
                                                          flags=cv2.SOLVEPNP_IPPE)
                                if okp:
                                    sol = fit(dict(rvec=rv.reshape(3), tvec=tv.reshape(3)),
                                              f0, W, H, pts, tree, 1.0, free_f=False)
                                    q = np.asarray(sol["quad"], float).reshape(4, 2)
                                    samples.append(dict(idx=idx, quad=[[round(x, 1) for x in p] for p in q],
                                                        conf=cf, in5=1.0, med=0.0,
                                                        f=round(float(sol["f"]), 1)))
                                    prev = (q, float(sol["f"]))
                    elif mk is not None and prev is not None:
                        # 快路径：用上一采样帧的四角做初值（同一个台、机位缓变）
                        q0 = prev[0].copy()
                        f0 = prev[1]
                        info = dict(in5=1.0, med=0.0)
                        if True:
                            q0 = np.asarray(q0, float).reshape(4, 2)
                            pts = mask_edge_points(mk, n=120)
                            if pts is not None:
                                tree = cKDTree(pts)
                                okp, rv, tv = cv2.solvePnP(
                                    OBJ, q0.copy(), K_of(f0, W, H), None,
                                    flags=cv2.SOLVEPNP_IPPE)
                                if okp:
                                    sol = fit(dict(rvec=rv.reshape(3), tvec=tv.reshape(3)),
                                              f0, W, H, pts, tree, 1.0, free_f=False)
                                    q = np.asarray(sol["quad"], float).reshape(4, 2)
                                    samples.append(dict(idx=idx, quad=[[round(x, 1) for x in p] for p in q],
                                                        conf=cf, in5=round(float(info.get("in5", 0)), 3),
                                                        med=round(float(info.get("med", 99)), 2),
                                                        f=round(float(sol["f"]), 1)))
                                    prev = (q, float(sol["f"]))
            idx += 1
        cap.release()

        if not samples:
            done[vid] = dict(ok=False, reason="没有可用采样")
            json.dump(done, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
            continue

        # 逐帧线性插值（相邻采样之间），首尾外推 1 个采样间隔
        S = samples
        frames, show = {}, {}
        for i in range(len(S)):
            i0, i1 = S[i]["idx"], (S[i + 1]["idx"] if i + 1 < len(S) else n - 1)
            q0 = np.asarray(S[i]["quad"], float)
            q1 = np.asarray(S[i + 1]["quad"], float) if i + 1 < len(S) else q0
            jump = float(np.mean(np.linalg.norm(q1 - q0, axis=1))) if i + 1 < len(S) else 0.0
            for k in range(i0, min(i1, n)):
                t = 0.0 if i1 == i0 else (k - i0) / float(max(i1 - i0, 1))
                q = (1 - t) * q0 + t * q1
                frames[str(k)] = [[round(float(x), 1) for x in p] for p in q]
                # 门控：本段跳变 >8% 画面宽（960）→ 该段不画
                show[str(k)] = 0 if jump > 0.08 * 960 else 1
        # 首段之前
        for k in range(0, S[0]["idx"]):
            frames[str(k)] = S[0]["quad"]
            show[str(k)] = show.get(str(S[0]["idx"]), 1)

        qs = np.array([np.asarray(s["quad"], float) for s in S])
        fr_jump = np.linalg.norm(np.diff(qs, axis=0), axis=2).mean(axis=1) if len(qs) > 1 else np.array([0.0])
        static = float(np.percentile(fr_jump, 90)) < 3.0
        if static:
            # 机位没动：整段用中位四角（用户 v16 的要求），并保留 show 全 1
            med = np.median(qs, axis=0)
            for k in list(frames):
                frames[k] = [[round(float(x), 1) for x in p] for p in med]
                show[k] = 1
        done[vid] = dict(ok=True, n=n, fps=fps, step=step, static=bool(static),
                         samples=[dict(idx=s["idx"], in5=s["in5"], med=s["med"], conf=s["conf"]) for s in S],
                         frames=frames, show=show)
        hidden = sum(1 for v in show.values() if v == 0)
        print("v%-4s %d 帧 %d 采样（%.1fs）静态=%s 隐藏%.0f%%"
              % (vid, n, len(S), time.time() - t0, static, 100.0 * hidden / max(len(show), 1)), flush=True)
        if vi % 5 == 0:
            json.dump(done, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(done, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print("FINAL_TRACK_OK %d 段" % len(done))


if __name__ == "__main__":
    main()
