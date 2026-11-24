# -*- coding: utf-8 -*-
"""任务-049 · M1b：只到 2D，量「4 倍抽帧到底削掉多少腕速峰」。

## 为什么退到 2D

M1 想让 GVHMR 吃 120 fps 拿更高时间分辨率，实测**这条路不通**：
  每帧位移 p99  120fps 0.52 m / 60fps 0.32 m / 30fps 0.35 m
  真实运动下应分别 ≈0.09 / 0.17 / 0.35 m（1/4、1/2、1）
  → 120 fps 反而**比 30 fps 还大**，是模型逐帧编出来的抖动（末端能看到单帧 0.5 m 来回跳）
GVHMR 是按 30 fps 训练的，喂更密的帧它的时序先验就崩。所以**不能用它来回答"30 fps 是否削峰"**。

## 那就用 2D

YOLO-pose 没有时序先验，同一帧喂进去结果一样，**帧率只会影响"采样密不密"**，
正好是我们要量的那个效应。代价：2D 是投影，会压掉朝镜头方向的分量，
所以**这不是 3D 结论**；它能回答的只有一件事 ——
**"手腕轨迹的尖峰在 4 倍抽帧后还剩下多少比例"**，这个比例主要由轨迹的陡峭程度决定，
和维度基本无关（投影是线性的，峰的位置大致保留）。

这条数拿到手，047 的 A 口径才有个绝对参照：0.982 是"保住 F 的 98.2%"，
而 F 本身的峰在 30 fps 上可能已经只剩真值的 X%。

用法：
  /gemini/code/envs/rv48/bin/python hum49_fps2d.py --cases game_1:12314 --strides 1,2,4
"""
import argparse
import json
import os
import sys

import numpy as np

OPENTT = "/gemini/data-1/openttgames"
WEIGHTS = "/gemini/code/zoo/rv48/yolov8n-pose.pt"
HALF = 144
SRC_FPS = 120.0


def log(m):
    print("[m1b] %s" % m, flush=True)


def cut(src, f0, n_src, stride):
    import cv2
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(src)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f0))
    frames, i = [], 0
    while i < n_src:
        ok, img = cap.read()
        if not ok:
            break
        if i % stride == 0:
            frames.append(img)
        i += 1
    cap.release()
    return frames, w, h


def medfilt_time(v, fps, ms=100.0):
    k = max(1, int(round(fps * ms / 1000.0)))
    if k <= 1:
        return np.asarray(v, float)
    if k % 2 == 0:
        k += 1
    pad = k // 2
    vp = np.pad(np.asarray(v, float), pad, mode="edge")
    return np.median(np.stack([vp[i:i + len(v)] for i in range(k)]), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--strides", default="1,2,4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ball", default="/tmp/opentt_json")
    a = ap.parse_args()

    from ultralytics import YOLO
    pose = YOLO(WEIGHTS)
    strides = [int(x) for x in a.strides.split(",")]
    report = {}

    for case in a.cases:
        v, fs = case.split(":")
        fimp = int(fs)
        f0 = fimp - HALF
        log("=== %s f=%d ===" % (v, fimp))
        per = {}
        ref = None
        # 击球帧的球（±2 源帧就近取），用来定"哪个人在击球"
        uv_imp, bd = None, 10 ** 9
        bj = json.load(open(os.path.join(a.ball, "%s_ball.json" % v), encoding="utf-8"))
        for kk, q in bj.items():
            if float(q.get("x", -1)) < 0:
                continue
            dd = abs(int(kk) - fimp)
            if dd <= 2 and dd < bd:
                bd, uv_imp = dd, (float(q["x"]), float(q["y"]))
        for st in strides:
            fname = "%dfps" % int(round(SRC_FPS / st))
            frames, w, h = cut(os.path.join(OPENTT, v + ".mp4"), f0, 2 * HALF + 1, st)
            res = []
            for s in range(0, len(frames), 48):
                res += pose.predict(frames[s:s + 48], verbose=False, device="cpu")
            idx_imp = (fimp - f0) // st
            # 人只挑一次（三档共用同一个 ref 框），否则比出来的差异里会混进"挑人不同"。
            # 规则：击球那一帧，**框里含球的**那个人就是击球者（球在拍面上）；
            # 没有球坐标时退回画面里最大的那个人。
            if ref is None:
                r = res[idx_imp]
                if r.boxes is None or len(r.boxes) == 0:
                    log("  击球帧没检到人")
                    break
                bx = r.boxes.xyxy.cpu().numpy()
                j = int(np.argmax((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])))
                if uv_imp is not None:
                    ins = [i for i, b in enumerate(bx)
                           if b[0] <= uv_imp[0] <= b[2] and b[1] <= uv_imp[1] <= b[3]]
                    if ins:
                        j = ins[0]
                ref = bx[j]
            # 逐帧跟同一人
            xyxy = np.zeros((len(res), 4), np.float32)
            kp = np.zeros((len(res), 17, 3), np.float32)
            cur = ref
            for t, r in enumerate(res):
                if r.boxes is None or len(r.boxes) == 0:
                    xyxy[t] = cur
                    continue
                bx = r.boxes.xyxy.cpu().numpy()
                x0 = np.maximum(bx[:, 0], cur[0]); y0 = np.maximum(bx[:, 1], cur[1])
                x1 = np.minimum(bx[:, 2], cur[2]); y1 = np.minimum(bx[:, 3], cur[3])
                inter = np.maximum(0, x1 - x0) * np.maximum(0, y1 - y0)
                ar = (cur[2] - cur[0]) * (cur[3] - cur[1])
                are = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
                j = int(np.argmax(inter / np.maximum(ar + are - inter, 1e-6)))
                cur = bx[j]
                xyxy[t] = cur
                xy = r.keypoints.xy.cpu().numpy()[j]
                cf = (r.keypoints.conf.cpu().numpy()[j] if r.keypoints.conf is not None
                      else np.ones(17))
                kp[t, :, :2], kp[t, :, 2] = xy, cf
            fps = SRC_FPS / st
            # 用「击球帧那两只腕里更快的」当持拍手，三档保持一致
            sp = {}
            for nm, j in (("L", 9), ("R", 10)):
                d = np.linalg.norm(np.diff(kp[:, j, :2], axis=0), axis=-1) * fps
                d = np.nan_to_num(d, nan=0.0, posinf=0.0)
                sp[nm] = np.r_[d, d[-1] if len(d) else 0.0]
            per[fname] = {
                "n": len(frames), "fps": fps,
                "peak_raw": {k: float(x.max()) for k, x in sp.items()},
                "peak_100ms": {k: float(medfilt_time(x, fps).max()) for k, x in sp.items()},
                "at_impact": {k: float(x[min(idx_imp, len(x) - 1)]) for k, x in sp.items()},
                "step_p99": float(np.percentile(np.linalg.norm(
                    np.diff(kp[:, 10, :2], axis=0), axis=-1), 99)),
            }
            log("  %-6s 帧 %3d  %s 腕峰 raw %6.1f px/s  100ms %6.1f  (%.0fs)"
                % (fname, len(frames), "%.0ffps" % fps,
                   max(per[fname]["peak_raw"].values()),
                   max(per[fname]["peak_100ms"].values()), 0))
        if len(per) >= 2:
            names = list(per)
            hi, lo = names[0], names[-1]
            r = {k: per[hi]["peak_100ms"][k] / max(per[lo]["peak_100ms"][k], 1e-9)
                 for k in ("L", "R")}
            per["ratio"] = r
            log("  比值 %s/%s（100ms）：左腕 %.3f 右腕 %.3f；每帧位移 p99 %.1f vs %.1f px"
                % (hi, lo, r["L"], r["R"], per[hi]["step_p99"], per[lo]["step_p99"]))
        report["%s_%06d" % (v, fimp)] = per

    json.dump(report, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("写出 %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
