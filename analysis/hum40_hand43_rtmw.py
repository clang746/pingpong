#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任务-043 第 2 步 · RTMW（独立 2D 手部点）在 13 段原始帧上提点。

严格按任务单：
  * rtmlib `Wholebody`，mode='performance'（384×288，手部 AP 66.3，比 balanced 59.8 好），
    后端 onnxruntime / **CPU**；
  * 在**整帧**上跑（帧号取 npz 的 `frames`，视频路径只从平台库 `mode=ro` 读取），
    **不做手部 ROI 裁剪**（不像 HaMeR 那样裁空间）——整帧检测人，再用 H 的人框按 IoU
    选目标人喂姿态模型，避免多人画面里选错人；
  * 取 coco133 里左手 91:112、右手 112:133 各 21 点 + 置信度。rtmlib 返回的是
    SIMCC logit（不是 0~1），统一过 sigmoid 归一化后写盘；
  * 顺带把「喂给 HaMeR 的左/右手标志是否跟身体手臂一致」用独立的 2D 点核一遍：
    把 HaMeR 原始逐帧 21 点锚到 H 腕投影，看 k=0 是不是一直更接近 RTMW 的左手点。

**AI 不看画面**：全程只跑程序读数值，不打开/不保存任何图像、截图。
权重在 E:\\pingpong_data\\_wb_040\\_rtmw\\（不落 C 盘，TORCH_HOME 指过去）。

输出：E:\\pingpong_data\\_wb_040\\h43\\rtmw_<段>.npz
      E:\\pingpong_data\\_wb_040\\h43\\rtmw_汇总.csv
用法：python analysis/hum40_hand43_rtmw.py [--one <段名>] [--limit N]
"""
import argparse
import csv
import glob
import json
import os
import sqlite3
import sys
import time

import cv2
import numpy as np

DATA = os.environ.get("PINGPONG_DATA", r"E:\pingpong_data")
BASE = os.path.join(DATA, "_wb_040")
OUT = os.path.join(BASE, "h43")
RAW = os.path.join(BASE, "_hamer_result")
RTM = os.path.join(BASE, "_rtmw")
DB = os.path.join(DATA, "platform", "pingpong.db")

DET = os.path.join(RTM, "yolox_m_8xb8-300e_humanart-c2c7a14a.onnx")
POSE = os.path.join(RTM, "end2end.onnx")
LH, RH = (91, 112), (112, 133)     # coco133 左手/右手各 21 点


def video_paths():
    """平台库只读，不 import backend/db.py（一连就会给真库装规则）。"""
    c = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    try:
        return {str(r[0]): r[1] for r in c.execute("select id, stored_path from videos")}
    finally:
        c.close()


def seg_meta(paths):
    """按视频分组，避免每段都从头 seek 一遍（同一视频 2–3 段重叠帧号）。"""
    groups = {}
    for f in sorted(glob.glob(os.path.join(RAW, "hamer_H_*.npz"))):
        name = os.path.basename(f)[6:-4]
        h = np.load(os.path.join(BASE, "npz", name + ".npz"), allow_pickle=True)
        st = json.loads(str(h["settings"]))
        vid = str(st["video_id"])
        p = paths.get(vid)
        if not (p and os.path.exists(p)):
            print("  跳过 %s：源视频不在（%s）" % (name, p), flush=True)
            continue
        frames = np.asarray(h["frames"], np.int64)
        bbx = np.asarray(h["bbx_xyxy"], np.float64)
        focal, W, H = float(st["focal"]), int(st["width"]), int(st["height"])
        kp = np.asarray(h["kp2d"], np.float64)
        groups.setdefault(p, dict(W=W, H=H, segs=[]))["segs"].append(
            dict(name=name, frames=frames, bbx=bbx, focal=focal, W=W, H=H, kp=kp,
                 out=os.path.join(OUT, "rtmw_" + name + ".npz")))
    return groups


def pick_box(boxes, hbb):
    """整帧检测出的多个人框里，选与 H 人框 IoU 最大的那个。"""
    if boxes is None or len(boxes) == 0:
        return None, 0.0
    b = np.asarray(boxes, np.float64)
    if b.ndim == 1:
        b = b[None, :]
    b = b[:, :4]
    ix = np.maximum(0, np.minimum(b[:, 2], hbb[2]) - np.maximum(b[:, 0], hbb[0]))
    iy = np.maximum(0, np.minimum(b[:, 3], hbb[3]) - np.maximum(b[:, 1], hbb[1]))
    inter = ix * iy
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + \
           (hbb[2] - hbb[0]) * (hbb[3] - hbb[1]) - inter
    iou = inter / np.maximum(area, 1.0)
    j = int(np.argmax(iou))
    return b[j:j + 1], float(iou[j])


def run(model, groups, limit=None):
    os.makedirs(OUT, exist_ok=True)
    rows, nseg = [], 0
    for vpath, g in sorted(groups.items()):
        segs = g["segs"]
        if limit:
            segs = segs[:limit]
        need = {}
        for s in segs:
            for t, fr in enumerate(s["frames"]):
                need.setdefault(int(fr), []).append((s, t))
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            print("  打不开视频 %s" % vpath, flush=True)
            continue
        # 先给每段预分配结果
        for s in segs:
            T = len(s["frames"])
            s["pts"] = np.full((T, 2, 21, 2), np.nan, np.float32)
            s["conf"] = np.zeros((T, 2, 21), np.float32)
            s["iou"] = np.zeros(T, np.float32)
            s["nbox"] = np.zeros(T, np.int16)
        maxf = max(need) if need else 0
        got = 0
        t0 = time.time()
        for fidx in range(maxf + 1):
            ok, img = cap.read()
            if not ok:
                break
            if fidx not in need:
                continue
            hh, ww = img.shape[:2]
            boxes = model.det_model(img)
            nb = 0 if boxes is None else len(boxes)
            for s, t in need[fidx]:
                box, iou = pick_box(boxes, s["bbx"][t])
                s["iou"][t], s["nbox"][t] = iou, nb
                if box is None:
                    continue
                kp, sc = model.pose_model(img, bboxes=box)
                k = np.asarray(kp, np.float64)
                v = np.asarray(sc, np.float64)
                if k.ndim == 3:
                    k, v = k[0], v[0]
                if k.shape[0] < 133:
                    continue
                conf = 1.0 / (1.0 + np.exp(-np.clip(v, -30, 30)))   # SIMCC logit → 0~1
                s["pts"][t, 0] = k[LH[0]:LH[1], :2]
                s["pts"][t, 1] = k[RH[0]:RH[1], :2]
                s["conf"][t, 0] = conf[LH[0]:LH[1]]
                s["conf"][t, 1] = conf[RH[0]:RH[1]]
            got += 1
            if got % 100 == 0:
                print("    %s 已跑 %d/%d 帧，%.0fs" %
                      (os.path.basename(vpath), got, len(need), time.time() - t0), flush=True)
        cap.release()
        for s in segs:
            np.savez_compressed(s["out"], pts=s["pts"], conf=s["conf"],
                                iou=s["iou"], nbox=s["nbox"],
                                frames=s["frames"], W=s["W"], H=s["H"], focal=s["focal"])
            # 每帧只要有「一只手 21 点全有限」就算有手点帧
            hands_ok = np.isfinite(s["pts"][:, :, :, 0]).all(axis=2)   # (T,2)
            n_ok = int(hands_ok.any(axis=1).sum())
            p30 = float((s["conf"] > 0.3).mean())
            rows.append(dict(段=s["name"], 帧=len(s["frames"]), 有手点帧=n_ok,
                             有手点的手帧数=int(hands_ok.sum()),
                             conf_gt03=p30, 选人IoU中位=float(np.median(s["iou"])),
                             检测框中位=float(np.median(s["nbox"]))))
            nseg += 1
            print("  %-22s 有手点 %3d/%3d 帧  conf>0.3 %.2f  IoU %.2f" %
                  (s["name"], n_ok, len(s["frames"]), p30, np.median(s["iou"])), flush=True)
        if limit and nseg >= limit:
            break
    with open(os.path.join(OUT, "rtmw_汇总.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("RTMW_OK 共 %d 段" % nseg, flush=True)
    return rows


def check_handedness():
    """第 2 步第 3 点：HaMeR 的左/右标志是否一直跟身体手臂一致。

    独立证据用 RTMW 2D 手点 + H 骨架 2D 腕：若 HaMeR 的 k=0 手锚到骨架左腕后
    投影更接近 RTMW「左手点」，k=1 更接近「右手点」，则标志一致；
    整段系统性反过来就说明喂给 HaMeR 的左右标错了（会造成整段翻面）。
    """
    print("\n=== 左右手标志一致性（独立 2D 证据）===", flush=True)
    lines = []
    for p in sorted(glob.glob(os.path.join(OUT, "rtmw_*.npz"))):
        name = os.path.basename(p)[5:-4]
        d = np.load(p, allow_pickle=True)
        H = np.load(os.path.join(BASE, "npz", name + ".npz"), allow_pickle=True)
        st = json.loads(str(H["settings"]))
        X = np.asarray(H["joints_cam"], np.float64)
        f, W, Hh = float(st["focal"]), int(st["width"]), int(st["height"])
        rr = np.load(os.path.join(RAW, "hamer_" + name + ".npz"), allow_pickle=True)
        raw = np.full((len(d["frames"]), 2, 21, 3), np.nan)
        for j, m in zip(rr["joints"], rr["meta"]):
            if m["i"] < len(raw):
                raw[m["i"], m["k"]] = j
        pts, cf = np.asarray(d["pts"], np.float64), np.asarray(d["conf"], np.float64)
        # HaMeR 21 点（腕原点）+ 骨架腕 → 相机系绝对 → 投影
        vote = np.zeros(2)
        for k in (0, 1):
            wr = X[:, 9 + k]
            u = W / 2 + f * (raw[:, k, :, 0] + wr[:, None, 0]) / (raw[:, k, :, 2] + wr[:, None, 2])
            v = Hh / 2 + f * (raw[:, k, :, 1] + wr[:, None, 1]) / (raw[:, k, :, 2] + wr[:, None, 2])
            P = np.stack([u, v], -1)
            e = []
            for h in (0, 1):
                m = (cf[:, h] > 0.3) & np.isfinite(pts[:, h, :, 0])
                if m.sum() > 20:
                    e.append(float(np.nanmedian(np.linalg.norm(P - pts[:, h], axis=-1)[m])))
                else:
                    e.append(np.inf)
            vote[k] = 0 if e[0] < e[1] else 1
            lines.append((name, k, e[0], e[1]))
    ok = sum(1 for n, k, a, b in lines if int(vote[k]) == k)
    print("  共 %d 只手，标志与身体手臂一致 %d 只（%.0f%%）" %
          (len(lines), ok, 100.0 * ok / max(1, len(lines))), flush=True)
    bad = [(n, k, round(a, 1), round(b, 1)) for n, k, a, b in lines if int(vote[k]) != k]
    print("  疑似标反：", bad if bad else "无", flush=True)
    return ok, len(lines), bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if a.check_only:
        check_handedness()
        return 0
    os.environ["TORCH_HOME"] = os.path.join(RTM, "cache")
    from rtmlib import Wholebody
    model = Wholebody(det=DET, pose=POSE, det_input_size=(640, 640),
                      pose_input_size=(288, 384), mode="performance",
                      backend="onnxruntime", device="cpu")
    groups = seg_meta(video_paths())
    if a.one:
        groups = {p: g for p, g in groups.items()
                  if any(s["name"] == a.one for s in g["segs"])}
        for g in groups.values():
            g["segs"] = [s for s in g["segs"] if s["name"] == a.one]
    run(model, groups, a.limit or None)
    check_handedness()
    return 0


if __name__ == "__main__":
    sys.exit(main())
