# -*- coding: utf-8 -*-
"""任务-050 第十轮 第 1 步：**零样本底线** —— 通用大模型直接认球台（不训练）。

用户 11-17：「人眼不管什么视频都能准确识别球台边缘，模型没理由做不到」。
所以先不碰训练：拿通用模型（YOLO-World 开放词表检测 + SAM 2.1 分割）在
**组员画过线的 101 帧**上直接跑一遍，用组员的线量误差。这个数就是"随便一段视频"的现状。

链路（每帧）
-----------
1. YOLO-World（`yolov8s-worldv2.pt`，词 "table tennis table"）→ 框；
2. SAM 2.1（`sam2.1_b.pt`，用上一步的框当 prompt）→ 台面掩膜；
3. 掩膜边界点 + 044 的矩形位姿拟合（`tbl44_maskfit.fit_pose_to_mask`）→ 完整球台四角；
   这一步很关键：掩膜只覆盖**看得见的部分**（球员挡掉一块、桌腿带进来），
   直接取外接矩形/凸包实测会差 20–60% 台长；把 2.74×1.525 的矩形配到边界上才稳。
4. 把握度：检测分 + 边界解释率（in5）+ 拟合残差 + 长宽比合理性。

用法（服务器，GPU，拿锁）：
  /gemini/code/envs/rv48/bin/python tbl50_zs.py --out /gemini/data-1/tbl50_human/pred_zs.json
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G                      # noqa: E402
from tbl44_maskfit import mask_edge_points, fit_pose_to_mask  # noqa: E402

HUMAN = "/gemini/data-1/tbl50_human/labels.json"
WEIGHTS = "/gemini/code/zoo/tbl50/weights"


def canon(q):
    q = np.asarray(q, float).reshape(4, 2)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    return np.roll(q, -int(np.argmin(q[:, 0] + q[:, 1])), axis=0)


def hold_lock(path, timeout=1800):
    import fcntl
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    t0 = time.time()
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.truncate(fd, 0)
            os.write(fd, str(os.getpid()).encode())
            return fd
        except BlockingIOError:
            if time.time() - t0 > timeout:
                return None
            time.sleep(15)


def fit_from_mask(mk, W, H):
    """掩膜 → 完整球台四角（配矩形位姿）。返回 (quad, info)。"""
    mk = (mk > 0.5).astype(np.uint8)      # SAM 输出是 bool，cv2.erode 只吃 uint8
    pts = mask_edge_points(mk)
    if pts is None or len(pts) < 20:
        return None, dict(reason="掩膜边界点太少")
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, dict(reason="掩膜无轮廓")
    c = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    q0 = canon(cv2.boxPoints(rect))
    f0 = G.focal_from_quad(q0, W, H)
    cands = []
    for f_try in ([f0] if f0 else []) + [0.7 * max(W, H), 1.0 * max(W, H), 1.4 * max(W, H),
                                         1.9 * max(W, H), 2.5 * max(W, H)]:
        for c0 in G.pose_candidates(q0, f_try, W, H, G.L_TABLE, G.W_TABLE, top_n=2):
            cands.append((dict(rvec=c0["rvec"], tvec=c0["tvec"]), f_try))
    best = None
    for pose0, f_try in cands:
        try:
            pose, f, info = fit_pose_to_mask(pts, f_try, W, H, pose0, fix_f=True)
        except Exception:
            continue
        score = info["med"] - 8.0 * info["in5"]
        if best is None or score < best[0]:
            best = (score, pose, f, info)
    if best is None:
        return None, dict(reason="位姿拟合失败")
    _, pose, f, info = best
    return canon(G.quad_from_pose(pose, f, W, H)), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default=HUMAN)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_human/pred_zs.json")
    ap.add_argument("--yw", default=os.path.join(WEIGHTS, "yolov8s-worldv2.pt"))
    ap.add_argument("--sam", default=os.path.join(WEIGHTS, "sam2.1_b.pt"))
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--classes", default="table tennis table,ping pong table,dining table")
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="", help="i/n 分片（CPU 并行用）")
    ap.add_argument("--lock", default="/gemini/code/zoo/gpu_big.lock")
    ap.add_argument("--lock-wait", type=int, default=1200)
    a = ap.parse_args()
    if a.lock:
        if hold_lock(a.lock, a.lock_wait) is None:
            print("等锁超时，退出码 2", flush=True)
            sys.exit(2)
    from ultralytics import YOLOWorld, SAM
    print("加载 YOLO-World %s" % os.path.basename(a.yw), flush=True)
    yw = YOLOWorld(a.yw)
    yw.set_classes([s.strip() for s in a.classes.split(",") if s.strip()])
    print("加载 SAM %s" % os.path.basename(a.sam), flush=True)
    sam = SAM(a.sam)

    rows = json.load(open(a.human, encoding="utf-8"))
    if a.limit:
        rows = rows[:a.limit]
    if a.shard:
        i, n = [int(x) for x in a.shard.split("/")]
        rows = rows[i::n]
    base = os.path.dirname(a.human)
    out = {}
    diag = []
    n_ok = 0
    for i, r in enumerate(rows):
        img = cv2.imread(os.path.join(base, r["img"]))
        if img is None:
            continue
        H, W = img.shape[:2]
        det = yw.predict(img, conf=a.conf, verbose=False, device=a.device)[0]
        boxes = det.boxes
        if boxes is None or len(boxes) == 0:
            diag.append(dict(frame_id=r["frame_id"], ok=False, reason="没检出"))
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        keep = np.where(areas >= 0.01 * W * H)[0]
        if len(keep) == 0:
            diag.append(dict(frame_id=r["frame_id"], ok=False, reason="框太小"))
            continue
        # 开放词表置信度在我们场次上只有 0.01–0.04（实测 s/l/x 三档都这样），
        # 所以**不能只挑置信度最高的框**：取前 3 个候选，各跑一遍 SAM+矩形拟合，
        # 用「边界解释率 in5 高、残差 med 小」选最好的那个。
        cand = keep[np.argsort(-conf[keep])][:3]
        best = None
        for bi in cand:
            box = xyxy[bi]
            sr = sam.predict(img, bboxes=[box.tolist()], verbose=False, device=a.device)[0]
            if sr.masks is None or len(sr.masks) == 0:
                continue
            mk = sr.masks.data[0].cpu().numpy()
            if mk.shape[:2] != (H, W):
                mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
            q, info = fit_from_mask(mk, W, H)
            if q is None:
                continue
            in5 = float(info.get("in5", 0.0))
            med = float(info.get("med", 99.0))
            fit_score = in5 - med / 12.0
            if best is None or fit_score > best[0]:
                best = (fit_score, q, float(conf[bi]), in5, med, float(mk.mean()))
        if best is None:
            diag.append(dict(frame_id=r["frame_id"], ok=False, reason="SAM/拟合失败",
                             det=float(conf[cand[0]])))
            continue
        fit_score, q, dconf, in5, med, marea = best
        score = float(np.clip(dconf / 0.05, 0, 1)) * 0.35 + in5 * 0.45 + max(0.0, 1 - med / 12.0) * 0.2
        out[r["frame_id"]] = q.tolist()
        n_ok += 1
        diag.append(dict(frame_id=r["frame_id"], ok=True, det=dconf, mask_area=marea,
                         in5=in5, med=med, fit_score=fit_score, score=score))
        if i % 10 == 0:
            print("  %3d/%d  %-22s det %.3f in5 %.2f med %.1f"
                  % (i, len(rows), r["frame_id"], dconf, in5, med), flush=True)
    json.dump(dict(frames=out, diag=diag), open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print()
    print("ZS_OK %d/%d 帧出四角 → %s" % (n_ok, len(rows), a.out))
    bad = [d for d in diag if not d.get("ok")]
    if bad:
        from collections import Counter
        print("   失败原因：%s" % dict(Counter(d.get("reason") for d in bad)))


if __name__ == "__main__":
    main()
