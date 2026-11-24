# -*- coding: utf-8 -*-
"""任务-049 · 第 1c 步：在公开数据上跑**和我们 040 同一条 3D 链路**（GVHMR → COCO17 3D）。

只在击球窗口上跑：每个击球取 30 fps 下 ±36 帧（源视频 120 fps，每 4 帧取 1），
相机用 `hum49_calib_opentt.py` 标出来的（focal + 我们只在这里用 focal，R/t 后面在世界系才用）。

为什么这么做：上一轮我用 2D 腕速给 3D 流水线下结论，是错的。这里把 040 的 M2（GVHMR）原样搬过来，
产物字段和 `_wb_032/npz/v1_hum32_*.npz` 一致（joints_cam / kp2d / bbx_xyxy / fps / frames），
下游 F/H 可以直接吃。

用法（服务器，rv48 里跑不了 GVHMR，要用 hum32_gvhmr 环境）：
  /gemini/code/envs/hum32_gvhmr/bin/python hum49_gvhmr_opentt.py \
      --jobs /gemini/code/zoo/rv49/out/jobs.json --out /gemini/code/zoo/rv49/out/gvhmr --limit 4
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/hum32/code")   # 服务器上的 hum32_batch/hum32_gvhmr_run
sys.path.insert(0, "/gemini/code/zoo/rv49/code")
import hum32_batch as B                      # 复用 write_bbx / run_module / cut 的写法

OPENTT = "/gemini/data-1/openttgames"
CALIB = "/gemini/code/zoo/rv49/out/opentt_calib.json"
WEIGHTS = "/gemini/code/zoo/rv48/yolov8n-pose.pt"
FPS_OUT = 30.0
STEP = 4                                     # 120 → 30 fps
HALF = 36                                    # ±36 帧 @30fps


def log(m):
    print("[r49] %s" % m, flush=True)


def cut_clip_30(src, f0, f1, dst):
    """把源视频 [f0,f1]（120fps）每 4 帧取 1 写成 30fps 片段。返回 (n, w, h)。"""
    import cv2
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError("打不开 %s" % src)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f0 - 40))
    cur = max(0, f0 - 40)
    while cur < f0:
        if not cap.grab():
            break
        cur += 1
    vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), FPS_OUT, (w, h))
    n = 0
    frames = []
    while cur <= f1:
        ok, img = cap.read()
        if not ok:
            break
        if (cur - f0) % STEP == 0:
            vw.write(img)
            frames.append(img)
            n += 1
        cur += 1
    vw.release()
    cap.release()
    return n, w, h, frames


def pick_hitter(res, ball_uv, idx, side=None, width=1920):
    """挑击球的人：**先用标注的台面左右（side）**把范围缩到那一半，再看手离球多远。

    早先只用“手离球最近”——击球帧有 90% 没有球坐标，退回画面中心，结果挑到了站在中间的
    裁判/球童（检查 3 的叠图第一张就抓到了）。side 是扩充标注给的，比猜可靠。
    """
    best, who = 1e9, -1
    for i, r in enumerate(res):
        if r.keypoints is None or len(r.keypoints) == 0 or r.boxes is None:
            continue
        xy = r.keypoints.xy.cpu().numpy()
        bx = r.boxes.xyxy.cpu().numpy()
        # 只留最大的两个人：转播画面里裁判/球童比球员小得多，侧向过滤挡不住他们（11-15 踩过两次）
        area = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
        keep = set(np.argsort(-area)[:2].tolist()) if len(bx) > 2 else set(range(len(bx)))
        for j in range(len(xy)):
            if j not in keep:
                continue
            cx = 0.5 * (bx[j, 0] + bx[j, 2])
            if side == "left" and cx > width * 0.5:
                continue
            if side == "right" and cx < width * 0.5:
                continue
            for wj in (9, 10):
                d = float(np.hypot(xy[j, wj, 0] - ball_uv[0], xy[j, wj, 1] - ball_uv[1]))
                if d < best:
                    best, who = d, (i, j)
    return who, best


def boxes_of(res, who):
    i, j = who
    bx = res[i].boxes.xyxy.cpu().numpy()
    return bx[j]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", default=CALIB)
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lock-wait", type=int, default=900)
    ap.add_argument("--no-lock", action="store_true")
    a = ap.parse_args()

    jobs = json.load(open(a.jobs, encoding="utf-8"))
    if a.limit:
        jobs = jobs[:a.limit]
    calib = json.load(open(a.calib, encoding="utf-8"))
    os.makedirs(a.out, exist_ok=True)

    from ultralytics import YOLO
    pose = YOLO(a.weights)

    # —— 与 hum32_batch 相同的环境准备顺序
    run_mod = B.run_module()
    os.environ.update(getattr(run_mod, "ENV_VARS", {}))
    os.environ["PYTHONPATH"] = B.REPO
    os.chdir(B.REPO)
    sys.path.insert(0, B.REPO)

    fd, waited = (None, 0.0) if a.no_lock else run_mod.acquire_lock(a.lock_wait)
    if (not a.no_lock) and fd is None:          # --no-lock 时 fd 本来就是 None（父进程已持锁）
        log("=== LOCK_TIMEOUT 等锁 %.0fs ===" % waited)
        return 2
    log("拿到共用锁（等 %.1fs）" % waited)

    import torch
    import hydra
    from hmr4d.utils.net_utils import detach_to_cpu
    spec = importlib.util.spec_from_file_location("gvhmr_demo", B.REPO + "/tools/demo/demo.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)

    first = jobs[0]
    # 每个进程一个 init 目录：并行时两个 worker 抢同一个 init.mp4 会把文件写坏（pyav 打不开）
    tmp = os.path.join(a.out, "_init_%d" % os.getpid())
    os.makedirs(tmp, exist_ok=True)
    init_mp4 = os.path.join(tmp, "init.mp4")
    cut_clip_30(os.path.join(OPENTT, first["video"] + ".mp4"),
                first["frame"] - HALF * STEP, first["frame"] + HALF * STEP, init_mp4)
    old = sys.argv
    sys.argv = ["demo.py", "--video", init_mp4, "-s", "--output_root", tmp]
    try:
        cfg0 = official.parse_args_to_cfg()
    finally:
        sys.argv = old
    model = hydra.utils.instantiate(cfg0.model, _recursive_=False)
    model.load_pretrained_model(cfg0.ckpt_path)
    model = model.eval().cuda()
    log("GVHMR 模型就绪")

    done = 0
    for k, j in enumerate(jobs, 1):
        v, fimp = j["video"], int(j["frame"])
        tag = "%s_%06d" % (v, fimp)
        dst = os.path.join(a.out, "M2_%s.npz" % tag)
        if os.path.exists(dst):
            log("[%d/%d] %s 已存在，跳过" % (k, len(jobs), tag))
            continue
        like = calib[v]
        focal = float(like["focal"])
        t0 = time.time()
        # 中间目录带 pid：并行/中断重跑时，上一轮被杀留下的半截 clip/0_input_video.mp4
        # 会被 GVHMR 当成现成文件去读（moov atom not found）。每个进程用自己的目录就不会撞。
        root = os.path.join(a.out, "%s_p%d" % (tag, os.getpid()))
        os.makedirs(root, exist_ok=True)
        clip = os.path.join(root, "clip.mp4")
        f0, f1 = fimp - HALF * STEP, fimp + HALF * STEP
        n, w, h, _frames = cut_clip_30(os.path.join(OPENTT, v + ".mp4"), f0, f1, clip)
        if n < 20:
            log("[%d/%d] %s 只切到 %d 帧，跳过" % (k, len(jobs), tag, n))
            continue
        # 球在击球帧的位置（球坐标是 1920×1080 原图）
        ball = json.load(open("/tmp/opentt_json/%s_ball.json" % v))
        # 击球帧本身 90% 没有球坐标；退到画面中心会挑到裁判（11-15 踩过）。
        # 改成：在整个窗口里找**时间上最近**的那个球坐标（窗口 ±144 原帧），它仍然指向这一拍。
        uv, best_dt = None, 10 ** 9
        for kk, q in ball.items():
            if float(q.get("x", -1)) < 0:
                continue
            dt = abs(int(kk) - fimp)
            if dt < best_dt and dt <= 144:
                best_dt, uv = dt, (float(q["x"]), float(q["y"]))
        if uv is None:
            uv = (w / 2.0, h / 2.0)
        # 2D：对片段逐帧跑姿态
        import cv2
        cap = cv2.VideoCapture(clip)
        fr = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            fr.append(img)
        cap.release()
        res = pose.predict(fr, imgsz=640, verbose=False, device="cpu", classes=[0])
        idx_imp = min(HALF, len(res) - 1)
        if uv is None:
            uv = (w / 2.0, h / 2.0)
        who, dist = pick_hitter([res[idx_imp]], uv, idx_imp, side=j.get("side"), width=w)
        if who[0] < 0:
            log("[%d/%d] %s 击球帧没检到人，跳过" % (k, len(jobs), tag))
            continue
        ref = boxes_of([res[idx_imp]], who)
        xyxy, kp2d = np.zeros((len(res), 4)), np.zeros((len(res), 17, 3))
        for t, r in enumerate(res):
            if r.boxes is None or len(r.boxes) == 0:
                xyxy[t], kp2d[t] = ref, np.zeros((17, 3))
                continue
            bx = r.boxes.xyxy.cpu().numpy()
            iou = []
            for b in bx:
                x0, y0 = max(b[0], ref[0]), max(b[1], ref[1])
                x1, y1 = min(b[2], ref[2]), min(b[3], ref[3])
                inter = max(0, x1 - x0) * max(0, y1 - y0)
                iou.append(inter / max((b[2] - b[0]) * (b[3] - b[1]) + (ref[2] - ref[0]) * (ref[3] - ref[1]) - inter, 1e-6))
            jj = int(np.argmax(iou))          # 注意别用 j：外层的 j 是任务字典
            xyxy[t] = bx[jj]
            xy = r.keypoints.xy.cpu().numpy()[jj]
            cf = (r.keypoints.conf.cpu().numpy()[jj] if r.keypoints.conf is not None
                  else np.ones(17))
            kp2d[t, :, :2], kp2d[t, :, 2] = xy, cf
        # 官方 cfg（用这一段的视频）
        sys.argv = ["demo.py", "--video", clip, "-s", "--output_root", root]
        try:
            cfg = official.parse_args_to_cfg()
        finally:
            sys.argv = old
        pre = os.path.join(cfg.preprocess_dir)
        os.makedirs(pre, exist_ok=True)
        B.write_bbx(cfg.paths.bbx, xyxy)
        for kk in ("vitpose", "vit_features"):
            p = getattr(cfg.paths, kk, None)
            if p and os.path.exists(p):
                os.remove(p)
        official.run_preprocess(cfg)
        data, length = run_mod.build_data(pre, focal, w, h,
                                          kp2d_override=torch.tensor(kp2d, dtype=torch.float32))
        with torch.no_grad():
            pred = detach_to_cpu(model.predict(data, static_cam=True))
        joints, _ = run_mod.smplx_to_coco17(pred)
        np.savez_compressed(
            dst, frames=np.arange(f0, f1 + 1, STEP)[:length],
            t=np.arange(length) / FPS_OUT, fps=np.float32(FPS_OUT),
            joints_cam=joints.astype(np.float32), kp2d=kp2d[:length].astype(np.float32),
            bbx_xyxy=xyxy[:length].astype(np.float32), track_id=np.int32(0),
            method="M2_gvhmr_yolo_box_opentt",
            settings=json.dumps({"video": v, "impact_frame": fimp, "impact_idx": idx_imp,
                                 "focal": focal, "width": w, "height": h,
                                 "tech": j.get("tech"), "hand": j.get("hand"),
                                 "wrist_ball_px": round(dist, 1)},
                                ensure_ascii=False))
        done += 1
        log("[%d/%d] %s 完成：%d 帧，%.0fs（%s/%s）" %
            (k, len(jobs), tag, length, time.time() - t0, j.get("tech"), j.get("hand")))
    log("完成 %d 段" % done)
    return 0


if __name__ == "__main__":
    sys.exit(main())
