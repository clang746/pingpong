# -*- coding: utf-8 -*-
"""任务-054 · 在 EMDB 上跑我们 040 的 M2（YOLO bbx + ViTPose 2D + GVHMR），产物与 _wb_032/npz 同格式。

为什么用 EMDB：真实场景、米制 3D 真值（EM 传感器，2.3 cm）、每帧相机内外参都有、81 段 10 人，
正好用来量"误差随距离/视角/动作快慢怎么变"。相机是手持的，所以 static_cam=False（我们生产是固定机位，
这一点在结果里写明；评估只用相机系的姿态，不受全局轨迹影响）。

输入：EMDB 解压目录 <root>/P5/P5/<seq>/{images, P5_<seq>_data.pkl}
输出：<out>/M2_<P5>_<seq>.npz（frames/fps/joints_cam/kp2d/bbx_xyxy/settings）

用法（ks2，hum32_gvhmr 环境）：
  /gemini/code/envs/hum32_gvhmr/bin/python hum54_gvhmr_emdb.py \
     --root /gemini/data-1/wb054/P5/P5 --out /gemini/data-1/wb054/m2 --who P5 --seqs 41_indoor_jogging_workout
"""
import argparse
import glob
import importlib.util
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/hum32/code")
import hum32_batch as B                      # noqa: E402

WEIGHTS = "/gemini/code/zoo/rv48/yolov8n-pose.pt"
FPS = 30.0


def log(m):
    print("[54] %s" % m, flush=True)


def images_to_mp4(seq_dir, dst, wh=None):
    """把 images/%05d.jpg 写成 30fps mp4（原分辨率）。返回 (n, w, h)。"""
    import cv2
    fs = sorted(glob.glob(os.path.join(seq_dir, "images", "*.jpg")))
    if not fs:
        raise RuntimeError("没有图片：%s" % seq_dir)
    img0 = cv2.imread(fs[0])
    h, w = img0.shape[:2]
    vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    n = 0
    for f in fs:
        im = cv2.imread(f)
        if im is None:
            continue
        if im.shape[1] != w or im.shape[0] != h:
            im = cv2.resize(im, (w, h))
        vw.write(im)
        n += 1
    vw.release()
    return n, w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="…/P5/P5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--who", default="P5")
    ap.add_argument("--seqs", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lock-wait", type=int, default=1800)
    ap.add_argument("--no-lock", action="store_true")
    a = ap.parse_args()

    seqs = [s for s in a.seqs.split(",") if s] or sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(a.root, "*")) if os.path.isdir(p))
    if a.limit:
        seqs = seqs[:a.limit]
    os.makedirs(a.out, exist_ok=True)

    from ultralytics import YOLO
    pose = YOLO(WEIGHTS)

    run_mod = B.run_module()
    os.environ.update(getattr(run_mod, "ENV_VARS", {}))
    os.environ["PYTHONPATH"] = B.REPO
    os.chdir(B.REPO)
    sys.path.insert(0, B.REPO)

    fd, waited = (None, 0.0) if a.no_lock else run_mod.acquire_lock(a.lock_wait)
    if (not a.no_lock) and fd is None:
        log("=== LOCK_TIMEOUT 等锁 %.0fs ===" % waited)
        return 2
    log("拿到共用锁（等 %.1fs）" % waited)

    import torch
    import hydra
    from hmr4d.utils.net_utils import detach_to_cpu
    spec = importlib.util.spec_from_file_location("gvhmr_demo", B.REPO + "/tools/demo/demo.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)

    # 先建一个 init 视频，用来实例化模型
    tmp = os.path.join(a.out, "_init_%d" % os.getpid())
    os.makedirs(tmp, exist_ok=True)
    init_mp4 = os.path.join(tmp, "init.mp4")
    if not os.path.exists(init_mp4):
        s0 = seqs[0]
        images_to_mp4(os.path.join(a.root, s0), init_mp4)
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
    for k, seq in enumerate(seqs, 1):
        t0 = time.time()
        seq_dir = os.path.join(a.root, seq)
        pkl = os.path.join(seq_dir, "%s_%s_data.pkl" % (a.who, seq))
        if not os.path.exists(pkl):
            log("[%d/%d] %s 缺 pkl，跳过" % (k, len(seqs), seq))
            continue
        d = pickle.load(open(pkl, "rb"))
        K = np.asarray(d["camera"]["intrinsics"], float)
        W, H = int(d["camera"]["width"]), int(d["camera"]["height"])
        focal = float(K[0, 0])
        dst = os.path.join(a.out, "M2_%s_%s.npz" % (a.who, seq))
        if os.path.exists(dst):
            log("[%d/%d] %s 已存在" % (k, len(seqs), seq))
            continue
        root = os.path.join(a.out, "%s_p%d" % (seq, os.getpid()))
        os.makedirs(root, exist_ok=True)
        clip = os.path.join(root, "clip.mp4")
        if not os.path.exists(clip):
            n, w, h = images_to_mp4(seq_dir, clip)
        else:
            n, w, h = d["n_frames"], W, H
        log("[%d/%d] %s：%d 帧 %dx%d f=%.1f" % (k, len(seqs), seq, n, w, h, focal))

        import cv2
        cap = cv2.VideoCapture(clip)
        fr = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            fr.append(img)
        cap.release()
        res = pose.predict(fr, imgsz=640, verbose=False, device=0, classes=[0])
        # 主人物：取面积最大的那个人（EMDB 单人，偶尔有路人）
        ref = None
        for r in res:
            if r.boxes is not None and len(r.boxes):
                bx = r.boxes.xyxy.cpu().numpy()
                ref = bx[int(np.argmax((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])))]
                break
        if ref is None:
            log("  一帧都没检到人，跳过")
            continue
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
            jj = int(np.argmax(iou))
            xyxy[t] = bx[jj]
            xy = r.keypoints.xy.cpu().numpy()[jj]
            cf = r.keypoints.conf.cpu().numpy()[jj] if r.keypoints.conf is not None else np.ones(17)
            kp2d[t, :, :2], kp2d[t, :, 2] = xy, cf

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
            dst, frames=np.arange(length), t=np.arange(length) / FPS, fps=np.float32(FPS),
            joints_cam=joints.astype(np.float32), kp2d=kp2d[:length].astype(np.float32),
            bbx_xyxy=xyxy[:length].astype(np.float32), track_id=np.int32(0),
            method="M2_gvhmr_yolo_emdb",
            settings=json.dumps({"dataset": "EMDB", "who": a.who, "seq": seq,
                                 "focal": focal, "width": w, "height": h,
                                 "K": K.tolist(), "static_cam": True, "note": "emu: 不跑 DPVO；我们只用相机系姿态（joints_cam），全局轨迹不用"}, ensure_ascii=False))
        done += 1
        log("[%d/%d] %s 完成：%d 帧，%.0fs" % (k, len(seqs), seq, length, time.time() - t0))
    log("完成 %d 段" % done)
    return 0


if __name__ == "__main__":
    sys.exit(main())
