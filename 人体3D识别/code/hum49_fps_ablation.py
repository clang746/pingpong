# -*- coding: utf-8 -*-
"""任务-049 · M1：同段双帧率，量「抽帧到底削掉多少峰」。

做法：同一段公开视频、同一个击球、同一套 YOLO 检测器，**只改一件事**——
  变体 A：120 fps 全帧（288 帧，覆盖 2.4 s）
  变体 B：每 4 帧取 1（72 帧，同样 2.4 s）
两份都送进 GVHMR（模型不知道 fps，只按帧序推理），拿 joints_cam；
再用**各自的真实 dt**（A: 1/120 s，B: 1/30 s）算腕速，比峰值。

这一步回答的是 047 判据的地基问题：
  A 口径 = peak(H) / peak(F) ≥ 0.97，只考核「H 有没有磨掉 F 的峰」，
  **从没人验证过 F 的峰本身对不对**。若 A 的峰明显高于 B，说明 30 fps 抽帧就已经
  把峰削掉一截，0.982 已贴天花板；若两者相当，说明峰没被抽掉，0.982 是真损失，
  要回头查是哪一项残差在磨峰。

两个相反的作用会同时存在，所以结论不能预设：
  ① 时间采样更密 → 更不容易错过峰（A 偏高）
  ② GVHMR 按 30 fps 训练，喂 120 fps 时逐帧位移只有 1/4，可能被当成「动作很慢」而过平滑（A 偏低）

平滑一律用**时间常数**（100 ms 中值），不用写死帧数——否则 120 fps 的 3 帧只有 25 ms，
和 30 fps 的 3 帧（100 ms）不是一回事，比出来的东西不可比。

用法（服务器，hum32_gvhmr 环境）：
  /gemini/code/envs/hum32_gvhmr/bin/python hum49_fps_ablation.py \
      --cases game_1:12314 game_2:48971 --out /gemini/code/zoo/rv49/out/fps_ab
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/hum32/code")
sys.path.insert(0, "/gemini/code/zoo/rv49/code")
import hum32_batch as B                      # write_bbx / run_module / acquire_lock
import hum49_gvhmr_opentt as G               # pick_hitter / boxes_of（已经过叠图验证的挑人逻辑）

OPENTT = "/gemini/data-1/openttgames"
CALIB = "/gemini/code/zoo/rv49/out/opentt_calib.json"
WEIGHTS = "/gemini/code/zoo/rv48/yolov8n-pose.pt"
HALF = 144                                   # ±1.2 s（源 120 fps）
N_SRC = 2 * HALF + 1
SRC_FPS = 120.0


def log(m):
    print("[m1] %s" % m, flush=True)


def cut(src, f0, n_src, stride, dst, fps_out):
    """按 stride 抽帧写片段，返回帧列表（顺带省掉再解码一遍）。"""
    import cv2
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError("打不开 %s" % src)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))
    frames, i = [], 0
    while i < n_src:
        ok, img = cap.read()
        if not ok:
            break
        if i % stride == 0:
            vw.write(img)
            frames.append(img)
        i += 1
    vw.release()
    cap.release()
    return frames, w, h


def detect(pose, frames, chunk=48):
    out = []
    for s in range(0, len(frames), chunk):
        out += pose.predict(frames[s:s + chunk], verbose=False, device="cpu")
    return out


def tracks_from(res, ref):
    """按 IoU 追同一个人（和 hum49_gvhmr_opentt 完全一致）。"""
    xyxy = np.zeros((len(res), 4), np.float32)
    kp2d = np.zeros((len(res), 17, 3), np.float32)
    ar = max((ref[2] - ref[0]) * (ref[3] - ref[1]), 1e-6)
    for t, r in enumerate(res):
        if r.boxes is None or len(r.boxes) == 0:
            xyxy[t] = ref
            continue
        bx = r.boxes.xyxy.cpu().numpy()
        x0 = np.maximum(bx[:, 0], ref[0]); y0 = np.maximum(bx[:, 1], ref[1])
        x1 = np.minimum(bx[:, 2], ref[2]); y1 = np.minimum(bx[:, 3], ref[3])
        inter = np.maximum(0.0, x1 - x0) * np.maximum(0.0, y1 - y0)
        a = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
        iou = inter / np.maximum(a + ar - inter, 1e-6)
        j = int(np.argmax(iou))
        xyxy[t] = bx[j]
        xy = r.keypoints.xy.cpu().numpy()[j]
        cf = (r.keypoints.conf.cpu().numpy()[j] if r.keypoints.conf is not None
              else np.ones(17))
        kp2d[t, :, :2] = xy
        kp2d[t, :, 2] = cf
    return xyxy, kp2d


def medfilt_time(v, fps, ms=100.0):
    """**按时间**的中值滤波：窗口 = ms 毫秒，不是固定帧数。"""
    k = max(1, int(round(fps * ms / 1000.0)))
    if k <= 1:
        return np.asarray(v, float)
    if k % 2 == 0:
        k += 1
    pad = k // 2
    vp = np.pad(np.asarray(v, float), pad, mode="edge")
    return np.median(np.stack([vp[i:i + len(v)] for i in range(k)]), axis=0)


def wrist_speeds(joints, fps):
    """三个关节都给：9=左腕、10=右腕、11=左髋（髋当「身体在不在动」的对照）。"""
    out = {}
    for name, idx in (("Lwrist", 9), ("Rwrist", 10), ("Lhip", 11)):
        d = np.linalg.norm(np.diff(joints[:, idx], axis=0), axis=-1) * fps
        out[name] = np.r_[d, d[-1] if len(d) else 0.0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True, help="video:frame …")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", default=CALIB)
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--lock-wait", type=int, default=1800)
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--strides", default="1,4",
                    help="源帧步长，逗号分隔：1=120fps 2=60fps 4=30fps")
    ap.add_argument("--phase", type=int, default=0,
                    help="变体 C 的相位偏移（源帧），f_low 平移这么多")
    a = ap.parse_args()
    strides = [int(x) for x in a.strides.split(",") if x.strip()]
    variants = [("%dfps" % int(round(SRC_FPS / s_)), s_, SRC_FPS / s_) for s_ in strides]

    import torch
    import hydra
    from hmr4d.utils.net_utils import detach_to_cpu
    from ultralytics import YOLO

    calib = json.load(open(a.calib, encoding="utf-8"))
    os.makedirs(a.out, exist_ok=True)
    pose = YOLO(a.weights)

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

    spec = importlib.util.spec_from_file_location("gvhmr_demo", B.REPO + "/tools/demo/demo.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)

    # 模型只加载一次：拿第一个用例的片段建 cfg
    v0, f0_0 = a.cases[0].split(":")
    tmp0 = os.path.join(a.out, "_init_%d" % os.getpid())
    os.makedirs(tmp0, exist_ok=True)
    init_mp4 = os.path.join(tmp0, "init.mp4")
    fr, _, _ = cut(os.path.join(OPENTT, v0 + ".mp4"), int(f0_0) - HALF, N_SRC, 4, init_mp4, 30.0)
    old = sys.argv
    sys.argv = ["demo.py", "--video", init_mp4, "-s", "--output_root", tmp0]
    try:
        cfg0 = official.parse_args_to_cfg()
    finally:
        sys.argv = old
    model = hydra.utils.instantiate(cfg0.model, _recursive_=False)
    model.load_pretrained_model(cfg0.ckpt_path)
    model = model.eval().cuda()
    log("GVHMR 模型就绪")

    report = {}
    for case in a.cases:
        v, fs = case.split(":")
        fimp = int(fs)
        # 变体 C：相位偏移。f_low 平移 p 个源帧，窗口仍覆盖同一时间段，
        # 4 个相位（p=0..3）各跑 30fps 后按源帧号交错拼回 120fps（任务-051 第 1 步）。
        f_low = fimp - HALF + getattr(a, "phase", 0)
        rec = calib[v]
        focal = float(rec["focal"])
        log("=== %s f=%d ===" % (v, fimp))
        per = {}
        for name, stride, fps in variants:
            t0 = time.time()
            root = os.path.join(a.out, "%s_%06d_%s" % (v, fimp, name))
            os.makedirs(root, exist_ok=True)
            clip = os.path.join(root, "clip.mp4")
            frames, w, h = cut(os.path.join(OPENTT, v + ".mp4"),
                               f_low, N_SRC, stride, clip, fps)
            idx_imp = (fimp - f_low) // stride
            res = detect(pose, frames)
            who, _ = G.pick_hitter([res[idx_imp]], (w / 2.0, h / 2.0), idx_imp,
                                   side=None, width=w)
            ref = G.boxes_of([res[idx_imp]], who)
            xyxy, kp2d = tracks_from(res, ref)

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
            data, length = run_mod.build_data(
                pre, focal, w, h,
                kp2d_override=torch.tensor(kp2d, dtype=torch.float32))
            with torch.no_grad():
                pred = detach_to_cpu(model.predict(data, static_cam=True))
            joints, _ = run_mod.smplx_to_coco17(pred)
            joints = joints.astype(np.float32)[:length]

            sp = wrist_speeds(joints, fps)
            per[name] = {
                "n_frames": int(length),
                "fps": fps,
                "idx_impact": int(idx_imp),
                "dt_used": 1.0 / fps,
                "peak_raw": {k: float(v.max()) for k, v in sp.items()},
                "peak_100ms": {k: float(medfilt_time(v, fps).max()) for k, v in sp.items()},
                "at_impact": {k: float(v[min(idx_imp, len(v) - 1)]) for k, v in sp.items()},
                # 稳定性：每帧位移的 p99。真实运动下 120fps 应≈30fps 的 1/4；
                # 若反而更大，说明模型在逐帧编（不是运动更快）
                "step_p99": float(np.percentile(
                    np.linalg.norm(np.diff(joints[:, 10], axis=0), axis=-1), 99)),
            }
            np.savez_compressed(os.path.join(a.out, "J_%s_%06d_%s.npz" % (v, fimp, name)),
                                joints_cam=joints, fps=np.float32(fps),
                                frames=np.arange(f_low, f_low + N_SRC, stride)[:length],
                                xyxy=xyxy[:length])
            log("  %-6s 帧 %3d  dt=1/%.0f  腕峰 raw %.2f / 100ms %.2f m/s  (%.0fs)"
                % (name, length, fps,
                   max(per[name]["peak_raw"]["Lwrist"], per[name]["peak_raw"]["Rwrist"]),
                   max(per[name]["peak_100ms"]["Lwrist"], per[name]["peak_100ms"]["Rwrist"]),
                   time.time() - t0))

        first, last = variants[0][0], variants[-1][0]
        A, Bv = per[first], per[last]
        ratio = {}
        for k in ("Lwrist", "Rwrist", "Lhip"):
            ratio[k + "_raw"] = A["peak_raw"][k] / max(Bv["peak_raw"][k], 1e-9)
            ratio[k + "_100ms"] = A["peak_100ms"][k] / max(Bv["peak_100ms"][k], 1e-9)
        per["ratio_A_over_B"] = ratio
        report["%s_%06d" % (v, fimp)] = per
        log("  比值 %s/%s：右腕 raw %.3f  100ms %.3f；每帧位移 p99 %.3f vs %.3f m"
            % (first, last, ratio["Rwrist_raw"], ratio["Rwrist_100ms"],
               A["step_p99"], Bv["step_p99"]))

    dst = os.path.join(a.out, "fps_ablation.json")
    json.dump(report, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("写出 %s" % dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
