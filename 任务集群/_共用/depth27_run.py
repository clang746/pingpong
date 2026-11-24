#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-027 统一入口：给一段视频算深度（图片版 / 视频版 / 米制版）。

## 命令格式（固定，别改）

    python analysis/depth27_run.py --video <路径> --out <目录> --model <名字>
           [--frames 300-750 | --frames 10,20,30] [--every 1] [--kp <骨架npz>]
           [--input-size 518] [--chunk 32] [--fp32] [--save-maps]

`--model` 可选：

    dav2_s / dav2_b / dav2_l    图片版 Depth Anything V2（逐帧，相对反深度）
    dav2m_hyp_l                 米制室内版（Hypersim 训练，max_depth=20，单位米）
    vda_s / vda_b / vda_l       视频版 Video Depth Anything（窗口 32 帧）
    depthpro                    可选（要另外装 apple/depth-pro 仓库，没装就报错退出）

## 关键口径

1. **读帧一律走 `analysis/video_io.open_video`**。它会把手机竖拍的旋转矩阵转正，
   所以这里所有像素坐标都是"转正后"的画面坐标，和平台骨架、球台四角同一套。
   （视频版官方用 decord 读，不管旋转；这里换成 open_video 后再交给模型。）
2. 图片版照官方写法：`DepthAnythingV2(**model_configs[enc])` → `load_state_dict`
   → 每帧 `infer_image(rgb_float01, input_size)`，模型自己插值回原图大小。
   官方 run.py 是先把 BGR 转 RGB、除以 255 再喂，这里照做。
   米制版同一接口，`max_depth=20`，输出单位米（kind=metric_m）。
3. 视频版照它仓库 `run.py` 的调用方式：
   `VideoDepthAnything(**model_configs[enc])` → `load_state_dict(strict=True)` →
   `infer_video_depth(frames_rgb_uint8, fps, input_size=..., device=..., fp32=...)`，
   返回 `(depths, fps)`，depths 形状 (N,H,W)，已插值回原图大小。
   **它内部按固定窗口推理**（源码常量 INFER_LEN=32、OVERLAP=10、INTERP_LEN=8），
   窗口长度是训练时定的，不能改小。跨窗口的尺度对齐只在**一次调用内部**做。
   → 所以 `--chunk` 对视频版的含义是「每次 `infer_video_depth` 调用喂多少帧」，
     **默认 0 = 整段一次调用**（保持同一尺度）。给了 N 就按 N 帧切段，
     各段各自对齐，除排障外不要用。图片版的 `--chunk` 只是进度打印/写盘粒度，
     单帧推理，不影响显存。
4. 时间两种都给：帧号 `frames` 和秒 `t`（= 帧号 ÷ 视频 fps）。
5. 给了 `--kp`：在每个骨架点的像素位置取深度图上 **7×7 小方块的中位数**
   （防止点正好落在人和背景的边上），和骨架点置信度一起存。

## 输出

`<out>/<视频名>__<model>.npz`：

    frames (N,) int            帧号
    t (N,) float               秒
    fps                        float
    size_hw                    (H, W) 转正后的原图高宽
    kind                       "rel_inverse"（相对反深度，越大越近）
                               或 "metric_m"（米）
    model, ckpt_sha256, input_size, chunk, fp32
    joint_depth (N,26) float32  给了 --kp 才有（没给的帧填 NaN）
    joint_score (N,26) float32  同上
    maps (N,h,w) float16        只在 --save-maps 时存，长边缩到 640
    maps_scale                 maps 相对原图的缩放倍数（1.0 = 没缩）

同名 `.json`：耗时、每秒帧数、峰值显存 `torch.cuda.max_memory_allocated()`、
GPU 型号、开跑前 `mem_get_info()` 的空闲显存。

## 权重和仓库在哪

    Linux（服务器）: /gemini/code/zoo/depth27/{weights,repos}
    Windows（本机）: <DATA_ROOT>/_wb_027\\{weights,repos}

可用环境变量覆盖：`DEPTH27_WEIGHTS`、`DEPTH27_REPOS`。
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── 权重 / 仓库目录 ────────────────────────────────────────────────
if os.name == "nt":
    _DEF_W = DATA_ROOT + "/_wb_027\weights"
    _DEF_R = DATA_ROOT + "/_wb_027\repos"
else:
    _DEF_W = "/gemini/code/zoo/depth27/weights"
    _DEF_R = "/gemini/code/zoo/depth27/repos"
WEIGHTS = os.environ.get("DEPTH27_WEIGHTS", _DEF_W)
REPOS = os.environ.get("DEPTH27_REPOS", _DEF_R)

# 官方 model_configs（照抄两个仓库 run.py，别改）
DAV2_CFG = {
    "vits": dict(encoder="vits", features=64, out_channels=[48, 96, 192, 384]),
    "vitb": dict(encoder="vitb", features=128, out_channels=[96, 192, 384, 768]),
    "vitl": dict(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024]),
}
VDA_CFG = {
    "vits": dict(encoder="vits", features=64, out_channels=[48, 96, 192, 384]),
    "vitb": dict(encoder="vitb", features=128, out_channels=[96, 192, 384, 768]),
    "vitl": dict(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024]),
}

# model → (家族, 编码器, 权重文件名, kind)
MODELS = {
    "dav2_s": ("dav2", "vits", "depth_anything_v2_vits.pth", "rel_inverse"),
    "dav2_b": ("dav2", "vitb", "depth_anything_v2_vitb.pth", "rel_inverse"),
    "dav2_l": ("dav2", "vitl", "depth_anything_v2_vitl.pth", "rel_inverse"),
    "dav2m_hyp_l": ("dav2m", "vitl", "depth_anything_v2_metric_hypersim_vitl.pth",
                    "metric_m"),
    "vda_s": ("vda", "vits", "video_depth_anything_vits.pth", "rel_inverse"),
    "vda_b": ("vda", "vitb", "video_depth_anything_vitb.pth", "rel_inverse"),
    "vda_l": ("vda", "vitl", "video_depth_anything_vitl.pth", "rel_inverse"),
    "depthpro": ("depthpro", "vitl", "depth_pro.pt", "metric_m"),
}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_frames(spec, n_frames):
    """'300-750'（含两端）或 '10,20,30' → 升序帧号列表。"""
    if not spec:
        return list(range(n_frames))
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a), int(b)
            if a > b:
                a, b = b, a
            out.update(range(max(0, a), min(b, n_frames - 1) + 1))
        else:
            out.add(int(part))
    return sorted(x for x in out if 0 <= x < n_frames)


def read_frames(path, frame_ids):
    """用统一入口读指定帧号，返回 (list[RGB uint8], fps, (H,W))。

    顺带把越界帧报出来，不静默丢。
    """
    from video_io import open_video
    cap = open_video(path)
    if not cap.isOpened():
        raise RuntimeError("打不开视频: %s" % path)
    fps = float(cap.get(5))  # CAP_PROP_FPS
    total = int(cap.get(7))  # CAP_PROP_FRAME_COUNT
    got = {}
    want = set(frame_ids)
    pos = 0
    last = max(want) if want else -1
    while pos <= last:
        ok, bgr = cap.read()
        if not ok:
            break
        if pos in want:
            got[pos] = bgr[:, :, ::-1].copy()  # BGR → RGB
        pos += 1
    cap.release()
    missing = sorted(want - set(got))
    if missing:
        print("[警] 这些帧没读到（文件只有 %d 帧?）: %s%s"
              % (total, missing[:10], " ..." if len(missing) > 10 else ""))
    ids = [f for f in frame_ids if f in got]
    if not ids:
        raise RuntimeError("一帧都没读到")
    h, w = got[ids[0]].shape[:2]
    return [got[i] for i in ids], fps, (h, w), ids


def load_kp(path):
    """骨架 npz → {帧号: (kpts(26,2), scores(26,))}。"""
    d = np.load(path, allow_pickle=True)
    keys = list(d.keys())
    if "kpts" not in keys:
        raise RuntimeError("kp npz 里没有 kpts，现有键: %s" % keys)
    kpts = d["kpts"]
    scores = d["scores"] if "scores" in keys else np.ones(kpts.shape[:2], np.float32)
    frames = d["frames"] if "frames" in keys else np.arange(len(kpts))
    out = {}
    for i, f in enumerate(np.asarray(frames).astype(int)):
        if i >= len(kpts):
            break
        out[int(f)] = (np.asarray(kpts[i], np.float32),
                       np.asarray(scores[i], np.float32))
    return out


def sample_joints(depth_hw, kpts, scores):
    """7×7 中位数取值。返回 (26,) float32。"""
    h, w = depth_hw.shape
    out = np.full(len(kpts), np.nan, np.float32)
    for j, (x, y) in enumerate(kpts):
        xi, yi = int(round(float(x))), int(round(float(y)))
        if xi < 0 or yi < 0 or xi >= w or yi >= h:
            continue
        x0, x1 = max(0, xi - 3), min(w, xi + 4)
        y0, y1 = max(0, yi - 3), min(h, yi + 4)
        blk = depth_hw[y0:y1, x0:x1]
        if blk.size:
            out[j] = np.median(blk)
    return out


def build_model(name, device):
    """→ (model, ckpt_path, kind, 额外说明)"""
    import torch

    fam, enc, ckpt_name, kind = MODELS[name]
    ckpt = os.path.join(WEIGHTS, ckpt_name)
    if not os.path.isfile(ckpt):
        raise RuntimeError("权重不在: %s" % ckpt)

    if fam == "dav2":
        sys.path.insert(0, os.path.join(REPOS, "Depth-Anything-V2"))
        from depth_anything_v2.dpt import DepthAnythingV2
        model = DepthAnythingV2(**DAV2_CFG[enc])
    elif fam == "dav2m":
        sys.path.insert(0, os.path.join(REPOS, "Depth-Anything-V2", "metric_depth"))
        from depth_anything_v2.dpt import DepthAnythingV2
        model = DepthAnythingV2(**DAV2_CFG[enc], max_depth=20.0)
    elif fam == "vda":
        sys.path.insert(0, os.path.join(REPOS, "Video-Depth-Anything"))
        from video_depth_anything.video_depth import VideoDepthAnything
        model = VideoDepthAnything(**VDA_CFG[enc])
    elif fam == "depthpro":
        try:
            sys.path.insert(0, os.path.join(REPOS, "ml-depth-pro", "src"))
            import depth_pro  # noqa: F401
        except Exception as e:
            raise RuntimeError("depth_pro 仓库没装（可选模型，跳过）: %r" % e)
        model = depth_pro.create_model_and_transforms()[0]
    else:
        raise RuntimeError("未知模型家族: %s" % fam)

    sd = torch.load(ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    extra = ""
    if fam == "dav2m":
        extra = "max_depth=20"
    return model, ckpt, kind, extra


def main():
    ap = argparse.ArgumentParser(description="任务-027 深度模型统一入口")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--frames", default="", help="300-750（含两端）或 10,20,30；默认整段")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--kp", default="")
    ap.add_argument("--input-size", type=int, default=518)
    ap.add_argument("--chunk", type=int, default=-1,
                    help="图片版: 进度粒度; 视频版: 每次调用帧数, -1=整段（默认）")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--save-maps", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0, help="调试用，截断帧数")
    a = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("[错] CUDA 不可用")
        return 3
    device = "cuda"
    free_b, total_b = torch.cuda.mem_get_info()
    gpu_name = torch.cuda.get_device_name(0)
    print("GPU %s  空闲 %.2f / %.2f GB" % (gpu_name, free_b / 1e9, total_b / 1e9))

    # 帧列表
    from video_io import open_video
    cap = open_video(a.video)
    n_frames = int(cap.get(7))
    fps0 = float(cap.get(5))
    cap.release()
    print("视频 %s  %d 帧 @ %.3f fps" % (os.path.basename(a.video), n_frames, fps0))

    ids = parse_frames(a.frames, n_frames)
    if a.every > 1:
        ids = ids[::a.every]
    if a.max_frames:
        ids = ids[:a.max_frames]
    if not ids:
        print("[错] 没有要跑的帧")
        return 4

    frames, fps, (h, w), ids = read_frames(a.video, ids)
    print("读入 %d 帧  %dx%d" % (len(frames), w, h))

    kp = load_kp(a.kp) if a.kp else {}

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    fam = MODELS[a.model][0]
    maps = None
    maps_scale = 1.0
    depths = None

    if fam in ("dav2", "dav2m", "depthpro"):
        model, ckpt, kind, extra = build_model(a.model, device)
        chunk = a.chunk if a.chunk and a.chunk > 0 else 32
        out_depths = []
        with torch.no_grad():
            for i, rgb in enumerate(frames):
                d = model.infer_image(rgb.astype(np.float32) / 255.0, a.input_size)
                out_depths.append(np.asarray(d, np.float32))
                if (i + 1) % chunk == 0 or i + 1 == len(frames):
                    print("  %d/%d  %.2f 帧/秒" % (i + 1, len(frames),
                                                  (i + 1) / max(1e-6, time.time() - t0)))
        depths = np.stack(out_depths)
    else:
        model, ckpt, kind, extra = build_model(a.model, device)
        chunk = a.chunk if a.chunk and a.chunk > 0 else 0
        arr = np.stack(frames)  # RGB uint8
        out_depths = []
        if chunk == 0:
            d, _ = model.infer_video_depth(arr, fps, input_size=a.input_size,
                                           device=device, fp32=a.fp32)
            out_depths = list(np.asarray(d, np.float32))
            print("  视频版整段一次调用: %d 帧" % len(out_depths))
        else:
            for s in range(0, len(arr), chunk):
                part = arr[s:s + chunk]
                d, _ = model.infer_video_depth(part, fps, input_size=a.input_size,
                                               device=device, fp32=a.fp32)
                out_depths.extend(list(np.asarray(d, np.float32)))
                print("  视频版分块 %d-%d" % (s, s + len(part) - 1))
        depths = np.stack(out_depths)

    elapsed = time.time() - t0
    peak = float(torch.cuda.max_memory_allocated())

    # 骨架点取值
    jd = js = None
    if kp:
        jd = np.full((len(ids), 26), np.nan, np.float32)
        js = np.full((len(ids), 26), np.nan, np.float32)
        used = 0
        for i, f in enumerate(ids):
            if f in kp:
                kpts, sc = kp[f]
                jd[i] = sample_joints(depths[i], kpts, sc)
                js[i] = sc
                used += 1
        print("  骨架取值: %d/%d 帧有 kp" % (used, len(ids)))

    # maps 降采样到长边 640
    if a.save_maps:
        import cv2
        long_side = max(h, w)
        maps_scale = 1.0 if long_side <= 640 else 640.0 / long_side
        nh, nw = int(round(h * maps_scale)), int(round(w * maps_scale))
        maps = np.empty((len(depths), nh, nw), np.float16)
        for i in range(len(depths)):
            maps[i] = cv2.resize(depths[i], (nw, nh), interpolation=cv2.INTER_AREA)
        print("  maps: %s  scale=%.4f" % (maps.shape, maps_scale))

    os.makedirs(a.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.video))[0]
    npz_path = os.path.join(a.out, "%s__%s.npz" % (stem, a.model))
    payload = dict(
        frames=np.asarray(ids, np.int32),
        t=np.asarray([f / fps for f in ids], np.float64),
        fps=np.float64(fps),
        size_hw=np.asarray([h, w], np.int32),
        kind=np.array(kind),
        model=np.array(a.model),
        ckpt_sha256=np.array(sha256_of(ckpt)),
        input_size=np.int32(a.input_size),
        chunk=np.int32(chunk),
        fp32=np.bool_(a.fp32),
    )
    if jd is not None:
        payload["joint_depth"] = jd
        payload["joint_score"] = js
    if maps is not None:
        payload["maps"] = maps
        payload["maps_scale"] = np.float32(maps_scale)
    np.savez_compressed(npz_path, **payload)

    meta = dict(
        video=a.video, model=a.model, frames=[int(ids[0]), int(ids[-1])],
        n_frames=int(len(ids)), fps=fps, size_hw=[int(h), int(w)],
        kind=kind, input_size=a.input_size, chunk=chunk, fp32=bool(a.fp32),
        elapsed_sec=round(elapsed, 2), frames_per_sec=round(len(ids) / elapsed, 2),
        peak_mem_gb=round(peak / 1e9, 2),
        free_mem_before_gb=round(free_b / 1e9, 2),
        total_mem_gb=round(total_b / 1e9, 2),
        gpu=gpu_name, extra=extra,
        torch_version=torch.__version__,
    )
    json_path = os.path.join(a.out, "%s__%s.json" % (stem, a.model))
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("写出 %s" % npz_path)
    print("  %.2fs  %.2f 帧/秒  峰值显存 %.2f GB"
          % (elapsed, len(ids) / elapsed, peak / 1e9))
    return 0


if __name__ == "__main__":
    sys.exit(main())
