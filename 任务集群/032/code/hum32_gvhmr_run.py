#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-032 第 2/3 步：GVHMR 包装脚本（**不渲染**、喂我们的 K / 人框 / 2D 点）。

为什么不直接用官方 tools/demo/demo.py：
  - 它结尾无条件 render_incam/render_global，跑我们的画面属于任务单明令禁止；
    而且本机实测渲染段会因 SMPL_NEUTRAL.pkl 的 numpy._core 直接崩
    （官方推理结果 hmr4d_results.pt 其实已经写出来了）。
  - 它的 K_fullimg 来自 estimate_K(width,height)，里面还带随机选焦距；
    我们要用球台四角 PnP 算出的 f 和固定主点。
  - 它的人框来自 YOLOv8 跟踪，会锁错人（任务-025 坑 1：25/83 帧锁到对面那位）。

做法（不改第三方仓库任何文件）：
  复用官方的三个前处理缓存（bbx.pt / vitpose.pt / vit_features.pt），
  自己拼 load_data_dict 返回的那个字典，只把 K_fullimg 换成我们的 K，
  再调 DemoPL.predict。人框和 2D 点通过"先写好同格式缓存再让官方跳过"来替换。

关节换算（脚本开头交代来源）：
  GVHMR 输出 SMPL-X 参数 -> 仓库自带 **SmplxLiteCoco17**（读 SMPLX_NEUTRAL.npz，
  绕开会崩的 pkl），它内部用 hmr4d/utils/body_model/smplx2smpl_sparse.pt
  (6890,10475 的 sparse COO 张量) + smpl_coco17_J_regressor.pt (17,6890)
  合成 132 个兴趣顶点 -> COCO17 关节。全部是 GVHMR 仓库自带文件，没从外面拿。
  注意 smplx2smpl_sparse.pt 是 sparse_coo，不能直接 einsum，所以用它自带的类。

用法（服务器，先 source env.sh）：
  /gemini/code/envs/hum32_gvhmr/bin/python -u \
    /gemini/code/zoo/hum32/code/hum32_gvhmr_run.py \
    --cache-dir /gemini/code/zoo/hum32/out/smoke_v2/demo/smoke_v2_clip/preprocess \
    --focal 1500 --width 1920 --height 1080 \
    --out /gemini/code/zoo/hum32/out/probe_K1500.npz --tag M1_probe

只用公开视频的前处理缓存做"换 K 生效"验证；我们的画面要等 clips.csv 的片段。
"""
import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

REPO = "/gemini/code/zoo/hum32/repos/GVHMR"
HUM32 = "/gemini/code/zoo/hum32"
LOCK = "/gemini/code/zoo/gpu_big.lock"
BODY = "hmr4d/utils/body_model/"

ENV_VARS = {
    "TORCH_HOME": "/gemini/code/cache/torch",
    "HF_HOME": "/gemini/code/cache/hf",
    "HF_ENDPOINT": "https://hf-mirror.com",
    "PIP_CACHE_DIR": "/gemini/code/cache/pip",
    "CONDA_PKGS_DIRS": "/gemini/code/cache/conda_pkgs",
    "XDG_CACHE_HOME": "/gemini/code/cache/xdg",
    "YOLO_CONFIG_DIR": f"{HUM32}/tmp/yolo_cfg",
    "TMPDIR": f"{HUM32}/tmp", "TEMP": f"{HUM32}/tmp", "TMP": f"{HUM32}/tmp",
}

COCO17 = ["nose", "l_eye", "r_eye", "l_ear", "r_ear",
          "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip",
          "l_knee", "r_knee", "l_ankle", "r_ankle"]


def log(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def acquire_lock(wait_seconds):
    fd = os.open(LOCK, os.O_RDWR)
    t0 = time.time()
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd, round(time.time() - t0, 1)
        except BlockingIOError:
            if time.time() - t0 >= wait_seconds:
                os.close(fd)
                return None, round(time.time() - t0, 1)
            time.sleep(2)


def build_data(cache_dir, focal, width, height, kp2d_override=None):
    """复刻官方 load_data_dict，但 K_fullimg 用我们的 K（每帧一份）。"""
    import torch
    from hmr4d.utils.geo_transform import compute_cam_angvel

    bbx = torch.load(str(Path(cache_dir) / "bbx.pt"), map_location="cpu")
    kp2d = (torch.load(str(Path(cache_dir) / "vitpose.pt"), map_location="cpu")
            if kp2d_override is None else kp2d_override)
    feat = torch.load(str(Path(cache_dir) / "vit_features.pt"), map_location="cpu")
    length = int(bbx["bbx_xys"].shape[0])

    K = torch.eye(3).float()
    K[0, 0] = K[1, 1] = float(focal)
    K[0, 2], K[1, 2] = width / 2.0, height / 2.0
    K_fullimg = K.repeat(length, 1, 1)     # (L,3,3)

    data = {
        "length": torch.tensor(length),
        "bbx_xys": bbx["bbx_xys"].float(),
        "kp2d": kp2d.float(),
        "K_fullimg": K_fullimg,
        "cam_angvel": compute_cam_angvel(torch.eye(3).repeat(length, 1, 1)),
        "f_imgseq": feat.float(),
    }
    log("数据字典: length=%d kp2d=%s K_fullimg=%s f=%.1f 主点=(%.1f,%.1f)" %
        (length, tuple(kp2d.shape), tuple(K_fullimg.shape), focal,
         K[0, 2], K[1, 2]))
    return data, length


def smplx_to_coco17(pred):
    """SMPL-X 参数 -> (L,17,3) COCO17 相机系关节（米），用仓库自带的类。"""
    import torch
    from hmr4d.utils.body_model.smplx_lite import SmplxLiteCoco17

    sp = pred["smpl_params_incam"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmplxLiteCoco17().to(dev).eval()
    with torch.no_grad():
        joints = model(
            body_pose=sp["body_pose"][None].float().to(dev),
            betas=sp["betas"][None].float().to(dev),
            global_orient=sp["global_orient"][None].float().to(dev),
            transl=sp["transl"][None].float().to(dev),
        )[0]                       # (L,17,3)
    return joints.cpu().numpy(), joints.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--focal", type=float, required=True)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="M1")
    ap.add_argument("--lock-wait", type=int, default=600)
    ap.add_argument("--no-lock", action="store_true", help="仅供诊断")
    ap.add_argument("--baseline-results", default="",
                    help="官方 demo 的 hmr4d_results.pt，用来对比换 K 前后的焦距")
    args = ap.parse_args()

    os.environ.update(ENV_VARS)
    os.chdir(REPO)
    sys.path.insert(0, REPO)

    import torch
    import hydra
    from hmr4d.utils.net_utils import detach_to_cpu

    data, length = build_data(args.cache_dir, args.focal, args.width, args.height)

    baseline_f = None
    if args.baseline_results and Path(args.baseline_results).exists():
        d0 = torch.load(args.baseline_results, map_location="cpu")
        if "K_fullimg" in d0:
            baseline_f = float(d0["K_fullimg"][0, 0, 0])
    log("换 K 前后焦距：官方 estimate_K = %s，我们的 PnP f = %.1f" %
        (("无基线文件" if baseline_f is None else "%.1f" % baseline_f), args.focal))
    assert baseline_f is None or abs(baseline_f - args.focal) > 1e-3, \
        "焦距没变，K 替换没生效"

    fd, waited = (None, 0.0) if args.no_lock else acquire_lock(args.lock_wait)
    if fd is None:
        log("=== LOCK_TIMEOUT 等锁 %.0fs，先做不用显卡的步骤，过一会儿再试 ===" % waited)
        return 2
    log("拿到共用锁（等 %.1fs）" % waited)

    try:
        # 复用官方 parse_args_to_cfg()，不要自己 compose：
        # Hydra 的 config store 是官方 demo 在自己模块上下文里注册的，
        # 独立脚本里直接 compose 会报 MissingConfigException（model/gvhmr/gvhmr_pl_demo）。
        import importlib.util
        video_for_cfg = str(Path(args.cache_dir).parent / "0_input_video.mp4")
        if not Path(video_for_cfg).exists():
            video_for_cfg = str(Path(HUM32) / "tmp" / "smoke_v2_clip.mp4")
        spec = importlib.util.spec_from_file_location(
            "gvhmr_official_demo", REPO + "/tools/demo/demo.py")
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        old_argv = sys.argv
        sys.argv = ["demo.py", "--video", video_for_cfg, "-s",
                    "--output_root", "%s/out" % HUM32]
        try:
            cfg = official.parse_args_to_cfg()
        finally:
            sys.argv = old_argv
        model = hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().cuda()
        t0 = time.time()
        # 官方 demo.py 传的就是 CPU data，模型内部自己搬；不要提前 .cuda()
        with torch.no_grad():
            pred = detach_to_cpu(model.predict(data, static_cam=True))
        predict_s = round(time.time() - t0, 2)
        peak_mb = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
        log("推理完成 %.2fs，峰值显存(torch 口径) %.1f MiB" % (predict_s, peak_mb))

        joints_cam, n = smplx_to_coco17(pred)
        log("COCO17 相机系关节 %s" % (joints_cam.shape,))
    finally:
        if fd is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np
    np.savez_compressed(
        str(out),
        frames=np.arange(n), t=np.arange(n) / 30.0, fps=np.float32(30.0),
        joints_cam=joints_cam.astype(np.float32),
        method=args.tag,
        settings=json.dumps({"focal": args.focal, "width": args.width,
                             "height": args.height, "static_cam": True,
                             "K": "[[f,0,W/2],[0,f,H/2],[0,0,1]]",
                             "2d_source": "官方 ViTPose（本次探针，未换 RTMW）"}),
        license="GVHMR: educational/research/non-profit only; derived work must be open-source and non-commercial",
    )
    meta = {
        "status": "OK", "tag": args.tag, "frames": n,
        "baseline_focal": baseline_f, "our_focal": args.focal,
        "focal_changed": baseline_f is None or abs(baseline_f - args.focal) > 1e-3,
        "predict_s": predict_s,
        "predict_fps": round(n / predict_s, 2) if predict_s > 0 else None,
        "peak_vram_torch_mb": peak_mb,
        "joints_cam_shape": list(joints_cam.shape),
        "joint_order": COCO17,
        "rendered": False,
        "note": "官方 demo 的渲染段因 numpy._core 崩溃，本脚本完全不渲染；"
                "关节由仓库自带 SmplxLite + smplx2smpl_sparse + smpl_coco17_J_regressor 得到。",
    }
    Path(str(out) + ".json").write_text(json.dumps(meta, indent=2,
                                                   ensure_ascii=False), encoding="utf-8")
    log("WROTE %s (+.json)" % out)
    log("=== RESULT OK focal %s -> %.1f, joints %s ===" %
        (baseline_f, args.focal, joints_cam.shape))
    return 0


if __name__ == "__main__":
    sys.exit(main())
