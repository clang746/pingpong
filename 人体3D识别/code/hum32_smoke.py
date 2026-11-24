#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-032：GVHMR 在**公开视频**上的试跑（smoke）。

为什么单独写这个脚本（2026-11-07 整改）：
  昨天下午的 run_smoke_gvhmr.sh 用 `flock -w 7200 ... python demo.py`，
  等满 2 小时拿不到锁，flock 自己返回 1，被记成 SMOKE_RC=1，
  看起来像"模型跑挂了"，其实 demo.py 一帧都没跑。而当时显卡是被别的任务
  占着、锁被空转持有，属于"占锁不占卡"。
  本脚本把两件事彻底分开：
    退出码 0 = 模型跑通且出了 smpl_params_incam
    退出码 2 = 只是没拿到锁（外层应先做不用显卡的步骤，过一会儿再试，不要停）
    退出码 3 = 拿到锁了、但 demo.py 自己失败
    退出码 4 = 出了结果但结构不对

规矩：
  - 只用 /gemini/data-1/openttgames 的公开视频或仓库自带示例，绝不喂我们的画面。
  - 官方 demo 会渲染两段视频；这里跑公开视频允许渲染，AI 不打开任何图/视频。
  - 大显存活一律套共用锁 gpu_big.lock，不删锁文件、不杀别人的进程。
  - 产物只写 /gemini/code/zoo/hum32/{out,tmp}/。

用法（服务器上）：
  /gemini/code/envs/hum32_gvhmr/bin/python /gemini/code/zoo/hum32/code/hum32_smoke.py \
      --video /gemini/data-1/openttgames/test_2.mp4 \
      --frames 90 --lock-wait 600 --tag smoke_v2
"""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HUM32 = "/gemini/code/zoo/hum32"
REPO = f"{HUM32}/repos/GVHMR"
PY = "/gemini/code/envs/hum32_gvhmr/bin/python"
LOCK = "/gemini/code/zoo/gpu_big.lock"

# 与 /gemini/code/zoo/hum32/env.sh 保持一致，避免每次开终端忘了 source
ENV_VARS = {
    "TORCH_HOME": "/gemini/code/cache/torch",
    "HF_HOME": "/gemini/code/cache/hf",
    "HF_ENDPOINT": "https://hf-mirror.com",
    "PIP_CACHE_DIR": "/gemini/code/cache/pip",
    "CONDA_PKGS_DIRS": "/gemini/code/cache/conda_pkgs",
    "XDG_CACHE_HOME": "/gemini/code/cache/xdg",
    "YOLO_CONFIG_DIR": f"{HUM32}/tmp/yolo_cfg",
    "TMPDIR": f"{HUM32}/tmp",
    "TEMP": f"{HUM32}/tmp",
    "TMP": f"{HUM32}/tmp",
}


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def free_vram_mb():
    """开跑前/后的空闲显存（MiB），用 torch 读，和任务单口径一致。"""
    code = "import torch;print(int(torch.cuda.mem_get_info()[0]/1024/1024))"
    try:
        out = subprocess.check_output([PY, "-c", code], env=os.environ,
                                      stderr=subprocess.DEVNULL, timeout=60)
        return int(out.decode().strip())
    except Exception as e:
        log("free_vram_mb 读取失败: %s" % e)
        return -1


def make_short_clip(src, dst, frames, fps=30):
    """公开视频太长（test_2.mp4 是 3600 帧@120fps），切前 N 帧做 smoke。"""
    import cv2
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError("打不开公开视频: %s" % src)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(dst, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("写不出短片段（编码器不可用）: %s" % dst)
    n = 0
    while n < frames:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        n += 1
    cap.release()
    writer.release()
    if n < 10:
        raise RuntimeError("短片段只有 %d 帧，太短" % n)
    log("短片段 %s: %d 帧 %dx%d @%dfps" % (dst, n, w, h, fps))
    return n


class VramSampler(threading.Thread):
    """每 2 秒采一次已用显存，取峰值（包含别人的任务，结果里要注明）。"""

    def __init__(self, interval=2.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_flag = threading.Event()
        self.samples = []

    def run(self):
        while not self.stop_flag.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, timeout=20)
                self.samples.append(int(out.decode().splitlines()[0].strip()))
            except Exception:
                pass
            self.stop_flag.wait(self.interval)

    def stop(self):
        self.stop_flag.set()
        self.join(timeout=10)
        return max(self.samples) if self.samples else -1


def acquire_lock(wait_seconds):
    """拿共用锁。返回 (fd, 等待秒数)；拿不到返回 (None, 等待秒数)。

    注意：这里**不**用 flock -w 一把梭，因为那样超时和子进程失败会混成
    同一个退出码。超时由外层决定"先做不用显卡的活、过会儿再试"。
    """
    fd = os.open(LOCK, os.O_RDWR)
    t0 = time.time()
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd, round(time.time() - t0, 1)
        except BlockingIOError:
            waited = time.time() - t0
            if waited >= wait_seconds:
                os.close(fd)
                return None, round(waited, 1)
            if int(waited) % 60 == 0 and int(waited) > 0:
                log("仍在等锁 %.0fs（此时先去做不用显卡的步骤）" % waited)
            time.sleep(2)


def inspect_results(out_root):
    """只读数字：找 hmr4d_results.pt，打印 smpl_params_incam 的形状。"""
    pts = sorted(Path(out_root).rglob("hmr4d_results.pt"))
    if not pts:
        return {"found": False}
    p = pts[0]
    code = (
        "import torch,json,sys;d=torch.load(sys.argv[1],map_location='cpu');"
        "print(json.dumps({k:(list(v.shape) if hasattr(v,'shape') else type(v).__name__) "
        "for k,v in d.items()}))"
    )
    try:
        out = subprocess.check_output([PY, "-c", code, str(p)], env=os.environ,
                                      stderr=subprocess.STDOUT, timeout=180)
        keys = json.loads(out.decode().strip().splitlines()[-1])
    except Exception as e:
        keys = {"parse_error": str(e)[:200]}
    return {"found": True, "path": str(p), "bytes": p.stat().st_size, "keys": keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="/gemini/data-1/openttgames/test_2.mp4")
    ap.add_argument("--frames", type=int, default=90, help="只取前 N 帧做 smoke")
    ap.add_argument("--lock-wait", type=int, default=600)
    ap.add_argument("--tag", default="smoke_v2")
    ap.add_argument("--no-lock", action="store_true",
                    help="仅供诊断；正式试跑必须套锁")
    args = ap.parse_args()

    env = os.environ.copy()
    env.update(ENV_VARS)
    os.environ.update(ENV_VARS)

    out = Path(HUM32) / "out" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(HUM32) / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    free_before = free_vram_mb()
    log("开跑前空闲显存 %d MiB" % free_before)

    clip = str(tmp / ("%s_clip.mp4" % args.tag))
    n_frames = make_short_clip(args.video, clip, args.frames)

    sampler = VramSampler()
    sampler.start()

    if args.no_lock:
        fd, waited = None, 0.0
        log("诊断模式：未套锁")
    else:
        fd, waited = acquire_lock(args.lock_wait)
        if fd is None:
            peak = sampler.stop()
            log("=== LOCK_TIMEOUT 等锁 %.0fs，显卡空闲不代表锁空；"
                "先做不用显卡的步骤，过一会儿再试 ===" % waited)
            (out / "metrics.json").write_text(json.dumps({
                "status": "LOCK_TIMEOUT", "lock_wait_s": waited,
                "free_vram_before_mb": free_before, "peak_vram_used_mb": peak,
            }, indent=2), encoding="utf-8")
            return 2
    log("拿到共用锁（等了 %.1fs）" % waited)

    t0 = time.time()
    demo_log = out / "demo.log"
    cmd = [PY, "-u", "tools/demo/demo.py", "--video", clip, "-s",
           "--output_root", str(out / "demo")]
    log("开始 demo: %s" % " ".join(cmd))
    with open(demo_log, "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, cwd=REPO, env=env, stdout=f,
                             stderr=subprocess.STDOUT)
    wall = round(time.time() - t0, 1)
    log("demo 退出码 %d，耗时 %.1fs" % (rc, wall))

    if fd is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    peak = sampler.stop()

    result = inspect_results(out / "demo")
    predict_ok = bool(result.get("found")) and "smpl_params_incam" in result.get("keys", {})
    render_error = None
    try:
        tail = demo_log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")[-6000:]
        for line in tail.splitlines():
            if "ModuleNotFoundError" in line or "Traceback" in line or "RuntimeError:" in line:
                render_error = line.strip()[:200]
    except Exception:
        pass
    if rc == 0 and predict_ok:
        status = "OK"
    elif predict_ok:
        # 关键：官方 demo 结尾无条件渲染，渲染崩了不代表推理没跑出来。
        # 任务单本来就要求"跑我们的画面时包装脚本一律不渲染"，所以这里不算失败。
        status = "PREDICT_OK_RENDER_FAILED"
    else:
        status = "DEMO_FAILED"
    metrics = {
        "status": status,
        "predict_ok": predict_ok,
        "render_error": render_error,
        "video": args.video,
        "frames": n_frames,
        "fps_assumed": 30,
        "demo_rc": rc,
        "wall_s": wall,
        "frames_per_second": round(n_frames / wall, 3) if wall > 0 else None,
        "free_vram_before_mb": free_before,
        "peak_vram_used_mb": peak,
        "peak_vram_note": "nvidia-smi 整机采样，含同时段别人的任务；"
                          "torch.cuda.max_memory_allocated 以 demo 日志为准",
        "lock_wait_s": waited,
        "result": result,
        "demo_log": str(demo_log),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2,
                                                 ensure_ascii=False), encoding="utf-8")
    log("=== RESULT %s | DEMO_RC=%d WALL=%.1fs fps=%.2f peak_vram=%dMiB ===" %
        (status, rc, wall, metrics["frames_per_second"] or 0, peak))
    log("结果键: %s" % json.dumps(result.get("keys", {}), ensure_ascii=False)[:600])
    if status == "PREDICT_OK_RENDER_FAILED":
        log("推理已出结果，仅渲染段失败（%s）。按任务单包装脚本本来就不渲染，"
            "这次不算试跑失败、不停工。" % render_error)
        return 0
    if status == "DEMO_FAILED":
        return 3 if not result.get("found") else 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
