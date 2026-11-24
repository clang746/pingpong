# -*- coding: utf-8 -*-
"""任务-050 第十轮 第 3 步：微调通用分割模型（YOLO11-seg）认球台。

只教"台面边缘的准确定义"：从 COCO 预训练权重出发，在 Roboflow 8 个跨场馆数据集
（1543 张真掩膜）+ 我们场馆 82 张（组员的线解出的四角，留出场次已剔除）上微调。
OpenTT 不放进去——它只有一个场馆，正是前八轮"背下一张台子"的病根。

用法（服务器，GPU，拿锁）：
  /gemini/code/envs/zs10/bin/python tbl50_segtrain.py --epochs 60 --bs 16
"""
import argparse
import os
import sys
import time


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
            time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/gemini/data-1/tbl50_seg/data.yaml")
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="/gemini/code/zoo/tbl50/out_seg")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", default="true", help="false 时跳过 AMP 自检（cudnn 报错后卡住的那一步）")
    ap.add_argument("--cache", default="disk",
                    help="ultralytics 的 cache：disk/ram/False。数据集在 NFS 上时 disk 缓存反而拖慢 I/O")
    ap.add_argument("--lock", default="/gemini/code/zoo/gpu_big.lock")
    ap.add_argument("--lock-wait", type=int, default=1200)
    a = ap.parse_args()
    if a.lock and hold_lock(a.lock, a.lock_wait) is None:
        print("等锁超时，退出码 2", flush=True)
        sys.exit(2)
    # GPU 可能被平台按空闲收回（用户 11-19 提醒）：拿锁后先确认 CUDA 还在，
    # 不在就返回退出码 2（与等锁超时同路），队列会睡 5 分钟重试，而不是当失败跳过。
    import torch as _torch
    if not _torch.cuda.is_available():
        print('GPU 已被收回/不可用（cuda=False），退出码 2 等重试', flush=True)
        sys.exit(2)
    from ultralytics import YOLO
    model = YOLO(a.model)
    r = model.train(data=a.data, epochs=a.epochs, batch=a.bs, imgsz=a.imgsz,
                    project=a.out, name="run", exist_ok=True, device=0,
                    patience=20, workers=a.workers, amp=(a.amp.lower() != "false"), cache=(False if a.cache.lower() == "false" else a.cache), plots=False,
                    hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, degrees=5.0, translate=0.1,
                    scale=0.5, fliplr=0.5, mosaic=0.6, close_mosaic=10)
    print("SEGTRAIN_OK best %s" % getattr(r, "save_dir", a.out), flush=True)


if __name__ == "__main__":
    main()
