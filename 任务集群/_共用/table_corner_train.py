# -*- coding: utf-8 -*-
"""球台四角回归 CNN —— 训练 + 评估（baseline）。

数据：准机位(side/wang_demo/联调测试)视频 → 背景帧 + detect_table 弱标签。
模型：轻量 CNN 回归 4 角点(8 个数，归一化坐标)。
划分：按视频(样本)分训练/验证，防同视频泄漏。

用法：
  python analysis/table_corner_train.py --collect   # 只收集数据，打印统计
  python analysis/table_corner_train.py             # 收集 + 训练 + 评估
"""
import os
import sys
import argparse
import sqlite3

import numpy as np
import cv2
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table_detect as TD

INPUT_W, INPUT_H = 160, 90
# 用户 2026-09 筛出的"清晰"机位（detect_table 在这几类上准）
GOOD_SESSIONS = {"ball_trajectory__side", "wang_demo", "联调测试"}
DB = DATA_ROOT + "/platform\pingpong.db"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_corner_cache.npz")


def collect_data():
    """遍历准机位视频，收集 (背景帧, 归一化四角)。→ list[dict]"""
    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT session_key, stored_path, width, height FROM videos "
        "WHERE work_dir IS NOT NULL AND stored_path IS NOT NULL").fetchall()
    con.close()

    data = []
    per_sess = {}
    for r in rows:
        sk = r["session_key"]
        if sk not in GOOD_SESSIONS:
            continue
        if not os.path.exists(r["stored_path"]):
            continue
        try:
            bg = TD.background(r["stored_path"])
            res = TD.detect_table(bg)
        except Exception:
            continue
        if not res:
            continue
        W, H = r["width"] or 1280, r["height"] or 720
        norm = np.asarray(res["corners"], float) / np.array([W, H], float)
        data.append({"sess": sk, "img": bg, "norm": norm, "W": W, "H": H})
        per_sess[sk] = per_sess.get(sk, 0) + 1
    return data, per_sess


def build_tensors(data, augment=0):
    """背景帧 → tensor，归一化角点 → 目标。augment>0 时做随机裁剪增强。"""
    xs, ys = [], []
    for d in data:
        xs.append(prep(d["img"]))
        ys.append(d["norm"].reshape(-1).astype(np.float32))
        # 增强：随机裁剪 90%~100% 区域，角点坐标相应平移缩放
        for _ in range(augment):
            h, w = d["img"].shape[:2]
            sc = np.random.uniform(0.88, 1.0)
            cw, ch = int(w * sc), int(h * sc)
            x0 = np.random.randint(0, max(1, w - cw + 1))
            y0 = np.random.randint(0, max(1, h - ch + 1))
            crop = d["img"][y0:y0 + ch, x0:x0 + cw]
            xs.append(prep(cv2.resize(crop, (INPUT_W, INPUT_H))))
            # 角点：先按原始 W,H 归一化，再映射到裁剪区域
            W, H = d["W"], d["H"]
            c_norm = d["norm"].copy()
            c_norm[:, 0] = (c_norm[:, 0] * W - x0) / cw
            c_norm[:, 1] = (c_norm[:, 1] * H - y0) / ch
            ys.append(c_norm.reshape(-1).astype(np.float32))
    return np.stack(xs), np.stack(ys)


def prep(img):
    """BGR(H,W,3) → float tensor(3,H,W)，归一化到 [0,1]。"""
    x = cv2.resize(img, (INPUT_W, INPUT_H)).astype(np.float32) / 255.0
    return x.transpose(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--augment", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args()

    data, per_sess = collect_data()
    print("准机位数据:")
    for k, v in sorted(per_sess.items()):
        print(f"  {k}: {v} 个视频")
    print(f"  合计 {len(data)} 个背景帧")

    if args.collect:
        return
    if len(data) < 4:
        print("数据太少(<4)，不够训练。先多标几个准机位视频，或加 --collect 只看统计。")
        return

    # 按视频 split（每个样本=一个视频，简单 80/20）
    n = len(data)
    idx = np.random.RandomState(0).permutation(n)
    ntr = int(n * 0.8)
    tr, va = [data[i] for i in idx[:ntr]], [data[i] for i in idx[ntr:]]

    Xtr, Ytr = build_tensors(tr, augment=args.augment)
    Xva, Yva = build_tensors(va)
    print(f"训练样本 {len(Xtr)}（含增强） 验证样本 {len(Xva)}")

    import torch
    import torch.nn as nn
    torch.manual_seed(0)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            )
            self.fc = nn.Linear(64, 8)

        def forward(self, x):
            f = self.cnn(x)
            return self.fc(f.mean(dim=(2, 3)))

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.MSELoss()
    Xtr_t = torch.from_numpy(Xtr)
    Ytr_t = torch.from_numpy(Ytr)
    Xva_t = torch.from_numpy(Xva)
    Yva_t = torch.from_numpy(Yva)

    for ep in range(args.epochs):
        net.train()
        opt.zero_grad()
        pred = net(Xtr_t)
        loss = lossf(pred, Ytr_t)
        loss.backward()
        opt.step()
        if (ep + 1) % 30 == 0:
            net.eval()
            with torch.no_grad():
                vl = lossf(net(Xva_t), Yva_t).item()
            print(f"  epoch {ep+1}: train loss {loss.item():.5f}  val loss {vl:.5f}")

    # 评估：角点像素误差
    net.eval()
    with torch.no_grad():
        pv = net(Xva_t).numpy()
    # 还原到像素（验证集用各自视频的 W,H）
    errs = []
    for i, d in enumerate(va):
        W, H = d["W"], d["H"]
        pred_px = pv[i].reshape(4, 2) * np.array([W, H])
        true_px = d["norm"] * np.array([W, H])
        errs.append(np.mean(np.linalg.norm(pred_px - true_px, axis=1)))
    print(f"\n验证集角点平均误差: {np.mean(errs):.1f}px  (中位 {np.median(errs):.1f}px)")
    print("说明: baseline 目标是复现 detect_table 弱标签(侧视角<10px)，"
          "不代表能泛化到正后方/特写。")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
