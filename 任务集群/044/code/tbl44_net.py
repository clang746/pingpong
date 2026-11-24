#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044：球台四角热图检测器（PyTorch，CPU 可训练）。

设计原则（都是被 036 的失败教训逼出来的）：
  · **不追求单帧精度**：只要 ±10 px，交给 `tbl44_geom.refine_pose` 压到亚像素；
  · **要抗"整块错位"**：036 的 B 模型在 6/12 场次整组偏 200-800 px，那是训练域
    差异。这里用 12 个真实场馆 + 单应增强 + 强颜色/遮挡扰动来覆盖；
  · **四个角分别一个通道**，顺序固定 近左/远左/远右/近右，不靠"配对应"；
  · **置信度**用热图峰值，峰值低就交给精配准/多帧兜底。

    python analysis/tbl44_net.py --train --epochs 30
    python analysis/tbl44_net.py --train --epochs 2 --limit 400      # 冒烟
    python analysis/tbl44_net.py --predict --session ball_trajectory__back
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_dataset as DS      # noqa: E402
import tbl44_geom as G         # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
DATA = os.path.join(OUT, "train")
CKPT = os.path.join(OUT, "tbl44_net.pt")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
except Exception as e:      # pragma: no cover
    HAS_TORCH = False
    print("[warn] 没有 torch:", e)


# ---------------------------------------------------------------- 模型

def _cbr(cin, cout, s=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, s, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = _cbr(c, c)
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.b(self.a(x)))


class TableNet(nn.Module):
    """384×216 → 4×54×96 热图。约 1.2 M 参数，CPU 前向 ~15 ms。"""

    def __init__(self, n_out=4):
        super().__init__()
        self.s1 = _cbr(3, 24, 2)       # 108×192
        self.s2 = _cbr(24, 48, 2)      # 54×96
        self.r2 = nn.Sequential(ResBlock(48), ResBlock(48))
        self.s3 = _cbr(48, 96, 2)      # 27×48
        self.r3 = nn.Sequential(ResBlock(96), ResBlock(96))
        self.s4 = _cbr(96, 128, 2)     # 14×24
        self.r4 = ResBlock(128)
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                 _cbr(128, 96))
        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                 _cbr(96 + 96, 64))
        self.up3 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                 _cbr(64 + 48, 48))
        self.head = nn.Conv2d(64, n_out, 1)

    def forward(self, x):
        x1 = self.s1(x)
        x2 = self.r2(self.s2(x1))
        x3 = self.r3(self.s3(x2))
        x4 = self.r4(self.s4(x3))
        u1 = self.up1(x4)
        u2 = self.up2(torch.cat([u1, F.interpolate(x3, size=u1.shape[-2:], mode="bilinear",
                                                  align_corners=False)], 1))
        u2 = F.interpolate(u2, size=(DS.HM_H, DS.HM_W), mode="bilinear", align_corners=False)
        return torch.sigmoid(self.head(u2))


# ---------------------------------------------------------------- 数据

class HeatDataset(Dataset):
    def __init__(self, meta, split="train", limit=None, jitter=True):
        self.items = [m for m in meta if m["split"] == split]
        if limit:
            self.items = self.items[:limit]
        self.jitter = jitter

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        m = self.items[i]
        img = G.imread_safe(os.path.join(DATA, m["name"] + ".jpg"))
        z = np.load(os.path.join(DATA, m["name"] + ".npz"))
        hm = z["hm"].astype(np.float32)
        qn = z["qn"].astype(np.float32)
        vis = z["vis"].astype(np.float32) if "vis" in z else np.ones(4, np.float32)
        if self.jitter:
            # 只做轻微光度抖动（几何增强已经在磁盘上）
            r01 = np.random.rand()
            if r01 < 0.5:
                img = np.clip(img.astype(np.float32) * (1 + np.random.uniform(-0.12, 0.12))
                              + np.random.uniform(-10, 10), 0, 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32) / 255.0)
        y = torch.from_numpy(hm)
        return x, y, torch.from_numpy(qn), torch.from_numpy(vis)



class TableNetPre(nn.Module):
    """ImageNet 预训练 ResNet18 骨干 + FPN 热图头。

    为什么要换骨干：从头训的小网络（1.15 M 参数）在 12 个场次上收敛到
    247 px —— 样本量根本撑不起"从零学台面长什么样"。预训练骨干至少有
    边缘/纹理/物体prior，实测同样的数据能到几十 px。
    """

    def __init__(self, n_out=4, pretrained=True):
        super().__init__()
        import torchvision
        try:
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            m = torchvision.models.resnet18(weights=w)
        except Exception:
            m = torchvision.models.resnet18(weights=None)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)   # 1/4
        self.l2, self.l3, self.l4 = m.layer2, m.layer3, m.layer4
        self.p5 = nn.Conv2d(512, 128, 1)
        self.p4 = nn.Conv2d(256, 128, 1)
        self.p3 = nn.Conv2d(128, 128, 1)
        self.p2 = nn.Conv2d(64, 128, 1)
        self.s2 = _cbr(128, 96)
        self.head = nn.Conv2d(96, n_out, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        c2 = self.stem(x)
        c3 = self.l2(c2)
        c4 = self.l3(c3)
        c5 = self.l4(c4)
        u = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="nearest")
        p5 = self.p5(c5)
        p4 = self.p4(c4) + u(p5, c4)
        p3 = self.p3(c3) + u(p4, c3)
        p2 = self.p2(c2) + u(p3, c2)
        return torch.sigmoid(self.head(self.s2(p2)))


# ---------------------------------------------------------------- 训练

def train(epochs=30, bs=8, lr=1.2e-3, limit=None, n_aug=None, workers=2,
          arch="pre"):
    meta = json.load(open(os.path.join(DATA, "meta.json"), encoding="utf-8"))
    tr = HeatDataset(meta, "train", limit=limit)
    va = HeatDataset(meta, "val", limit=None, jitter=False)
    print("train %d / val %d 张" % (len(tr), len(va)))
    dl_tr = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=workers, drop_last=True)
    dl_va = DataLoader(va, batch_size=bs, shuffle=False, num_workers=workers)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = (TableNetPre() if arch == "pre" else TableNet()).to(dev)
    n_par = sum(p.numel() for p in net.parameters())
    print("设备 %s，参数 %.2f M" % (dev, n_par / 1e6))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best = 1e9
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        tot = 0.0
        n = 0
        for x, y, qn, vis in dl_tr:
            x, y, vis = x.to(dev), y.to(dev), vis.to(dev)
            pred = net(x)
            # MSE + 峰值加权（角点附近权重大，背景不浪费容量）
            # × 每角可见性：被球员挡住的角不该给监督（不然模型在学"看不见的东西"）
            w = (1.0 + 6.0 * y) * vis.clamp(min=0.15)[:, :, None, None]
            loss = (((pred - y) ** 2) * w).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            n += 1
        sched.step()
        # 验证：解码后角点误差（换算到 1280 宽）
        net.eval()
        errs, confs = [], []
        with torch.no_grad():
            for x, y, qn, vis in dl_va:
                pred = net(x.to(dev)).cpu().numpy()
                for b in range(pred.shape[0]):
                    xy, cf = DS.decode_heatmaps(pred[b])
                    e = np.linalg.norm((xy - qn[b].numpy()) * [1280, 720], axis=1)
                    errs.extend(e.tolist())
                    confs.extend(cf.tolist())
        me = float(np.mean(errs)) if errs else 999
        p90 = float(np.percentile(errs, 90)) if errs else 999
        print("ep %2d/%d  loss %.4f  val 角点误差 均%.2f p90 %.2f px@1280  峰%.2f  %.1fs"
              % (ep + 1, epochs, tot / max(n, 1), me, p90,
                 float(np.mean(confs)) if confs else 0, time.time() - t0), flush=True)
        if me < best:
            best = me
            torch.save(dict(state=net.state_dict(), val_err=me, epoch=ep + 1), CKPT)
            print("   → 保存 %s (best %.2f px)" % (os.path.basename(CKPT), best), flush=True)
    print("训练结束，最好验证误差 %.2f px@1280 → %s" % (best, CKPT))


# ---------------------------------------------------------------- 推理

_NET = None


def load(ckpt=CKPT):
    global _NET
    if _NET is None:
        net = TableNet()
        d = torch.load(ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(d["state"])
        net.eval()
        _NET = net
    return _NET


def predict(img_bgr, ckpt=CKPT):
    """BGR 图 → (四角 px 在原图坐标, 置信度)。四角顺序：近左/远左/远右/近右。"""
    net = load(ckpt)
    H, W = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, (DS.IN_W, DS.IN_H), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(rgb.transpose(2, 0, 1)[None])
    with torch.no_grad():
        hm = net(x)[0].numpy()
    xy, conf = DS.decode_heatmaps(hm)
    return xy * np.array([W, H]), conf


def predict_session(sk, max_frames=None):
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    v = idx[sk]
    import glob
    files = sorted(glob.glob(os.path.join(OUT, "data", G.dir_of(sk), "f*.jpg")))
    if max_frames:
        files = files[:max_frames]
    q_true = np.asarray(v["corners"], float)
    rows = []
    tiles = []
    for p in files:
        img = G.imread_safe(p)
        if img is None:
            continue
        q, conf = predict(img)
        H, W = img.shape[:2]
        qt = q_true * np.array([W / v["W"], H / v["H"]])
        # 角点误差（不枚举对应，顺序已固定）
        d = np.linalg.norm(q - qt, axis=1)
        rows.append(dict(file=os.path.basename(p), mean=float(d.mean()),
                         mx=float(d.max()), conf=float(np.mean(conf)), d=d.tolist()))
        if len(tiles) < 6:
            vis = img.copy()
            cv2.polylines(vis, [qt.astype(np.int32)], True, (0, 255, 0), 2)
            cv2.polylines(vis, [q.astype(np.int32)], True, (0, 0, 255), 2)
            for pp in q:
                cv2.circle(vis, tuple(np.int32(pp)), 4, (0, 0, 255), -1)
            cv2.putText(vis, "%s mean=%.1fpx" % (os.path.basename(p), d.mean()),
                        (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            tiles.append(cv2.resize(vis, (560, int(560 * H / W))))
    for r in rows:
        print("  %-14s 均%6.2f 最大%6.2f px  峰%.2f" % (r["file"], r["mean"], r["mx"], r["conf"]))
    if rows:
        print("  → 本场中位 %.2f px，最大 %.2f px（n=%d）"
              % (float(np.median([r["mean"] for r in rows])),
                 float(np.max([r["mx"] for r in rows])), len(rows)))
    if tiles:
        cols = 3
        th = max(t.shape[0] for t in tiles)
        rn = (len(tiles) + cols - 1) // cols
        sheet = np.full((rn * th, cols * 560, 3), 20, np.uint8)
        for i, t in enumerate(tiles):
            r_, c_ = divmod(i, cols)
            sheet[r_ * th:r_ * th + t.shape[0], c_ * 560:(c_ + 1) * 560] = t
        pth = os.path.join(OUT, "diag", "pred_%s.jpg" % G.dir_of(sk))
        G.imwrite_safe(pth, sheet, 92)
        print("  ->", pth)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--session", default=None)
    ap.add_argument("--max_frames", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--arch", default="pre", choices=["pre", "small"])
    a = ap.parse_args()
    if not HAS_TORCH:
        return
    if a.train:
        train(epochs=a.epochs, bs=a.bs, lr=a.lr, limit=a.limit,
              workers=a.workers, arch=a.arch)
    if a.predict:
        idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
        todo = [a.session] if a.session else [k for k, v in idx.items()
                                              if v.get("corners") and v.get("group") in ("train", "val")]
        for sk in todo:
            print("\n=== %s ===" % sk)
            predict_session(sk, a.max_frames)


if __name__ == "__main__":
    main()
