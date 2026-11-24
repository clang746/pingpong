#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 受限残差 3D 提升（第三轮方法：时序去噪，零额外输入）。

迭代过程（都量化过，不猜）：
  v1 冻结模板 + 单个 6D 旋转 → 2D 骨架相对观测漂移 0.444 个手长（用户「错很多」主因）。
  v2 2D 硬保真、网络只学深度 z → 2D 偏差=0，但 HaMeR 观测本身帧间翻面，
     掌法向跳变仍有 110–176°、手性翻转率 0.41。硬保真把噪声全留住了。
  v3 **受限残差 + 时序去噪**：网络输出 21×3 的小残差，
     xy 每点修正 ≤6% 手长（强 2D 软保真），z 修正 ≤0.3m；
     主损失是加速度（二阶差分）+ 可微手性 + 骨长稳定 + 前臂几何，
     让模型自己把离群翻面帧拉回连续轨迹，而不是用规则去掰。

发力链（ω2d / 链峰 / 旋前旋后与腕屈伸力矩）是**输入条件**：ω 峰值附近
自动降低平滑权重，保留快速挥拍；不再作为硬矫正规则（χ 镜像已回滚）。

用法：CUDA_VISIBLE_DEVICES='' python -u hum40_hand_lift.py --epochs 150
     本机可设 HUM40_LIFT_WORK 指到 _wb_040/train
输出 hand_lift_out.npz / hand_lift_net.pt / lift_metrics.json
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("HUM40_LIFT_WORK", HERE)
PACK = os.path.join(WORK, "hand_lift_pack.npz")
OUT_NPZ = os.path.join(WORK, "hand_lift_out.npz")
OUT_PT = os.path.join(WORK, "hand_lift_net.pt")
OUT_JSON = os.path.join(WORK, "lift_metrics.json")
DEG = math.pi / 180.0
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
         (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def unit_t(V):
    return V / torch.sqrt((V * V).sum(dim=-1, keepdim=True) + 1e-8)


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.c2 = nn.Conv1d(ch, ch, k, padding=k // 2)

    def forward(self, x):
        return x + self.c2(torch.relu(self.c1(x)))


class LiftNet(nn.Module):
    def __init__(self, cin=71, ch=96, nk=63):
        super().__init__()
        self.head = nn.Conv1d(cin, ch, 7, padding=3)
        self.blocks = nn.ModuleList([ResBlock(ch, 5) for _ in range(4)])
        self.tail = nn.Conv1d(ch, nk, 1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)     # 初始残差=0 → 从观测出发

    def forward(self, x):                  # (B,C,T) -> (B,T,21,3)
        h = torch.relu(self.head(x))
        for b in self.blocks:
            h = torch.relu(b(h))
        return self.tail(h).transpose(1, 2).contiguous().view(x.shape[0], -1, 21, 3)


def build_batch():
    p = np.load(PACK, allow_pickle=True)
    names = [str(x) for x in p["names"]]
    items = []
    for i, nm in enumerate(names):
        T = int(p["LENS"][i])
        xy = np.asarray(p["OBSXY"][i], np.float32)
        z = np.asarray(p["OBSZ"][i], np.float32)
        wr = np.asarray(p["WRIST"][i], np.float32)
        fo = np.asarray(p["FORE"][i], np.float32)
        ft = np.asarray(p["FEAT"][i], np.float32)
        dt = np.asarray(p["DET"][i], np.float32)
        for k in range(2):
            items.append(dict(seg=nm, k=k, T=T, feat=ft[:, k].T.copy(),
                              xy=xy[:, k], z=z[:, k], wrist=wr[:, k],
                              fore=fo[:, k], det=dt[:, k]))
    B, C, MAXT = len(items), items[0]["feat"].shape[0], max(x["T"] for x in items)
    z0 = lambda *s: np.zeros(s, np.float32)
    feat, xy, zobs, wr, fo, det, mask = (z0(B, C, MAXT), z0(B, MAXT, 21, 2),
                                         z0(B, MAXT, 21), z0(B, MAXT, 3),
                                         z0(B, MAXT, 3), z0(B, MAXT), z0(B, MAXT))
    for b, it in enumerate(items):
        T = it["T"]
        feat[b, :, :T] = it["feat"]
        xy[b, :T], zobs[b, :T], wr[b, :T] = it["xy"], it["z"], it["wrist"]
        fo[b, :T], det[b, :T], mask[b, :T] = it["fore"], it["det"], 1.0
    assert np.isfinite(feat).all() and np.isfinite(xy).all() and np.isfinite(zobs).all()
    return items, dict(feat=feat, xy=xy, zobs=zobs, wr=wr, fo=fo, det=det, mask=mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--acc", type=float, default=10.0)
    ap.add_argument("--xycap", type=float, default=0.06)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device =", dev, flush=True)
    items, B = build_batch()
    g = {k: torch.tensor(v).to(dev) for k, v in B.items()}
    print("batch =", tuple(g["feat"].shape), "| seq =", len(items), flush=True)

    net = LiftNet(cin=g["feat"].shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.1)
    m, wdet = g["mask"], 0.3 + 0.7 * g["det"]
    adj = m[:, 1:] * m[:, :-1]
    om = g["feat"][:, 66, :]
    CF_HI, CF_LO = math.cos(50 * DEG), math.cos(10 * DEG)
    # 观测手长（腕→中指尖的 xy 距离），用于限制 2D 修正幅度
    Lh = torch.sqrt((g["xy"][:, :, 12, :] ** 2).sum(-1) + 1e-8).clamp(min=0.03)

    def forward_H():
        delta = net(g["feat"])                          # (B,T,21,3)
        dxy = a.xycap * Lh[:, :, None, None] * torch.tanh(delta[..., :2])
        dz = 0.30 * torch.tanh(delta[..., 2])
        H = torch.cat([g["xy"] + dxy, (g["zobs"] + dz)[..., None]], dim=-1)
        return delta, dxy, H

    for ep in range(a.epochs):
        delta, dxy, H = forward_H()
        # 主损失：时序加速度（二阶差分），发力峰附近降权保留快动作
        acc = ((H[:, 2:] - 2 * H[:, 1:-1] + H[:, :-2]) ** 2).sum(dim=(-1, -2))
        wt = 1.0 / (1.0 + 3.0 * om[:, 1:-1])
        wacc = wt * adj[:, 1:]
        Lacc = (acc * wacc).sum() / torch.clamp(wacc.sum(), min=1.0)
        # 2D 软保真：允许小幅修正，但惩罚大改动（相对手长）
        L2d = ((dxy / Lh[:, :, None, None]) ** 2 * m[:, :, None, None]).mean()
        bones = torch.stack([torch.sqrt(((H[:, :, i] - H[:, :, j]) ** 2).sum(-1) + 1e-8)
                             for i, j in EDGES], dim=-1)
        Lbone = ((bones[:, 1:] - bones[:, :-1]) ** 2 * adj[:, :, None]).mean()
        a5, a17, a4 = H[:, :, 5] - H[:, :, 0], H[:, :, 17] - H[:, :, 0], H[:, :, 4] - H[:, :, 0]
        vol = torch.linalg.det(torch.stack([a5, a17, a4], dim=-2))
        maj = torch.sign((vol * m).sum(dim=1))
        maj = torch.where(maj == 0, torch.ones_like(maj), maj)
        Lchi = (torch.relu(-vol * maj[:, None]) * m).sum() / torch.clamp(m.sum(), min=1.0)
        e1 = unit_t(H[:, :, 9] - H[:, :, 0])
        cf = (e1 * g["fo"]).sum(-1)
        Lfore = ((torch.relu(CF_HI - cf) ** 2 + torch.relu(cf - CF_LO) ** 2) * m).sum() / torch.clamp(m.sum(), min=1.0)
        Lreg = (delta ** 2 * m[:, :, None, None]).mean()
        loss = a.acc * Lacc + 20.0 * L2d + 1.0 * Lbone + 0.5 * Lchi + 0.5 * Lfore + 0.02 * Lreg
        if not torch.isfinite(loss):
            print("LOSS_NONFINITE at epoch", ep + 1, flush=True)
            break
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if ep % 10 == 0 or ep == a.epochs - 1:
            print("epoch %3d/%d loss %.5f (acc %.4f 2d %.4f bone %.4f chi %.4f fore %.4f) %.1fs" %
                  (ep + 1, a.epochs, float(loss.detach()), float(Lacc.detach()),
                   float(L2d.detach()), float(Lbone.detach()), float(Lchi.detach()),
                   float(Lfore.detach()), time.time() - t0), flush=True)

    net.eval()
    out, metrics = {}, []
    with torch.no_grad():
        _, dxy, Hn = forward_H()
    xy = g["xy"].cpu().numpy(); Hn = Hn.cpu().numpy(); dxy = dxy.cpu().numpy()
    wr = g["wr"].cpu().numpy(); fo = g["fo"].cpu().numpy()
    Lhn = Lh.cpu().numpy()
    def unit_np(V):
        return V / (np.linalg.norm(V, axis=-1, keepdims=True) + 1e-12)
    def ang(a, b):
        c = np.clip(np.einsum("ij,ij->i", unit_np(a), unit_np(b)), -1, 1)
        return np.degrees(np.arccos(c))
    for b, it in enumerate(items):
        T = it["T"]
        H = Hn[b, :T] + wr[b, :T][:, None, :]
        out.setdefault(it["seg"], [None, None])[it["k"]] = H.astype(np.float32)
        e1 = unit_np(H[:, 9] - H[:, 0])
        q = unit_np(H[:, 5] - H[:, 17])
        n = np.cross(q, e1)
        fa = ang(e1, fo[b, :T])
        chi_v = np.sign(np.linalg.det(np.stack([H[:, 5]-H[:, 0], H[:, 17]-H[:, 0],
                                                H[:, 4]-H[:, 0]], axis=-2)))
        metrics.append(dict(seg=it["seg"], k=it["k"],
                            nstep_max=float(ang(n[:-1], n[1:]).max()),
                            step_max=float(ang(e1[:-1], e1[1:]).max()),
                            fore_med=float(np.median(fa)),
                            chi_flip=float(np.mean(chi_v != np.sign(np.median(chi_v)))),
                            d2=float(np.median(np.linalg.norm(dxy[b, :T], axis=2) / Lhn[b, :T, None]))))
    np.savez_compressed(OUT_NPZ, **{"H_" + k: np.stack(v, axis=1) for k, v in out.items()})
    torch.save(net.state_dict(), OUT_PT)
    summary = dict(epochs=a.epochs, device=str(dev), seconds=round(time.time() - t0, 1),
                   n_seq=len(items), n_seg=len(out), xycap=a.xycap, acc_weight=a.acc,
                   two_d_drift=float(np.median([x["d2"] for x in metrics])),
                   nstep_max_all=max(x["nstep_max"] for x in metrics),
                   step_max_all=max(x["step_max"] for x in metrics),
                   fore_med_all=float(np.median([x["fore_med"] for x in metrics])),
                   chi_flip_max=max(x["chi_flip"] for x in metrics),
                   per_hand=metrics)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "per_hand"},
                                ensure_ascii=False), flush=True)
    print("DONE", OUT_NPZ, flush=True)


if __name__ == "__main__":
    main()
