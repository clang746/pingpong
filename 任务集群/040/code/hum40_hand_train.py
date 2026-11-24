#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 手部朝向精修（自监督时序模型，ks2 服务器上训练）。

问题（本机量化过）：单目 HaMeR 的 3D 深度/手性有歧义，掌心滚转逐帧跳变可达
100-176°，规则平滑（窗口均值 + 限速）压不住，还把朝向相对原始观测改动了 30-46°。

做法：把「每帧手掌朝向」参数化成**连续 6D 旋转表示**（Zhou 2019），用一个轻量
时间卷积网络从整段序列回归，天然跨帧去噪、不会产生四元数/欧拉角的 180° 跳变。
只把冻结模板旋到预测基，指形不变、骨长恒定、腕点仍锚骨架腕。

监督信号全部来自已有数据，**零人工标签、零额外输入**：
  1. 2D 重投影方向一致性：预测掌纵向/掌横向的 (x,y) 对齐原始观测的 (x,y)
     （2D 可信；深度交给网络用时序与几何去解）；
  2. 时序平滑：相邻帧旋转基的 Frobenius 差（消除翻面，主损失）；
  3. 前臂几何：掌-前臂夹角软约束在 8-55°；
  4. 滚转生理区间：掌心相对「前臂×掌纵向」参考只放 ±70°；
  5. 检出帧权重高、推测/插值帧降权。

输入 hand_train_pack.npz（纯数值坐标，无图像；原始观测的缺帧先沿时间插值）。
输出 hand_rot_out.npz / hand_rot_net.pt / train_metrics.json。

用法（ks2）：
  CUDA_VISIBLE_DEVICES='' python -u hum40_hand_train.py --epochs 150
  python -u hum40_hand_train.py --epochs 5      # smoke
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
PACK = os.path.join(HERE, "hand_train_pack.npz")
OUT_NPZ = os.path.join(HERE, "hand_rot_out.npz")
OUT_PT = os.path.join(HERE, "hand_rot_net.pt")
OUT_JSON = os.path.join(HERE, "train_metrics.json")
DEG = math.pi / 180.0


def unit_np(V):
    return V / (np.linalg.norm(V, axis=-1, keepdims=True) + 1e-12)


def unit_t(V):
    # sqrt(Σv²+ε) 而不是 norm+clamp：norm 在 0 处的反向是 NaN，会把整网训炸
    return V / torch.sqrt((V * V).sum(dim=-1, keepdim=True) + 1e-8)


def basis_from_points(P):
    """21 点（腕原点）→ (3,3)，列 = 掌纵向 / 掌横向 / 掌法向。"""
    e1 = unit_np(P[9] - P[0])
    e2 = P[5] - P[17]
    e2 = unit_np(e2 - np.dot(e2, e1) * e1)
    return np.stack([e1, e2, np.cross(e1, e2)], axis=1)


def fill_nan(A):
    """沿时间轴（第 0 维）对每维线性插值补缺；全缺置 0。"""
    A = np.array(A, np.float32, copy=True)
    T = A.shape[0]
    flat = A.reshape(T, -1)
    idx = np.arange(T)
    for j in range(flat.shape[1]):
        v = flat[:, j]
        ok = np.isfinite(v)
        if ok.sum() >= 2:
            v[~ok] = np.interp(idx[~ok], idx[ok], v[ok])
        elif ok.sum() == 1:
            v[~ok] = v[ok][0]
        else:
            v[:] = 0.0
    return np.nan_to_num(flat.reshape(A.shape), nan=0.0, posinf=0.0, neginf=0.0)


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.c2 = nn.Conv1d(ch, ch, k, padding=k // 2)

    def forward(self, x):
        return x + self.c2(torch.relu(self.c1(x)))


class RotNet(nn.Module):
    def __init__(self, cin=70, ch=64):
        super().__init__()
        self.head = nn.Conv1d(cin, ch, 7, padding=3)
        self.blocks = nn.ModuleList([ResBlock(ch, 5) for _ in range(3)])
        self.tail = nn.Conv1d(ch, 6, 1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)      # 初始 = 模板朝向，只学小修正

    def forward(self, x):                   # (B,70,T) -> (B,T,6)
        h = torch.relu(self.head(x))
        for b in self.blocks:
            h = torch.relu(b(h))
        return self.tail(h).transpose(1, 2)


def sixd_to_F(s):                           # (B,T,6) -> (B,T,3,3)，最后一维 = 列
    a1, a2 = s[..., 0:3], s[..., 3:6]
    e1 = unit_t(a1)
    u = a2 - (a2 * e1).sum(-1, keepdim=True) * e1
    e2 = unit_t(u)
    e3 = torch.cross(e1, e2, dim=-1)
    return torch.stack([e1, e2, e3], dim=-1)


def cos2d(a, b):                            # (...,3)
    ax, bx = a[..., :2], b[..., :2]
    na = torch.sqrt((ax * ax).sum(-1) + 1e-8)
    nb = torch.sqrt((bx * bx).sum(-1) + 1e-8)
    c = (ax * bx).sum(-1) / (na * nb + 1e-8)
    w = torch.clamp(na * nb, max=1.0)      # 2D 投影越短越不可信
    return c, w


def build_batch():
    p = np.load(PACK, allow_pickle=True)
    names = [str(x) for x in p["names"]]
    items = []
    for i, nm in enumerate(names):
        X = fill_nan(np.asarray(p["X"][i], np.float32))       # (T,2,21,3)
        TPL = np.asarray(p["TPL"][i], np.float32)
        WR = np.asarray(p["WRIST"][i], np.float32)
        FO = np.asarray(p["FORE"][i], np.float32)
        DET = np.asarray(p["DET"][i], np.float32)
        T = X.shape[0]
        for k in range(2):
            rel = X[:, k].copy()
            scale = float(np.clip(np.linalg.norm(TPL[k, 12]), 0.06, 0.18))
            rel /= scale
            o1 = unit_np(rel[:, 9] - rel[:, 0])
            q = rel[:, 5] - rel[:, 17]
            q -= (np.sum(q * o1, axis=1, keepdims=True)) * o1
            o2 = unit_np(q)
            feat = np.concatenate([rel.reshape(T, 63), FO[:, k],
                                   o1[:, :2], o2[:, :2]], axis=1).astype(np.float32)
            E = basis_from_points(TPL[k]).astype(np.float32)
            items.append(dict(seg=nm, k=k, T=T, feat=feat,
                              init6=np.concatenate([E[:, 0], E[:, 1]]).astype(np.float32),
                              E=E, tpl=TPL[k], wrist=WR[:, k], fore=FO[:, k],
                              o1=o1.astype(np.float32), o2=o2.astype(np.float32),
                              det=DET[:, k]))
    B, C, MAXT = len(items), items[0]["feat"].shape[1], max(x["T"] for x in items)
    def zeros(*s):
        return np.zeros(s, np.float32)
    feat, mask = zeros(B, C, MAXT), zeros(B, MAXT)
    fore, o1, o2, det = zeros(B, MAXT, 3), zeros(B, MAXT, 3), zeros(B, MAXT, 3), zeros(B, MAXT)
    init6, E = zeros(B, 6), zeros(B, 3, 3)
    for b, it in enumerate(items):
        T = it["T"]
        feat[b, :, :T] = it["feat"].T
        mask[b, :T] = 1.0
        fore[b, :T], o1[b, :T], o2[b, :T] = it["fore"], it["o1"], it["o2"]
        det[b, :T] = it["det"]
        init6[b], E[b] = it["init6"], it["E"]
    assert np.isfinite(feat).all() and np.isfinite(fore).all(), "训练特征仍有 NaN"
    return items, dict(feat=feat, mask=mask, fore=fore, o1=o1, o2=o2,
                       det=det, init6=init6, E=E)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--smooth", type=float, default=5.0)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device =", dev, flush=True)

    items, B = build_batch()
    g = {k: torch.tensor(v).to(dev) for k, v in B.items()}
    print("batch =", tuple(g["feat"].shape), "| seq =", len(items), flush=True)

    net = RotNet(cin=g["feat"].shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.1)
    CF_HI, CF_LO = math.cos(50 * DEG), math.cos(10 * DEG)   # 掌-前臂夹角 10-50°
    m = g["mask"]
    wdet = 0.3 + 0.7 * g["det"]             # 推测帧降权但不清零
    adj = m[:, 1:] * m[:, :-1]

    for ep in range(a.epochs):
        sixd = net(g["feat"]) + g["init6"][:, None, :]
        F = sixd_to_F(sixd)
        f0, f1 = F[..., 0], F[..., 1]
        c1, w1 = cos2d(f0, g["o1"])
        c2, w2 = cos2d(f1, g["o2"])
        w = w1 * m * wdet + 1e-6
        L2d = (w * (1.0 - c1)).sum() / torch.clamp(w.sum(), min=1.0)
        w = w2 * m * wdet + 1e-6
        L2d2 = (w * (1.0 - torch.abs(c2))).sum() / torch.clamp(w.sum(), min=1.0)
        Lsm = (((F[:, 1:] - F[:, :-1]) ** 2).sum(dim=(-1, -2)) * adj).sum() / torch.clamp(adj.sum(), min=1.0)
        cf = (f0 * g["fore"]).sum(-1)
        lf = (torch.relu(CF_HI - cf) ** 2 + torch.relu(cf - CF_LO) ** 2) * m
        Lfore = lf.sum() / torch.clamp(m.sum(), min=1.0)
        # 滚转约束用 cos 而不是 atan2：atan2(0,0) 反向是 0/0=NaN，
        # 前臂与掌方向平行时必炸（首次 smoke 第 5 epoch 全 NaN 就是这里）。
        ref_raw = torch.cross(g["fore"], f0, dim=-1)
        reflen = torch.sqrt((ref_raw * ref_raw).sum(-1) + 1e-8)
        ref = ref_raw / reflen.unsqueeze(-1)
        croll = (f1 * ref).sum(-1)
        valid = (reflen > 1e-3).float() * m
        lr = (torch.relu(math.cos(70 * DEG) - croll) ** 2) * valid
        Lroll = lr.sum() / torch.clamp(valid.sum(), min=1.0)
        loss = L2d + 0.5 * L2d2 + a.smooth * Lsm + 1.0 * Lfore + 0.5 * Lroll
        if not torch.isfinite(loss):
            print("LOSS_NONFINITE at epoch", ep + 1, flush=True)
            break
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if ep % 10 == 0 or ep == a.epochs - 1:
            print("epoch %3d/%d loss %.5f (2d %.4f sm %.4f fore %.4f roll %.4f) %.1fs" %
                  (ep + 1, a.epochs, float(loss.item()), float(L2d), float(Lsm),
                   float(Lfore), float(Lroll), time.time() - t0), flush=True)

    net.eval()
    out, metrics = {}, []
    with torch.no_grad():
        F = sixd_to_F(net(g["feat"]) + g["init6"][:, None, :]).cpu().numpy()
        E = g["E"].cpu().numpy()
    def ang(x, y):
        c = np.clip(np.einsum("ij,ij->i", unit_np(x), unit_np(y)), -1, 1)
        return np.degrees(np.arccos(c))
    for b, it in enumerate(items):
        T = it["T"]
        Fb = F[b, :T]
        R = Fb @ E[b].T
        H = it["wrist"][:, None, :] + np.einsum("tij,kj->tki", R, it["tpl"])
        out.setdefault(it["seg"], [None, None])[it["k"]] = H.astype(np.float32)
        e1 = Fb[:, :, 0]
        n = np.cross(Fb[:, :, 1], e1)
        ns, st, fa = ang(n[:-1], n[1:]), ang(e1[:-1], e1[1:]), ang(e1, it["fore"])
        metrics.append(dict(seg=it["seg"], k=it["k"], nstep_max=float(ns.max()),
                            nstep_p95=float(np.percentile(ns, 95)), step_max=float(st.max()),
                            fore_med=float(np.median(fa)), fore_p95=float(np.percentile(fa, 95)),
                            span_n=float(ang(n, n[:1]).max()),
                            span_e1=float(ang(e1, e1[:1]).max())))
    np.savez_compressed(OUT_NPZ, **{"H_" + k: np.stack(v, axis=1) for k, v in out.items()})
    torch.save(net.state_dict(), OUT_PT)
    summary = dict(epochs=a.epochs, device=str(dev), seconds=round(time.time() - t0, 1),
                   n_seq=len(items), n_seg=len(out),
                   nstep_max_all=max(x["nstep_max"] for x in metrics),
                   nstep_p95_med=float(np.median([x["nstep_p95"] for x in metrics])),
                   step_max_all=max(x["step_max"] for x in metrics),
                   fore_med_all=float(np.median([x["fore_med"] for x in metrics])),
                   span_n_min=min(x["span_n"] for x in metrics),
                   span_e1_min=min(x["span_e1"] for x in metrics),
                   per_hand=metrics)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "per_hand"},
                                ensure_ascii=False), flush=True)
    print("DONE", OUT_NPZ, flush=True)


if __name__ == "__main__":
    main()
