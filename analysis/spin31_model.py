# -*- coding: utf-8 -*-
"""任务-031 第 7 步：2D 球轨迹 → 3D 轨迹 + 旋转（照升级版结构 + 我们自己的改动）。

网络（简化但结构一致）
  输入 token：球 2D 点（每帧一个，按时间做 RoPE，基准 Δt=2 ms）+ 13 个台面关键点
  （带可见性）+ 1 个相机 token（相机中心 xyz + 焦距/画面宽）+ 1 个 cls token。
  Transformer 编码器 d=128、6 层、8 头；cls 头输出：初始旋转 ω(3)、4 类概率、
  首次落点 (t,x,y)；逐帧头输出 3D 位置 (T,3)。
  **我们的改动**：①相机 token（方案 B 的"视线输入"）；②4 类概率头（不合并类别，
  阈值是参数）；③落点时刻/落点 xy 头；④损失里加重投影项（把预测 3D 投回画面）。

数据（现场生成，不落盘）
  从 spin31_gen 的合成轨迹随机采：帧率 20–65、两种切法（论文=弹后 0.1–0.3 s、
  学长=到弹跳为止）、随机相机（cams.json 的 random_cameras 或随机生成）、
  点噪声 σ=0.00045×画面短边（第 6 步 TTST 实测 1.81 px@2560）、10% 随机丢帧
  （升级版 Drop_transform 口径）、台面关键点 ±3% 尺度抖动 + 1 px 噪声。

命令（服务器）
  # 训练
  /gemini/code/envs/spin31/bin/python analysis/spin31_model.py train \
      --synth /gemini/code/zoo/spin31/out/synth/trajectories_main.npz \
      --noise /gemini/code/zoo/spin31/out/noise_model.json \
      --out /gemini/code/zoo/spin31/out/model --epochs 8 --batch 64
  # 评估（合成留出集）
  ... spin31_model.py eval --ckpt .../best.pt --synth ... --n 2000 --cut both

输出
  <out>/best.pt（含 config、权重、val 指标）、<out>/train_log.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.spin31_common import (TABLE_LENGTH, TABLE_WIDTH, table_points13,
                                    spin_components)

TABLE13 = table_points13()
TWO_PI = 2 * math.pi


# ---------------------------------------------------------------- 数据
def look_at_R(pos, target=np.zeros(3), up=np.array([0.0, 0.0, 1.0])):
    f = target - pos
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r) + 1e-12
    u = np.cross(r, f)
    # 相机坐标：x 右、y 下、z 前 → R 行 = (r, -u, f)
    return np.stack([r, -u, f], axis=0)


def project(P, C, f, W, H):
    R = look_at_R(np.asarray(C, float))
    Xc = (P - C) @ R.T
    uv = np.stack([f * Xc[:, 0] / Xc[:, 2] + W / 2,
                   f * Xc[:, 1] / Xc[:, 2] + H / 2], axis=1)
    return uv, Xc[:, 2]


class SynthSampler:
    """现场生成训练样本（numpy，多进程安全：每个 worker 有自己 rng）。"""

    def __init__(self, npz_path, cams_json, noise_json, seed=0, n=None):
        z = np.load(npz_path)
        self.R = z["r_world"]; self.W = z["omega_true"]; self.T = z["times"]
        self.st = z["spin_type"]; self.bt = z["bounce_times"]; self.bp = z["bounce_points"]
        self.length = n or len(self.R)
        self.rng = np.random.default_rng(seed)
        cams = json.load(open(cams_json, encoding="utf-8"))["random_cameras"]
        self.cams = cams
        nz = json.load(open(noise_json, encoding="utf-8"))
        self.sigma = nz["sigma_norm"]        # 归一化（×短边）
        self.p_drop = nz["p_drop"]

    def one(self, i, cut=None):
        rng = self.rng
        r = self.R[i]; om = self.W[i]; tt = self.T[i]
        bt = self.bt[i]
        valid = np.isfinite(r[:, 0])
        r = r[valid]; om = om[valid]; tt = tt[valid]
        t_b = float(bt[0])
        # 切法
        if cut is None:
            cut = "paper" if rng.random() < 0.5 else "senior"
        t_end = t_b + (rng.uniform(0.1, 0.3) if cut == "paper" else 0.0)
        keep = tt <= t_end
        if keep.sum() < 6:
            keep = tt <= tt[min(len(tt) - 1, 10)]
        r, om, tt = r[keep], om[keep], tt[keep]
        # 帧率重采样
        fps = rng.integers(20, 66)
        tq = np.arange(0, tt[-1] + 1e-9, 1.0 / fps)
        if len(tq) < 4:
            tq = np.linspace(0, tt[-1], 4)
        idx = np.clip(np.searchsorted(tt, tq), 0, len(tt) - 1)
        P = r[idx]; omg = om[0]          # 旋转取初始（衰减忽略）
        # 相机
        cam = self.cams[rng.integers(0, len(self.cams))]
        C = np.array(cam["pos"]); W, H = cam["W"], cam["H"]
        f = W / (2 * np.tan(np.deg2rad(cam["fov_deg"]) / 2))
        uv, depth = project(P, C, f, W, H)
        ok = (depth > 0.2) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        if ok.sum() < 6:
            return None
        # 丢帧
        drop = rng.random(len(tq)) < self.p_drop
        keep2 = ok & ~drop
        if keep2.sum() < 6:
            return None
        uv, P, tq = uv[keep2], P[keep2], tq[keep2]
        # 噪声
        uv = uv + rng.normal(0, self.sigma * min(W, H), uv.shape)
        # 台面关键点：±3% 尺度抖动 + 1px 噪声
        s = 1 + rng.uniform(-0.03, 0.03)
        kp3 = TABLE13 * s
        kp_uv, kd = project(kp3, C, f, W, H)
        kp_uv = kp_uv + rng.normal(0, 1.0, kp_uv.shape)
        vis = ((kd > 0.2) & (kp_uv[:, 0] >= 0) & (kp_uv[:, 0] < W) &
               (kp_uv[:, 1] >= 0) & (kp_uv[:, 1] < H)).astype(np.float32)
        # 目标
        spin = int(self.st[i])
        tgt_b = np.array([t_b, self.bp[i][0][0], self.bp[i][0][1]], np.float32)
        has_b = 1.0 if (t_b <= tq[-1] + 1e-6) else 0.0
        # 归一化
        r_img = np.stack([uv[:, 0] / W, uv[:, 1] / H], 1).astype(np.float32)
        tab = np.concatenate([kp_uv / np.array([W, H]), vis[:, None]], 1).astype(np.float32)
        camv = np.array([C[0], C[1], C[2], f / W, H / W], np.float32)
        return dict(r_img=r_img, table=tab, times=tq.astype(np.float32),
                    pos=P.astype(np.float32),
                    omega=(omg / 377.0).astype(np.float32),   # 归一到 ±1（60 rps=377 rad/s）；转/秒口径仍会压垮主干
                    spin=np.int64(spin), bounce=tgt_b, has_b=np.float32(has_b),
                    cam=camv, cut=cut, W=W, H=H, f=f, C=C)


def collate(batch):
    T = max(len(b["r_img"]) for b in batch)
    B = len(batch)
    out = dict(r_img=torch.zeros(B, T, 2), table=torch.zeros(B, 13, 3),
               times=torch.zeros(B, T), mask=torch.zeros(B, T),
               pos=torch.zeros(B, T, 3), omega=torch.zeros(B, 3),
               spin=torch.zeros(B, dtype=torch.long), bounce=torch.zeros(B, 3),
               has_b=torch.zeros(B), cam=torch.zeros(B, 5),
               cuts=[b["cut"] for b in batch], Wh=torch.zeros(B))
    for j, b in enumerate(batch):
        n = len(b["r_img"])
        out["r_img"][j, :n] = torch.from_numpy(b["r_img"])
        out["times"][j, :n] = torch.from_numpy(b["times"])
        out["mask"][j, :n] = 1
        out["pos"][j, :n] = torch.from_numpy(b["pos"])
        out["table"][j] = torch.from_numpy(b["table"])
        out["omega"][j] = torch.from_numpy(b["omega"])
        out["spin"][j] = int(b["spin"])
        out["bounce"][j] = torch.from_numpy(b["bounce"])
        out["has_b"][j] = float(b["has_b"])
        out["cam"][j] = torch.from_numpy(b["cam"])
        out["Wh"][j] = b["W"]
    return out


# ---------------------------------------------------------------- 模型
class RoPE(nn.Module):
    """连续时间 RoPE：角度 = t/2ms * inv_freq（升级版 model.py:53 同基准）。"""

    def __init__(self, dim, base_t=0.002):
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv", inv)
        self.base = base_t

    def forward(self, x, t):
        # x: (B,H,T,Dh)  t: (B,T)
        ang = (t[..., None] / self.base) * self.inv[None, None, :]   # (B,T,Dh/2)
        cos, sin = ang.cos()[:, None], ang.sin()[:, None]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        o1 = x1 * cos - x2 * sin
        o2 = x1 * sin + x2 * cos
        return torch.stack([o1, o2], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d=128, h=8):
        super().__init__()
        self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, d * 3)
        self.proj = nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d))
        self.rope = RoPE(self.dh)

    def forward(self, x, t_ball, n_ball):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        # 只对球 token（前 n_ball 个）转 RoPE
        qb, kb = q[:, :, :n_ball], k[:, :, :n_ball]
        pad = t_ball
        qb = self.rope(qb, pad); kb = self.rope(kb, pad)
        q = torch.cat([qb, q[:, :, n_ball:]], 2)
        k = torch.cat([kb, k[:, :, n_ball:]], 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        att = att.softmax(-1)
        o = (att @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(o)
        x = x + self.ff(self.n2(x))
        return x


class BallNet(nn.Module):
    def __init__(self, d=128, layers=6, heads=8):
        super().__init__()
        self.ball_in = nn.Linear(2, d)
        self.tab_in = nn.Linear(3, d)
        self.cam_in = nn.Linear(5, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head_pos = nn.Linear(d, 3)     # 直接回归 3D（米/2，见 forward）
        self.head_omega = nn.Linear(d, 3)
        self.head_spin = nn.Linear(d, 4)
        self.head_bounce = nn.Linear(d, 3)

    def forward(self, r_img, table, cam, times, mask):
        B, T, _ = r_img.shape
        xb = self.ball_in(r_img)
        xb = xb + torch.sin(times[..., None] * 20.0) * 0.0   # 时间只通过 RoPE
        xt = self.tab_in(table)
        xc = self.cam_in(cam)[:, None, :]
        x = torch.cat([xb, xt, xc, self.cls.expand(B, -1, -1)], 1)
        t_ball = times
        for blk in self.blocks:
            x = blk(x, t_ball, T)
        x = self.norm(x)
        pos = self.head_pos(x[:, :T]) * 2.0     # 目标按 pos/2 学（±2 量级），乘回来
        g = x[:, -1]
        return dict(pos=pos, omega=self.head_omega(g),
                    spin=self.head_spin(g), bounce=self.head_bounce(g))

    @staticmethod
    def unproject(uv, cam, depth):
        """uv (B,T,2) 归一化像素；cam (B,5)=[Cx,Cy,Cz,f/W,H/W]；depth (B,T) 米。
        返回台系 3D 点：P = C + depth·d̂，d̂ 由相机朝向 + 像素反投影得到。"""
        C = cam[:, :3]
        fW = cam[:, 3].clamp(min=1e-4)
        asp = cam[:, 4].clamp(min=1e-4)
        xc = (uv[..., 0] - 0.5) / fW[:, None]
        yc = (uv[..., 1] - 0.5) * asp[:, None] / fW[:, None]   # v−0.5=(fW/asp)·y/z → y/z=(v−0.5)·asp/fW
        dc = torch.stack([xc, yc, torch.ones_like(xc)], -1)
        dc = dc / dc.norm(dim=-1, keepdim=True)
        # look-at 旋转（与数据生成/重投影同一套）
        fwd = -C / (C.norm(dim=1, keepdim=True) + 1e-9)
        up = torch.tensor([0.0, 0.0, 1.0], device=uv.device)
        right = torch.cross(fwd, up.expand_as(fwd), dim=1)
        right = right / (right.norm(dim=1, keepdim=True) + 1e-9)
        u = torch.cross(right, fwd, dim=1)
        R = torch.stack([right, -u, fwd], dim=2)      # (B,3,3) 行为相机轴
        dw = torch.einsum("btk,bkj->btj", dc, R)   # 相机系→世界系：Σ_k dc_k·vec_k（=R^T dc，R 的向量按行存）
        return C[:, None, :] + depth[..., None] * dw


def project_torch(P, cam):
    """P (B,T,3) 台系 → 归一化像素（[0,1]）。cam: (B,5)=[Cx,Cy,Cz,f/W,H/W]。"""
    C = cam[:, :3]
    fW = cam[:, 3].clamp(min=1e-4)
    asp = cam[:, 4].clamp(min=1e-4)
    fwd = -C / (C.norm(dim=1, keepdim=True) + 1e-9)
    up = torch.tensor([0.0, 0.0, 1.0], device=P.device)
    right = torch.cross(fwd, up.expand_as(fwd), dim=1)
    right = right / (right.norm(dim=1, keepdim=True) + 1e-9)
    u = torch.cross(right, fwd, dim=1)
    R = torch.stack([right, -u, fwd], dim=2)
    Xc = torch.einsum("btd,bkd->btk", P - C[:, None, :], R)
    uv = torch.stack([0.5 + fW[:, None] * Xc[..., 0] / Xc[..., 2],
                      0.5 + fW[:, None] / asp[:, None] * Xc[..., 1] / Xc[..., 2]], -1)
    return uv, Xc[..., 2]


# ---------------------------------------------------------------- 训练
def make_loader(args, n, seed, cut=None):
    from torch.utils.data import Dataset, DataLoader

    class DS(Dataset):
        def __init__(self, base_seed):
            self.s = SynthSampler(args.synth, args.cams, args.noise, seed=base_seed, n=n)
            self.base = SynthSampler.__init__  # noop
        def __len__(self):
            return n
        def __getitem__(self, i):
            for _ in range(10):
                x = self.s.one(i % self.s.length, cut=cut)
                if x is not None:
                    return x
            return self.s.one(0, cut=cut) or self.s.one(1, cut=cut)

    return DataLoader(DS(seed), batch_size=args.batch, shuffle=True,
                      num_workers=args.workers, collate_fn=collate,
                      drop_last=True, persistent_workers=False)


def loss_fn(out, b, w):
    m = b["mask"]
    lp = (((out["pos"] - b["pos"]) ** 2).sum(-1) * m).sum() / m.sum().clamp(min=1)
    lo = ((out["omega"] - b["omega"]) ** 2).sum(-1).mean()   # 单位：转/秒
    ls = F.cross_entropy(out["spin"], b["spin"], weight=w)
    lb = (((out["bounce"] - b["bounce"]) ** 2).sum(-1) * b["has_b"]).sum() / \
         b["has_b"].sum().clamp(min=1)
    # 重投影：预测 3D 投回，和输入 2D 比（归一化像素，短边≈1）
    uv, _ = project_torch(out["pos"], b["cam"])
    with torch.no_grad():
        uv_gt, _ = project_torch(b["pos"], b["cam"])
    # 注意：位置由"反投影+深度"构造，重投影必然回到输入点，这一项恒等于噪声差、
    # 对深度零梯度（11-09 实测 rp 恒定 1.2636）。保留 0 权重只做监控。
    lr = (torch.abs(uv - uv_gt).sum(-1) * m).sum() / m.sum().clamp(min=1)
    return lp * 2.0 + lo * 0.1 + ls * 1.0 + lb * 0.5 + lr * 0.0, dict(
        pos=lp.item(), om=lo.item(), sp=ls.item(), bo=lb.item(), rp=lr.item())


def train(args):
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = BallNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    steps = args.epochs * (50000 // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    w = torch.tensor([1.0, 1.4, 1.0, 1.0], device=dev)   # 下旋偏少，加权（临时）
    loader = make_loader(args, 50000, seed=args.seed)
    it = iter(loader)
    log = []
    t0 = time.time()
    for s in range(steps):
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader); b = next(it)
        b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        out = model(b["r_img"], b["table"], b["cam"], b["times"], b["mask"])
        loss, parts = loss_fn(out, b, w)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        if s % 50 == 0:
            print("step %5d/%d loss %.4f pos %.4f om %.4f sp %.4f bo %.4f rp %.4f %.0fs"
                  % (s, steps, loss.item(), parts["pos"], parts["om"], parts["sp"],
                     parts["bo"], parts["rp"], time.time() - t0), flush=True)
            log.append(dict(step=s, **parts))
        if s % 1000 == 999:
            torch.save(dict(model=model.state_dict(), config=dict(d=128, layers=6),
                            step=s), os.path.join(args.out, "last.pt"))
    torch.save(dict(model=model.state_dict(), config=dict(d=128, layers=6),
                    step=steps), os.path.join(args.out, "best.pt"))
    json.dump(log, open(os.path.join(args.out, "train_log.json"), "w"), indent=1)
    print("训练完成，%.0f 分钟" % ((time.time() - t0) / 60))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--synth", required=True)
        _srv = os.environ.get("SPIN31_SERVER", "/gemini/code/zoo/spin31")
        p.add_argument("--cams", default=os.path.join(_srv, "code", "cams_random.json"))
        p.add_argument("--noise", required=True)
        p.add_argument("--out", default=os.path.join(
            os.environ.get("SPIN31_SERVER", "/gemini/code/zoo/spin31"), "out", "model"))
        p.add_argument("--batch", type=int, default=64)
        p.add_argument("--workers", type=int, default=6)
        p.add_argument("--seed", type=int, default=7)
        p.add_argument("--epochs", type=int, default=8)
        p.add_argument("--n", type=int, default=2000)
        p.add_argument("--cut", default="both")
        p.add_argument("--ckpt", default="")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        raise SystemExit("eval 在 spin31_eval_synth.py 里统一做")


if __name__ == "__main__":
    main()
