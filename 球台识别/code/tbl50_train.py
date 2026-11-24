# -*- coding: utf-8 -*-
"""任务-050 第 2 步（服务器，A40 + gpu_big.lock）：训台面粗定位分割网络。

设计取舍（都写在结果文件里，这里只留一句）：
- 监督 = 每帧的**可见台面掩膜**（数据集真掩膜，128×320 最近邻放大），不是标定四角填多边形
  ——真实边界（含球员遮挡）才是配准要贴的东西；
- OpenTT 12 场全是同一场馆同一机位，只拿它训会「只认那个场馆」——用强增广顶着：
  随机透视/尺度/裁剪、整图光度抖动（含刻意压白线对比度）、p=0.5 把台面抠出来贴到
  另一场次的帧上（跨游戏背景 + 随机单应）；真正的泛化考试只在我们 20 个场次上做。
- 留出 game_5 + test_3 当服务器侧验证（同场馆，只防过拟合，不代表场馆泛化）。

用法（服务器，tmux + 日志）：
  /gemini/code/envs/tbl36/bin/python tbl50_train.py \
      --data /gemini/data-1/tbl50_data --out /gemini/code/zoo/tbl50/out \
      --enc /gemini/code/zoo/tbl50/weights/resnet34-b627a593.pth
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import cv2
import fcntl
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tbl50_net import UNet34, load_pretrained  # noqa: E402

VAL_GAMES = {"game_5", "test_3"}
IN_H, IN_W = 360, 640
MASK_UP = (960, 540)
W_TABLE_PX, W_EDGE_PX = 2.0, 8.0     # 加权 BCE：台面内部 / 边界带（白线）权重


def weighted_bce(logit, y):
    """边界加权 BCE（逐样本返回）：台面边界带（±1px，白线所在）权重最高——逼模型认
    「白线围出来的边」，这比颜色跨场馆稳定。band 在 GPU 上用形态学算，不进 DataLoader。"""
    er = -F.max_pool2d(-y, 3, 1, 1)          # 腐蚀
    dil = F.max_pool2d(y, 3, 1, 1)           # 膨胀
    band = ((dil - er) > 0).float()
    w = 1.0 + (W_TABLE_PX - 1.0) * y + (W_EDGE_PX - W_TABLE_PX) * band * y
    return F.binary_cross_entropy_with_logits(logit, y, weight=w, reduction="none").mean((1, 2, 3))


def gpu_lock_hold(path="/gemini/code/zoo/gpu_big.lock", timeout=7200):
    """一把锁一个任务；超时退出码 2，跟 029 的教训保持一致（超时和崩要分得开）。"""
    f = open(path, "a+")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            f.seek(0)
            f.truncate()
            f.write("%d tbl50_train %s\n" % (os.getpid(), time.strftime("%F %T")))
            f.flush()
            return f
        except BlockingIOError:
            if time.time() - t0 > timeout:
                print("LOCK_TIMEOUT 等锁 %.0f s 放弃" % (time.time() - t0), flush=True)
                sys.exit(2)
            time.sleep(30)


def up_mask(m):
    """128×320 → 960×540（最近邻，台面掩膜本来就是块状的，不引入假边界）。"""
    return cv2.resize(m, MASK_UP, interpolation=cv2.INTER_NEAREST)


def photometric(img):
    """在 640×360 的小图上做（960×540 全帧做这套太慢，第一次实测 0.67 it/s）。

    跨场馆的关键增广在后面三条：灰度化（逼模型认形状不认颜色）、通道乱序/色相反转
    （地板和墙的颜色千奇百怪）、大幅明暗。OpenTT 单场馆的教训就是模型容易只认颜色。
    """
    if random.random() < 0.9:
        al = 0.75 + 0.5 * random.random()          # 对比度
        be = random.uniform(-0.25, 0.25) * 255     # 亮度
        img = np.clip(img.astype(np.float32) * al + be, 0, 255).astype(np.uint8)
    if random.random() < 0.5:
        g = random.uniform(0.6, 1.6)
        lut = (np.clip((np.arange(256) / 255.0) ** (1.0 / g) * 255, 0, 255)).astype(np.uint8)
        img = cv2.LUT(img, lut)
    if random.random() < 0.6:
        gains = 1.0 + np.random.uniform(-0.12, 0.12, 3)   # 色温/白平衡偏差
        img = np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    if random.random() < 0.4:                       # 刻意压白线对比度（我们场次白线很弱）
        img = (img.astype(np.float32) * random.uniform(0.72, 0.92)).astype(np.uint8)
    if random.random() < 0.35:
        s = random.uniform(0.4, 1.0)
        if s < 1.0:
            img = cv2.addWeighted(img, s, cv2.GaussianBlur(img, (0, 0), 1.2), 1 - s, 0)
    if random.random() < 0.3:
        n = np.random.normal(0, random.uniform(2, 7), img.shape)
        img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if random.random() < 0.20:                      # 灰度化
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if random.random() < 0.15:                      # 通道乱序（颜色分布彻底打乱）
        perm = list(range(3))
        random.shuffle(perm)
        img = img[:, :, perm].copy()
    if random.random() < 0.15:                      # 色相大挪移
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int32) + random.randint(30, 150)) % 180
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return img


def warp_pair(img, m, Hmat, size):
    return (cv2.warpPerspective(img, Hmat, size, flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT),
            cv2.warpPerspective(m, Hmat, size, flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0))


def homography_aug(img, m):
    """中等强度的透视/旋转抖动（同一张图上做）。"""
    h, w = img.shape[:2]
    amp = random.uniform(0.02, 0.06)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[random.uniform(0, amp) * w, random.uniform(0, amp) * h],
                      [w - random.uniform(0, amp) * w, random.uniform(0, amp) * h],
                      [w - random.uniform(0, amp) * w, h - random.uniform(0, amp) * h],
                      [random.uniform(0, amp) * w, h - random.uniform(0, amp) * h]])
    Hm = cv2.getPerspectiveTransform(src, dst)
    return warp_pair(img, m, Hm, (w, h))


def paste_aug(img, m, bg_img):
    """把台面（alpha=掩膜）从本帧抠出来，随机单应后贴到另一帧上。"""
    h, w = img.shape[:2]
    ys, xs = np.where(m > 0)
    if len(xs) < 500:
        return img, m
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = int(0.15 * max(x1 - x0, y1 - y0)) + 2
    x0, x1 = max(0, x0 - pad), min(w, x1 + pad)
    y0, y1 = max(0, y0 - pad), min(h, y1 + pad)
    crop_i, crop_m = img[y0:y1, x0:x1].copy(), m[y0:y1, x0:x1].copy()
    cw, ch = x1 - x0, y1 - y0
    wb, hb = bg_img.shape[1], bg_img.shape[0]
    # 贴的尺度不能超过背景（多源混训时供体和背景尺寸不同，第一版就是这里 1px 越界崩的）
    s = min(random.uniform(0.35, 1.5), wb / max(cw, 1), hb / max(ch, 1))
    nw, nh = max(1, int(cw * s)), max(1, int(ch * s))
    src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    jx, jy = 0.05, 0.05
    dst = np.float32([
        [random.uniform(0, jx) * cw, random.uniform(0, jy) * ch],
        [nw - random.uniform(0, jx) * nw, random.uniform(0, jy) * nh],
        [nw - random.uniform(0, jx) * nw, nh - random.uniform(0, jy) * nh],
        [random.uniform(0, jx) * nw, nh - random.uniform(0, jy) * nh]])
    Hm = cv2.getPerspectiveTransform(src, dst)
    wi, wm = warp_pair(crop_i, crop_m, Hm, (nw, nh))
    # 贴的位置：让台面中心落在画面中部附近（训练分布贴近我们的机位）
    px = int(random.uniform(0.18, 0.82) * (wb - nw)) if wb > nw else 0
    py = int(random.uniform(0.30, 0.80) * (hb - nh)) if hb > nh else 0
    px, py = max(0, px), max(0, py)
    alpha = wm > 0
    region = bg_img[py:py + nh, px:px + nw]
    if region.shape[:2] != (nh, nw):
        return img, m
    region[alpha] = wi[alpha]
    out_m = np.zeros((hb, wb), np.uint8)
    out_m[py:py + nh, px:px + nw] = wm
    return bg_img, out_m


def scale_crop(img, m):
    """随机尺度 + 以掩膜为锚的裁剪/补边 → 640×360。台面小在画面里也是要学的情况
    （我们不少场次台面只有 100–200 px 长，OpenTT 是 330 px，所以下限放到 0.35）。"""
    h, w = img.shape[:2]
    s = random.uniform(0.35, 1.35)
    nw, nh = int(w * s), int(h * s)
    img2 = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    m2 = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(m2 > 0)
    if len(xs) > 100:
        cx, cy = xs.mean(), ys.mean()
        x0 = int(np.clip(cx - random.uniform(0.25, 0.75) * IN_W, 0, max(0, nw - IN_W)))
        y0 = int(np.clip(cy - random.uniform(0.25, 0.75) * IN_H, 0, max(0, nh - IN_H)))
    else:
        x0 = random.randint(0, max(0, nw - IN_W))
        y0 = random.randint(0, max(0, nh - IN_H))
    img3 = np.zeros((IN_H, IN_W, 3), np.uint8)
    m3 = np.zeros((IN_H, IN_W), np.uint8)
    ex0, ey0 = max(-x0, 0), max(-y0, 0)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    ew = min(IN_W - ex0, nw - sx0)
    eh = min(IN_H - ey0, nh - sy0)
    if ew > 0 and eh > 0:
        img3[ey0:ey0 + eh, ex0:ex0 + ew] = img2[sy0:sy0 + eh, sx0:sx0 + ew]
        m3[ey0:ey0 + eh, ex0:ex0 + ew] = m2[sy0:sy0 + eh, sx0:sx0 + ew]
    return img3, m3


def _worker_init(pid):
    """Python random / numpy 在 fork 出的 worker 里不会自动换种子，不 seed 的话
    8 个 worker 的增广序列完全一样。cv2 线程数清零，避免和 DataLoader 抢核。"""
    s = (torch.initial_seed() + pid * 1000003) % (2 ** 31 - 1)
    random.seed(s)
    np.random.seed(s % (2 ** 31 - 1))
    cv2.setNumThreads(0)


def zoom_sim(img, m):
    """放大模拟：把台面 bbox（外扩 25–70%）裁出来按原比例放进 640×360 画布——
    台面占画面 40–80%。这是推理端「两段式放大镜」看到的视角，训练里没见过这种
    视角的话放大镜就会帮倒忙（第一轮实测：6 场里 3 场 IoU 掉一半以上）。"""
    h, w = img.shape[:2]
    ys, xs = np.where(m > 0)
    if len(xs) < 300:
        return scale_crop(img, m)
    bw, bh = int(xs.max() - xs.min()), int(ys.max() - ys.min())
    r = int(random.uniform(0.25, 0.70) * max(bw, bh)) + 4
    x0, x1 = max(0, int(xs.min()) - r), min(w, int(xs.max()) + r)
    y0, y1 = max(0, int(ys.min()) - r), min(h, int(ys.max()) + r)
    ci, cm = img[y0:y1, x0:x1], m[y0:y1, x0:x1]
    ch_, cw_ = ci.shape[:2]
    s = min(IN_W / cw_, IN_H / ch_)
    nw, nh = max(1, int(cw_ * s)), max(1, int(ch_ * s))
    ci = cv2.resize(ci, (nw, nh), interpolation=cv2.INTER_AREA)
    cm = cv2.resize(cm, (nw, nh), interpolation=cv2.INTER_NEAREST)
    img3 = np.zeros((IN_H, IN_W, 3), np.uint8)
    m3 = np.zeros((IN_H, IN_W), np.uint8)
    px = random.randint(0, IN_W - nw) if nw < IN_W else 0
    py = random.randint(0, IN_H - nh) if nh < IN_H else 0
    img3[py:py + nh, px:px + nw] = ci
    m3[py:py + nh, px:px + nw] = cm
    return img3, m3


class TTData(Dataset):
    """两种布局都支持：
    - OpenTT（npz）：<dir>/f%07d.jpg + masks.npz(ids,128x320)；
    - Roboflow 转换（png）：<dir>/imgs/*.jpg + masks/*.png + meta.json{repeat,weight}。
    每个样本带一个权重（真掩膜 1.0，bbox+SAM2 伪标签 0.5），直接进加权损失。
    """

    def __init__(self, sets, train=True):
        """sets: [(dir_path, repeat, weight)]"""
        self.items = []
        self.masks = {}
        self.root = None
        self.train = train
        for si, (d, repeat, weight) in enumerate(sets):
            meta = os.path.join(d, "meta.json")
            if os.path.exists(os.path.join(d, "masks.npz")):
                npz = np.load(os.path.join(d, "masks.npz"))
                self.masks[si] = dict(ids=npz["ids"], masks=npz["masks"])
                idset = list(enumerate(npz["ids"]))
                for k in range(max(1, repeat)):
                    for i, fid in idset:
                        self.items.append((si, str(fid), i, weight))
            else:
                names = sorted(os.path.basename(p)[:-4]
                               for p in glob.glob(os.path.join(d, "imgs", "*.jpg")))
                for k in range(max(1, repeat)):
                    for nm in names:
                        self.items.append((si, nm, None, weight))
        self.dirs = [s[0] for s in sets]
        self.all_items = self.items

    def __len__(self):
        return len(self.items)

    def _load(self, si, key, idx):
        d = self.dirs[si]
        if si in self.masks:                      # OpenTT npz 布局
            img = cv2.imread(os.path.join(d, "f%07d.jpg" % int(key)))
            if img is None:
                return None, None
            return img, up_mask(self.masks[si]["masks"][idx])
        img = cv2.imread(os.path.join(d, "imgs", key + ".jpg"))
        mk = cv2.imread(os.path.join(d, "masks", key + ".png"), cv2.IMREAD_GRAYSCALE)
        if img is None or mk is None:
            return None, None
        if mk.shape[:2] != img.shape[:2]:
            mk = cv2.resize(mk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        return img, (mk > 127).astype(np.uint8)

    def __getitem__(self, idx):
        si, key, i, sw = self.items[idx]
        img, m = self._load(si, key, i)
        if img is None:
            img = np.zeros((540, 960, 3), np.uint8)
            m = np.zeros((540, 960), np.uint8)
        if self.train:
            if random.random() < 0.6:                     # 贴到另一帧的背景上
                j = random.randrange(len(self.all_items))
                sj, kj, ij, _ = self.all_items[j]
                bg, _ = self._load(sj, kj, ij)
                if bg is not None:
                    if random.random() < 0.4:             # 背景退化：散景/灰度，压掉背景依赖
                        if random.random() < 0.5:
                            bg = cv2.GaussianBlur(bg, (0, 0), random.uniform(3, 7))
                        else:
                            bg = cv2.cvtColor(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY),
                                              cv2.COLOR_GRAY2BGR)
                    img, m = paste_aug(img.copy(), m.copy(), bg)
            img, m = homography_aug(img.copy(), m.copy())
            if random.random() < 0.5:
                img = img[:, ::-1].copy()
                m = m[:, ::-1].copy()
            if random.random() < 0.25:                    # 放大模拟（配两段式放大镜）
                img, m = zoom_sim(img, m)
            else:
                img, m = scale_crop(img, m)
            img = photometric(img)                        # 小图上做，省一半 CPU
            if random.random() < 0.30 and m.any():        # 台面区域遮挡模拟（球员挡）
                ys, xs = np.where(m > 0)
                if len(xs) > 200:
                    step = max(1, len(xs) // 200)
                    cx_s, cy_s = xs[::step], ys[::step]
                    for _ in range(random.randint(1, 3)):
                        k = random.randrange(len(cx_s))
                        cx, cy = int(cx_s[k]), int(cy_s[k])
                        ew, eh = random.randint(12, 60), random.randint(12, 60)
                        x0, y0 = max(0, cx - ew // 2), max(0, cy - eh // 2)
                        img[y0:y0 + eh, x0:x0 + ew] = np.clip(
                            img[y0:y0 + eh, x0:x0 + ew].astype(np.float32)
                            * random.uniform(0.1, 0.45), 0, 255).astype(np.uint8)
        else:
            img = cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
            m = cv2.resize(m, (IN_W, IN_H), interpolation=cv2.INTER_NEAREST)
        x = torch.from_numpy(img[:, :, ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)
        y = torch.from_numpy((m > 0).astype(np.float32))[None]
        return x, y, torch.tensor(float(sw), dtype=torch.float32)


def dice_loss(logit, y, eps=1.0):
    """逐样本 Dice 损失（返回 (B,)）。"""
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3))
    card = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (card + eps))


@torch.no_grad()
def evaluate(model, ds, dev, max_n=1200):
    model.eval()
    ious = []
    idxs = random.sample(range(len(ds)), min(max_n, len(ds)))
    for k in idxs:
        x, y, _w = ds[k]
        with torch.amp.autocast("cuda"):
            logit = model(x[None].to(dev))
        logit = F.interpolate(logit, size=(IN_H, IN_W), mode="bilinear",
                              align_corners=False)
        p = (torch.sigmoid(logit)[0, 0] > 0.5).cpu().numpy()
        gt = y[0].numpy().astype(bool)
        union = (p | gt).sum()
        ious.append(float((p & gt).sum() / union) if union > 0 else 1.0)
    model.train()
    return float(np.mean(ious))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/gemini/data-1/tbl50_data")
    ap.add_argument("--out", default="/gemini/code/zoo/tbl50/out")
    ap.add_argument("--enc", default="/gemini/code/zoo/tbl50/weights/resnet34-b627a593.pth")
    ap.add_argument("--epochs", type=int, default=7)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--in-size", default="640x360",
                    help="输入分辨率 WxH（A800 80G 可直接上 960x540）")
    ap.add_argument("--max-steps", type=int, default=0,
                    help=">0 时只跑这么多步就停（环境冒烟测试用）")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--attn", type=int, default=1, help="1=Attention U-Net 门控跳连（第二轮）")
    ap.add_argument("--extra", nargs="*", default=["/gemini/data-1/tbl50_rf_prep"],
                    help="补充集根目录（每个子目录含 meta.json：Roboflow 转换 / 我们场馆自标注）")
    ap.add_argument("--init", default=None,
                    help="从已有 checkpoint 继续（微调用；不给则只加载 ImageNet 编码器）")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    global IN_H, IN_W
    _w, _h = [int(x) for x in a.in_size.lower().split("x")]
    IN_W, IN_H = _w, _h
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    games = sorted(os.listdir(a.data))
    games = [g for g in games if os.path.isdir(os.path.join(a.data, g))]
    tr_g = [g for g in games if g not in VAL_GAMES]
    va_g = [g for g in games if g in VAL_GAMES]
    print("train 场次 %s | val 场次 %s" % (tr_g, va_g), flush=True)
    tr_sets = [(os.path.join(a.data, g), 1, 1.0) for g in tr_g]
    for root in (a.extra or []):
        if not os.path.isdir(root):
            continue
        for d in sorted(glob.glob(os.path.join(root, "*"))):
            mp = os.path.join(d, "meta.json")
            if not os.path.isdir(d) or not os.path.exists(mp):
                continue
            mt = json.load(open(mp, encoding="utf-8"))
            tr_sets.append((d, int(mt.get("repeat", 1)), float(mt.get("weight", 1.0))))
            print("  补充集 %-40s n=%s repeat=%s weight=%s"
                  % (os.path.basename(d), mt.get("n"), mt.get("repeat"), mt.get("weight")),
                  flush=True)
    va_sets = [(os.path.join(a.data, g), 1, 1.0) for g in va_g]
    ds_tr = TTData(tr_sets, train=True)
    ds_va = TTData(va_sets, train=False)
    print("train %d 样本（含补充集重复）/ val %d 帧" % (len(ds_tr), len(ds_va)), flush=True)
    dev = "cuda"
    model = UNet34(attn=bool(a.attn)).to(dev)
    if a.init:
        sd = torch.load(a.init, map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
        print("从 checkpoint 继续：%s" % a.init, flush=True)
    else:
        n = load_pretrained(model, a.enc)
        print("编码器加载 %d 个张量（ImageNet resnet34）；attention=%s" % (n, bool(a.attn)),
              flush=True)
    dl = DataLoader(ds_tr, batch_size=a.bs, shuffle=True, num_workers=a.workers,
                    pin_memory=True, drop_last=True, persistent_workers=True,
                    prefetch_factor=4, worker_init_fn=_worker_init)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = len(dl) * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps,
                                                pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda")
    best = -1.0
    log = []
    t0 = time.time()
    model.train()
    step = 0
    stop_early = False
    for ep in range(a.epochs):
        for x, y, sw in dl:
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            sw = sw.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda"):
                logit = model(x)
                logit = F.interpolate(logit, size=(IN_H, IN_W), mode="bilinear",
                                      align_corners=False)
                # 逐样本损失 × 样本权重（伪标签 0.5，真掩膜 1.0）
                loss = (sw * (0.5 * weighted_bce(logit, y)
                              + 0.5 * dice_loss(logit, y))).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if a.max_steps and step >= a.max_steps:
                stop_early = True
                print("SMOKE_STOP 到 --max-steps %d 停止" % a.max_steps, flush=True)
                break
            if step % 100 == 0:
                print("ep%d step%d/%d loss %.4f  %.1f min  %s"
                      % (ep, step, steps, loss.item(), (time.time() - t0) / 60,
                         time.strftime("%T")), flush=True)
        if stop_early:
            torch.save(model.state_dict(), os.path.join(a.out, "tbl50_unet34_smoke.pt"))
            print("SMOKE_OK 冒烟通过（环境/数据/显存都可用）", flush=True)
            return
        iou = evaluate(model, ds_va, dev)
        log.append(dict(ep=ep, val_iou=iou, minutes=round((time.time() - t0) / 60, 1)))
        print("== epoch %d val IoU %.4f (%.1f min) ==" % (ep, iou, (time.time() - t0) / 60),
              flush=True)
        json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
        torch.save(model.state_dict(), os.path.join(a.out, "tbl50_unet34_last.pt"))
        if iou > best:
            best = iou
            torch.save(model.state_dict(), os.path.join(a.out, "tbl50_unet34_best.pt"))
    print("TRAIN_OK best val IoU %.4f" % best, flush=True)


if __name__ == "__main__":
    main()
