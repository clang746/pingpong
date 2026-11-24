# -*- coding: utf-8 -*-
"""任务-050 第六轮：角点热图模型（直接回归球台四角，不经过掩膜）。

为什么换到角点
--------------
前五轮都卡在同一个定义问题上：掩膜到底该包含**被球员挡住的部分**还是只含**可见部分**？
训练目标和验收口径因此互相打架（第四轮训练过的场次都过不了门，就是这个原因）。
下游 044 精配准真正需要的只是**四个角**，所以这里直接回归四角：
被挡住时四角也能从相邻白线的延长线推出来，这正是「看不出 4 个点也能猜」的落点。

网络
----
复用 UNet34 编码器（ResNet34 + Attention 门控跳连），输出 **4 通道热图**（H/2），
每个通道对应一个角点。四角顺序由 `canon()` 统一（逆时针、从最长边起点开始）。

损失
----
1. 热图回归：GT 是每个角位置上的二维高斯（σ=2），MSE 对 sigmoid 输出；
2. 位置回归：对热图做 soft-argmax 得到亚像素坐标，和 GT 做 L1。
两条一起用——热图给空间监督好收敛，soft-argmax 直接压位置误差。

增广（图像和四角必须同步变换）
------------------------------
随机透视（对图像四角做扰动，一并产生旋转/缩放/平移/透视）+ 水平翻转 + 光度 + zoom_sim。
变换后**重新 canon 化**四角：翻转/大角度旋转会改变「最长边起点」，不重排顺序会让 4 个通道
学到互相矛盾的标签。

借卡（2026-11-17 的教训，写进脚本）
----------------------------------
这台机器的 GPU 是 orion 池化的 vGPU，空闲 1 小时回收，池子忙时报
`insufficient GPU resources`。**那不是故障**，重试即可。所以训练入口先探测再重试，
绝不把「借不到卡」当成代码错误。

用法：
  /gemini/code/envs/tbl36/bin/python tbl50_kptrain.py
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import cv2
import numpy as np

cv2.setNumThreads(0)          # DataLoader worker 里必须关掉，否则多进程抢线程慢 3 倍
import torch                      # noqa: E402
import torch.nn.functional as F   # noqa: E402
from torch.utils.data import Dataset, DataLoader  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tbl50_net import UNet34, load_pretrained  # noqa: E402

KP_DIR = "/gemini/data-1/tbl50_kp"
VAL_GROUPS = {"test_5", "test_6", "test_7"}     # OpenTT 留出的三场（不同视频、没参与训练）
IN_H, IN_W = 360, 640           # main() 里按 --in-size 覆盖（全局，别在别处写死）
HEAT_H, HEAT_W = IN_H // 2, IN_W // 2
SIGMA = 2.0
PAD = 0.07


# ------------------------------------------------------------------ 工具
def canon(q):
    """四角规范化：逆时针/顺时针 + 起点。

    第九轮改口径（重要）
    --------------------
    旧口径「从**最长边**起点开始」在两条长边几乎一样长时会翻车：实测 20 个场次里
    `长边2/长边1` 有 5 场在 0.94–0.99（students__013 0.9912、front_side 0.9788），
    台面宽 288px 时 1% 只差 3px——网络稍有噪声，「最长边」就换了另一条，
    四个通道的**身份互相错位**。训练里这叫标签不一致，模型只能输出四个聚在一起的平均位置
    （实测预测框退化成一个点簇/横带，就是这个症状）。

    新口径只用**图像坐标本身**：先按极角排序（y 向下，角度升序 = 顺时针），
    起点取 x+y 最小的角（画面左上方那个）。这套判据不依赖边长比例，逐帧稳定。
    训练、增广后重排、推理、评分必须全部用这一个函数。
    """
    q = np.asarray(q, float).reshape(4, 2)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    i0 = int(np.argmin(q[:, 0] + q[:, 1]))
    return np.roll(q, -i0, axis=0)


def letterbox(img, w, h, pad=0.07):
    """等比放进 (h,w) 画布（黑边），返回 (画布, 缩放比, x0, y0)。

    留 7% 边距：透视增广会把四角往外推，贴边的四角一推就出界、样本被丢弃
    （实测 OpenTT 的台面几乎顶到画面边缘，不留边距时增广成功率接近 0）。
    """
    H, W = img.shape[:2]
    s = min(w * (1 - pad) / float(W), h * (1 - pad) / float(H))
    nw, nh = max(1, int(round(W * s))), max(1, int(round(H * s)))
    out = np.zeros((h, w, 3), np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, s, x0, y0


def photometric(img):
    """光度增广。**关键是降饱和 + 运动模糊**：

    实测（11-17）：OpenTT 台面是 H122/S≈250 的纯蓝，我们 20 个场次是 H115/S≈76 的灰蓝
    —— 色相几乎一样，饱和度差 3 倍。之前只做对比度/色温扰动，没做饱和度衰减，
    模型就没见过"褪色、灰、糊"的业余场馆画面，这是跨场馆泛化的一个真实缺口。
    """
    # 1) 饱和度衰减（模拟我们场次的低饱和台面；p=0.6，幅度 0.25–1.0）
    if random.random() < 0.6:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= random.uniform(0.25, 1.0)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    # 2) 运动模糊（手持机位常见；p=0.3）
    if random.random() < 0.3:
        k = random.choice([3, 5, 7])
        ang = random.uniform(0, 180)
        kern = np.zeros((k, k), np.float32)
        cv2.line(kern, (0, int(k / 2)), (k - 1, int(k / 2)), 1, 1)
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), ang, 1.0)
        kern = cv2.warpAffine(kern, M, (k, k))
        ssum = kern.sum()
        if ssum > 0:
            img = cv2.filter2D(img, -1, kern / ssum)
    # 3) 整体压暗（业余场馆照明差；p=0.4）
    if random.random() < 0.4:
        img = np.clip(img.astype(np.float32) * random.uniform(0.55, 0.85), 0, 255).astype(np.uint8)
    if random.random() < 0.9:
        al = 0.75 + 0.5 * random.random()
        be = random.uniform(-0.22, 0.22) * 255
        img = np.clip(img.astype(np.float32) * al + be, 0, 255).astype(np.uint8)
    if random.random() < 0.5:
        g = random.uniform(0.65, 1.5)
        lut = np.clip((np.arange(256) / 255.0) ** (1.0 / g) * 255, 0, 255).astype(np.uint8)
        img = cv2.LUT(img, lut)
    if random.random() < 0.55:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if random.random() < 0.5:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if random.random() < 0.4:                     # 压白线对比度（我们场次白线很弱）
        img = (img.astype(np.float32) * random.uniform(0.75, 0.94)).astype(np.uint8)
    if random.random() < 0.3:
        n = np.random.normal(0, random.uniform(2, 6), img.shape)
        img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return img


def warp_aug(img, quad, w, h):
    """随机透视（含旋转/缩放/平移）+ 翻转，图像与四角同步。返回 (img, quad) 或 None。"""
    amp = random.uniform(0.02, 0.09) * max(w, h)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.random.uniform(-amp, amp, (4, 2)).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    q2 = cv2.perspectiveTransform(np.asarray(quad, np.float32)[None], M)[0]
    # 四角必须仍在画面内，否则标签被裁掉，样本作废
    if q2[:, 0].min() < 2 or q2[:, 0].max() > w - 2 or q2[:, 1].min() < 2 or q2[:, 1].max() > h - 2:
        return None
    img2 = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR)
    if random.random() < 0.5:
        img2 = img2[:, ::-1].copy()
        q2 = q2.copy()
        q2[:, 0] = (w - 1) - q2[:, 0]
    return img2, canon(q2)


def zoom_sim(img, quad, w, h):
    """把四角 bbox 外扩一点后铺满画面（配推理端的两段式放大）。"""
    q = np.asarray(quad, float)
    x0, x1 = q[:, 0].min(), q[:, 0].max()
    y0, y1 = q[:, 1].min(), q[:, 1].max()
    bw, bh = x1 - x0, y1 - y0
    if bw < 20 or bh < 15:
        return None
    k = random.uniform(0.06, 0.30) * max(bw, bh) + 4
    X0, X1 = x0 - k, x1 + k
    Y0, Y1 = y0 - k, y1 + k
    s = min(w / (X1 - X0), h / (Y1 - Y0))
    M = np.array([[s, 0, -(X0 * s) + (w - (X1 - X0) * s) / 2],
                  [0, s, -(Y0 * s) + (h - (Y1 - Y0) * s) / 2],
                  [0, 0, 1]], np.float64)
    q2 = cv2.perspectiveTransform(q.astype(np.float32)[None], M)[0]
    if q2[:, 0].min() < 1 or q2[:, 0].max() > w - 1 or q2[:, 1].min() < 1 or q2[:, 1].max() > h - 1:
        return None
    img2 = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR)
    return img2, canon(q2)


# ------------------------------------------------------------------ 数据集
class KpData(Dataset):
    def __init__(self, groups, train=True, fixed_stride=1):
        self.train = train
        self.samples = []          # (dir, frame, quad, in_imgs)
        self.all = []
        for g in groups:
            sub = "imgs" if os.path.isdir(os.path.join(g["dir"], "imgs")) else ""
            q = np.asarray(g["quad"], float)
            # 逐帧四角（我们场馆的移动机位每帧位姿不同，不能只用一个中位四角）
            qs = g.get("quads")
            n = len(g["frames"])
            # OpenTT 是同一场馆的连续帧，全用等于重复喂同一个视角 —— 按 stride 抽样
            # 只对 OpenTT 抽样（它有 4k+ 帧连续同视角）；我们场馆每场只有几十到两百帧，抽了就没了
            is_open = str(g.get("src", "")).startswith("opentt")
            st = int(fixed_stride) if (is_open and g["kind"] == "fixed") else 1
            base = list(range(0, n, max(1, st)))
            idxs = base * max(1, int(g.get("repeat", 1)))
            for k in idxs:
                kk = k % n
                qq = np.asarray(qs[kk], float) if qs else q
                self.samples.append((g["dir"], g["frames"][kk], qq, sub))
        self.all = list(range(len(self.samples)))

    def __len__(self):
        return len(self.samples)

    def _path(self, d, fn, sub):
        return os.path.join(d, sub, fn) if sub else os.path.join(d, fn)

    def _load(self, i):
        d, fn, q, sub = self.samples[i]
        p = self._path(d, fn, sub)
        img = cv2.imread(p)
        return img, np.asarray(q, float).copy()

    def __getitem__(self, idx):
        img, quad = self._load(idx)
        if img is None:
            img = np.zeros((360, 640, 3), np.uint8)
            quad = np.array([[40, 40], [600, 40], [600, 320], [40, 320]], float)
        # quad 已由 prep 换算到「960 宽」空间；这里只把图像缩到 960 宽，**quad 不能再缩一次**
        if img.shape[1] != 960:
            img = cv2.resize(img, (960, max(1, int(round(img.shape[0] * 960.0 / img.shape[1])))),
                             interpolation=cv2.INTER_AREA)
        # 直接 letterbox 到网络输入尺寸（原来先在 960x540 上 warp 再缩，白多一次大图变换）
        img, s, x0, y0 = letterbox(img, IN_W, IN_H, pad=PAD)
        quad = quad * s + np.array([x0, y0], float)
        if self.train:
            r = random.random()
            if r < 0.22:
                got = zoom_sim(img, quad, IN_W, IN_H)
                if got is not None:
                    img, quad = got
            for _ in range(3):                     # 透视增广容易把四角推出画面，多试几次
                got = warp_aug(img, quad, IN_W, IN_H)
                if got is not None:
                    img, quad = got
                    break
            img = photometric(img)
        if img.shape[1] != IN_W or img.shape[0] != IN_H:
            sx, sy = IN_W / float(img.shape[1]), IN_H / float(img.shape[0])
            img = cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
            quad = quad * np.array([sx, sy], float)
        x = torch.from_numpy(img[:, :, ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)
        y = torch.from_numpy(quad.astype(np.float32))
        return x, y


# ------------------------------------------------------------------ 损失
def heatmap_gt(quads, H, W, sigma=SIGMA):
    B = quads.shape[0]
    ys = torch.arange(H, device=quads.device).view(1, 1, H, 1).float()
    xs = torch.arange(W, device=quads.device).view(1, 1, 1, W).float()
    gx = quads[:, :, 0].view(B, 4, 1, 1) * (W / float(IN_W))
    gy = quads[:, :, 1].view(B, 4, 1, 1) * (H / float(IN_H))
    return torch.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2.0 * sigma ** 2))


def soft_argmax(logit):
    B, C, H, W = logit.shape
    p = torch.softmax(logit.view(B, C, -1), dim=-1).view(B, C, H, W)
    xs = torch.arange(W, device=logit.device).float().view(1, 1, 1, W)
    ys = torch.arange(H, device=logit.device).float().view(1, 1, H, 1)
    ex = (p * xs).sum(-1).sum(-1)
    ey = (p * ys).sum(-1).sum(-1)
    return torch.stack([ex * (IN_W / float(W)), ey * (IN_H / float(H))], dim=-1)


def _poly_area(q):
    """鞋带公式（q: B,4,2），返回 (B,) 面积。"""
    x, y = q[:, :, 0], q[:, :, 1]
    x2, y2 = q.roll(-1, 1)[:, :, 0], q.roll(-1, 1)[:, :, 1]
    return 0.5 * (x * y2 - x2 * y).sum(1).abs()


@torch.no_grad()
def evaluate(model, ds, dev, max_n=600):
    """返回 (角点误差 px, 占台面宽 %)。% 是产品口径，px 只用来和旧轮次对比。"""
    model.eval()
    errs, pcts = [], []
    idxs = random.sample(range(len(ds)), min(max_n, len(ds)))
    for k in idxs:
        x, y = ds[k]
        with torch.amp.autocast("cuda"):
            logit = model(x[None].to(dev))
        logit = F.interpolate(logit, size=(HEAT_H, HEAT_W), mode="bilinear", align_corners=False)
        p = soft_argmax(logit)[0].float().cpu().numpy()
        yy = y.numpy()
        errs.append(float(np.mean(np.linalg.norm(p - yy, axis=1))))
        side = 0.5 * (np.linalg.norm(yy[1] - yy[0]) + np.linalg.norm(yy[2] - yy[3]))
        pcts.append(errs[-1] / max(float(side), 1.0) * 100.0)
    model.train()
    if not errs:
        return 99.0, 99.0
    return float(np.mean(errs)), float(np.mean(pcts))


# ------------------------------------------------------------------ 借卡
def wait_gpu(tries=20, gap=30):
    """2026-11-17 教训：orion 池化 vGPU 借不到时报 insufficient GPU resources，重试即可。"""
    for i in range(tries):
        try:
            import torch as T
            if T.cuda.is_available():
                T.zeros(4, device="cuda")
                print("借到卡：%s" % T.cuda.get_device_name(0), flush=True)
                return True
        except Exception as e:
            print("第 %d 次没借到（%s）" % (i + 1, str(e)[:80]), flush=True)
        time.sleep(gap)
    return False


def hold_lock(path, timeout=1800):
    """拿共享显卡锁（fd 加锁，超时单独返回 None → 退出码 2）。

    不用 `flock -w ... python`：那样「超时」和「脚本崩」混成同一个退出码 1，事后分不清。
    """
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
            time.sleep(15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kp", default=os.path.join(KP_DIR, "groups.json"))
    ap.add_argument("--val-groups", nargs="*", default=None,
                    help="指定验证场次（用我们场馆的场次才反映真实效果）")
    ap.add_argument("--enc", default="/gemini/code/zoo/tbl50/weights/resnet34-b627a593.pth")
    ap.add_argument("--out", default="/gemini/code/zoo/tbl50/out_kp")
    ap.add_argument("--init", default="", help="从已有角点权重继续")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--fixed-stride", type=int, default=2,
                    help="OpenTT 连续帧抽样步长（1=全用，2=隔一帧）")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-steps", type=int, default=0, help=">0 只跑这么多步（冒烟用）")
    ap.add_argument("--in-size", nargs=2, type=int, default=[640, 360], metavar=("W", "H"),
                    help="网络输入尺寸；必须是 32 的倍数（UNet34 下采样 5 次）")
    ap.add_argument("--pad", type=float, default=0.07, help="letterbox 边距（训练/推理必须一致）")
    ap.add_argument("--sigma", type=float, default=0.0,
                    help="热图高斯 σ（热图坐标）；0=按输入宽度自适应 2.0*W/640")
    ap.add_argument("--pos-w", type=float, default=0.05, help="位置损失权重（归一化口径）")
    ap.add_argument("--shape-w", type=float, default=5.0,
                    help="形状损失权重（四条边归一化长度比，治「四角塌成一团」）")
    ap.add_argument("--area-w", type=float, default=1.0, help="面积损失权重（log 比值）")
    ap.add_argument("--lock", default="", help="共享显卡锁文件；给了就拿锁再跑")
    ap.add_argument("--lock-wait", type=int, default=1800)
    ap.add_argument("--reset-head", action="store_true",
                    help="换了四角编号口径后，旧 head 的通道语义已错位，必须重置")
    ap.add_argument("--no-norm-loss", action="store_true",
                    help="关掉「按台面像素宽归一化」的位置损失（旧口径，看像素）")
    a = ap.parse_args()
    global IN_W, IN_H, HEAT_W, HEAT_H, SIGMA, PAD
    IN_W, IN_H = int(a.in_size[0]), int(a.in_size[1])
    HEAT_W, HEAT_H = IN_W // 2, IN_H // 2
    PAD = float(a.pad)
    SIGMA = float(a.sigma) if a.sigma > 0 else 2.0 * IN_W / 640.0
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    print("输入 %d×%d | 热图 %d×%d | σ=%.2f | pad=%.3f"
          % (IN_W, IN_H, HEAT_W, HEAT_H, SIGMA, PAD), flush=True)
    json.dump(dict(in_w=IN_W, in_h=IN_H, pad=PAD, sigma=SIGMA),
              open(os.path.join(a.out, "model_meta.json"), "w"), indent=1)

    if a.lock:
        fd = hold_lock(a.lock, a.lock_wait)
        if fd is None:
            print("等锁超时（%d 秒），退出码 2；这是排队，不是故障" % a.lock_wait, flush=True)
            sys.exit(2)
        print("拿到显卡锁 %s" % a.lock, flush=True)

    if not wait_gpu():
        print("借不到卡，退出（这是平台限流，不是故障）", flush=True)
        sys.exit(2)

    groups = json.load(open(a.kp, encoding="utf-8"))
    if a.val_groups:
        vs = set(a.val_groups)
        va = [g for g in groups if g["name"] in vs]
        tr = [g for g in groups if g["name"] not in vs]
    else:
        tr = [g for g in groups if g["name"] not in VAL_GROUPS and g["kind"] != "rf"]
        va = [g for g in groups if g["name"] in VAL_GROUPS]
        rf = [g for g in groups if g["kind"] == "rf"]
        random.shuffle(rf)
        n_val = max(1, int(len(rf) * 0.15))
        va += rf[:n_val]
        tr += rf[n_val:]
    ds_tr = KpData(tr, train=True, fixed_stride=a.fixed_stride)
    ds_va = KpData(va, train=False)
    print("train %d 样本（组 %d）| val %d 样本（组 %d）"
          % (len(ds_tr), len(tr), len(ds_va), len(va)), flush=True)

    dev = "cuda"
    model = UNet34(attn=True, out_ch=4).to(dev)
    if a.init and os.path.exists(a.init):
        sd = torch.load(a.init, map_location=dev, weights_only=True)
        miss, unexp = model.load_state_dict(sd, strict=False)
        print("续训 %s（缺 %d 键）" % (os.path.basename(a.init), len(miss)), flush=True)
        if a.reset_head:
            nn_init = torch.nn.init
            nn_init.kaiming_normal_(model.head.weight, mode="fan_out", nonlinearity="relu")
            nn_init.constant_(model.head.bias, 0.0)
            print("   head 已重置（四角编号口径变了，旧通道语义不通用）", flush=True)
    elif os.path.exists(a.enc):
        n = load_pretrained(model, a.enc)
        print("编码器加载 %d 个张量（ImageNet resnet34）" % n, flush=True)

    dl = DataLoader(ds_tr, batch_size=a.bs, shuffle=True, num_workers=a.workers,
                    pin_memory=True, drop_last=True, persistent_workers=True,
                    prefetch_factor=4)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr,
                                                total_steps=a.epochs * len(dl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")
    best = 99.0
    hist = []
    for ep in range(a.epochs):
        t0 = time.time()
        run = 0.0
        for step, (x, y) in enumerate(dl):
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda"):
                logit = model(x)
                logit = F.interpolate(logit, size=(HEAT_H, HEAT_W), mode="bilinear",
                                      align_corners=False)
                gt = heatmap_gt(y, HEAT_H, HEAT_W)
                l_hm = F.mse_loss(torch.sigmoid(logit), gt)
                sa = soft_argmax(logit)
                if a.no_norm_loss:
                    l_pos = F.l1_loss(sa, y)
                    loss = l_hm * 30.0 + l_pos
                else:
                    # 归一化口径：误差 / 台面长边像素宽 ×100（≈ 产品口径的「占比%」）。
                    # 不归一化时，台面 600px 宽的场次主导梯度，台面 110px 宽的场次（错得最狠）
                    # 几乎不影响 loss —— 这正是「大台面准、小台面乱」的成因。
                    side = 0.5 * ((y[:, 1] - y[:, 0]).norm(dim=1) + (y[:, 2] - y[:, 3]).norm(dim=1))
                    l_pos = ((sa - y).norm(dim=2).mean(1) / side.clamp(min=24.0)).mean() * 100.0
                    # 形状项：四条边的归一化长度比。四角塌成一团时比值全变 0.25，直接被罚。
                    sp = (sa.roll(-1, 1) - sa).norm(dim=2)
                    sg = (y.roll(-1, 1) - y).norm(dim=2)
                    l_shape = F.l1_loss(sp / sp.sum(1, keepdim=True).clamp(min=1e-6),
                                        sg / sg.sum(1, keepdim=True).clamp(min=1e-6))
                    l_area = (_poly_area(sa).clamp(min=1.0).log()
                              - _poly_area(y).clamp(min=1.0).log()).abs().mean()
                    loss = (l_hm * 30.0 + l_pos * a.pos_w
                            + l_shape * a.shape_w + l_area * a.area_w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += float(loss.item())
            if a.max_steps and step + 1 >= a.max_steps:
                print("SMOKE_STOP 到 --max-steps %d" % a.max_steps, flush=True)
                torch.save(model.state_dict(), os.path.join(a.out, "tbl50_kp_smoke.pt"))
                return
            if step % 50 == 0:
                print("ep%d step %d/%d loss %.4f (hm %.4f pos %.2f)"
                      % (ep, step, len(dl), run / (step + 1),
                         float(l_hm), float(l_pos)), flush=True)
        err, pct = evaluate(model, ds_va, dev)
        hist.append(dict(ep=ep, loss=run / max(len(dl), 1), val_err_px=err, val_pct=pct,
                         minutes=round((time.time() - t0) / 60.0, 1)))
        print("== ep%d 结束  loss %.4f  val 角点 %.2f px = %.1f%% 台面宽  %.1f 分钟"
              % (ep, hist[-1]["loss"], err, pct, hist[-1]["minutes"]), flush=True)
        torch.save(model.state_dict(), os.path.join(a.out, "tbl50_kp_last.pt"))
        if err < best:
            best = err
            torch.save(model.state_dict(), os.path.join(a.out, "tbl50_kp_best.pt"))
            print("   ↑ 新最好 %.2f px (%.1f%%)" % (err, pct), flush=True)
        json.dump(hist, open(os.path.join(a.out, "kp_log.json"), "w"), ensure_ascii=False, indent=1)
    print("KP_TRAIN_OK best val %.2f px → %s" % (best, a.out), flush=True)


if __name__ == "__main__":
    main()
