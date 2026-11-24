# -*- coding: utf-8 -*-
"""任务-014：两个基线（第 3 步）+ 角点热图模型（第 5 步）。

热图模型的思路：不回归 8 个数，而是让网络输出一张「这里像球台角」的热图
（**1 个通道，4 个角画在同一张图上**），再取 4 个最高峰。
角点顺序问题因此消失，位置也不会在池化那一步丢掉。

输入：等比缩放让整幅图装进 512×288（`s=min(512/W, 288/H)`），居中补黑边，
      竖拍的 matches__004 就是两侧补黑边，不拉伸。记下 s 和偏移用于还原。
网络：ResNet18 去掉 layer4 和 fc，接 2 层反卷积上采样到 1/4（128×72），输出 1 通道。
目标：每个角在对应格子上放一个高斯（σ≈2 格），损失 MSE。
增强：随机透视（四角各抖动 ≤12%）、缩放 0.7–1.3、旋转 ±10°、水平翻转、
      HSV/亮度对比度抖动、模糊、JPEG 压缩、随机贴 1–3 个灰块（模拟人挡台子）。
      变换后出画的角不在热图里画。

用法：
  python analysis/tbl2_train.py --baseline     # 第 3 步两个基线
  python analysis/tbl2_train.py --augcheck     # 存 8 张增强样本给人看（第 5 步先做的事）
  python analysis/tbl2_train.py --loso         # 20 折留一场次
  python analysis/tbl2_train.py --final        # 用 20 条全部训练，存 model_all.pt
CPU 速度实测约 0.26 s/张（4 线程，512×288，resnet18 到 layer3），
比任务单预估的慢，所以 --epochs/--aug 默认取小值，实际用了多少写在结果里。
"""
import argparse
import json
import os
import sys
import time
from paths import DATA_ROOT

# venv 继承 Pose2Sim 的 numpy(MKL) 又装了 torch，两者各带一份 libiomp5md.dll，
# 不加这一句 import torch 会直接 OMP Error #15 退出。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table_detect as TD  # noqa: E402
from pnp_long_edge import ring  # noqa: E402

OUT = DATA_ROOT + "/_wb_014"
CW, CH = 512, 288             # 画布
HW, HH = CW // 4, CH // 4     # 热图 128×72
SIGMA = 2.0
S = json.load(open(os.path.join(OUT, "samples.json"), encoding="utf-8"))
SAMPLES = S["samples"]


# ---------------------------------------------------------------- 基线（第 3 步）
def pair_err(pred, true, scale):
    """四对四最优配对后的平均角误差（px@1280）。角没有固定身份。"""
    from scipy.optimize import linear_sum_assignment
    p = np.asarray(pred, float)
    t = np.asarray(true, float)
    d = np.linalg.norm(p[:, None, :] - t[None, :, :], axis=2)
    r, c = linear_sum_assignment(d)
    return float(d[r, c].mean() * scale)


def baseline_mean_shape():
    rows = []
    for i, s in enumerate(SAMPLES):
        others = [SAMPLES[j] for j in range(len(SAMPLES)) if j != i]
        norm = np.stack([np.asarray(o["corners"], float) / np.array([o["W"], o["H"]], float)
                         for o in others])
        mean = norm.mean(axis=0)
        mean = np.asarray(ring(mean * np.array([s["W"], s["H"]], float)), float)
        rows.append(dict(session_key=s["session_key"],
                         err=pair_err(mean, s["corners"], s["scale_1280"])))
    return rows


def baseline_detect_table():
    import cv2
    rows = []
    for s in SAMPLES:
        im = cv2.imdecode(np.fromfile(s["bg"], np.uint8), 1)
        res = TD.detect_table(im)
        if not res:
            rows.append(dict(session_key=s["session_key"], ok=False,
                             reason=TD.last_reason()))
            continue
        q = np.asarray(ring(res["corners"]), float)
        rows.append(dict(session_key=s["session_key"], ok=True,
                         err=pair_err(q, s["corners"], s["scale_1280"]),
                         score=res.get("score"), center=res.get("center")))
    return rows


# ---------------------------------------------------------------- 画布映射
def to_canvas(img, corners):
    """整幅装进 512×288，居中补黑边。→ (画布, 角点画布坐标, 还原参数)"""
    import cv2
    H, W = img.shape[:2]
    s = min(CW / float(W), CH / float(H))
    nw, nh = max(1, int(round(W * s))), max(1, int(round(H * s)))
    ox, oy = (CW - nw) // 2, (CH - nh) // 2
    canvas = np.zeros((CH, CW, 3), np.uint8)
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    q = np.asarray(corners, float) * s + np.array([ox, oy], float)
    return canvas, q, dict(scale=float(s), ox=int(ox), oy=int(oy), nw=int(nw), nh=int(nh),
                           W=int(W), H=int(H))


def canvas_to_orig(q, mp):
    return (np.asarray(q, float) - np.array([mp["ox"], mp["oy"]], float)) / mp["scale"]


def load_bases():
    """每张背景帧 → 画布版本 + 画布角点。→ list[dict]"""
    import cv2
    bases = []
    for s in SAMPLES:
        im = cv2.imdecode(np.fromfile(s["bg"], np.uint8), 1)
        can, q, mp = to_canvas(im, s["corners"])
        bases.append(dict(session_key=s["session_key"], canvas=can, corners=q, mp=mp,
                          W=s["W"], H=s["H"], scale_1280=s["scale_1280"],
                          orig=s["corners"]))
    return bases


# ---------------------------------------------------------------- 增强
def aug_pair(img, q, rng, strength=1.0):
    """画布图 + 画布角点 → 增强后的图和角点（同一个变换）。"""
    import cv2
    q = np.asarray(q, float).copy()
    h, w = img.shape[:2]

    # 1) 随机透视：四角各抖动 ≤12%
    if rng.random() < 0.9:
        j = 0.12 * strength
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = src + rng.uniform(-j, j, (4, 2)) * np.array([w, h], float)
        M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        img = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        q = cv2.perspectiveTransform(q.reshape(-1, 1, 2).astype(np.float32), M).reshape(-1, 2)

    # 2) 缩放 0.7–1.3 + 旋转 ±10°
    sc = float(rng.uniform(0.7, 1.3))
    ang = float(rng.uniform(-10, 10))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, sc)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    q = q @ M[:, :2].T + M[:, 2]

    # 3) 水平翻转（角本来没有顺序，可以放心翻）
    if rng.random() < 0.5:
        img = img[:, ::-1].copy()
        q[:, 0] = (w - 1) - q[:, 0]

    # 4) HSV / 亮度对比度
    if rng.random() < 0.8:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-10, 10)) % 180
        hsv[..., 1] *= rng.uniform(0.7, 1.3)
        hsv[..., 2] *= rng.uniform(0.7, 1.3)
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        img = np.clip(img.astype(np.float32) * rng.uniform(0.85, 1.18)
                      + rng.uniform(-18, 18), 0, 255).astype(np.uint8)

    # 5) 模糊
    if rng.random() < 0.35:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)

    # 6) JPEG 压缩
    if rng.random() < 0.5:
        qual = int(rng.integers(35, 90))
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), qual])
        if ok:
            img = cv2.imdecode(buf, 1)

    # 7) 随机贴 1–3 个灰块（模拟人挡住台子）
    for _ in range(int(rng.integers(1, 4)) if rng.random() < 0.6 else 0):
        bw = int(rng.uniform(0.06, 0.18) * w)
        bh = int(rng.uniform(0.10, 0.35) * h)
        x0 = int(rng.integers(0, max(1, w - bw)))
        y0 = int(rng.integers(0, max(1, h - bh)))
        g = int(rng.integers(60, 140))
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (g, g, g), -1)
    return img, q


def make_target(q):
    """画布角点 → 1×HH×HW 热图（出画的角不画）。"""
    hm = np.zeros((HH, HW), np.float32)
    yy, xx = np.mgrid[0:HH, 0:HW]
    for x, y in q:
        cx, cy = x / 4.0, y / 4.0
        if not (-2 <= cx < HW + 2 and -2 <= cy < HH + 2):
            continue
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * SIGMA ** 2))
        hm = np.maximum(hm, g.astype(np.float32))
    return hm


def cv2_to_float(img):
    x = img.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(x)


# ---------------------------------------------------------------- 网络
def build_model(pretrained=True, freeze_trunk=True):
    import torch
    import torch.nn as nn
    from torchvision.models import resnet18
    m = resnet18(weights="DEFAULT" if pretrained else None)
    trunk = nn.Sequential(*list(m.children())[:7])   # conv1..layer3 → 1/16, 256 通道
    if freeze_trunk:
        # 只有 19 张训练图，放开整网会先把 ImageNet 特征冲掉；
        # 冻结骨干、只训头部，反向也只走到头部，CPU 上快一倍多。
        for p in trunk.parameters():
            p.requires_grad = False
    head = nn.Sequential(
        nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
        nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
        nn.Conv2d(64, 1, 3, padding=1),
    )

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk, self.head = trunk, head

        def forward(self, x):
            return torch.sigmoid(self.head(self.trunk(x)))

    return Net()


def focal_loss(pred, target):
    """CenterNet 那种焦点损失：正样本 (1-p)^2 加权，负样本 p^2 (1-y)^4 压。
    MSE 在 128×72 上被 99% 的零像素主导，收敛太慢，这是实测换掉它的原因。"""
    import torch
    p = pred.clamp(1e-4, 1 - 1e-4)
    pos = target
    neg = 1 - target
    pos_loss = -torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = -torch.log(1 - p) * p ** 2 * neg ** 4
    return (pos_loss.sum() + neg_loss.sum()) / max(float(pos.sum()), 1.0)


# ---------------------------------------------------------------- 解码
def decode(hm, k=4, radius=5):
    """热图 → 4 个峰（热图坐标）+ 峰值分数。3×3 极大值抑制，半径 5 格。"""
    h = hm.copy()
    pts, scores = [], []
    for _ in range(k):
        idx = int(np.argmax(h))
        y, x = divmod(idx, h.shape[1])
        s = float(h[y, x])
        if s <= 1e-4:
            break
        pts.append([x, y])
        scores.append(s)
        y0, y1 = max(0, y - radius), min(h.shape[0], y + radius + 1)
        x0, x1 = max(0, x - radius), min(h.shape[1], x + radius + 1)
        h[y0:y1, x0:x1] = 0.0
    # 亚像素：峰附近 3×3 加权平均
    out = []
    for (x, y), s in zip(pts, scores):
        y0, y1 = max(0, y - 1), min(hm.shape[0], y + 2)
        x0, x1 = max(0, x - 1), min(hm.shape[1], x + 2)
        win = hm[y0:y1, x0:x1]
        wsum = float(win.sum())
        if wsum <= 1e-8:
            out.append([float(x), float(y)])
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out.append([float((win * xx).sum() / wsum), float((win * yy).sum() / wsum)])
    return np.asarray(out, float), scores


def predict(net, img_canvas, mp):
    """画布图 → 原图像素四角（ring 排序）+ 峰值分数 + 原始热图。"""
    import torch
    net.eval()
    with torch.no_grad():
        x = torch.from_numpy(cv2_to_float(img_canvas)[None])
        hm = net(x)[0, 0].numpy()
    pts, scores = decode(hm)
    if len(pts) < 4:
        pts = np.vstack([pts, np.tile(pts.mean(axis=0) if len(pts) else [CW / 8, CH / 8],
                                      (4 - len(pts), 1))])
        scores = scores + [0.0] * (4 - len(scores))
    qc = pts * 4.0                       # 热图 → 画布
    qo = canvas_to_orig(qc, mp)          # 画布 → 原图
    return ring(qo), scores[:4], hm


# ---------------------------------------------------------------- 增强自检
def run_augcheck(n=8):
    import cv2
    os.makedirs(os.path.join(OUT, "aug_check"), exist_ok=True)
    bases = load_bases()
    rng = np.random.default_rng(0)
    for i in range(n):
        b = bases[i % len(bases)]
        img, q = aug_pair(b["canvas"].copy(), b["corners"], rng)
        vis = img.copy()
        for j, (x, y) in enumerate(q):
            if -20 <= x < CW + 20 and -20 <= y < CH + 20:
                cv2.drawMarker(vis, (int(round(x)), int(round(y))), (0, 0, 255),
                               cv2.MARKER_CROSS, 16, 2)
                cv2.putText(vis, str(j), (int(x) + 6, int(y) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        p = os.path.join(OUT, "aug_check", "%02d_%s.jpg" % (i, b["session_key"]))
        cv2.imencode(".jpg", vis)[1].tofile(p)
        print("  →", p)


# ---------------------------------------------------------------- 训练
def _avail_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:
        return 99.0


def _wait_mem(need=1.0, timeout=1800):
    """别的任务在跑（16 GB 机器常常只剩几百 MB），等内存够了再走下一步。"""
    t0 = time.time()
    while _avail_gb() < need and time.time() - t0 < timeout:
        time.sleep(15)


def train_one(train_bases, epochs, aug, seed=0, threads=3, log_every=0,
              freeze=True, loss_kind="focal", bs=4):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    net = build_model(True, freeze_trunk=freeze)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    lossf = focal_loss if loss_kind == "focal" else torch.nn.MSELoss()
    rng = np.random.default_rng(seed)
    steps = max(1, int(round(len(train_bases) * aug / float(bs))))
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        # **骨干必须整体 eval。** 参数冻结了，但 BatchNorm 在 train 模式下仍会拿
        # 每批 4 张增强图的统计量去改 running_mean/var；预测时又用 running stats，
        # 训练和推理就不是同一个网络了（第一版误差 120–310 px 的主要原因）。
        if freeze:
            net.trunk.eval()
        tot = 0.0
        for _ in range(steps):
            xs, ys = [], []
            for _ in range(bs):
                b = train_bases[int(rng.integers(0, len(train_bases)))]
                img, q = aug_pair(b["canvas"].copy(), b["corners"], rng)
                xs.append(cv2_to_float(img))
                ys.append(make_target(q)[None])
            x = torch.from_numpy(np.stack(xs))
            y = torch.from_numpy(np.stack(ys))
            for attempt in range(40):          # 内存不够就等，不把整折跑废
                try:
                    opt.zero_grad()
                    loss = lossf(net(x), y)
                    loss.backward()
                    opt.step()
                    break
                except RuntimeError as e:
                    if "memory" not in str(e).lower() or attempt == 39:
                        raise
                    _wait_mem(0.8)
            tot += float(loss.item())
        sched.step()
        if log_every and (ep + 1) % log_every == 0:
            print("    ep %d/%d loss %.4f  %.0fs" % (ep + 1, epochs, tot / steps,
                                                     time.time() - t0), flush=True)
    return net, time.time() - t0


def evaluate(net, bases, idxs, ck=True):
    """对指定样本评估：误差 px@1280、每角误差、峰值分数、几何自检。"""
    from tbl2_check import check
    rows = []
    for i in idxs:
        b = bases[i]
        q, sc, hm = predict(net, b["canvas"], b["mp"])
        err = pair_err(q, b["orig"], b["scale_1280"])
        per = np.linalg.norm(np.asarray(ring(b["orig"])) - np.asarray(q), axis=1) * b["scale_1280"]
        c = check(q, b["W"], b["H"]) if ck else {}
        rows.append(dict(session_key=b["session_key"], pred=q.tolist(), err=float(err),
                         per_corner=[float(v) for v in per],
                         peak=[float(v) for v in sc],
                         max_corner=float(np.max(per)),
                         check=(dict(verdict=c.get("verdict"), dev=c.get("dev"),
                                     err=c.get("err"), a=c.get("a"), f=c.get("f"))
                                if ck else None)))
    return rows


def run_loso(epochs, aug, folds=None, out_name="loso.json"):
    bases = load_bases()
    idxs = list(range(len(bases))) if not folds else folds
    rows, t_all = [], time.time()
    for k, i in enumerate(idxs):
        t0 = time.time()
        tr = [b for j, b in enumerate(bases) if j != i]
        _wait_mem(1.5)                       # 16 GB 机器上五个任务同时在跑，不等就段错误
        try:
            net, dt = train_one(tr, epochs, aug, seed=100 + i)
            r = evaluate(net, bases, [i])[0]
        except Exception as e:               # 某一折报错就跳过，记下是哪个场次
            print("[%d/%d] %-28s 这一折失败：%s" % (k + 1, len(idxs),
                                                    bases[i]["session_key"], e), flush=True)
            rows.append(dict(session_key=bases[i]["session_key"], err=None,
                             failed=str(e)))
            json.dump(rows, open(os.path.join(OUT, out_name), "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
            continue
        r["train_sec"] = round(dt, 1)
        rows.append(r)
        print("[%d/%d] %-28s err %6.1f px@1280  峰值 %s  用时 %.1f 分" % (
            k + 1, len(idxs), r["session_key"], r["err"],
            " ".join("%.2f" % v for v in r["peak"]), dt / 60.0), flush=True)
        with open(os.path.join(OUT, out_name), "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
    good = [r["err"] for r in rows if r.get("err") is not None]
    if good:
        print("\n留一场次：中位 %.1f px@1280，范围 %.1f–%.1f，均值 %.1f；总用时 %.1f 分" % (
            np.median(good), min(good), max(good), np.mean(good), (time.time() - t_all) / 60.0))
        print("4 个角都在 25 px 内：%d/%d" % (
            sum(r.get("max_corner", 1e9) <= 25 for r in rows if r.get("err") is not None),
            len(good)))
    print("失败的折：", [r["session_key"] for r in rows if r.get("err") is None])
    return rows


def run_final(epochs, aug):
    import torch
    bases = load_bases()
    net, dt = train_one(bases, epochs, aug, seed=7, log_every=2)
    p = os.path.join(OUT, "model_all.pt")
    torch.save(dict(state=net.state_dict(), epochs=epochs, aug=aug, canvas=[CW, CH]), p)
    print("模型存", p, "训练 %.1f 分" % (dt / 60))
    # 训练集上自检（只用来确认没写错，不当泛化指标）
    rows = evaluate(net, bases, range(len(bases)))
    e = [r["err"] for r in rows]
    print("训练集自检：中位 %.1f px@1280（不作泛化指标）" % np.median(e))
    json.dump(rows, open(os.path.join(OUT, "train_selfcheck.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--augcheck", action="store_true")
    ap.add_argument("--loso", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--aug", type=int, default=6)
    ap.add_argument("--folds", type=str, default="")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    if a.baseline:
        m = baseline_mean_shape()
        d = baseline_detect_table()
        dm = [r["err"] for r in d if r["ok"]]
        mm = [r["err"] for r in m]
        print("== ① 平均形状（留一场次）==")
        for r in m:
            print("%-28s %8.1f" % (r["session_key"], r["err"]))
        print("中位 %.1f px，范围 %.1f–%.1f px，均值 %.1f" % (
            np.median(mm), min(mm), max(mm), np.mean(mm)))
        print("\n== ② detect_table(背景帧) ==")
        for r in d:
            print("%-28s %s" % (r["session_key"],
                                ("%8.1f px@1280（score %.2f）" % (r["err"], r["score"]))
                                if r["ok"] else ("没有结果：" + r["reason"][:36])))
        print("覆盖率 %d/%d，有结果时中位 %s" % (
            len(dm), len(d), "%.1f px@1280" % np.median(dm) if dm else "—"))
        json.dump(dict(mean_shape=m, detect_table=d),
                  open(os.path.join(OUT, "baselines.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        return
    if a.augcheck:
        run_augcheck()
        return
    if a.loso:
        folds = [int(x) for x in a.folds.split(",")] if a.folds else None
        run_loso(a.epochs, a.aug, folds, "loso.json" if folds is None else "loso_part.json")
        return
    if a.final:
        run_final(a.epochs, a.aug)
        return
    print("选一个：--baseline / --augcheck / --loso / --final")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
