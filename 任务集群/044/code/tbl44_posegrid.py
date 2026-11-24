# -*- coding: utf-8 -*-
"""任务-044 路线 A：位姿穷举（无初值、无训练、无深度）。

为什么这条能成立
----------------
台面尺寸已知（2.74×1.525 m）且**必须法向朝上**，相机**必须在上方**。
把相机位置写成绕台面中心的球坐标 (方位角 φ, 距离 r, 高度 h)，
再允许光轴指向台面内任意一点 (a, b)，整个位姿空间只有 5 个自由度 ——
比 6 自由度少一个，且每维都有物理范围，可以暴力枚举。

更关键：检测阶段**不需要知道焦距**。f 与 r 在 2D 投影上互为补偿
（f 翻倍、r 也翻倍，图像上看到的四边形几乎不变），所以固定 f 搜索结果不变，
f 留到最后一步用 `tbl44_geom.fit_pose_f` 或 DepthPro 定。

打分用白线证据（"白带比台面内侧亮、也比台面外侧亮"），这个判据在
`tbl44_pipeline` 里已经验证过能区分白线与地板/桌沿。
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import tbl44_geom as G     # noqa: E402
import tbl44_index as IDX  # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


# ------------------------------------------------------------------ 位姿构造
def look_at(C, target, roll=0.0):
    """相机在 C，看向 target，roll 绕视轴滚转 → (R_wc, t)，OpenCV 约定 x右 y下 z前。"""
    C = np.asarray(C, float).reshape(-1, 3)
    T = np.asarray(target, float).reshape(-1, 3)
    up = np.array([0.0, 0.0, 1.0])
    z = T - C
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    x = np.cross(z, up)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    bad = (n[:, 0] < 1e-6)                      # 视轴与重力平行 → 退化
    x = np.where(bad[:, None], np.array([[1.0, 0.0, 0.0]]), x)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    y = np.cross(z, x)
    if np.any(roll):
        r = np.asarray(roll, float).reshape(-1, 1, 1)
        c, s = np.cos(r), np.sin(r)
        x2 = c[:, :, 0] * x + s[:, :, 0] * y
        y2 = -s[:, :, 0] * x + c[:, :, 0] * y
        x, y = x2, y2
    R = np.stack([x, y, z], axis=1)             # (N,3,3) 行 = 相机轴在世界系
    t = -np.einsum("nij,nj->ni", R, C)
    return R, t, bad


def project_pts(R, t, Pw, f, W, H):
    """(N,3,3),(N,3),(M,3) → (N,M,2) 像素坐标（前向 z>0 才有效）。

    f 可以是标量或 (N,) —— 焦距也要参与搜索（见 candidates 的说明）。
    """
    Pc = np.einsum("nij,mj->nmi", R, Pw) + t[:, None, :]
    zz = Pc[:, :, 2]
    ok = zz > 1e-3
    fa = np.asarray(f, float).reshape(-1)
    fa = fa[:, None] if fa.size > 1 else float(fa[0])
    u = fa * Pc[:, :, 0] / np.where(ok, zz, 1e-9) + W / 2.0
    v = fa * Pc[:, :, 1] / np.where(ok, zz, 1e-9) + H / 2.0
    return np.stack([u, v], axis=2), ok



def sample_many(g, pts, chunk=20000):
    """批量双线性采样（cv2.remap 一次最多 32767 行，必须分块）。"""
    g = np.ascontiguousarray(g.astype(np.float32))
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    out = np.empty(len(pts), np.float32)
    for i in range(0, len(pts), chunk):
        p = pts[i:i + chunk]
        out[i:i + chunk] = cv2.remap(
            g, p[:, 0].reshape(-1, 1), p[:, 1].reshape(-1, 1),
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
    return out


# ------------------------------------------------------------------ 候选生成
# 焦距档位（相对画面长边）。**必须枚举**：给定图像上四点，f 是唯一确定的
# （4 点 8 方程 / 位置姿 6 + f 1），所以 f 猜错时正确的四边形根本不在搜索空间里
# —— 实测 f=960 时真实四角的 PnP 残差 22 px，怎么搜都搜不到。
F_STEPS = np.array([0.55, 0.75, 1.00, 1.35, 1.80, 2.35])


def candidates(f_scale, W, H, phi_n=24, r_n=6, h_n=5, a_n=5, b_n=3,
               r_rng=(1.4, 11.0), h_rng=(0.15, 2.6), f_mul=None):
    """6 参数笛卡尔积（焦距 × 位姿 5）→ (C, target, f) 三组 (N,3)/(N,)。"""
    phis = np.linspace(0, 2 * np.pi, phi_n, endpoint=False)
    rs = np.geomspace(r_rng[0], r_rng[1], r_n)
    hs = np.linspace(h_rng[0], h_rng[1], h_n)
    As = np.linspace(-1.15, 1.15, a_n)
    Bs = np.linspace(-0.58, 0.58, b_n)
    fm = F_STEPS if f_mul is None else np.asarray(f_mul, float).reshape(-1)
    Cs, Ts = [], []
    for ph in phis:
        for r in rs:
            for h in hs:
                cx, cy = r * np.cos(ph), r * np.sin(ph)
                for a in As:
                    for b in Bs:
                        Cs.append([cx, cy, h])
                        Ts.append([a, b, 0.0])
    Cs = np.array(Cs)
    Ts = np.array(Ts)
    C3 = np.repeat(Cs, len(fm), axis=0)
    T3 = np.repeat(Ts, len(fm), axis=0)
    F3 = np.tile(fm * f_scale, len(Cs))
    return C3, T3, F3


# ------------------------------------------------------------------ 打分
def quad_bbox_iou(q, bbox):
    """四边形与检测框的 IoU（用四边形的外接框近似，够用于筛选）。"""
    x0 = q[:, :, 0].min(axis=1)
    x1 = q[:, :, 0].max(axis=1)
    y0 = q[:, :, 1].min(axis=1)
    y1 = q[:, :, 1].max(axis=1)
    bx0, by0, bx1, by1 = bbox
    iw = np.clip(np.minimum(x1, bx1) - np.maximum(x0, bx0), 0, None)
    ih = np.clip(np.minimum(y1, by1) - np.maximum(y0, by0), 0, None)
    inter = iw * ih
    a1 = np.maximum((x1 - x0) * (y1 - y0), 1e-6)
    a2 = max((bx1 - bx0) * (by1 - by0), 1e-6)
    return inter / (a1 + a2 - inter)


def score_batch(grays, R, t, f, W, H, n_edge=10, margin=2.0, cam_ratio=None,
                bbox=None, bbox_min_iou=0.20):
    """对 N 个位姿，用多帧平均的白线证据打分。

    判据（每条边、每个采样点）：
        s = I(白带中心) - 0.5 * (I(台面内侧) + I(白带外侧))
    白带是标准 2 cm 宽、贴外沿的亮带，所以这三个位置沿**外法向**的
    相对距离是固定比例，由该边在图像上的长度换算。
    """
    corners3d = G.rect3d(G.L_TABLE, G.W_TABLE)[[0, 1, 2, 3]].astype(float)
    q, ok = project_pts(R, t, corners3d, f, W, H)         # (N,4,2)
    N = q.shape[0]
    good = ok.all(axis=1)
    # 四角必须在画面内（留边）——出画的四边形不可能完整贴合
    good &= (q[:, :, 0] > -margin).all(axis=1) & (q[:, :, 0] < W + margin).all(axis=1)
    good &= (q[:, :, 1] > -margin).all(axis=1) & (q[:, :, 1] < H + margin).all(axis=1)
    if good.sum() == 0:
        return np.full(N, -9.0), np.zeros(N)
    # 投影四边形必须同向（世界系逆时针 → 图像坐标 y 向下时为顺时针，故叉积 < 0）
    e1 = q[:, 1] - q[:, 0]
    e2 = q[:, 2] - q[:, 1]
    cr = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    good &= cr < 0
    # 面积占比要像台面（用 shoelace，退化时不会爆掉）
    x, y = q[:, :, 0], q[:, :, 1]
    area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))
    rel = area / (W * H)
    good &= (rel > 0.008) & (rel < 0.85)
    # 台面在图像上不能退化成一条线：最长边 / 次长边 的比值要合理。
    # 实测"扁平解"（四条边挤成一条水平线）能靠覆盖率拿最高分，必须挡掉。
    Ls = np.linalg.norm(np.stack([q[:, (i + 1) % 4] - q[:, i] for i in range(4)], axis=1), axis=2)
    Lmax = Ls.max(axis=1)
    Lnxt = np.sort(Ls, axis=1)[:, 2]
    good &= (Lnxt / np.maximum(Lmax, 1e-6)) > 0.20
    # 相机俯角不能太小（否则台面被压成线，白线全挤在一起）
    if cam_ratio is not None:
        good &= cam_ratio > 0.055
    # 有检测框时，投影四边形必须落在框内 —— 这一条能把搜索空间砍掉两个数量级，
    # 也让"锁到远处某条亮线"这类错误解直接出局。
    if bbox is not None:
        good &= quad_bbox_iou(q, bbox) >= bbox_min_iou

    idx = np.nonzero(good)[0]
    if len(idx) == 0:
        return np.full(N, -9.0), rel
    qg = q[idx]
    M = len(idx)
    ctr = qg.mean(axis=1)
    N_IN = 7
    tu = (np.arange(N_IN) + 0.5) / N_IN
    UU, VV = np.meshgrid(tu, tu, indexing="ij")
    uu = UU.reshape(-1)
    vv = VV.reshape(-1)
    # 采样距离（相对外沿，沿外法向为正，单位 m）：白带中心 / 台面内 5cm / 台面外 1.2cm
    off_m = np.array([-0.010, -0.050, 0.012])
    edge_len_m = np.array([G.L_TABLE, G.W_TABLE, G.L_TABLE, G.W_TABLE])
    edge_med = []
    edge_cov = []
    for e in range(4):
        p0 = qg[:, e]
        p1 = qg[:, (e + 1) % 4]
        v = p1 - p0
        L = np.maximum(np.linalg.norm(v, axis=1), 1.0)
        tv = v / L[:, None]
        nrm = np.stack([-tv[:, 1], tv[:, 0]], axis=1)
        mid = 0.5 * (p0 + p1)
        flip = ((ctr - mid) * nrm).sum(axis=1) < 0
        nrm[flip] *= -1.0                                   # 统一指向内
        u = -nrm                                            # 外法向
        ss = (np.arange(n_edge) + 0.5) / n_edge
        base = p0[:, None, :] + v[:, None, :] * ss[None, :, None]     # (M,n,2)
        ppm = (L / edge_len_m[e])[:, None, None]                       # px per meter
        pts = base[:, :, None, :] + off_m[None, None, :, None] * ppm[:, :, :, None] * u[:, None, None, :]
        flat = pts.reshape(-1, 2)
        resp = [sample_many(g, flat).reshape(M, n_edge, 3) for g in grays]
        I = np.mean(resp, axis=0)                            # (M,n,3)
        sc_pt = I[:, :, 0] - 0.5 * (I[:, :, 1] + I[:, :, 2])  # 白带亮于内、外
        edge_med.append(np.median(sc_pt, axis=1))
        edge_cov.append((sc_pt > 2.0).mean(axis=1))          # 这条边上有多少采样点真有信号
    # 区域判据：台面是一块**颜色均匀**的区域；里面混进人/地板/墙时方差会变大。
    # 这一条能强力排除"框住半张台面 + 半个房间"的解 —— 它们边缘证据可能也还行。
    qs = (qg[:, 0][:, None, :]
          + (qg[:, 1] - qg[:, 0])[:, None, :] * uu[None, :, None]
          + (qg[:, 3] - qg[:, 0])[:, None, :] * vv[None, :, None])
    # uu/vv 是单位化后的两条邻边方向上的采样参数
    inner = qs.reshape(-1, 2)
    # 只取在画面内的
    ok2 = (inner[:, 0] > 0) & (inner[:, 0] < W - 1) & (inner[:, 1] > 0) & (inner[:, 1] < H - 1)
    r_in = np.full(len(idx), 0.0)
    for gi, g in enumerate(grays[:2]):
        vals = sample_many(g, inner).reshape(len(idx), N_IN, N_IN)
        med = np.median(vals.reshape(len(idx), -1), axis=1)
        mad = np.median(np.abs(vals.reshape(len(idx), -1) - med[:, None]), axis=1)
        r_in += mad
    r_in /= min(len(grays), 2)
    uniform = np.exp(-r_in / 12.0)                           # 1=非常均匀，0=很杂

    contrast = np.stack(edge_med, axis=1)                    # (M,4)
    cov = np.stack(edge_cov, axis=1).mean(axis=1)            # (M,)
    per_pose = np.median(contrast, axis=1)                   # 四边中位 → 抗单边遮挡
    # ★ 覆盖率惩罚：只对上 2 条边的解会拿到很高的中位分（实测 9.07 分的解
    #   其实另外两条边落在空处）。要求四条边**都有**白线证据。
    per_pose = per_pose * cov ** 2
    # 均匀性作为乘性因子（0.35–1.0），不主导，但能把"框住半个房间"的解压下去
    per_pose = per_pose * (0.35 + 0.65 * uniform)
    out = np.full(N, -9.0)
    out[idx] = per_pose
    return out, rel


# ------------------------------------------------------------------ 精化
def refine_candidates(grays, R0, t0, f0, W, H, C0, T0, rounds=4, fmax=1.0, bbox=None):
    """在最优点附近逐轮加密（φ/r/h/a/b/**f** 共 6 维），每轮细分 3^6 个点。

    f 也要细化：它和位姿耦合，粗档 6 个（0.55–2.35×长边）之间还有空隙，
    而 f 差 10% 就会让四角偏几个像素。
    """
    best = (-9.0, None, None, None, None, None)
    cur_C = np.asarray(C0, float)
    cur_T = np.asarray(T0, float)
    cur_f = float(np.asarray(f0, float).reshape(-1)[0])
    span = np.array([2 * np.pi / 24, 0.55, 0.42, 0.28, 0.15, 0.30])
    for rd in range(rounds):
        n = 3
        grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, n) for _ in range(6)],
                                    indexing="ij"), -1).reshape(-1, 6)
        g = grid
        r = np.linalg.norm(cur_C[:2])
        ph = np.arctan2(cur_C[1], cur_C[0]) + g[:, 0] * span[0]
        r2 = np.clip(r * (1 + g[:, 1] * span[1] * 0.5), 0.8, 20.0)
        h2 = np.clip(cur_C[2] + g[:, 2] * span[2], 0.08, 4.0)
        Cs = np.stack([r2 * np.cos(ph), r2 * np.sin(ph), h2], axis=1)
        Ts = np.stack([cur_T[0] + g[:, 3] * span[3], cur_T[1] + g[:, 4] * span[4],
                       np.zeros(len(g))], axis=1)
        Fs = np.clip(cur_f * (1 + g[:, 5] * span[5]), 0.35 * fmax, 3.0 * fmax)
        R, t, _ = look_at(Cs, Ts)
        cr = Cs[:, 2] / np.maximum(np.linalg.norm(Cs[:, :2], axis=1), 1e-6)
        sc, _ = score_batch(grays, R, t, Fs, W, H, cam_ratio=cr, bbox=bbox)
        i = int(np.argmax(sc))
        if sc[i] > best[0]:
            best = (float(sc[i]), R[i], t[i], Cs[i], Ts[i], float(Fs[i]))
        cur_C, cur_T, cur_f = Cs[i], Ts[i], float(Fs[i])
        span = span * 0.42
    return best


# ------------------------------------------------------------------ 主流程
def run_session(grays, f=None, W=None, H=None, verbose=False, topk=5, f_mul=None,
                bbox=None):
    """多帧 → (四边形, info, f)。f 给定时只在该 f 附近细化。"""
    H, W = grays[0].shape[:2]
    fmax = float(max(W, H))
    fs = 1.0 if f is None else float(f) / fmax
    t0 = time.time()
    if f is None:
        C, T, F = candidates(fmax, W, H, f_mul=f_mul)
    else:
        C, T, F = candidates(fmax, W, H, f_mul=np.array([fs]))
    R, t, _ = look_at(C, T)
    cr = C[:, 2] / np.maximum(np.linalg.norm(C[:, :2], axis=1), 1e-6)
    sc, rel = score_batch(grays, R, t, F, W, H, cam_ratio=cr, bbox=bbox)
    t1 = time.time()
    order = np.argsort(-sc)[:topk]
    best = (-9.0, None, None, None, None, None)
    for i in order:
        r = refine_candidates(grays, R[i], t[i], F[i], W, H, C[i], T[i], fmax=fmax,
                              bbox=bbox)
        if r[0] > best[0]:
            best = r
    t2 = time.time()
    sc_b, R_b, t_b, C_b, T_b, f_b = best
    if R_b is None:
        return None, dict(ok=False, score=-9.0), f
    q = project_pts(R_b[None], t_b[None],
                    G.rect3d(G.L_TABLE, G.W_TABLE).astype(float), f_b, W, H)[0][0]
    info = dict(ok=True, score=float(sc_b), n_cand=len(C),
                t_grid=t1 - t0, t_ref=t2 - t1, f=float(f_b),
                f_norm=float(f_b) / fmax,
                cam=np.asarray(C_b).tolist(), target=np.asarray(T_b).tolist())
    return IDX.canon(q), info, f_b


def load_grays(sk, n=6, max_w=960):
    d = os.path.join(OUT, "data", G.dir_of(sk))
    fs = sorted(glob.glob(os.path.join(d, "f*.jpg")))[:n]
    gs = []
    for p in fs:
        im = G.imread_safe(p)
        if im is None:
            continue
        if im.shape[1] > max_w:
            s = max_w / im.shape[1]
            im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        gs.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    return gs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--json", default="posegrid.json")
    ap.add_argument("--save_diag", action="store_true")
    a = ap.parse_args()

    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    sks = [a.session] if a.session else sorted(
        [k for k, v in idx.items() if v.get("corners")])
    rows = []
    print("%-26s %7s %8s %8s %6s %5s" % ("场次", "得分", "粗定位px", "占台长%", "耗时s", "进域"))
    for sk in sks:
        if not idx.get(sk, {}).get("corners"):
            continue
        gs = load_grays(sk, a.n)
        if not gs:
            continue
        H, W = gs[0].shape[:2]
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        Lpx = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        q0, info, f = run_session(gs, None, W, H)
        em, ex, _ = G.corner_err_px(qt, q0)
        ok = em <= 0.02 * Lpx
        print("%-26s %7.2f %8.2f %8.2f %6.1f %5s"
              % (sk, info["score"], em, em / Lpx * 100,
                 info["t_grid"] + info["t_ref"], "Y" if ok else "-"))
        rows.append(dict(sk=sk, score=info["score"], err_px=float(em),
                         err_rel=float(em / Lpx), ok=bool(ok),
                         quad=q0.tolist(), t=info["t_grid"] + info["t_ref"],
                         cam=info["cam"]))
        if a.save_diag:
            os.makedirs(os.path.join(OUT, "diag", "grid"), exist_ok=True)
            im = cv2.cvtColor(gs[0], cv2.COLOR_GRAY2BGR)
            cv2.polylines(im, [qt.astype(np.int32)], True, (0, 0, 255), 2)
            cv2.polylines(im, [q0.astype(np.int32)], True, (0, 255, 0), 2)
            G.imwrite_safe(os.path.join(OUT, "diag", "grid", G.dir_of(sk) + ".jpg"), im, 92)
    json.dump(rows, open(os.path.join(OUT, "diag", a.json), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    okn = sum(1 for r in rows if r["ok"])
    print("\n进收敛域（≤2%% 台长）：%d / %d" % (okn, len(rows)))
    if rows:
        print("粗定位误差中位 %.1f px (%.2f%% 台长)"
              % (float(np.median([r["err_px"] for r in rows])),
                 float(np.median([r["err_rel"] for r in rows])) * 100))


if __name__ == "__main__":
    main()
