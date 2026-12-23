#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-036 第二轮 路线 A：锐角找角（用户的思路）。

第一轮是"先抠一块再判断是不是台面"，块常连着桌腿/球网判断不了。
这轮反过来：**台面四条边是 2 cm 白边线，两条白线相交处就是台角**。
远端两角在画面上是锐角、形状独特；先锁定 ≥2 个可信的角，
再按 2.74×1.525 的矩形把另外两个补出来。

流程（每步都是函数）：
  1. detect_segments   —— LSD 线段检测（cv2 4.11 自带）；
  2. white_line_score  —— 只留"亮、细、长"的线（线身比两侧亮 = 白边线，
                          写法参考 table_detect._white_border_score /
                          bright_lines 的思路，抄进本文件，不 import 会读真值的文件）；
  3. corner_candidates —— 端点相交的线段两两配对成"角候选"，按白边分、
                          内楔形颜色均匀偏深、深度台阶（外比内远）、SAM 掩膜打分；
  4. find_table_pair   —— 找"连着同一条白边、内楔形同侧"的两个角（≥2 个可信角）；
  5. complete_rect     —— 已知两角 + 共享边 + 两条侧边方向 + 台面 2.74×1.525，
                          在 (t1,t2) 网格上找 aspect≈1.797 且 PnP 重投影最小的补角；
  6. net_direction     —— 球网白带横跨台面、平行于端线，用来核对长边方向（可选）；
  7. 多帧合议          —— 6 张图互相咬合取中位数（第一轮 v5c 同款）。

**本文件不读库、不读 truth_summary、不 import 会读真值的文件**（grep 自查在
tbl36_eval.py --self-test 里）。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tbl36_geom as G

OUT = r"E:\pingpong_data\_wb_036"
CFGP = os.path.join(OUT, "tbl36_cfg.json")

DEFAULT_CFG = {
    "min_seg_len": 0.035,        # 线段最短长度 / 画面长边
    "white_diff": 10.0,          # 线身比两侧亮的最低差（灰度）
    "white_width_max": 10.0,     # 白线最大宽度 px@1920（2cm 线在常见机位 2-7 px）
    "corner_angle_min": 12.0,    # 角候选的夹角范围（度）
    "corner_angle_max": 168.0,
    "corner_ext_frac": 0.45,     # 交点允许超出线段端点的比例
    "corner_ext_px": 25.0,       # 同上，px@1920
    "inner_r0": 6.0,             # 内楔形采样半径范围 px@1920
    "inner_r1": 26.0,
    "inner_std_max": 26.0,       # 内楔形 V 标准差上限（均匀）
    "inner_darker": 0.0,         # 内侧要比外侧暗多少（0=不要求，软分用）
    "step_min_frac": 0.012,      # 深度台阶阈值（占全图深度极差比）
    "pair_line_dist": 14.0,      # 两角"共享一条边"时角到边线的最大距离 px@1920
    "pair_collinear_deg": 8.0,   # 两条边线近共线的角度容差
    "aspect_tol": 0.18,
    "aspect_tol_complete": 0.06,   # 补角阶段：两角已锁，aspect 该很准
    "dres_max": 2.5,               # 补角深度残差上限（5% 极差=1，2.5=12.5%）
    "grid_n": 26,                # 补角网格每边点数
    "grid_lo": 0.12,             # 侧边长度 / 共享边长度 的搜索范围
    "grid_hi": 3.2,
    "mask_inner_frac": 0.55,     # 内楔形点落在同一 SAM 掩膜里的比例（加分项）
    "min_corner_score": 0.30,    # 角候选的最低分
    "min_pair_score": 0.45,      # 两角成台的最低分
}


def load_cfg():
    c = json.load(open(CFGP, encoding="utf-8"))
    cfg = dict(DEFAULT_CFG)
    cfg.update(c.get("round2", {}).get("corner", {}))
    return cfg


def scale_cfg(cfg, W, H):
    """几何尺寸参数按 1920 基准缩放。

    注意用 max(1.0, k)：2cm 白线在 720p 图上本来就有 ~4px，再乘 0.375
    会把宽度和采样半径缩到比线还小（第一版就栽在这）。
    """
    k = max(W, H) / 1920.0
    c = dict(cfg)
    kk = max(1.0, k)
    for key in ("white_width_max", "corner_ext_px", "inner_r0", "inner_r1",
                "pair_line_dist"):
        c[key] = cfg[key] * kk
    c["_k"] = kk
    return c


# ---------------------------------------------------------------- 线段检测

def detect_segments(img, cfg):
    """LSD 线段 → [{"p1","p2","len","dir","line"}]，只留够长的。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lsd = cv2.createLineSegmentDetector()
    raw, _, _, _ = lsd.detect(gray)
    H, W = gray.shape
    k = max(W, H)
    segs = []
    if raw is None:
        return segs
    for r in raw.reshape(-1, 4):
        x1, y1, x2, y2 = map(float, r)
        L = float(np.hypot(x2 - x1, y2 - y1))
        if L < cfg["min_seg_len"] * k or L < 4:
            continue
        d = np.array([x2 - x1, y2 - y1]) / (L + 1e-9)
        n = np.array([-d[1], d[0]])
        segs.append({"p1": np.array([x1, y1]), "p2": np.array([x2, y2]),
                     "len": L, "dir": d, "nrm": n,
                     "line": [n[0], n[1], -(n[0] * x1 + n[1] * y1)]})
    return segs


def _gray_at(gray, p):
    x, y = int(round(p[0])), int(round(p[1]))
    if 0 <= x < gray.shape[1] and 0 <= y < gray.shape[0]:
        return float(gray[y, x])
    return None


def white_line_score(gray, seg, cfg):
    """线身比两侧亮多少（两侧取 max，两边都亮才算白边线）。→ (score, width)

    LSD 的中心线常偏离细白线 1-2px：先在 ±4px 里估**全段统一的峰位偏移**
    （各采样点峰位的中位数，比逐点吸附抗噪），把整条线平移过去再量宽度
    和两侧平台。
    """
    p1, p2, d, n = seg["p1"], seg["p2"], seg["dir"], seg["nrm"]
    L = seg["len"]
    k = cfg["_k"]
    offs_c = np.linspace(0.15, 0.85, 13) * L
    max_off = 14.0 * max(1.0, k)      # 绝对像素：白线本身就有 4-5px
    # --- 第一步：全段统一峰位偏移 ---
    pk_offs = []
    for t in offs_c:
        p0 = p1 + d * t
        pr = [(o, _gray_at(gray, p0 + n * o))
              for o in np.arange(-4.0, 4.5, 0.5)]
        pr = [(o, v) for o, v in pr if v is not None]
        if len(pr) >= 5:
            pk_offs.append(max(pr, key=lambda x: x[1])[0])
    if len(pk_offs) < 5:
        return 0.0, 99.0
    shift = float(np.median(pk_offs))
    if abs(shift) > 3.0:
        return 0.0, 99.0              # 峰离中心线太远，这条 LSD 线不是线身
    # --- 第二步：在平移后的线上量宽度与两侧 ---
    diffs, widths = [], []
    for t in offs_c:
        p = p1 + d * t + n * shift
        c = _gray_at(gray, p)
        if c is None:
            continue
        prof = []
        for o in np.arange(0.5, max_off, 0.5):
            v1 = _gray_at(gray, p + n * o)
            v2 = _gray_at(gray, p - n * o)
            prof.append((o, v1, v2))
        tail = [v for _, a, b in prof for v in (a, b) if v is not None][-6:]
        outer = float(np.median(tail)) if tail else c - 30.0
        thr_w = (c + outer) / 2
        wid = []
        for sign in (+1, -1):
            w_found = None
            for o, a, b in prof:
                v = a if sign > 0 else b
                if v is None:
                    continue
                if v < thr_w:
                    w_found = o
                    break
            wid.append(w_found if w_found is not None else max_off)
        w = max(wid)

        def side(sign):
            vals = []
            for o, a, b in prof:
                if o >= w + 1.0 and o <= w + 5.0:
                    v = a if sign > 0 else b
                    if v is not None:
                        vals.append(v)
            return float(np.mean(vals)) if vals else None
        s1, s2 = side(+1), side(-1)
        if s1 is None or s2 is None:
            continue
        diffs.append(min(c - s1, c - s2))
        widths.append(w)
    if len(diffs) < 5:
        return 0.0, 99.0
    score = float(np.median(diffs))
    width = float(np.median(widths)) if widths else 99.0
    return score, width


def filter_white_segments(img, segs, cfg):
    """只留白边线：亮差够、宽度够细。附 white 分数。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out = []
    for s in segs:
        sc, wd = white_line_score(gray, s, cfg)
        if sc >= cfg["white_diff"] and wd <= cfg["white_width_max"]:
            s = dict(s, white=sc, width=wd)
            out.append(s)
    return out


# ---------------------------------------------------------------- 角候选

def _seg_ray(seg):
    """P 附近端点 → 指向线段主体的单位射线。"""
    p1, p2 = seg["p1"], seg["p2"]
    d = seg["dir"]
    # 端点次序无所谓：返回 (靠近 p1 的假设)
    return d, p1, p2


def corner_from_pair(s1, s2, cfg, W, H):
    """两条白边线 → 角候选（可能为 None）。交点要靠近两条线段的端点。"""
    P = G._inter(s1["line"], s2["line"])
    if P is None:
        return None
    P = np.asarray(P, float)
    ext = max(cfg["corner_ext_frac"], 0.0) * 0  # 用 px 容差
    ext_px = cfg["corner_ext_px"]
    for s in (s1, s2):
        # P 到线段（含端点延长 ext_px）的最近距离
        d = s["dir"]
        t = float((P - s["p1"]) @ d)
        if t < -ext_px or t > s["len"] + ext_px:
            return None
        perp = abs(float((P - s["p1"]) @ s["nrm"]))
        if perp > 5.0:
            return None
    ang = float(np.degrees(np.arccos(np.clip(abs(float(s1["dir"] @ s2["dir"])), -1, 1))))
    if not (cfg["corner_angle_min"] <= ang <= cfg["corner_angle_max"]):
        return None
    # 每条线段上取"从 P 指向线段主体"的射线
    def ray(s):
        t = float((P - s["p1"]) @ s["dir"])
        mid_t = np.clip(t, 0, s["len"])
        # 射线方向：指向线段上离 P 最近的点之外的主体
        if t < s["len"] / 2:
            return s["dir"]
        return -s["dir"]
    a1, a2 = ray(s1), ray(s2)
    # 内楔形 = 两条射线夹着的那个（P + α a1 + β a2, α,β>0）
    bis = a1 + a2
    nb = np.linalg.norm(bis)
    if nb < 1e-6:                     # 两条线几乎共线反向，不是角
        return None
    bis /= nb
    ang_in = float(np.degrees(np.arccos(np.clip(float(a1 @ a2), -1, 1))))
    return {"P": P, "s1": s1, "s2": s2, "a1": a1, "a2": a2, "bis": bis,
            "angle": ang_in, "white": min(s1["white"], s2["white"])}


def corner_env_score(c, img, depth, masks_dec, cfg, W, H):
    """角的环境分：内楔形颜色均匀偏深、外比内亮、深度台阶、掩膜覆盖。→ dict"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    V = hsv[:, :, 2].astype(np.float32)
    P, a1, a2, bis = c["P"], c["a1"], c["a2"], c["bis"]
    r0, r1 = cfg["inner_r0"], cfg["inner_r1"]
    k = cfg["_k"]

    def samp(center, dirv, spread):
        """center 附近沿 dirv 扇形采点 → [(x,y)]

        楔形半角 = angle/2，扇面留 10° 余量；再筛掉离两条边 <4px 的点
        （白线抗锯齿肩部会把「内楔形均匀」打穿）。
        """
        pts = []
        half = max(6.0, c["angle"] / 2 - 10.0)

        def rel_dir(q, center, dirv):
            return (q - center) @ dirv

        for rr in np.linspace(r0, r1, 6) * k:
            for t in np.linspace(-spread, spread, 7):
                angv = t * np.deg2rad(half)
                ca, sa = np.cos(angv), np.sin(angv)
                dv = np.array([dirv[0] * ca - dirv[1] * sa,
                               dirv[0] * sa + dirv[1] * ca])
                q = center + dv * rr
                x, y = int(q[0]), int(q[1])
                if not (0 <= x < W and 0 <= y < H):
                    continue
                # 「在采样方向前方」（外楔的点对 a1/a2 都在"后方"，不能按 a1/a2 判）
                if float(rel_dir(q, center, dirv)) < 2.0:
                    continue
                okp = True
                for av in (c["a1"], c["a2"]):
                    perp = abs(float((q - center) @ np.array([-av[1], av[0]])))
                    if perp < 4.0:
                        okp = False
                        break
                if okp:
                    pts.append((x, y))
        return pts

    inner = samp(P, bis, 1.0)
    outer = samp(P, -bis, 1.0)
    if len(inner) < 8 or len(outer) < 8:
        return {"ok": False, "why": "采样点不够"}
    iv = np.array([V[y, x] for x, y in inner])
    ov = np.array([V[y, x] for x, y in outer])
    ig = np.array([gray[y, x] for x, y in inner], np.float32)
    res = {"ok": True}
    res["inner_mean_v"] = float(iv.mean())
    res["inner_std_v"] = float(iv.std())
    res["outer_mean_v"] = float(ov.mean())
    res["uniform"] = float(np.clip(1.0 - res["inner_std_v"] / cfg["inner_std_max"], 0, 1))
    res["darker"] = float(np.clip((res["outer_mean_v"] - res["inner_mean_v"]) / 60.0, -1, 1))
    # 深度台阶：沿两条边，外侧比内侧远（反深度更小）
    dh, dw = np.asarray(depth).shape[:2]
    sx, sy = dw / W, dh / H
    steps = []
    for av in (a1, a2):
        nrm_out = np.array([-av[1], av[0]])
        # 外侧 = 背离内楔形平分线的一侧
        if float(nrm_out @ bis) > 0:
            nrm_out = -nrm_out
        i_s, o_s = [], []
        for t in np.linspace(r0 * 1.5, min(120.0, 0.10 * max(W, H)), 12) * k / max(k, 1e-9) * max(k, 1e-9):
            pass
        for t in np.linspace(0.04, 0.16, 8) * max(W, H):
            p_on = P + av * t
            xi, yi = int(p_on[0] * sx), int(p_on[1] * sy)
            pi = p_on - nrm_out * cfg["inner_r0"] * k
            po = p_on + nrm_out * cfg["inner_r0"] * k
            xi_i, yi_i = int(pi[0] * sx), int(pi[1] * sy)
            xi_o, yi_o = int(po[0] * sx), int(po[1] * sy)
            if not (0 <= xi_i < dw and 0 <= yi_i < dh and 0 <= xi_o < dw and 0 <= yi_o < dh):
                continue
            if depth[yi_i, xi_i] > 0 and depth[yi_o, xi_o] > 0:
                i_s.append(float(depth[yi_i, xi_i]))
                o_s.append(float(depth[yi_o, xi_o]))
        if len(i_s) >= 5:
            steps.append(float(np.median(o_s) - np.median(i_s)))
        else:
            steps.append(None)
    res["edge_steps"] = [None if s is None else round(s, 1) for s in steps]
    rng = float(np.percentile(depth, 99) - np.percentile(depth, 1)) + 1e-9
    thr = cfg["step_min_frac"] * rng
    res["n_step_neg"] = sum(1 for s in steps if s is not None and s < -thr)
    res["step_score"] = res["n_step_neg"] / 2.0
    # 掩膜覆盖（可选）
    if masks_dec:
        hits = {}
        for x, y in inner:
            for mi, m in enumerate(masks_dec):
                if m[y, x] > 0:
                    hits[mi] = hits.get(mi, 0) + 1
                    break
        if hits:
            best = max(hits.values())
            res["mask_frac"] = best / len(inner)
        else:
            res["mask_frac"] = 0.0
    else:
        res["mask_frac"] = None
    # 总分
    s = 0.0
    s += 1.2 * res["uniform"]
    s += 0.8 * max(0.0, res["darker"])
    s += 1.0 * res["step_score"]
    s += 0.6 * np.clip(c["white"] / 40.0, 0, 1)
    if res["mask_frac"] is not None:
        s += 0.6 * (res["mask_frac"] >= cfg["mask_inner_frac"])
    res["score"] = float(s)
    res["pass"] = bool(res["score"] >= cfg["min_corner_score"] and
                       res["inner_std_v"] <= cfg["inner_std_max"] and
                       res["n_step_neg"] >= 1)
    return res


def corner_candidates(img, depth, masks_dec, cfg, W, H):
    """整图角候选（去重、打分、过滤）。"""
    segs = filter_white_segments(img, detect_segments(img, cfg), cfg)
    cands = []
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            c = corner_from_pair(segs[i], segs[j], cfg, W, H)
            if c is None:
                continue
            cands.append(c)
    # 近重角去重（12px@1920 内取分高者）
    cands.sort(key=lambda c: -c["white"])
    kept = []
    for c in cands:
        if all(np.linalg.norm(c["P"] - k["P"]) > 12.0 * cfg["_k"] for k in kept):
            kept.append(c)
    out = []
    for c in kept:
        env = corner_env_score(c, img, depth, masks_dec, cfg, W, H)
        if env["ok"]:
            c["env"] = env
            c["score"] = env["score"]
            if env["pass"]:
                out.append(c)
    out.sort(key=lambda c: -c["score"])
    return out, segs


# ---------------------------------------------------------------- 两角成台

def _side_of(line, p):
    return float(line[0] * p[0] + line[1] * p[1] + line[2])


def _edge_step_along(P1, P2, inner_dir1, inner_dir2, depth, cfg, W, H):
    """两角之间这条边的深度台阶：外侧应比内侧远。

    内侧方向由两个角的内平分线在边法线上的投影符号决定（一半概率法线
    本身就反着，不能拍脑袋取正负）。
    → (n_neg, n_ok)
    """
    dh, dw = np.asarray(depth).shape[:2]
    sx, sy = dw / W, dh / H
    d = (P2 - P1) / (np.linalg.norm(P2 - P1) + 1e-9)
    n = np.array([-d[1], d[0]])
    inward = inner_dir1 + inner_dir2
    if float(n @ inward) < 0:
        n = -n                       # n 现在指向内侧
    i_s, o_s = [], []
    for t in np.linspace(0.2, 0.8, 10):
        p = P1 + (P2 - P1) * t
        for off in (cfg["inner_r0"] * 0.8, cfg["inner_r0"] * 1.4):
            qi = p + n * off
            qo = p - n * off
            xi, yi = int(qi[0] * sx), int(qi[1] * sy)
            xo, yo = int(qo[0] * sx), int(qo[1] * sy)
            if 0 <= xi < dw and 0 <= yi < dh and depth[yi, xi] > 0:
                i_s.append(float(depth[yi, xi]))
            if 0 <= xo < dw and 0 <= yo < dh and depth[yo, xo] > 0:
                o_s.append(float(depth[yi * 0 + yo, xo]))
    if len(i_s) >= 5 and len(o_s) >= 5:
        diff = float(np.median(o_s) - np.median(i_s))
        rng = float(np.percentile(depth, 99) - np.percentile(depth, 1)) + 1e-9
        return int(diff < -cfg["step_min_frac"] * rng), 1
    return 0, 0


def find_table_pair(cands, cfg, depth=None, W=None, H=None, stats=None):
    """找"互相在对方边线上"的两个角（共享边的 LSD 断段无关紧要）。

    角 2 落在角 1 某条边线的延长线上（≤pair_line_dist）、角 1 也落在角 2
    某条边线上 → 这两条线就是同一条台边的两段；共享边取白分高的那条。
    其余关：内楔同侧、侧边不贴共享边、共享边有深度台阶。
    """
    out = []
    n = len(cands)

    def edge_of(c, other):
        """c 的边线里穿过 other 的那条 → (seg, dist) 或 None"""
        best = None
        for e in (c["s1"], c["s2"]):
            d = abs(_side_of(e["line"], other["P"]))
            t = float((other["P"] - e["p1"]) @ e["dir"])
            if d <= cfg["pair_line_dist"] and -0.2 * e["len"] <= t:
                if best is None or d < best[1]:
                    best = (e, d, t)
        return best

    for i in range(n):
        for j in range(i + 1, n):
            c1, c2 = cands[i], cands[j]
            dP = float(np.linalg.norm(c2["P"] - c1["P"]))
            if dP < 60.0 * cfg["_k"]:
                if stats is not None:
                    stats["两角太近"] = stats.get("两角太近", 0) + 1
                continue
            h1 = edge_of(c1, c2)
            if h1 is None:
                if stats is not None:
                    stats["角2不在角1的边线上"] = stats.get("角2不在角1的边线上", 0) + 1
                continue
            h2 = edge_of(c2, c1)
            if h2 is None:
                if stats is not None:
                    stats["角1不在角2的边线上"] = stats.get("角1不在角2的边线上", 0) + 1
                continue
            e1, e2 = h1[0], h2[0]
            # 两条线要近共线（同一条台边的两段）
            cosang = abs(float(e1["dir"] @ e2["dir"]))
            if np.degrees(np.arccos(np.clip(cosang, -1, 1))) > cfg["pair_collinear_deg"]:
                if stats is not None:
                    stats["两段不共线"] = stats.get("两段不共线", 0) + 1
                continue
            # 内楔同侧
            b1 = c1["P"] + c1["bis"] * cfg["inner_r1"] * cfg["_k"]
            b2 = c2["P"] + c2["bis"] * cfg["inner_r1"] * cfg["_k"]
            if np.sign(_side_of(e1["line"], b1)) != np.sign(_side_of(e1["line"], b2)):
                if stats is not None:
                    stats["内楔异侧"] = stats.get("内楔异侧", 0) + 1
                continue
            # 侧边（每角另一条边）不能贴着共享边
            o1 = c1["s2"] if e1 is c1["s1"] else c1["s1"]
            o2 = c2["s2"] if e2 is c2["s1"] else c2["s1"]
            if (np.degrees(np.arccos(np.clip(abs(float(o1["dir"] @ e1["dir"])), -1, 1))) < 12 or
                    np.degrees(np.arccos(np.clip(abs(float(o2["dir"] @ e2["dir"])), -1, 1))) < 12):
                if stats is not None:
                    stats["侧边贴着共享边"] = stats.get("侧边贴着共享边", 0) + 1
                continue
            # 共享边要有台阶
            step_ok = True
            if depth is not None and W:
                st = _edge_step_along(c1["P"], c2["P"], c1["bis"], c2["bis"],
                                      depth, cfg, W, H)
                step_ok = st[0] >= 1 or st[1] == 0
            if not step_ok:
                if stats is not None:
                    stats["共享边没台阶"] = stats.get("共享边没台阶", 0) + 1
                continue
            edge = e1 if e1["white"] >= e2["white"] else e2
            out.append({"c1": c1, "c2": c2, "edge": edge, "side1": o1,
                        "side2": o2, "pair_score":
                            0.5 * (c1["score"] + c2["score"]) +
                            0.3 * min(edge["white"], 40.0) / 40.0})
    out.sort(key=lambda t: -t["pair_score"])
    return out


def _fit_depth_plane(depth, P1, P2, bis, cfg, W, H):
    """在两角连边内侧采深度，拟合反深度平面 d≈a·u+b·v+c（深度图分辨率）。"""
    dh, dw = np.asarray(depth).shape[:2]
    sx, sy = dw / W, dh / H
    k = cfg["_k"]
    dvec = (P2 - P1) / (np.linalg.norm(P2 - P1) + 1e-9)
    n1 = np.array([-dvec[1], dvec[0]])
    if float(n1 @ bis) > 0:
        n1 = -n1                        # n1 指向内侧
    pts = []
    for t in np.linspace(0.1, 0.9, 12):
        p = P1 + (P2 - P1) * t
        for o in np.linspace(cfg["inner_r0"], cfg["inner_r1"], 4) * k:
            q = p + n1 * o
            xi, yi = int(q[0] * sx), int(q[1] * sy)
            if 0 <= xi < dw and 0 <= yi < dh and depth[yi, xi] > 0:
                pts.append((xi, yi, float(depth[yi, xi])))
    if len(pts) < 20:
        return None
    A = np.array([[x, y, 1] for x, y, _ in pts], float)
    d = np.array([v for _, _, v in pts], float)
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    return {"coef": coef,
            "rng": float(np.percentile(depth, 99) - np.percentile(depth, 1))}


def _depth_at_plane(plane, p, depth, W, H):
    """点相对深度平面的残差（单位 = 5% 全图极差）。"""
    dh, dw = np.asarray(depth).shape[:2]
    sx, sy = dw / W, dh / H
    xi, yi = int(p[0] * sx), int(p[1] * sy)
    if not (0 <= xi < dw and 0 <= yi < dh):
        return None
    v = float(depth[yi, xi])
    if v <= 0:
        return None
    a, b, c = plane["coef"]
    pred = a * xi + b * yi + c
    return abs(v - pred) / max(plane["rng"] * 0.05, 1e-9)


def _find_side_end(P, u, plane, depth, cfg, W, H, t_min, t_max):
    """沿侧边从 P 走到台面结束的地方（深度持续偏离平面 = 台沿）。

    返回 (t_end, break_found)。这是补角的主约束：aspect 对"同族"四角都成立，
    只有台沿的深度台阶能定 t。
    """
    dh, dw = np.asarray(depth).shape[:2]
    sx, sy = dw / W, dh / H
    tol_in = 1.6                      # 台内：残差 < 1.6（单位=5% 极差）
    ts = np.linspace(t_min, t_max, 50)
    outside_since = None
    last_in = t_min
    for t in ts:
        q = P + u * t
        r = _depth_at_plane(plane, q, depth, W, H)
        if r is None:
            continue
        if r < tol_in:
            last_in = t
            outside_since = None
        else:
            if outside_since is None:
                outside_since = t
            elif t - outside_since > (t_max - t_min) * 0.06:
                break
    # 末段细化：在 last_in 与第一个外点之间二分
    lo, hi = last_in, min(last_in + (t_max - t_min) * 0.06, t_max)
    for _ in range(12):
        mid = (lo + hi) / 2
        r = _depth_at_plane(plane, P + u * mid, depth, W, H)
        if r is None:
            break
        if r < tol_in:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, last_in > t_min + (t_max - t_min) * 0.25


def complete_rect(pair, cfg, W, H, depth=None):
    """已知两角 + 共享边 + 两条侧边方向 → 补出四角。

    P3 = P1 + t1·u1, P4 = P2 + t2·u2（u 指向台面内侧）。
    网格搜 (t1,t2)：aspect≈1.797（或倒数），**用深度平面残差挑最优**
    （PnP 残差对 aspect 一致的四角恒为 0，没有鉴别力），PnP 只做兜底。
    """
    P1, P2 = pair["c1"]["P"], pair["c2"]["P"]
    base = float(np.linalg.norm(P2 - P1)) + 1e-9
    bis = (pair["c1"]["bis"] + pair["c2"]["bis"]) / 2.0
    plane = _fit_depth_plane(depth, P1, P2, bis, cfg, W, H) if depth is not None else None

    def toward(c, side):
        """侧边方向：取从角出发、指向台面内部（与共享边同侧、离内平分线近）的射线。"""
        d = side["dir"]
        if float(d @ c["bis"]) < 0:
            d = -d
        return d

    u1 = toward(pair["c1"], pair["side1"])
    u2 = toward(pair["c2"], pair["side2"])
    # --- 主约束：沿两条侧边找台沿（深度持续偏离平面）---
    t_hint = None
    if plane is not None:
        try:
            t1e, ok1 = _find_side_end(P1, u1, plane, depth, cfg, W, H,
                                      0.15 * base, 3.5 * base)
            t2e, ok2 = _find_side_end(P2, u2, plane, depth, cfg, W, H,
                                      0.15 * base, 3.5 * base)
            if ok1 and ok2:
                t_hint = (t1e, t2e)
        except Exception:
            t_hint = None
    best = None
    ts = np.geomspace(cfg["grid_lo"], cfg["grid_hi"], cfg["grid_n"])
    if t_hint is not None:
        # 台沿给了初值：在它附近细化，同时要求 aspect
        cands_tt = [(t_hint[0] * f1, t_hint[1] * f2)
                    for f1 in np.linspace(0.82, 1.18, 13)
                    for f2 in np.linspace(0.82, 1.18, 13)]
    else:
        cands_tt = [(a * base, b * base) for a in ts for b in ts]
    for t1, t2 in cands_tt:
        P3 = P1 + u1 * t1
        P4 = P2 + u2 * t2
        quad = np.array([P1, P2, P4, P3], float)
        pp = G.pnp_pair(quad, W, H)
        if not pp["valid"]:
            continue
        rel = min(abs(pp["aspect"] - 1.797), abs(1.0 / pp["aspect"] - 1.797)) / 1.797
        if rel > cfg["aspect_tol_complete"]:
            continue
        dres = 0.0
        if plane is not None:
            r3 = _depth_at_plane(plane, P3, depth, W, H)
            r4 = _depth_at_plane(plane, P4, depth, W, H)
            if r3 is None or r4 is None:
                continue
            dres = r3 + r4
        s = dres * 2.0 + pp["reproj"] / max(1.0, base / 300.0)
        if best is None or s < best["score"]:
            best = {"quad": quad, "score": float(s), "t1": float(t1),
                    "t2": float(t2), "pnp": pp, "dres": dres}
    if best is None or (plane is not None and best["dres"] > cfg["dres_max"]):
        return None
    # 细化一轮
    for t1 in np.linspace(best["t1"] * 0.9, best["t1"] * 1.1, 9):
        P3 = P1 + u1 * t1
        for t2 in np.linspace(best["t2"] * 0.9, best["t2"] * 1.1, 9):
            P4 = P2 + u2 * t2
            quad = np.array([P1, P2, P4, P3], float)
            pp = G.pnp_pair(quad, W, H)
            if not pp["valid"]:
                continue
            rel = min(abs(pp["aspect"] - 1.797), abs(1.0 / pp["aspect"] - 1.797)) / 1.797
            if rel > cfg["aspect_tol_complete"]:
                continue
            dres = 0.0
            if plane is not None:
                r3 = _depth_at_plane(plane, P3, depth, W, H)
                r4 = _depth_at_plane(plane, P4, depth, W, H)
                if r3 is None or r4 is None:
                    continue
                dres = r3 + r4
            s = dres * 2.0 + pp["reproj"] / max(1.0, base / 300.0)
            if s < best["score"]:
                best = {"quad": quad, "score": float(s), "t1": float(t1),
                        "t2": float(t2), "pnp": pp, "dres": dres}
    if plane is not None and best["dres"] > cfg["dres_max"]:
        return None
    q = best["quad"]
    # 出画检查：哪些角在画面外
    margin = 0.02 * max(W, H)
    inside = [bool(-margin <= x <= W + margin and -margin <= y <= H + margin)
              for x, y in q]
    best["inside"] = inside
    best["n_out"] = int(sum(1 for v in inside if not v))
    return best


def net_check(quad, segs, cfg, W, H):
    """球网：台面中部一条横跨的白线，两端落在台面侧边上。→ dict 或 None"""
    q = np.asarray(quad, float)
    cen = q.mean(axis=0)
    best = None
    for s in segs:
        for p in (s["p1"], s["p2"]):
            pass
        mid = (s["p1"] + s["p2"]) / 2
        # 线段中点要在四边形内部附近
        if cv2.pointPolygonTest(q.astype(np.int32), tuple(map(float, mid)), True) < -0.05 * max(W, H):
            continue
        # 与哪组对边更平行
        e_far = np.linalg.norm(q[1] - q[0])
        cosf = abs(float(s["dir"] @ ((q[1] - q[0]) / (e_far + 1e-9))))
        best = best if best and best["cos"] >= cosf else {"seg": s, "cos": cosf}
    return best


# ---------------------------------------------------------------- 单图提议

def propose_image(img, depth, masks_dec, cfg, W, H):
    """一张图 → dict（角候选、两角成台、补角结果）。"""
    cands, segs = corner_candidates(img, depth, masks_dec, cfg, W, H)
    res = {"n_seg": len(segs), "n_cand": len(cands), "tables": []}
    stats = {}
    pairs = find_table_pair(cands, cfg, depth=depth, W=W, H=H, stats=stats)
    res["pair_stats"] = stats
    for pr in pairs[:6]:
        comp = complete_rect(pr, cfg, W, H, depth=depth)
        if comp is None:
            continue
        if comp["n_out"] >= 2:      # 两角以上出画 → 没拍全
            continue
        net = net_check(comp["quad"], segs, cfg, W, H)
        if any(_corner_set_dist(np.array(t["corners"]), comp["quad"]) < 20.0 * cfg["_k"]
               for t in res["tables"]):
            continue
        comp_score = comp.get("dres", 0.0) * 2.0 + \
            comp["pnp"]["reproj"] / max(1.0, pr and 1.0)
        res["tables"].append({
            "corners": [[float(x), float(y)] for x, y in G.ring(comp["quad"])],
            "seen": [[float(x), float(y)] for x, y in (pr["c1"]["P"], pr["c2"]["P"])],
            "pnp_reproj": round(comp["pnp"]["reproj"], 2),
            "long_edge": comp["pnp"]["long_edge"],
            "aspect": round(comp["pnp"]["aspect"], 3),
            "net": None if net is None else round(net["cos"], 2),
            "corner_scores": [round(pr["c1"]["score"], 2), round(pr["c2"]["score"], 2)],
            "pair_score": round(pr["pair_score"], 2),
            "dres": round(comp.get("dres", 0.0), 3),
            "comp_score": round(comp_score, 3),
            "n_out": comp["n_out"]})
        res["tables"].sort(key=lambda t: t["comp_score"])
        if len(res["tables"]) >= 4:
            break
    res["corners_top"] = [{"P": [round(float(x), 1) for x in c["P"]],
                           "angle": round(c["angle"], 1),
                           "score": round(c["score"], 2),
                           "steps": c["env"]["edge_steps"]}
                          for c in cands[:8]]
    return res


def _corner_set_dist(a, b):
    best = 1e9
    for s in range(4):
        c = np.roll(a, s, axis=0)
        for rev in (False, True):
            cc = c[::-1] if rev else c
            best = min(best, float(np.linalg.norm(cc - b, axis=1).max()))
    return best


def _cluster_quads(quads, tol):
    n = len(quads)
    adj = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if _corner_set_dist(quads[i], quads[j]) <= tol:
                adj[i][j] = adj[j][i] = True
    seen = [False] * n
    clusters = []
    for i in range(n):
        if seen[i]:
            continue
        stack, comp = [i], []
        seen[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in range(n):
                if not seen[v] and adj[u][v]:
                    seen[v] = True
                    stack.append(v)
        clusters.append(comp)
    clusters.sort(key=len, reverse=True)
    return clusters


# ---------------------------------------------------------------- 合成自测

def _synth_scene(W, H, rvec, tvec, occlude=None, out_corner=None, seed=0):
    """带 2cm 白边的蓝台面 + 地板 + 球网白带 + 桌腿 + 可选遮挡/出画。→ (img, true_corners)"""
    rng = np.random.default_rng(seed)
    f = 0.85 * max(W, H)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], float)
    obj = np.array([[0, 0, 0], [G.L, 0, 0], [G.L, G.W_, 0], [0, G.W_, 0]], float)
    pr, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    true_c = pr.reshape(-1, 2)

    def proj(pts3):
        p, _ = cv2.projectPoints(np.asarray(pts3, float).reshape(-1, 1, 3),
                                 rvec, tvec, K, None)
        return p.reshape(-1, 2)

    img = np.full((H, W, 3), (150, 160, 170), np.uint8)      # 地板灰
    cv2.rectangle(img, (0, 0), (W, int(H * 0.35)), (170, 175, 185), -1)  # 墙
    # 桌腿（画在台面之前，上端会被台面盖住）
    for cx, cy in [(0.12, 0.12), (G.L - 0.12, 0.12),
                   (G.L - 0.12, G.W_ - 0.12), (0.12, G.W_ - 0.12)]:
        pt = proj([[cx, cy, 0.0]])[0]
        pb = proj([[cx, cy, -0.30]])[0]
        cv2.line(img, tuple(pt.astype(int)), tuple(pb.astype(int)), (60, 60, 65), 8)
    # 台面纹理：100 格/米，白边 2 格（2cm），中线 1 格；源坐标必须是**纹理像素**
    tex = np.zeros((int(G.W_ * 100), int(G.L * 100), 3), np.uint8)
    tex[:, :] = (150, 110, 60)                                # 深蓝 BGR
    t = 3                            # 2cm 在 720p 缩到 2-3px；3 格保证抗锯齿后仍 3px+
    tex[:t, :] = (240, 245, 250); tex[-t:, :] = (240, 245, 250)
    tex[:, :t] = (240, 245, 250); tex[:, -t:] = (240, 245, 250)
    tex[:, int(G.L * 50) - 1:int(G.L * 50) + 1] = (240, 245, 250)   # 中线（沿长轴）
    src = np.float32([[0, 0], [tex.shape[1] - 1, 0],
                      [tex.shape[1] - 1, tex.shape[0] - 1], [0, tex.shape[0] - 1]])
    Hm, _ = cv2.findHomography(src, true_c.astype(np.float32))
    warped = cv2.warpPerspective(tex, Hm, (W, H))
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [true_c.astype(np.int32)], 1)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))   # 不然最外圈白线被栅格化切掉
    img[m > 0] = warped[m > 0]
    # 球网：深色网身 + 顶部白色 Tape（真网长这样；整条白带会冒出假白线）
    net = proj([[G.L / 2, 0, 0.15], [G.L / 2, G.W_, 0.15],
                [G.L / 2, G.W_, 0.0], [G.L / 2, 0, 0.0]])
    cv2.fillPoly(img, [net.astype(np.int32)], (85, 88, 92))
    tape = proj([[G.L / 2, 0, 0.15], [G.L / 2, G.W_, 0.15],
                 [G.L / 2, G.W_, 0.12], [G.L / 2, 0, 0.12]])
    cv2.fillPoly(img, [tape.astype(np.int32)], (240, 245, 250))
    if occlude == "near_corner":
        c_near = true_c[np.argsort(true_c[:, 1])[-1]]
        cv2.rectangle(img, (int(c_near[0]) - 60, int(c_near[1]) - 200),
                      (int(c_near[0]) + 60, H - 1), (120, 110, 105), -1)
    if out_corner is not None:
        c_out = true_c[out_corner]
        cv2.rectangle(img, (int(c_out[0]) - 30, int(c_out[1]) - 30),
                      (int(c_out[0]) + 30, int(c_out[1]) + 30), (150, 160, 170), -1)
    img = (img + rng.normal(0, 2.0, img.shape)).clip(0, 255).astype(np.uint8)
    return img, true_c, K


def self_test():
    ok = True
    W, H = 1280, 720
    cfg = scale_cfg(dict(DEFAULT_CFG), W, H)
    cfg["min_seg_len"] = 0.02

    def report(name, cond, extra=""):
        nonlocal ok
        print("%-52s %s %s" % (name, "PASS" if cond else "FAIL", extra))
        ok = ok and bool(cond)

    scenes = [
        ("后方", np.array([np.deg2rad(64), np.deg2rad(2), np.deg2rad(4)]),
         np.array([-1.0, -1.2, 4.0]), None, None),
        ("斜后", np.array([np.deg2rad(58), np.deg2rad(14), np.deg2rad(-10)]),
         np.array([-2.2, -1.5, 4.4]), None, None),
        ("侧面", np.array([np.deg2rad(66), np.deg2rad(28), np.deg2rad(20)]),
         np.array([-0.6, -2.0, 5.2]), None, None),
        ("人挡近角", np.array([np.deg2rad(63), np.deg2rad(6), np.deg2rad(8)]),
         np.array([-1.4, -1.3, 4.1]), "near_corner", None),
    ]
    n_two = 0
    for name, rv, tv, occ, outc in scenes:
        img, true_c, K = _synth_scene(W, H, rv, tv, occ, outc, seed=hash(name) % 999)
        depth = _synth_depth(true_c, K, W, H, rv, tv)
        res = propose_image(img, depth, None, cfg, W, H)
        if res["tables"]:
            t = res["tables"][0]
            q = np.array(t["corners"])
            d = _corner_err_min(q, true_c)
            seen = np.array(t["seen"])
            ds = [float(np.min(np.linalg.norm(true_c - s, axis=1))) for s in seen]
            report("%s：补出四角 < 3 px" % name, d < 3.0,
                   "最大 %.2f px（PnP %.2f）" % (d, t["pnp_reproj"]))
            report("%s：看到的角 ≥2 且各 < 15 px" % name,
                   len(seen) >= 2 and max(ds) < 15.0,
                   "dist=%s" % np.round(ds, 1).tolist())
            n_two += int(len(seen) >= 2 and max(ds) < 15.0)
        else:
            report("%s：找到台" % name, False,
                   "线段 %d 角候选 %d" % (res["n_seg"], res["n_cand"]))
    report("四种机位都有 ≥2 个可信角", n_two == len(scenes), "%d/%d" % (n_two, len(scenes)))
    # 角出画：允许补角失败/出画，但至少要找到台内可见的两个角
    img, true_c, K = _synth_scene(W, H, np.array([np.deg2rad(60), np.deg2rad(10), np.deg2rad(6)]),
                                  np.array([-1.6, -1.4, 3.6]), None, 2, seed=7)
    depth = _synth_depth(true_c, K, W, H,
                         np.array([np.deg2rad(60), np.deg2rad(10), np.deg2rad(6)]),
                         np.array([-1.6, -1.4, 3.6]))
    res = propose_image(img, depth, None, cfg, W, H)
    report("一个角被盖住：仍找到 ≥2 个可信角（不强行补）",
           res["n_cand"] >= 2 or bool(res["tables"]),
           "角候选 %d，台 %d" % (res["n_cand"], len(res["tables"])))
    print("\n%s" % ("自测全部通过" if ok else "自测有失败项"))
    return ok


def _corner_err_min(q, true_c):
    best = 1e9
    for s in range(4):
        c = np.roll(q, s, axis=0)
        for rev in (False, True):
            cc = c[::-1] if rev else c
            best = min(best, float(np.linalg.norm(cc - true_c, axis=1).max()))
    return best


def _synth_depth(true_c, K, W, H, rvec, tvec):
    """按台面平面 + 相机位姿合成反深度（台面=平面 z=0，地板在外侧更远）。"""
    R, _ = cv2.Rodrigues(rvec)
    yy, xx = np.mgrid[0:H, 0:W]
    pts = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)], 0).astype(float)
    dirs = np.linalg.inv(K) @ pts
    Z = (R.T @ tvec)[2] / (R.T @ dirs)[2]
    invd = (1.0 / Z).reshape(H, W)
    # 台面区域内、向外一格都乘 0.93（台阶）
    q = true_c.astype(np.int32)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [q], 1)
    md = cv2.dilate(m, np.ones((9, 9), np.uint8))
    step = (md > 0) & (m == 0)
    invd[step] *= 0.93
    invd = invd / invd.max() * 400.0
    return invd.astype(np.float32)


def _alt_frames(video_path, alt_at):
    """从本机视频读备用帧（不转正，与 table_bg 同口径）。→ [(名字, img)]"""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = []
    for i, frac in enumerate(alt_at, 1):
        f = int(round(frac * (total - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if ok:
            out.append(("备用%d" % i, im))
    cap.release()
    return out


def run_sessions(out_dir, sessions=None):
    """真实数据：背景帧(table_bg) + 备用帧(本机视频) + 第一轮服务器深度/掩膜
    → proposals_r2/A_<场次>.json + 逐场诊断。"""
    import sqlite3
    S = json.load(open(os.path.join(OUT, "sessions.json"), encoding="utf-8"))
    cfg_all = json.load(open(CFGP, encoding="utf-8"))
    cfg = scale_cfg(dict(DEFAULT_CFG, **cfg_all.get("round2", {}).get("corner", {})), 1280, 720)
    con = sqlite3.connect("file:E:/pingpong_data/platform/pingpong.db?mode=ro",
                          uri=True, timeout=30)
    src = {r[0]: r[1] for r in con.execute("SELECT id, stored_path FROM videos")}
    con.close()
    os.makedirs(out_dir, exist_ok=True)
    diag_dir = os.path.join(OUT, "diag_r2")
    os.makedirs(diag_dir, exist_ok=True)
    want = sessions or list(S)
    alt_at = [0.10, 0.28, 0.46, 0.64, 0.82]
    for sk in want:
        d = S[sk]
        vid = d["video_id"]
        bgp = os.path.join(r"E://pingpong_data//platform//table_bg", "%d.jpg" % vid)
        sd = os.path.join(r"E://pingpong_data//_wb_036//server_out", sk)
        if not os.path.exists(bgp) or not os.path.isdir(sd):
            print("%-30s 没有背景帧或服务器输出，跳过" % sk)
            continue
        items = []
        W = H = None
        imgs = [("背景", cv2.imread(bgp))]
        vp = src.get(vid)
        if vp and os.path.exists(vp):
            imgs += _alt_frames(vp, alt_at)
        for name, im in imgs:
            jp = os.path.join(sd, name + ".json")
            npp = os.path.join(sd, name + ".npz")
            if not (os.path.exists(jp) and os.path.exists(npp)):
                continue
            meta = json.load(open(jp, encoding="utf-8"))
            if "masks" not in meta:
                continue
            z = np.load(npp)
            H, W = im.shape[:2]
            c2 = scale_cfg(dict(DEFAULT_CFG, **cfg_all.get("round2", {}).get("corner", {})), W, H)
            r = propose_image(im, z["depth"], None, c2, W, H)
            items.append((name, r))
        if not items:
            print("%-30s 没有可用图" % sk)
            continue
        # 合议（v5c 同款）
        quads, names = [], []
        for name, r in items:
            for t in r["tables"][:1]:
                quads.append(np.array(t["corners"]))
                names.append(name)
        res = {"session_key": sk, "video_id": vid, "cfg": "round2-A",
               "n_images": len(items)}
        if len(quads) >= 3:
            cl = _cluster_quads(quads, 60.0 * max(W, H) / 1920.0)
            big = cl[0]
            if len(big) >= 3:
                members = [quads[i] for i in big]
                med = min(members, key=lambda a: sum(_corner_set_dist(a, b) for b in members))
                res.update({"status": "提议",
                            "corners": [[float(x), float(y)] for x, y in G.ring(med)],
                            "n_agree": len(members), "confidence": "低"})
        if "status" not in res:
            res.update({"status": "标不了",
                        "reason": "6 张图里互相咬合的台 <3（每张的表数：%s）" %
                                  [len(r["tables"]) for _, r in items]})
        res["per_image"] = {name: {"n_seg": r["n_seg"], "n_cand": r["n_cand"],
                                   "n_tables": len(r["tables"]),
                                   "corners_top": r["corners_top"]}
                            for name, r in items}
        with open(os.path.join(out_dir, "A_%s.json" % sk), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("%-30s %-5s %s" % (sk, res["status"],
                                 res.get("reason", "n_agree=%s" % res.get("n_agree"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true", help="真实数据出 A 提议")
    ap.add_argument("--out_dir", default=os.path.join(OUT, "proposals_r2"))
    ap.add_argument("--sessions", nargs="*", default=[])
    a = ap.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if a.run:
        run_sessions(a.out_dir, [s for s in a.sessions if s] or None)


if __name__ == "__main__":
    main()
