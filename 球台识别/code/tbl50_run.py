# -*- coding: utf-8 -*-
"""任务-050 第 3 步（本机）：新粗定位模型 → 掩膜 → 044 路线 I 的几何链路 → 四角初值。

链路（都在本机，画面一帧都不出去）：
  1. 我们的场次帧（≤960 宽，044 的 load_grays）→ 模型出台面可见掩膜；
  2. 掩膜 → 路线 I 的几何机器（approxPolyDP 初值 + 模型驱动配准 + 沿光轴尺度扫描），
     几何代码从 tbl44_sampose.py 原样抄（quad_to_pose / scale_sweep / fit_one），
     **只改一件事：候选打分不用真值**（044 用了 corner_err 当平手判据，050 是零人工链路，
     改成 白线证据 white_score）；
  3. 输出每场次一个四角初值 → 交给 tbl50_eval.py 统一跑精配准和门控。

用法（本机，GPU 锁）：
  KMP_DUPLICATE_LIB_OK=TRUE python analysis/tbl50_run.py --model <weights.pt> --tag model
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = r"E:/乒乓球动作识别"
for p in (MAIN + "/analysis", MAIN + "/backend", os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gpu_lock  # noqa: E402
import tbl44_geom as G      # noqa: E402
import tbl44_maskfit as MF  # noqa: E402
import tbl44_maskline as ML  # noqa: E402
import tbl44_sam2 as S2     # noqa: E402
from tbl44_posegrid import load_grays  # noqa: E402

OUT50 = DATA_ROOT + "/_wb_050"
IN_H, IN_W = 360, 640


def quad_to_pose(q, W, H):
    """从 044 tbl44_sampose.py 原样抄。"""
    best = None
    f0 = G.focal_from_quad(q, W, H)
    fl = ([f0] if f0 else []) + [0.55 * max(W, H), 0.75 * max(W, H), 1.0 * max(W, H),
                                 1.3 * max(W, H), 1.75 * max(W, H), 2.3 * max(W, H)]
    for f_try in fl:
        cs = G.pose_candidates(q, f_try, W, H, G.L_TABLE, G.W_TABLE, top_n=1)
        if not cs or not np.isfinite(cs[0]["rms"]):
            continue
        if best is None or cs[0]["rms"] < best[0]:
            best = (float(cs[0]["rms"]), dict(rvec=cs[0]["rvec"], tvec=cs[0]["tvec"]), f_try)
    return best


def scale_sweep(pose, f, mk, W, H, lo=0.80, hi=1.22, n=43):
    """从 044 tbl44_sampose.py 原样抄：沿光轴扫尺度，四边形 vs 掩膜 IoU 选优。"""
    best = None
    t0 = np.asarray(pose["tvec"], float).copy()
    for sc in np.linspace(lo, hi, n):
        t = t0.copy()
        t[2] += (1.0 - sc) * abs(t0[2])
        if t[2] <= 0.05:
            continue
        q = G.quad_from_pose(dict(rvec=pose["rvec"], tvec=t), f, W, H)
        iou = ML.quad_fill(q, mk)
        if best is None or iou > best[0]:
            best = (iou, q, dict(rvec=pose["rvec"], tvec=t), sc)
    return best


def fit_one(bgr, gray, mask, W, H):
    """从 044 tbl44_sampose.py 原样抄：多边形初值 + 模型驱动配准。"""
    out = []
    r = S2.quad_poly(mask)
    if r is not None:
        iou0, q0 = r
        out.append(("poly", q0, iou0))
    mk2 = ML.strip_legs(mask, k_frac=0.012)
    pts = MF.mask_edge_points(mk2, n=320)
    if pts is None:
        return out
    seeds = [q for _, q, _ in out]
    if not seeds:
        cnts, _ = cv2.findContours(mk2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return out
        rect = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
        import tbl44_index as IDX
        seeds = [IDX.canon(cv2.boxPoints(rect))]
    for q_s in seeds:
        b = quad_to_pose(q_s, W, H)
        if b is None:
            continue
        _, pose0, f0 = b
        for fix in (True, False):
            pose, f, info = MF.fit_pose_to_mask(pts, f0, W, H, pose0, fix_f=fix)
            q = G.quad_from_pose(pose, f, W, H)
            iou = ML.quad_fill(q, mk2)
            cov = ML.quad_cover(q, mk2)
            out.append(("fit%d" % int(fix), q, iou, f, info, cov))
            sw = scale_sweep(pose, f, mk2, W, H)
            if sw is not None:
                iou2, q2, pose2, sc2 = sw
                iou1 = ML.quad_fill(q2, mk2)
                cov1 = ML.quad_cover(q2, mk2)
                out.append(("fit%d+s%.2f" % (int(fix), sc2), q2, iou1, f,
                            dict(med=info["med"], cost=info["cost"]), cov1))
    return out


def _forward_mask(model, bgr, dev):
    """单次前向：letterbox（竖屏用竖版画布）→ 概率图 → 回原尺寸。"""
    H, W = bgr.shape[:2]
    portrait = H > W
    cw, ch = (IN_W, IN_H) if not portrait else (IN_H, IN_W)
    s = min(cw / W, ch / H)
    nw, nh = int(round(W * s)), int(round(H * s))
    canvas = np.zeros((ch, cw, 3), np.uint8)
    im = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = (cw - nw) // 2, (ch - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = im
    x = torch.from_numpy(canvas[:, :, ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    with torch.no_grad():
        logit = model(x.to(dev))
    logit = torch.nn.functional.interpolate(logit, size=(ch, cw), mode="bilinear",
                                            align_corners=False)
    prob = torch.sigmoid(logit)[0, 0].cpu().numpy()
    prob = prob[y0:y0 + nh, x0:x0 + nw]
    return cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR)


def _tta_prob(model, bgr, dev):
    """水平翻转两个视角的概率图取平均（不改权重，纯推理端稳一手）。
    注：1.25× 整图缩放那个视角是无效的——letterbox 之后和原图同一个画面，白算一遍。"""
    probs = [_forward_mask(model, bgr, dev)]
    probs.append(_forward_mask(model, bgr[:, ::-1], dev)[:, ::-1])
    return np.mean(probs, axis=0)


def model_mask(model, bgr, dev, zoom=True, tta=True):
    """bgr(≤960 宽) → 台面可见掩膜(uint8, 原尺寸)。

    两段式放大镜只在**救场模式**下启用：第一段掩膜基本为空（<0.05%，真正没分出来）时，
    裁出 bbox 外扩 45% 再分一次。第二轮实测：0.6% 的阈值会把「弱但真实」的掩膜冲掉
    （lessons__023/students__001/school_team 四场因此变无四角，阈值收紧后全部恢复）。"""
    prob = _tta_prob(model, bgr, dev) if tta else _forward_mask(model, bgr, dev)
    H, W = bgr.shape[:2]
    mk1 = (prob > 0.5).astype(np.uint8)
    frac = float(mk1.mean())
    need_zoom = zoom and (frac < 0.0005)
    if need_zoom:
        n, lab = cv2.connectedComponents(mk1, connectivity=8)
        if n > 1:
            areas = [(int((lab == i).sum()), i) for i in range(1, n)]
            areas.sort(reverse=True)
            big = (lab == areas[0][1]).astype(np.uint8)
        else:
            big = mk1
        ys, xs = np.where(big > 0)
        if len(xs) > 100:
            bw, bh = int(xs.max() - xs.min()), int(ys.max() - ys.min())
            margin = int(0.45 * max(bw, bh)) + 8
            x0, x1 = max(0, int(xs.min()) - margin), min(W, int(xs.max()) + margin)
            y0, y1 = max(0, int(ys.min()) - margin), min(H, int(ys.max()) + margin)
            if (x1 - x0) * (y1 - y0) < 0.75 * W * H:
                crop = bgr[y0:y1, x0:x1]
                pc = _tta_prob(model, crop, dev) if tta else _forward_mask(model, crop, dev)
                prob = prob.copy()
                prob[y0:y1, x0:x1] = pc
    return (prob > 0.5).astype(np.uint8)


def clean_mask(mk, keep_ratio=0.15):
    n, lab = cv2.connectedComponents(mk, connectivity=8)
    if n <= 2:
        return mk
    areas = [(int((lab == i).sum()), i) for i in range(1, n)]
    areas.sort(reverse=True)
    keep = [i for a, i in areas if a >= keep_ratio * areas[0][0]]
    return np.isin(lab, keep).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--session", nargs="*", default=None)
    ap.add_argument("--zoom", type=int, default=1, help="1=两段式放大（第二轮）")
    ap.add_argument("--tta", type=int, default=1, help="1=翻转+1.25x 多视角平均")
    ap.add_argument("--device", default="cuda", help="cuda / cpu（本机内存紧时用 cpu）")
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    from tbl50_net import UNet34
    dev = a.device if a.device else ("cuda" if torch.cuda.is_available() else "cpu")
    # 权重里带不带 g1..g4（注意力门）自动识别——第二轮是 attention 版
    sd = torch.load(a.model, map_location=dev, weights_only=True)
    attn = any(k.startswith("g1.") for k in sd)
    model = UNet34(attn=attn).to(dev).eval()
    model.load_state_dict(sd)
    print("模型 attention=%s" % attn, flush=True)
    idx = json.load(open(DATA_ROOT + "/_wb_044/tbl44_index.json", encoding="utf-8"))
    sks = a.session or sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    print("%-26s %6s %6s %6s %8s" % ("场次", "掩膜%", "候选", "白线", "方式"), flush=True)
    with gpu_lock.hold("tbl50_run"):
        for sk in sks:
            gs = load_grays(sk, 5)
            if not gs:
                rows.append(dict(sk=sk, ok=False, reason="无帧"))
                print("%-26s 无帧" % sk)
                continue
            H, W = gs[0].shape
            bgr = cv2.cvtColor(gs[0], cv2.COLOR_GRAY2BGR)
            gray = gs[0]
            mk = model_mask(model, bgr, dev, zoom=bool(a.zoom), tta=bool(a.tta))
            mk = clean_mask(mk)
            frac = float(mk.mean())
            if frac > 0.45:
                rows.append(dict(sk=sk, ok=False, reason="模型掩膜占画面过大，输出异常",
                                 mask_frac=frac, W=W, H=H))
                print("%-26s %6.3f 异常（>45%）" % (sk, frac))
                continue
            od = os.path.join(OUT50, "prob")
            os.makedirs(od, exist_ok=True)
            G.imwrite_safe(os.path.join(od, G.dir_of(sk) + ".png"), (mk * 255), 90)
            cands = fit_one(bgr, gray, mk, W, H) if frac > 0.002 else []
            if not cands:
                rows.append(dict(sk=sk, ok=False, reason="模型掩膜出不了四边形",
                                 mask_frac=frac, W=W, H=H))
                print("%-26s %6.3f 候选 0" % (sk, frac))
                continue
            # 打分不用真值：掩膜 IoU + 覆盖 + 白线证据
            best = None
            for c in cands:
                q = c[1]
                iou = c[2]
                cov = c[5] if len(c) > 5 else 1.0
                ws = G.white_score(gray, q)
                sc = iou + 0.3 * cov + 0.4 * float(ws)
                if best is None or sc > best[0]:
                    best = (sc, c, ws)
            how, q, iou, f0 = best[1][0], best[1][1], best[1][2], (best[1][3] if len(best[1]) > 3 else None)
            rows.append(dict(sk=sk, ok=True, W=W, H=H, mask_frac=frac, how=how,
                             iou_mask=float(iou), white=float(best[2]),
                             quad=q.tolist(), f=(None if f0 is None else float(f0)),
                             n_cand=len(cands)))
            print("%-26s %6.3f %6d %6.2f %8s" % (sk, frac, len(cands), best[2], how),
                  flush=True)
    od = os.path.join(OUT50, "eval")
    os.makedirs(od, exist_ok=True)
    pj = os.path.join(od, "quads_%s.json" % a.tag)
    json.dump(rows, open(pj, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_ok = sum(1 for r in rows if r.get("ok"))
    print("RUN_OK %d/%d → %s" % (n_ok, len(rows), pj))


if __name__ == "__main__":
    main()
