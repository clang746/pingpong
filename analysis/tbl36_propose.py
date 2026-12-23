#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-036 第 4 步：从候选掩膜里挑出球台、拟四边形、定长边、打置信度。

**只用几何和深度**（不按颜色）。读的东西只有两样：
  - `sessions.json`（场次名、视频号、宽高）
  - 服务器跑出来的 `out/<场次>/<图>.json|npz`（候选掩膜的 RLE 和深度）
**不读库、不读真值**（grep 自查见 `tbl36_eval.py --self-test`）。

挑选顺序：
  1. 每块候选 → `tbl36_quad` 拟四边形（直线拟合 + 交点）；
  2. 长宽比、焦距比两项几何检查，明显不是一张台的直接淘汰；
  3. 深度平面检查：四边形内部拟合 `depth ≈ a·u + b·v + c`（透视下平面上反深度对图像坐标是线性的），
     看 R² 和残差 —— **只在候选区域内部拟合**，绕开"近处大脑袋把台面数值挤在一起"的问题；
  4. 近远方向：深度说最近的角，要和 PnP 相机几何算出来最近的角一致；
  5. 打分取最优，再用它的四边形照 028 的样式（中心 + 4 角收 20%）回 SAM 抠一轮（本轮不做，
     见结果文件"没做完"），最后定格。
6. 6 张图各出一份，报角点分散，作为一项置信度。

产物：`_wb_036\proposals\<场次>.json`
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tbl36_geom as G
import tbl36_quad as Q

OUT = r"E:\pingpong_data\_wb_036"
CFGP = os.path.join(OUT, "tbl36_cfg.json")


def load_cfg():
    return json.load(open(CFGP, encoding="utf-8"))


def _area_frac(m, W, H):
    a = G.rle_decode(m["rle"])
    return float(a.sum()) / (W * H), a


def _depth_plane(depth, quad, W, H):
    """四边形内部拟合 depth ≈ a·u + b·v + c。→ dict(R2, rel_res, grad_near_corner)"""
    dh, dw = depth.shape
    sx, sy = dw / W, dh / H
    q = np.asarray(quad, float) * [sx, sy]
    m = np.zeros((dh, dw), np.uint8)
    cv2.fillPoly(m, [q.astype(np.int32)], 1)
    ys, xs = np.where(m > 0)
    if len(xs) < 50:
        return {"ok": False}
    d = depth[ys, xs].astype(np.float32)
    A = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(np.float32)
    # 稳健一点：先最小二乘，去掉 3σ 外点再来一次
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    r = d - A @ coef
    keep = np.abs(r) < 3 * (np.std(r) + 1e-6)
    if keep.sum() > 50:
        coef, *_ = np.linalg.lstsq(A[keep], d[keep], rcond=None)
        r = d - A[keep] @ coef if False else d - A @ coef
    ss_res = float(np.sum(r ** 2))
    ss_tot = float(np.sum((d - d.mean()) ** 2)) + 1e-9
    rng = float(np.percentile(d, 95) - np.percentile(d, 5)) + 1e-6
    return {"ok": True, "R2": float(1 - ss_res / ss_tot),
            "rel_res": float(np.median(np.abs(r)) / rng),
            "coef": [float(c) for c in coef]}


def _near_corner_by_depth(coef, quad):
    """把四个角代进深度平面，值最大的那个 = 最近的角。"""
    a, b, c = coef
    vals = [a * p[0] + b * p[1] + c for p in quad]
    return int(np.argmax(vals))


def _near_corner_by_pnp(quad, W, H, long_edge):
    q = G.ring(quad)
    a, f = G.aspect_focal(q, W, H)
    if a is None:
        return None
    K = G.K_of(f, W, H)
    pose = G.pose_of(q, K, long_edge == "01")
    if pose is None:
        return None
    cam = pose["cam"]
    d = [float(np.linalg.norm(np.array([p[0], p[1], 0.0]) - cam)) for p in q]
    return int(np.argmin(d))


def _edge_steps(quad, depth, W, H):
    """台面四边外侧的深度台阶。台面比地面高 0.76 m：沿任一条边往外挪一点，
    反深度都该**变小**（更远）。地板块四边外侧还是地板，台阶≈0。

    → list[4]：每条边 median(外) − median(内)；没有样本的边是 None。
    """
    dh, dw = np.asarray(depth).shape[:2]
    sx, sy = dw / W, dh / H
    q = np.asarray(quad, float) * [sx, sy]
    cen = q.mean(axis=0)
    steps = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        L = float(np.linalg.norm(b - a)) + 1e-9
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        mid = (a + b) / 2
        if np.dot(mid + n - cen, mid + n - cen) < np.dot(mid - n - cen, mid - n - cen):
            n = -n                       # n 指向外侧
        ins, outs = [], []
        for t in np.linspace(0.15, 0.85, 15):
            p = a + (b - a) * t
            for o in (0.012 * L, 0.025 * L):
                xi, yi = int((p - n * o)[0]), int((p - n * o)[1])
                xo, yo = int((p + n * o)[0]), int((p + n * o)[1])
                if 0 <= xi < dw and 0 <= yi < dh and depth[yi, xi] > 0:
                    ins.append(float(depth[yi, xi]))
                if 0 <= xo < dw and 0 <= yo < dh and depth[yo, xo] > 0:
                    outs.append(float(depth[yi * 0 + yo, xo]))
        if len(ins) >= 6 and len(outs) >= 6:
            steps.append(float(np.median(outs) - np.median(ins)))
        else:
            steps.append(None)
    return steps


def _border_frac(quad, W, H, margin=0.02):
    """四边形周长里贴着画面边缘的比例。台面是"画里的一块"，不该有一半边贴边。"""
    q = np.asarray(quad, float)
    mx, my = margin * W, margin * H
    tot = 0.0
    on = 0.0
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        L = float(np.linalg.norm(b - a))
        tot += L
        ts = np.linspace(0, 1, 25)
        pts = a + (b - a) * ts[:, None]
        near = ((pts[:, 0] < mx) | (pts[:, 0] > W - mx) |
                (pts[:, 1] < my) | (pts[:, 1] > H - my))
        on += L * float(near.mean())
    return on / max(tot, 1e-6)


def _poly_area(p):
    x = np.asarray(p)[:, 0]
    y = np.asarray(p)[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def score_candidate(mask, depth, W, H, cfg, sam_score=0.0):
    """一块候选（uint8 掩膜）→ dict（含否决理由）。"""
    frac = float(mask.sum()) / (W * H)
    if frac < cfg["min_area_frac"]:
        return {"ok": False, "why": "面积太小"}
    # 深度平面内点把台面从桌腿/球网里剥出来（v4 新增；没有深度就退回旧路径）
    tr = Q.table_region_by_depth(mask, depth, W, H, cfg) if depth is not None \
        else {"ok": False, "reason": "没有深度"}
    if tr["ok"]:
        mask_use = tr["mask"]
        pts_use = tr["points"]
        init_lines = tr["init_lines"]
        cfg2 = dict(cfg, support_band=tr["support_band"])
        plane_inlier = tr["inlier_frac"]
        rms_ext = tr["rms"]
    else:
        mask_use, pts_use, init_lines, cfg2 = mask, None, None, cfg
        plane_inlier, rms_ext = 0.0, None
    q = Q.quad_from_mask(mask_use, W, H, cfg2, white_img=None,
                         pts_override=pts_use, init_lines=init_lines)
    if not q["ok"]:
        return {"ok": False, "why": q["reason"]}
    out = {"ok": True, "frac": frac, "quad": q, "sam_score": sam_score,
           "plane_inlier": plane_inlier}
    # 台面在画面里是一大块：精修后区域太小（<2%）的多半是窗框/标牌这类小矩形
    frac_use = float(mask_use.sum()) / (W * H)
    out["frac_use"] = frac_use
    if frac_use < cfg.get("size_lo", 0.02):
        out["ok"] = False
        out["why"] = "台面区域只占画面 %.1f%%，太小" % (100 * frac_use)
        return out
    # 拟出的四边形要罩得住台面：面积对不上说明线拟到了别的东西上
    cons = _poly_area(q["corners"]) / max(float(mask_use.sum()), 1.0)
    out["quad_area_consistency"] = float(cons)
    if not (cfg.get("quad_area_lo", 0.70) <= cons <= cfg.get("quad_area_hi", 1.20)):
        out["ok"] = False
        out["why"] = "四边形面积和台面区域差 %.0f%%" % (100 * abs(cons - 1))
        return out
    # 贴在画面边缘的大块（墙、地板）不是球台：周长里 >45% 贴边就淘汰
    bf = _border_frac(q["corners"], W, H)
    out["border_frac"] = bf
    if bf > cfg.get("border_max", 0.45):
        out["ok"] = False
        out["why"] = "%.0f%% 的边贴着画面边缘（多半是墙/地板）" % (100 * bf)
        return out
    a, f = q.get("aspect"), q.get("focal")
    if a is not None:
        # 角序决定哪条边当"长边"：a 或 1/a 都可能。倒数分支要拿 1/a 去比，
        # 不是拿 a 去比 1/T（v5 修：旧式 |a-1/T|/T 会让 a≈0.86、0.55 的垃圾过关）
        rel = min(abs(a - cfg["aspect_target"]),
                  abs(1.0 / a - cfg["aspect_target"])) / cfg["aspect_target"]
        out["aspect_rel_err"] = float(rel)
        if rel > cfg["aspect_tol"]:
            out["ok"] = False
            out["why"] = "长宽比 %.2f 偏离 1.80" % a
            return out
        if f is not None:
            fl = f / max(W, H)
            out["focal_long"] = float(fl)
            if not (cfg["focal_long_min"] <= fl <= cfg["focal_long_max"]):
                out["ok"] = False
                out["why"] = "焦距比 %.2f 不合理" % fl
                return out
    # 深度台阶：≥ step_min_edges 条边「外侧更远」才算台面（v5 新增）
    if depth is not None:
        st = _edge_steps(q["corners"], depth, W, H)
        rng = float(np.percentile(depth, 99) - np.percentile(depth, 1)) + 1e-9
        thr = cfg.get("step_min_frac", 0.015) * rng
        neg = sum(1 for x in st if x is not None and x < -thr)
        out["edge_steps"] = [None if x is None else round(x, 1) for x in st]
        out["n_step_neg"] = neg
        if neg < cfg.get("step_min_edges", 2):
            out["ok"] = False
            out["why"] = "四边外侧的深度台阶只有 %d 条成立（%s），不像立在地面上的台面" % (neg, out["edge_steps"])
            return out
    out["supports"] = q["supports"]
    out["rms"] = float(np.nanmean(rms_ext if rms_ext is not None else q["rms"]))
    dp = _depth_plane(depth, q["corners"], W, H)
    out["depth"] = dp
    # 长边
    pp = G.pnp_pair(q["corners"], W, H)
    out["pnp"] = pp
    out["long_edge"] = pp.get("long_edge") if pp.get("valid") else None
    out["ratio"] = pp.get("ratio") if pp.get("valid") else None
    if dp.get("ok") and out["long_edge"]:
        nd = _near_corner_by_depth(dp["coef"], G.ring(q["corners"]))
        npn = _near_corner_by_pnp(q["corners"], W, H, out["long_edge"])
        out["near_agree"] = (nd == npn) if npn is not None else None
    # 打分（越小越好）
    s = 0.0
    s += 3.0 * out.get("aspect_rel_err", 0.12)   # aspect 测不出(None)只轻罚
    s += 1.0 * (1.0 - min(q["supports"]))
    s += 1.0 * (1.0 - dp.get("R2", 0.0)) if dp.get("ok") else 1.0
    s += 0.5 * min(out["rms"] / 3.0, 1.0)
    s += 1.0 * (1.0 - min(frac_use / 0.25, 1.0))      # 大块的优先（台面就该大）
    s += 1.0 * min(bf / 0.45, 1.0)
    s += 1.5 * (1.0 - plane_inlier)                    # 平面内点占比高的优先
    if out.get("n_step_neg") is not None:
        s += 0.6 * max(0, 4 - out["n_step_neg"]) / 4.0  # 台阶边数越多越像台
    if out.get("near_agree") is False:
        s += 0.5
    out["score"] = float(s)
    return out


def decide(cands, W, H, cfg, spread=None):
    """从所有候选里定一个结论 + 置信度。"""
    ok = [c for c in cands if c.get("ok")]
    if not ok:
        return {"status": "标不了", "reason": "没有球台",
                "why": [c.get("why") for c in cands][:6]}
    best = min(ok, key=lambda c: c["score"])
    q = best["quad"]
    sup = best["supports"]
    low_edges = int(sum(1 for s in sup if s < cfg["support_min"]))
    reasons = []
    if q.get("out_of_frame", 0) > 0:
        return {"status": "标不了", "reason": "没拍全", "best": best}
    if low_edges >= 2:
        return {"status": "标不了", "reason": "台角被挡", "best": best}
    conf = "中"
    if low_edges == 1:
        conf = "低"
        reasons.append("有一条边支持比例只有 %.2f" % min(sup))
    dp = best.get("depth") or {}
    if not dp.get("ok") or dp.get("R2", 0) < cfg["depth_r2_min"]:
        conf = "低"
        reasons.append("深度平面 R²=%.2f 偏低" % dp.get("R2", 0))
    if spread is not None and spread > cfg["spread_hi"]:
        conf = "低"
        reasons.append("6 张图的角分散 %.1f px@1920" % spread)
    if best.get("ratio") is not None and best["ratio"] < cfg["long_edge_ratio_min"]:
        conf = "低"
        reasons.append("两种长边假设分不开（残差比 %.2f）" % best["ratio"])
    if best.get("near_agree") is False:
        conf = "低"
        reasons.append("深度说的近边和相机几何说的不一致")
    if conf != "低":
        good = (best.get("aspect_rel_err", 1) < cfg["hi_aspect"] and
                min(sup) > cfg["hi_support"] and
                dp.get("R2", 0) > cfg["hi_depth_r2"] and
                (spread is None or spread < cfg["spread_lo"]) and
                (best.get("ratio") or 0) > cfg["hi_long_ratio"])
        conf = "高" if good else "中"
        if conf == "高":
            reasons.append("长宽比 %.2f、四边支持 %s、深度 R² %.3f 都过"
                           % (best["quad"]["aspect"], np.round(sup, 2).tolist(),
                              dp.get("R2", 0)))
        else:
            reasons.append("几何检查通过但有一项不够硬")
    return {"status": "提议", "confidence": conf, "best": best, "reasons": reasons}


def _cluster_quads(quads, tol):
    """把多张图的四角按两两最大角距聚成簇。→ list[list[idx]]（按簇大小排序）"""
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


def one_session(sk, items, cfg, W, H, video_id):
    """items: [(图名, cands, depth)]。用「背景」那张定稿，其余算分散。

    v5 加「多帧合议」：背景帧没选出时，看其余 5 张——若 ≥3 张的四边形
    互相差 < spread_hi，取这个簇的中位数当提议（置信度一律「低」）；
    否则老实「标不了」。
    """
    per = {}
    for name, cands, depth in items:
        per[name] = decide(cands, W, H, cfg)
    bg = per.get("背景") or next(iter(per.values()))
    res = {"session_key": sk, "video_id": video_id, "W": W, "H": H,
           "image": "背景", "ref_t": None, "mode": "auto",
           "cfg_version": cfg.get("version"), "code_commit": None}
    if bg["status"] == "标不了":
        # 多帧合议
        good = [(n, per[n]["best"]["quad"]["corners"], per[n])
                for n, r in per.items()
                if n != "背景" and r.get("status") == "提议"]
        if len(good) >= 3:
            qs = [np.asarray(g[1], float) for g in good]
            clusters = _cluster_quads(qs, cfg["spread_hi"])
            big = clusters[0]
            if len(big) >= 3:
                members = [qs[i] for i in big]
                # 中位数四边形：每个角取簇内到其余角距离和最小的那个
                med = min(members, key=lambda a: sum(
                    _corner_set_dist(a, b) for b in members))
                sp = max(_corner_set_dist(med, b) for b in members)
                res.update({
                    "status": "提议", "image": "多帧合议(%d张)" % len(members),
                    "corners": [[float(x), float(y)] for x, y in G.ring(med)],
                    "long_edge": None, "confidence": "低",
                    "reasons": ["背景帧没选出候选（%s）；其余 5 张里 %d 张一致，"
                                "取中位数四边形" % (bg.get("reason", ""), len(members)),
                                "合议内最大角差 %.1f px@1920" % G.px_at_1920(sp, W, H)],
                    "checks": {"合议张数": len(members),
                               "合议最大角差px1920": round(G.px_at_1920(sp, W, H), 1),
                               "候选数": len(items[0][1]) if items else 0}})
                return res
        # 合议也不成：把落选原因的分布带给用户
        from collections import Counter
        cnt = Counter(str(c.get("why"))[:40] for n, cands, _ in items
                      for c in cands if not c.get("ok"))
        top = "；".join("%s×%d" % (w, n) for w, n in cnt.most_common(3))
        res.update({"status": "标不了", "unusable_reason": bg.get("reason", "没有球台"),
                    "corners": None, "confidence": "标不了",
                    "reasons": ["6 张图都没有过得了几何检查的台面候选；主要落选原因：" + top]})
        res["checks"] = {"candidates": len(items[0][1]) if items else 0}
        return res
    best = bg["best"]
    q = np.array(best["quad"]["corners"], float)
    # 6 张图的分散
    spreads = []
    for name, (cands, _depth) in [(n, (c, d)) for n, c, d in items if n != "背景"]:
        rn = per.get(name, {})
        if rn.get("status") == "提议":
            qo = np.array(rn["best"]["quad"]["corners"], float)
            d = _corner_set_dist(q, qo)
            spreads.append(G.px_at_1920(d, W, H))
    spread = max(spreads) if spreads else None
    conf = bg.get("confidence", "中")
    # v5c：分散大不再一票标不了 —— 固定机位下台面不动，但 SAM 在不同图里
    # 会切出不同的块。改用「合议」：≥3 张图的四边形互相咬合（簇容差
    # cluster_tol）就出中位数提议；只有合议也不成才标不了。
    cluster_tol = cfg.get("cluster_tol", 60.0)
    if spread is not None and spread > cfg["spread_hi"]:
        quads = [np.array(best["quad"]["corners"], float)]
        for name, (cands, _depth) in [(n, (c, d)) for n, c, d in items if n != "背景"]:
            rn = per.get(name, {})
            if rn.get("status") == "提议":
                quads.append(np.array(rn["best"]["quad"]["corners"], float))
        clusters = _cluster_quads(quads, cluster_tol)
        big = clusters[0] if clusters else []
        if len(big) >= 3:
            members = [quads[i] for i in big]
            med = min(members, key=lambda a: sum(
                _corner_set_dist(a, b) for b in members))
            sp = max(_corner_set_dist(med, b) for b in members)
            res = {"session_key": sk, "video_id": video_id, "W": W, "H": H,
                   "image": "多帧合议(%d张)" % len(members), "ref_t": None,
                   "mode": "auto", "cfg_version": cfg.get("version"),
                   "code_commit": None, "status": "提议",
                   "unusable_reason": None,
                   "corners": [[float(x), float(y)] for x, y in G.ring(med)],
                   "long_edge": best.get("long_edge") if len(big) == len(quads) else None,
                   "confidence": "中" if (len(big) >= 4 and sp <= cfg["spread_hi"]) else "低",
                   "reasons": ["6 张图的赢家分散 %.0f px@1920，但 %d 张互相咬合"
                               "（簇容差 %.0f px），取中位数四边形" % (spread, len(members), cluster_tol),
                               "合议内最大角差 %.1f px@1920" % G.px_at_1920(sp, W, H)]
                              + bg.get("reasons", [])[:1],
                   "checks": {"合议张数": len(members), "赢家总数": len(quads),
                              "合议最大角差px1920": round(G.px_at_1920(sp, W, H), 1),
                              "6帧分散px1920": round(spread, 1),
                              "候选数": len(items[0][1]) if items else 0}}
            return res
        return {"session_key": sk, "video_id": video_id, "W": W, "H": H,
                "image": "背景", "ref_t": None, "mode": "auto",
                "cfg_version": cfg.get("version"), "code_commit": None,
                "status": "标不了", "unusable_reason":
                    "6 张图角点分散 %.0f px@1920，且没有 ≥3 张互相咬合" % spread,
                "corners": None, "confidence": "标不了",
                "reasons": bg.get("reasons", []),
                "checks": {"6帧分散px1920": round(spread, 1),
                           "候选数": len(items[0][1]) if items else 0}}
    res.update({"status": "提议", "unusable_reason": None,
                "corners": [[float(x), float(y)] for x, y in G.ring(q)],
                "long_edge": best.get("long_edge"),
                "confidence": conf, "reasons": bg.get("reasons", []),
                "checks": {
                    "候选数": len(items[0][1]) if items else 0,
                    "面积占比": round(best["frac"], 4),
                    "长宽比": None if best["quad"].get("aspect") is None else round(best["quad"]["aspect"], 3),
                    "长宽比相对误差": round(best.get("aspect_rel_err", -1), 3),
                    "焦距比": round(best.get("focal_long", -1), 3),
                    "边支持": [round(s, 2) for s in best["supports"]],
                    "边拟合rms": round(best["rms"], 2),
                    "深度R2": round((best.get("depth") or {}).get("R2", -1), 3),
                    "深度相对残差": round((best.get("depth") or {}).get("rel_res", -1), 4),
                    "近远一致": best.get("near_agree"),
                    "长边残差比": None if best.get("ratio") is None else round(best["ratio"], 2),
                    "6帧分散px1920": None if spread is None else round(spread, 1),
                    "SAM分数": round(best.get("sam_score", 0), 3),
                    "代理指标": "以上都是「像一张台」的代理，不是角点准不准"}})
    return res


def _corner_set_dist(a, b):
    """两套四角按 8 种对应取最小，返回每对角距离的最大值。"""
    best = 1e9
    for s in range(4):
        c = np.roll(a, s, axis=0)
        for rev in (False, True):
            cc = c[::-1] if rev else c
            best = min(best, float(np.linalg.norm(cc - b, axis=1).max()))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=r"E:\pingpong_data\_wb_036\server_out")
    ap.add_argument("--sessions", nargs="*", default=[])
    a = ap.parse_args()
    cfg_all = load_cfg()
    cfg = dict(cfg_all.get("quad", {}), **cfg_all.get("propose", {}))
    cfg["version"] = cfg_all.get("version")
    sessions = json.load(open(os.path.join(OUT, "sessions.json"), encoding="utf-8"))
    props = os.path.join(OUT, "proposals")
    os.makedirs(props, exist_ok=True)
    want = list(a.sessions) or list(sessions)
    n_ok = 0
    for sk in want:
        d = sessions[sk]
        sd = os.path.join(a.out_dir, sk)
        if not os.path.isdir(sd):
            print("%-30s 没有服务器输出，跳过" % sk)
            continue
        items = []
        W = H = None
        for name in ["背景", "备用1", "备用2", "备用3", "备用4", "备用5"]:
            jp = os.path.join(sd, name + ".json")
            npp = os.path.join(sd, name + ".npz")
            if not (os.path.exists(jp) and os.path.exists(npp)):
                continue
            meta = json.load(open(jp, encoding="utf-8"))
            if "masks" not in meta:
                continue
            z = np.load(npp)
            depth = z["depth"]
            W, H = int(meta["W"]), int(meta["H"])
            arrs = [(G.rle_decode(m["rle"]), m.get("score", 0.0))
                    for m in meta["masks"]]
            cands = [score_candidate(mk, depth, W, H, cfg, sc)
                     for mk, sc in arrs]
            # SAM 常把台面沿球网切成两半：半张台长宽比 0.9 必落选。
            # 相邻两块两两合并（bbox 外扩 1.5% 有交集才算相邻）也当候选。
            pad = 0.015 * max(W, H)
            big = []
            for mk, sc in arrs:
                n = int(mk.sum())
                if n < cfg.get("union_min_frac", 0.02) * W * H:
                    continue
                yi, xi = np.where(mk > 0)
                big.append((mk, sc, xi.min(), yi.min(), xi.max(), yi.max()))
            for i in range(len(big)):
                for j in range(i + 1, len(big)):
                    ai, _, ax0, ay0, ax1, ay1 = big[i]
                    aj, _, bx0, by0, bx1, by1 = big[j]
                    if (ax0 > bx1 + pad or bx0 > ax1 + pad or
                            ay0 > by1 + pad or by0 > ay1 + pad):
                        continue
                    # 收紧配对（提速）：并起来的面积别超过画面的 40%（台面没这么大），
                    # 两个框的交集要有小框面积的 15% 以上（沿网切开的两半贴得很近）
                    area_i = (ax1 - ax0) * (ay1 - ay0)
                    area_j = (bx1 - bx0) * (by1 - by0)
                    ox = min(ax1, bx1) - max(ax0, bx0)
                    oy = min(ay1, by1) - max(ay0, by0)
                    if ox <= 0 or oy <= 0:
                        continue
                    inter = ox * oy
                    if inter < 0.15 * min(area_i, area_j):
                        continue
                    if (ai.sum() + aj.sum()) > 0.40 * W * H:
                        continue
                    u = ((ai | aj) > 0).astype(np.uint8)
                    c = score_candidate(u, depth, W, H, cfg,
                                        max(big[i][1], big[j][1]))
                    c["pair_union"] = True
                    cands.append(c)
            items.append((name, cands, depth))
        if not items:
            print("%-30s 没有可用数据" % sk)
            continue
        res = one_session(sk, items, cfg, W, H, d["video_id"])
        res["bg_source"] = "本机原图" if os.path.exists(
            os.path.join(r"E:\pingpong_data\platform\table_bg", "%d.jpg" % d["video_id"])) else "服务器现合成"
        with open(os.path.join(props, "%s.json" % sk), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        n_ok += 1
        print("%-30s %-4s %-4s %s" % (sk, res["status"], res.get("confidence", ""),
                                      "；".join(res.get("reasons", [])[:1])))
    print("\n写出 %d 个提议到 %s" % (n_ok, props))


if __name__ == "__main__":
    main()
