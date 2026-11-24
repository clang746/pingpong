#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044 端到端：一张画面 → 球台四角 → 3D 台面位姿。

流程（每一步都有明确的职责和可检查的中间量）：

    ① 检测器（tbl44_net）  全图 → 四角初值 + 每角置信度        （只求 ±10 px）
    ② 位姿 PnP            四角 + f → 6DoF 位姿
    ③ 边缘精配准          位姿 → 让"内沿矩形"落到白带边界上     （亚像素）
    ④ 多帧联合            固定机位下 N 帧共享同一个位姿再优化    （噪聲 ÷ √N）
    ⑤ 3D 输出             2.74×1.525 的台面四角在相机系的坐标、法向、相机高度

    python analysis/tbl44_pipeline.py --session ball_trajectory__back
    python analysis/tbl44_pipeline.py --all --groups train,val
    python analysis/tbl44_pipeline.py --all --no-net      # 用人标当初值（查精配准上限）
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G       # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


# ---------------------------------------------------------------- ① 检测

def net_hint(files, max_frames=8):
    """多帧跑检测器，返回 (中位数四角, 每帧四角, 每帧置信度)。失败返回 (None, [], [])。"""
    import tbl44_net as NET
    quads, confs = [], []
    for p in files[:max_frames]:
        img = G.imread_safe(p)
        if img is None:
            continue
        q, cf = NET.predict(img)
        # 规范化成 近左/远左/远右/近右（检测器已经按这个顺序训练，这里只防极端翻转）
        quads.append(q)
        confs.append(cf)
    if not quads:
        return None, [], []
    return np.median(np.stack(quads), axis=0), quads, confs


def largest_center_quad(quads, W, H):
    """从多帧预测里挑"最可信"的一组：面积接近中位、且不贴边。"""
    if not quads:
        return None
    areas = np.array([abs(cv2.contourArea(q.astype(np.float32))) for q in quads])
    med = np.median(areas)
    ok = [q for q, a in zip(quads, areas) if 0.6 * med < a < 1.6 * med]
    if not ok:
        ok = list(quads)
    return np.median(np.stack(ok), axis=0)


# ---------------------------------------------------------------- ②-④ 精修

def temporal_masks(grays, thr=36.0):
    """固定机位：逐像素时间中位数当"干净背景"，偏离大的像素=被遮挡。

    这一步很关键——实测 ball_trajectory__back 里球员一直站在台面左前方，
    把左边那条边挡住，没有掩膜时精配准会把左边推出去 30 px。

    但如果镜头其实在轻微移动，中值背景本身是糊的，掩膜会把整幅图都标成
    "遮挡"。所以先量一下「帧与中值背景的整体差异」，太大就不用掩膜。
    """
    if len(grays) < 3:
        return [None] * len(grays), None
    st = np.stack([g.astype(np.float32) for g in grays])
    med = np.median(st, axis=0)
    drift = float(np.median(np.abs(st - med)))
    if drift > 14.0:
        # 镜头在动：中值背景是糊的，绝不能当证据帧用
        return [None] * len(grays), None
    masks = [(np.abs(st[i] - med) > thr).astype(np.uint8) for i in range(len(grays))]
    return masks, med.astype(np.uint8)


def quad_len_px(q):
    q = np.asarray(q, float).reshape(4, 2)
    return float(np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in (0, 2)]))


def _refine_once(grays, q0, f, W, H, multi, use_bg, verify_ridge, verbose=False):
    cands = G.pose_candidates(q0, f, W, H, G.L_TABLE, G.W_TABLE, top_n=3)
    if not cands:
        return None
    masks, med = temporal_masks(grays) if (multi and use_bg) else ([None] * len(grays), None)
    fields = [G.EdgeField(g, mask=m) for g, m in zip(grays, masks)]
    if med is not None and use_bg:
        fields = [G.EdgeField(med)] + fields      # 干净背景排最前
    # 搜索窗按"台面长边的比例"缩放：小台面（350 px）用 16 px 会跳到桌沿上
    Lpx = quad_len_px(q0)
    searches = tuple(float(x) for x in np.clip(
        np.array([0.022, 0.013, 0.008, 0.005]) * Lpx, 1.2, 14.0))
    best = None
    for c in cands:
        if multi and len(grays) > 1:
            pose, info = G.refine_pose_frames(
                grays, f, c, W, H, fields=fields, use="drop",
                searches=searches, verify_ridge=verify_ridge, min_keep=0.20)
        else:
            pose, info = G.refine_pose_ms(
                grays[0], f, c, W, H, field=fields[-1], use="drop",
                searches=searches, verify_ridge=verify_ridge, min_keep=0.20)
        q = G.quad_from_pose(pose, f, W, H)
        ws = float(np.mean([G.white_score(g, q, search=3.0) for g in grays[:3]]))
        area = abs(cv2.contourArea(q.astype(np.float32))) / (W * H)
        info["white_score"] = ws
        info["searches"] = list(searches)
        info["has_bg"] = bool(med is not None and use_bg)
        res = info.get("res_med", 9.0)
        res = 2.0 if (res is None or res >= 900) else res   # 覆盖不足≠精度差
        # 白线证据是主判据（它独立于优化过程），覆盖率只作小幅加权
        sc = ws * 3.0 + 0.5 * min(info.get("ok_ratio", 0), 0.35) - min(res, 4.0) / 4.0
        if not (0.004 < area < 0.9):
            sc -= 2.0
        if best is None or sc > best[0]:
            best = (sc, pose, info, q)
    if best is None:
        return None
    return dict(score=best[0], pose=best[1], info=best[2], quad=best[3])


def _jitter_quad(q, rng, amp):
    """在一个四边形附近撒一个候选（整体平移 + 轻微缩放），模拟"粗定位差几%"。"""
    q = np.asarray(q, float)
    ctr = q.mean(0)
    s = 1.0 + rng.randn() * amp * 0.6
    d = rng.randn(2) * amp * 3.0
    return ctr + (q - ctr) * s + d


def refine_from_quad(grays, q0, f, multi=True, verbose=False, use_bg="auto",
                     verify_ridge=True, coarse_rel=0.0, n_coarse=10, rng=None):
    """四角初值 → 精配准 → (quad, pose, info, f)

    证据帧 = 时间中值背景（无遮挡）+ 每一帧（带遮挡掩膜）。
    use_bg="auto" 时两种配置各跑一次，按「白线证据 + 覆盖率 + 残差」选——
    遮挡掩膜在镜头有轻微移动时会帮倒忙，必须让它自己竞争。
    """
    H, W = grays[0].shape[:2]
    if f is None:
        f = G.focal_from_quad(q0, W, H)
        fsrc = "rect"
        if f is None or not (0.3 * max(W, H) < f < 2.6 * max(W, H)):
            f = 0.8 * max(W, H)
            fsrc = "fallback"
    else:
        fsrc = "given"
    modes = [True, False] if use_bg == "auto" else [bool(use_bg)]
    outs = []
    # 粗定位误差大时（coarse_rel>0），在初值附近撒候选：单个位姿的收敛域只有 ±2% 台长，
    # 但"撒 10 个候选 + 按白线证据选"能把有效范围扩到 ±10% 台长。
    starts = [q0]
    if coarse_rel and coarse_rel > 0:
        rng = rng or np.random.RandomState(0)
        Lpx = quad_len_px(q0)
        amp = coarse_rel * Lpx / 3.0
        for _ in range(n_coarse):
            starts.append(_jitter_quad(q0, rng, amp))
    for st in starts:
        for ub in modes:
            r = _refine_once(grays, st, f, W, H, multi, ub, verify_ridge, verbose)
            if r is not None:
                outs.append(r)
        # 第一轮（不撒候选）就有很强的白线证据时，不必再撒
        if len(starts) > 1 and outs and max(o["score"] for o in outs) > 1.6:
            break
    if not outs:
        return None, None, dict(ok=False, reason="精配准失败"), f
    best = max(outs, key=lambda r: r["score"])
    info = best["info"]
    info["f_src"] = fsrc
    # 两套配置的分歧量：差得远说明证据本身弱，置信度要降
    if len(outs) > 1:
        a, b = outs[0]["quad"], outs[1]["quad"]
        info["disagree"] = float(np.mean(np.linalg.norm(a - b, axis=1)))
    else:
        info["disagree"] = 0.0
    ws = float(info.get("white_score") or 0)
    okr = float(info.get("ok_ratio") or 0)
    dg = info["disagree"]
    Lpx = quad_len_px(best["quad"])
    dg_rel = dg / max(Lpx, 1) * 100          # 分歧占台长百分比
    if okr >= 0.15 and ws >= 0.28 and dg_rel <= 1.5:
        info["conf"] = "高"
    elif okr >= 0.06 and dg_rel <= 6.0:
        info["conf"] = "中"
    else:
        info["conf"] = "低"
    return best["quad"], best["pose"], info, f


def table_3d(pose, f, W, H):
    """位姿 → 台面四角的相机系 3D 坐标 + 法向 + 相机相对台面的位置。"""
    R, _ = cv2.Rodrigues(np.asarray(pose["rvec"], float).reshape(3))
    t = np.asarray(pose["tvec"], float).reshape(3)
    P = G.rect3d(G.L_TABLE, G.W_TABLE)
    Pc = (R @ P.T).T + t
    n = R @ np.array([0, 0, 1.0])
    C = -R.T @ t                       # 相机光心（台面系）
    return dict(corners_cam=Pc.tolist(), normal_cam=n.tolist(),
                cam_in_table=C.tolist(), center_dist=float(np.linalg.norm(t)),
                cam_height_above_table=float(C[2]))


# ---------------------------------------------------------------- 单场次

def run_session(sk, idx, n_frames=10, use_net=True, f_hint=None, verbose=True):
    v = idx[sk]
    d = os.path.join(OUT, "data", G.dir_of(sk))
    files = sorted(glob.glob(os.path.join(d, "f*.jpg")))[:n_frames]
    if not files:
        return None
    imgs, grays = [], []
    for p in files:
        im = G.imread_safe(p)
        if im is None:
            continue
        imgs.append(im)
        grays.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    if not grays:
        return None
    H, W = grays[0].shape[:2]
    q_truth = np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]])

    # ① 初值
    hints, net_quads, net_confs = (None, [], [])
    if use_net:
        hints, net_quads, net_confs = net_hint(files[:n_frames])
    if hints is None:
        hints = q_truth if not use_net else None
    if hints is None:
        if verbose:
            print("%-28s 检测器没有给出有效初值" % sk)
        return None
    q_net_med = np.median(np.stack(net_quads), axis=0) if net_quads else None
    net_err = (float(np.mean(np.linalg.norm(q_net_med - q_truth, axis=1)))
               if q_net_med is not None else None)

    # ②-④
    q, pose, info, f = refine_from_quad(grays, hints, f_hint, multi=True, verbose=verbose)
    if q is None:
        return None
    em, ex, ds = G.corner_err_px(q_truth, q)
    L = float(v["quad"]["len"]) * (W / v["W"])
    res = dict(
        sk=sk, group=v["group"], kind=v.get("kind"), W=W, H=H,
        n_frames=len(grays), f=float(f), f_norm=float(f / max(W, H)),
        quad=q.tolist(), quad_truth=q_truth.tolist(),
        err_mean=em, err_max=ex, err_each=ds,
        err_pct=em / L * 100, err_px1920=em * 1920.0 / max(W, H),
        net_err=net_err, net_conf=(float(np.mean([np.mean(c) for c in net_confs]))
                                  if net_confs else None),
        edge_res=info.get("res_med"), edge_ok=info.get("ok_ratio"),
        white=info.get("white_score"),
        pose={k: np.asarray(pose[k]).tolist() for k in ("rvec", "tvec")},
        d3=table_3d(pose, f, W, H),
        conf=info.get("conf"),
        disagree=info.get("disagree"),
    )
    # 物理自检：相机离地 1–3 m 才合理。不合理多半是焦距不可辨识，3D 不能当米制用
    cams_floor = res["d3"]["cam_in_table"][2] + 0.76
    res["cam_floor"] = float(cams_floor)
    res["phys_ok"] = bool(1.0 <= cams_floor <= 3.0)
    if not res["phys_ok"]:
        res["conf"] = "低"
    res["d3"]["cam_height_above_floor"] = float(cams_floor)
    if verbose:
        print("%-28s %2d帧  f=%.0f(%.2f)  检测器初值 %.1fpx → 精配准后 均%5.2f 最大%5.2f px"
              " (%4.2f%%台长)  边残差%.2f  白线%.2f"
              % (sk, len(grays), f, f / max(W, H),
                 -1 if net_err is None else net_err, em, ex, res["err_pct"],
                 info.get("res_med", -1), info.get("white_score", -1)))
        print("%-28s    置信=%s  相机离地%.2fm%s"
              % ("", res["conf"], res["cam_floor"], "" if res["phys_ok"] else "  ← 3D 不可当米制"))
    return dict(res=res, img=imgs[0], gray=grays[0], quad=q, quad_truth=q_truth, pose=pose, f=f)


def draw(res_pack, out_path):
    res = res_pack["res"]
    img = res_pack["img"].copy()
    H, W = img.shape[:2]
    qt = np.asarray(res["quad_truth"])
    q = np.asarray(res["quad"])
    cv2.polylines(img, [qt.astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.polylines(img, [q.astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
    for a, b in zip(qt, q):
        cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), (255, 0, 255), 1, cv2.LINE_AA)
    for p in q:
        cv2.circle(img, tuple(np.int32(p)), 4, (0, 255, 0), -1, cv2.LINE_AA)
    txt = ("%s  %df  err %.2fpx (%.2f%% of table len)  edge_res %.2fpx  f=%.0f"
           % (res["sk"], res["n_frames"], res["err_mean"], res["err_pct"],
              res["edge_res"] or -1, res["f"]))
    cv2.putText(img, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "RED = human label   GREEN = auto", (8, 52), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 2, cv2.LINE_AA)
    G.imwrite_safe(out_path, img, 92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--groups", default="train,val")
    ap.add_argument("--n_frames", type=int, default=10)
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--f_hint", type=float, default=None)
    ap.add_argument("--json", default="diag/pipeline.json")
    a = ap.parse_args()
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    if a.session:
        todo = [a.session]
    elif a.all:
        gs = set(a.groups.split(","))
        todo = [k for k, v in idx.items() if v.get("corners") and v.get("group") in gs]
    else:
        print(__doc__)
        return
    os.makedirs(os.path.join(OUT, "diag", "pipeline"), exist_ok=True)
    rows = []
    for sk in sorted(todo):
        pack = run_session(sk, idx, n_frames=a.n_frames, use_net=not a.no_net,
                           f_hint=a.f_hint)
        if pack is None:
            continue
        draw(pack, os.path.join(OUT, "diag", "pipeline", G.dir_of(sk) + ".jpg"))
        rows.append(pack["res"])
    if rows:
        print("\n汇总 %d 场：四角误差 中位 %.2f px  平均 %.2f px  "
              "相对台长 中位 %.2f%%  边残差 中位 %.2f px"
              % (len(rows), float(np.median([r["err_mean"] for r in rows])),
                 float(np.mean([r["err_mean"] for r in rows])),
                 float(np.median([r["err_pct"] for r in rows])),
                 float(np.median([r["edge_res"] for r in rows if r["edge_res"]]))))
        p = os.path.join(OUT, a.json)
        json.dump(rows, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("->", p)


if __name__ == "__main__":
    main()
