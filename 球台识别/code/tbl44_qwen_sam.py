# -*- coding: utf-8 -*-
"""任务-044 路线 J2：Qwen3-VL 给框 → SAM2 分割 → 模型配准 → 白线精配准。

为什么这样组合（前 9 条路线沉淀下来的最优结构）：
  · **认出来**（"哪块是打球的那面"）→ Qwen3-VL。COCO 的 dining table 先验含桌腿，
    SAM2 无提示时分不出主体；Qwen 一句话就能只框台面（实测目视贴边）。
  · **分干净**（像素级边界）→ SAM2。
  · **定量**（四角亚像素）→ 标准球台 3D 线框贴白线（`tbl44_pipeline.refine_from_quad`）。
    掩膜的 IoU 只能做初值，最终精度必须靠白线，否则系统性偏外（已踩过）。

实测要点（都是踩过的坑，别改回去）：
  1. Qwen 只能可靠给 **bbox_2d**（0–1000 归一化空间）；直接问四角是编的（误差 38.75%）。
  2. Qwen 的框**只含台面、不含桌腿**，所以 SAM2 提示要用**整框**；
     旧代码的 "框上部 62%" 是给含桌腿的 COCO 框用的，会把台面下半切掉。
  3. 掩膜 → 四角必须走 `approxPolyDP`（`tbl44_sam2.quad_poly`）；
     把外接框的四角当四边形在透视下差 50%+。

用法：
  python analysis/tbl44_qwen_sam.py --session <场次...> [--all] [--skip_sam]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G       # noqa: E402
import tbl44_index as IDX    # noqa: E402
import tbl44_pipeline as PL  # noqa: E402

OUT = DATA_ROOT + "/_wb_044"

# 清晰度清单（tbl44_sharp.py 产出）。★ 之前本脚本固定用 _medbg.jpg，
# 但实测 20 场里 15 场的中值背景是糊的（清晰度 72~404），会拖累千问定位。
# 现在默认改用每场最清晰的视频单帧。
_SHARP_P = os.path.join(OUT, "diag", "sharp_filter.json")
SHARP = ({os.path.basename(r["dir"]): r for r in json.load(open(_SHARP_P, encoding="utf-8"))}
         if os.path.exists(_SHARP_P) else {})


def frame_path(sk, mode="sharp"):
    if mode == "sharp":
        p = (SHARP.get(G.dir_of(sk)) or {}).get("best", {}).get("path")
        if p and os.path.exists(p):
            return p
    return os.path.join(OUT, "data", G.dir_of(sk), "_medbg.jpg")


def box_to_quad(b, W, H):
    """检测框 → 外接矩形四角（最粗的初值，只在掩膜失败时兜底）。"""
    x0, y0, x1, y1 = b
    x0, x1 = max(0, x0), min(W - 1, x1)
    y0, y1 = max(0, y0), min(H - 1, y1)
    return np.array([[x0, y1], [x0, y0], [x1, y0], [x1, y1]], float)


def sam_masks(m, bgr, box):
    """Qwen 的框 → SAM2 掩膜。**只用整框和内缩一档**，不做"框上部"。

    Qwen 的框已经贴着台面（目视核实），再用"框上部 62%"会把台面下半切掉。
    """
    x0, y0, x1, y1 = [float(v) for v in box]
    bw, bh = x1 - x0, y1 - y0
    out = []
    for tag, k in (("box", 0.0), ("box_in", 0.06)):
        b = [x0 + bw * k, y0 + bh * k, x1 - bw * k, y1 - bh * k]
        try:
            res = m(bgr, bboxes=[b], verbose=False)
        except Exception:
            continue
        if not res or res[0].masks is None:
            continue
        d = res[0].masks.data.cpu().numpy()
        for i in range(d.shape[0]):
            mk = (d[i] > 0.5).astype(np.uint8)
            if mk.sum() < 0.002 * mk.size:
                continue
            out.append((mk, tag if i == 0 else "%s%d" % (tag, i)))
    return out


def clean_mask(mk):
    """掩膜清洗：合并所有"够大的"连通块 + 用凸包填洞。

    ★ 不能只取最大连通域：**球网会把台面切成左右两块**，只取最大的那块
    会把半个台面丢掉（实测 `联调测试` 因此只覆盖台面右半，误差 25.6%）。
    正确做法是保留所有面积 ≥ 最大块 15% 的连通块，再合并。

    另外必须填洞：掩膜里球网竖条、球、反光造成的缺口会让 `approxPolyDP`
    找不出四边形（`联调测试` 的凸包曾被带歪成一条斜线，IoU 0.471）。
    台面本身是凸四边形，凸包正合适。
    """
    n, lb, st, _ = cv2.connectedComponentsWithStats(mk, 8)
    if n <= 1:
        return mk
    areas = st[1:, cv2.CC_STAT_AREA].astype(float)
    keep = np.nonzero(areas >= 0.15 * areas.max())[0] + 1
    mk = np.isin(lb, keep).astype(np.uint8)
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return mk
    # 所有保留块的凸包（合并成一个）
    allp = np.concatenate([c.reshape(-1, 2) for c in cnts], axis=0)
    out = np.zeros_like(mk)
    cv2.fillConvexPoly(out, cv2.convexHull(allp.astype(np.int32)), 1)
    return out


def quads_from_mask(mk, W, H):
    """掩膜 → 一组候选四角（多边形近似 + 位姿配准 + 尺度扫描）。"""
    import tbl44_maskfit as MF
    import tbl44_sampose as SP
    import tbl44_sam2 as S2

    cands = []
    r = S2.quad_poly(mk)
    if r is not None:
        cands.append(dict(tag="poly", quad=np.asarray(r[1], float), iou0=float(r[0])))
    seed = cands[0]["quad"] if cands else box_to_quad(
        [0, 0, W - 1, H - 1], W, H)
    b = SP.quad_to_pose(seed, W, H)
    if b is None:
        return cands
    _, pose0, f0 = b
    pts = MF.mask_edge_points(mk, n=320)
    if pts is None:
        return cands
    pose, f, info = MF.fit_pose_to_mask(pts, f0, W, H, pose0, fix_f=True)
    qf = G.quad_from_pose(pose, f, W, H)
    import tbl44_maskline as ML
    cands.append(dict(tag="fit", quad=np.asarray(qf, float), iou0=float(ML.quad_fill(qf, mk))))
    sw = SP.scale_sweep(pose, f, mk, W, H)
    if sw is not None:
        iou_s, qs, _, sc_s = sw
        cands.append(dict(tag="fit+s%.2f" % sc_s, quad=np.asarray(qs, float),
                          iou0=float(iou_s)))
    return cands


def run(sk, idx, qwen_fn, sam, args):
    p = frame_path(sk, getattr(args, "frame", "sharp"))
    if not os.path.exists(p):
        return None
    bgr = G.imread_safe(p)
    if bgr is None:
        return None
    if bgr.shape[1] > args.max_w:
        s = args.max_w / bgr.shape[1]
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 1) Qwen 给框
    box, qtxt = qwen_fn(bgr)
    if box is None:
        return dict(sk=sk, ok=False, why="Qwen 没给出框", txt=qtxt)
    box = [float(np.clip(box[0], 0, W - 1)), float(np.clip(box[1], 0, H - 1)),
           float(np.clip(box[2], 1, W)), float(np.clip(box[3], 1, H))]

    # 2) SAM2 分割 → 清洗 → 一组候选四角
    import tbl44_maskline as ML
    cands = []
    mks = []
    if sam is not None:
        for mk, tag in sam_masks(sam, bgr, box):
            mk = clean_mask(mk)
            mks.append((mk, tag))
            for c in quads_from_mask(mk, W, H):
                c["tag"] = tag + "/" + c["tag"]
                c["mask"] = mk
                cands.append(c)
    if not cands:
        cands = [dict(tag="bbox", quad=box_to_quad(box, W, H), iou0=None, mask=None)]

    # 3) 白线精配准——每个候选都跑，按"白线证据 + 掩膜 IoU"选
    out_rows = []
    for c in cands:
        q0 = c["quad"]
        q, pose, info, f = PL.refine_from_quad([gray], q0, None, multi=False)
        if q is None:
            q, pose, info, f = q0, None, dict(ok=False), None
        ws = float(info.get("white_score") or 0)
        iou_m = float(ML.quad_fill(q, c["mask"])) if c["mask"] is not None else 0.0
        # 白线证据是主判据（独立于优化过程），掩膜 IoU 只作辅助
        sc = ws * 2.0 + iou_m
        out_rows.append(dict(tag=c["tag"], q_init=np.asarray(q0).tolist(),
                             quad=np.asarray(q).tolist(),
                             iou_mask=iou_m, iou_poly=c.get("iou0"),
                             white=ws, res=info.get("res_med"), f=f, score=sc,
                             pose=(None if pose is None else
                                   {k: np.asarray(pose[k]).tolist() for k in ("rvec", "tvec")})))
    best = max(out_rows, key=lambda r: r["score"])
    return dict(sk=sk, ok=True, W=W, H=H, box=box, txt=qtxt,
                n_cand=len(out_rows), best=best, cands=out_rows,
                masks=[(m, t) for m, t in mks])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", default=os.path.join(OUT, "weights", "qwen3vl2b"))
    ap.add_argument("--session", default=None, nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max_w", type=int, default=960)
    ap.add_argument("--skip_sam", action="store_true")
    ap.add_argument("--coarse", type=float, default=0.0,
                    help="初值不可靠时撒候选的相对幅度（台长比例），0=不撒")
    ap.add_argument("--frame", default="sharp", choices=["sharp", "medbg"],
                    help="sharp=最清晰视频帧（默认）；medbg=旧的中值背景")
    ap.add_argument("--out", default="qwen_sam.json")
    a = ap.parse_args()

    import tbl44_qwen as Q
    proc, model = Q.load_model(a.qwen)

    def qwen_fn(bgr):
        txt = Q.ask(proc, model, bgr, Q.PROMPTS["box"])
        return Q.parse_box(txt, bgr.shape[1], bgr.shape[0]), txt

    sam = None
    if not a.skip_sam:
        from ultralytics import SAM
        sam = SAM(os.path.join(OUT, "weights", "sam2.1_b.pt"))

    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    sks = a.session if a.session else (sorted(k for k, v in idx.items() if v.get("corners"))
                                       if a.all else [])
    rows = []
    for sk in sks:
        r = run(sk, idx, qwen_fn, sam, a)
        if r is None:
            print("%-26s 跳过" % sk)
            continue
        if not r["ok"]:
            print("%-26s 失败：%s" % (sk, r["why"]))
            rows.append(r)
            continue
        v = idx[sk]
        if v.get("corners"):
            qt = IDX.canon(np.asarray(v["corners"], float) *
                           np.array([r["W"] / v["W"], r["H"] / v["H"]]))
            Lpx = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
            for c in r["cands"]:
                c["err_init"] = float(G.corner_err_px(qt, np.asarray(c["q_init"]))[0] / Lpx)
                c["err_final"] = float(G.corner_err_px(qt, np.asarray(c["quad"]))[0] / Lpx)
            b = r["best"]
            print("%-26s 候选%d  %-8s 初值%5.1f%% → 精配准%5.1f%%  IoU掩膜%.3f 白线%.2f"
                  % (sk, r["n_cand"], b["tag"], b["err_init"] * 100, b["err_final"] * 100,
                     b["iou_mask"], b["white"]))
        else:
            b = r["best"]
            print("%-26s 候选%d  %-8s [无人标，不报误差%%]  IoU掩膜%.3f 白线%.2f"
                  % (sk, r["n_cand"], b["tag"], b["iou_mask"], b["white"]))
        rows.append(r)
    json.dump([{k: v for k, v in r.items() if k != "masks"} for r in rows],
              open(os.path.join(OUT, "diag", a.out), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    fin = [r["best"]["err_final"] for r in rows
           if r.get("ok") and "err_final" in r.get("best", {})]
    ini = [r["best"]["err_init"] for r in rows
           if r.get("ok") and "err_init" in r.get("best", {})]
    if fin:
        print("\n初值 中位 %.2f%% → 精配准 中位 %.2f%% 台长（n=%d）"
              % (np.median(ini) * 100, np.median(fin) * 100, len(fin)))
        print("误差 <3%% 的场次：%d / %d"
              % (sum(1 for x in fin if x < 0.03), len(fin)))


if __name__ == "__main__":
    main()
