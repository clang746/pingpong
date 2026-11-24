# -*- coding: utf-8 -*-
"""任务-050 · 统一评分器：给一条链路的「每场次一个四角初值」，跑 044 白线精配准，按质量门控打分。

**判定口径（写死，看结果前就定好）**
- 主指标：20 个场次里零人工跑出来、且 **IoU ≥ 0.85 且 白线边缘残差 ≤ 2 px（精配准
  res_med）** 的场次数。044 基线是 7（IoU≥0.85 且目视贴合台面外沿）。
- 不拿人标当标准（matches__002、ball_trajectory__back 的人标是坏的）。
- 全程**不用真值四角**做任何选择或评分。

IoU 怎么算才公平（为什么不用预建参考掩膜）
------------------------------------------
预建「参考掩膜」试过三版（单一 box prompt、凸形最大块、medoid 共识）都被同一块石头绊倒：
SAM2 在我们场次上的掩膜本身就时大时小（联调测试 0.004–0.172 都出现过），谁当尺子谁偏。
改成**对称验证**：用每个方法自己的最终四角当 box prompt 去 SAM2 拿掩膜（box 与上 62% 两种
prompt 各来一次，清洗后取 IoU 大的那个）→ IoU(方法四角, 掩膜)。两条链路同一套动作，
「四角贴着一块语义上像球台的板」的程度才是这个 IoU 的含义；四角错了位置，SAM2 掩膜就
对不上，IoU 掉下去——这正是 044 用 IoU 做门控的本意。

用法：
  python analysis/tbl50_eval.py --quads <044 sampose.json> --key quad --tag baseline_rI
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = r"E:/乒乓球动作识别"
for p in (MAIN + "/analysis", MAIN + "/backend", os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gpu_lock  # noqa: E402
import tbl44_geom as G       # noqa: E402
import tbl44_pipeline as PL  # noqa: E402
import tbl44_sam as S        # noqa: E402
from tbl44_posegrid import load_grays  # noqa: E402

OUT44 = DATA_ROOT + "/_wb_044"
OUT50 = DATA_ROOT + "/_wb_050"
GATE_IOU = 0.85
GATE_RES = 2.0


def quad_to_pose(q, W, H):
    """四角 → 位姿（扫一组焦距，取 PnP 残差最小的）。从 044 tbl44_sampose.py 原样抄来。"""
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


def clean_mask(mk, keep_ratio=0.15):
    """路线 J 的清洗：保留 ≥ 最大块 15% 的连通块（球网会把台面切成两半，不能只留最大块）。"""
    n, lab = cv2.connectedComponents(mk, connectivity=8)
    if n <= 2:
        return mk
    areas = [(int((lab == i).sum()), i) for i in range(1, n)]
    areas.sort(reverse=True)
    keep = [i for a, i in areas if a >= keep_ratio * areas[0][0]]
    return np.isin(lab, keep).astype(np.uint8)


def verify_iou(sam, bgr, q, W, H, device=None):
    """用四角自己当 prompt 让 SAM2 验证：→ (IoU, cov, tag) 或 (None, None, None)。

    cov = 掩膜落在四边形里的比例。cov≈1 而 IoU 低 = 掩膜是四边形的子集（掩膜被遮挡/小台面
    切掉了）；cov 也低 = 四边形和掩膜根本不是一块地方（找错位置）。这个区别写进分类。
    """
    x0, y0 = float(q[:, 0].min()), float(q[:, 1].min())
    x1, y1 = float(q[:, 0].max()), float(q[:, 1].max())
    bw, bh = x1 - x0, y1 - y0
    best = (None, None, None)
    kw_dev = {"device": device} if device else {}
    for tag, bb in (("box", [x0, y0, x1, y1]),
                    ("box_up", [x0, y0, x1, y0 + 0.62 * bh])):
        if bb[3] - bb[1] < 4 or bb[2] - bb[0] < 4:
            continue
        try:
            res = sam(bgr, verbose=False, bboxes=[[bb[0], bb[1], bb[2], bb[3]]], **kw_dev)
        except Exception as e:
            print("   verify 异常 %s: %s" % (tag, str(e)[:80]), flush=True)
            continue
        if not res or res[0].masks is None:
            continue
        for k in range(res[0].masks.data.shape[0]):
            mk = (res[0].masks.data[k].cpu().numpy() > 0.5).astype(np.uint8)
            if mk.shape != (H, W):
                mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
            mk = clean_mask(mk)
            if mk.sum() < 0.002 * H * W:
                continue
            iou = float(_mask_iou(q, mk))
            cov = _mask_cov(q, mk)
            if best[0] is None or iou > best[0]:
                best = (iou, cov, tag)
    return best


def _mask_iou(q, mk):
    H, W = mk.shape[:2]
    m2 = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m2, np.round(q).astype(np.int32), 1)
    inter = float((m2 & (mk > 0)).sum())
    a1 = float(m2.sum())
    a2 = float((mk > 0).sum())
    return inter / max(a1 + a2 - inter, 1.0)


def _mask_cov(q, mk):
    H, W = mk.shape[:2]
    m2 = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m2, np.round(q).astype(np.int32), 1)
    inter = float((m2 & (mk > 0)).sum())
    return inter / max(float((mk > 0).sum()), 1.0)


def score_session(sk, q0, sam=None, bgr=None, coarse_rel=0.0, dev="cuda"):
    """一条链路的一个场次 → 评分行。绝不用真值。

    焦距必须用边缘证据扫出来（`fit_pose_f`）：quad_to_pose 那种「PnP 残差最小」的扫法在
    退化视角会错 1.5 倍（044 实测），f 错了精配准锁不上白线、res_med 报 999 哨兵。
    coarse_rel>0 时在初值附近撒候选（044 refine_from_quad 自带，按白线证据选），
    两条链路用同一档，扩大收敛域的本事算管线能力、不算人工。
    """
    gs = load_grays(sk, 5)
    if not gs:
        return dict(sk=sk, ok=False, reason="无帧")
    H, W = gs[0].shape
    if q0 is None:
        return dict(sk=sk, ok=False, reason="链路没给四角", W=W, H=H)
    q0 = np.asarray(q0, float)
    ff = G.fit_pose_f(gs[0], q0, W, H)
    f = ff["f"] if ff is not None else None
    if f is None:
        b = quad_to_pose(q0, W, H)
        f = b[2] if b else None
    q, pose, info, f2 = PL.refine_from_quad(gs, q0, f, multi=True, coarse_rel=coarse_rel)
    row = dict(sk=sk, ok=False, W=W, H=H, q0=q0.tolist(),
               f_fit=(None if ff is None else round(float(f) / max(W, H), 3)))
    if q is None:
        row["reason"] = "精配准失败"
        return row
    iou = None
    cov = None
    if sam is not None and bgr is not None:
        iou, cov, iou_tag = verify_iou(sam, bgr, q, W, H, device=dev)
        row["iou_tag"] = iou_tag
    res = info.get("res_med")
    res_src = "refine"
    if res is None or not np.isfinite(res) or res >= 998:
        rr, ww_, _ = G.edge_residuals(gs[0], q)
        mm = ww_ > 0
        if mm.any():
            res = float(np.median(np.abs(rr[mm])))
            res_src = "direct"
            if info.get("ok_ratio") is None:
                info["ok_ratio"] = float(mm.mean())
        else:
            res = None
    row.update(dict(ok=True, quad=q.tolist(), f=float(f2),
                    iou=iou, cov=cov,
                    res_med=(None if res is None else float(res)), res_src=res_src,
                    white=(None if info.get("white_score") is None else float(info["white_score"])),
                    ok_ratio=(None if info.get("ok_ratio") is None else float(info["ok_ratio"])),
                    conf=info.get("conf"), disagree=info.get("disagree"),
                    pose={k: np.asarray(pose[k]).tolist() for k in ("rvec", "tvec")}))
    gate = bool(iou is not None and iou >= GATE_IOU
                and res is not None and float(res) <= GATE_RES)
    row["gate_pass"] = gate
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quads", required=True, help="链路输出 json")
    ap.add_argument("--key", default="quad", help="quad 字段名（sampose 可选 quad_polish）")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--no-verify", action="store_true", help="跳过 SAM2 验证 IoU")
    ap.add_argument("--session", nargs="*", default=None,
                    help="只评这些场次（内存紧时拆段跑）")
    ap.add_argument("--device", default="cuda",
                    help="SAM2 跑在哪：cuda / cpu（本机内存紧时用 cpu，慢但省内存）")
    ap.add_argument("--coarse", type=float, default=0.10,
                    help="初值附近撒候选的幅度（占台长比例；两条链路必须同一档）")
    a = ap.parse_args()
    idx = json.load(open(os.path.join(OUT44, "tbl44_index.json"), encoding="utf-8"))
    d = json.load(open(a.quads, encoding="utf-8"))
    rows_in = d if isinstance(d, list) else [dict(sk=k, **v) for k, v in d.items()]
    quads = {}
    for r in rows_in:
        q = r.get(a.key) or r.get("quad")
        quads[r["sk"]] = None if (r.get("ok") is False or q is None) else np.asarray(q, float)
    sks = sorted(k for k, v in idx.items() if v.get("corners"))
    if a.session:
        sks = [k for k in sks if k in set(a.session)]
    rows = []
    sam = None
    with gpu_lock.hold("tbl50_eval:%s" % a.tag):
        if not a.no_verify:
            from ultralytics import SAM
            sam = SAM(os.path.join(OUT44, "weights", "sam2.1_b.pt"))
        print("%-26s %4s %6s %8s %6s %6s %4s %s" %
              ("场次", "过门", "IoU", "边残差", "白线", "置信", "分歧px", "验证prompt"))
        for sk in sks:
            gs = load_grays(sk, 5)
            bgr = cv2.cvtColor(gs[0], cv2.COLOR_GRAY2BGR) if gs else None
            r = score_session(sk, quads.get(sk), sam, bgr, coarse_rel=a.coarse, dev=a.device)
            rows.append(r)
            print("%-26s %4s %6s %8s %6s %6s %4s %s" % (
                sk, "✔" if r.get("gate_pass") else "✘",
                "-" if r.get("iou") is None else "%.3f" % r["iou"],
                "-" if r.get("res_med") is None else "%.2f" % r["res_med"],
                "-" if r.get("white") is None else "%.2f" % r["white"],
                str(r.get("conf", "-")),
                "-" if r.get("disagree") is None else "%.1f" % r["disagree"],
                str(r.get("iou_tag", "-"))), flush=True)
    okr = [r for r in rows if r.get("ok")]
    passed = [r for r in rows if r.get("gate_pass")]
    ious = [r["iou"] for r in okr if r.get("iou") is not None]
    ress = [r["res_med"] for r in okr if r.get("res_med") is not None]
    summary = dict(tag=a.tag, quads=a.quads, key=a.key, n=len(rows), ok=len(okr),
                   passed=len(passed), coarse=a.coarse,
                   iou_median=(float(np.median(ious)) if ious else None),
                   iou_ge_085=sum(1 for x in ious if x >= 0.85),
                   res_median=(float(np.median(ress)) if ress else None),
                   res_le_2=sum(1 for x in ress if x <= 2.0),
                   failed=[dict(sk=r["sk"], reason=r.get("reason"), iou=r.get("iou"),
                                res_med=r.get("res_med")) for r in rows if not r.get("gate_pass")])
    print("\n== %s == 过门控 %d/%d（IoU≥0.85: %d 场；边残差≤2px: %d 场；IoU 中位 %.3f；残差中位 %.2f px）"
          % (a.tag, len(passed), len(rows), summary["iou_ge_085"], summary["res_le_2"],
             summary["iou_median"] if summary["iou_median"] is not None else -1,
             summary["res_median"] if summary["res_median"] is not None else -1))
    od = os.path.join(OUT50, "eval")
    os.makedirs(od, exist_ok=True)
    json.dump(dict(summary=summary, rows=rows),
              open(os.path.join(od, "eval_%s.json" % a.tag), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("→ eval_%s.json" % a.tag)


if __name__ == "__main__":
    main()
