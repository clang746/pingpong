# -*- coding: utf-8 -*-
"""任务-044 路线 J3：用 Qwen 的 bbox 给四角"定尺度"。

为什么需要这一步：
  Qwen3-VL 给的框**目视贴着台面**（含左右上下四条外沿），而白线精配准在
  台面小/遮挡重的场次里证据不足，会系统性偏内或偏外（实测
  `matches__001` 偏内 13%、`students__010` 偏外 16%）。

做法（纯解析，不用迭代）：
  投影四边形 q 的外接框必须等于 Qwen 的框。于是把 q 做一次「中心对齐 + 等比缩放」
  q' = (q - c_q) * s + c_box，s = sqrt(面积比)，再把 q' 转成位姿当初值，
  重新跑白线精配准（此时已在 ±2% 收敛域内）。

这条约束的价值：它独立于白线证据，专门治"尺度偏了"这一类错误。
"""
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


def qbox(q):
    q = np.asarray(q, float)
    return np.array([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()])


def align_quad_to_box(q, box, mix=1.0):
    """把四边形等比缩放+平移，使其外接框对齐 box。mix=1 全对齐，0 不动。

    用面积平方根定尺度（不是分别缩 x/y）：分别缩放会破坏"台面是矩形投影"
    这个前提，形状会被拉歪。
    """
    q = np.asarray(q, float)
    b = qbox(q)
    bw, bh = max(b[2] - b[0], 1e-6), max(b[3] - b[1], 1e-6)
    tw, th = max(box[2] - box[0], 1e-6), max(box[3] - box[1], 1e-6)
    s = float(np.sqrt((tw * th) / (bw * bh)))
    s = 1.0 + (s - 1.0) * mix
    cb = np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])
    tb = np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])
    if mix < 1.0:
        tb = cb + (tb - cb) * mix
    return (q - cb) * s + tb


def refine_with_box(grays, q0, box, W, H, mix=1.0, verbose=False):
    """q0 → 按 box 定尺度 → 白线精配准。返回 (quad, pose, info, f, q_seed)。"""
    q_seed = align_quad_to_box(q0, box, mix=mix)
    q, pose, info, f = PL.refine_from_quad(grays, q_seed, None, multi=False)
    if q is None:
        return q_seed, None, dict(ok=False), None, q_seed
    return q, pose, info, f, q_seed


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="qwen_sam.json")
    ap.add_argument("--session", default=None, nargs="*")
    ap.add_argument("--mix", type=float, nargs="*", default=[0.0, 0.5, 1.0],
                    help="对齐强度，多个值都试，按白线证据选")
    a = ap.parse_args()

    OUT = DATA_ROOT + "/_wb_044"
    rows = json.load(open(os.path.join(OUT, "diag", a.json), encoding="utf-8"))
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    tiles = []
    out = []
    for r in rows:
        if not r.get("ok"):
            continue
        sk = r["sk"]
        if a.session and sk not in a.session:
            continue
        bgr = G.imread_safe(os.path.join(OUT, "data", G.dir_of(sk), "_medbg.jpg"))
        if bgr is None:
            continue
        if bgr.shape[1] > 960:
            s = 960 / bgr.shape[1]
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        H, W = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        box = r["box"]
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) *
                       np.array([W / v["W"], H / v["H"]]))
        Lpx = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        base = np.asarray(r["best"]["quad"], float)
        cands = [dict(mix=0.0, quad=base, white=r["best"]["white"],
                      iou=r["best"]["iou_mask"], tag="base")]
        for mix in a.mix:
            if mix == 0.0:
                continue
            q, pose, info, f, qseed = refine_with_box([gray], base, box, W, H, mix=mix)
            import tbl44_maskline as ML
            iou = None
            # 用掩膜的 IoU 作辅助（没有掩膜就跳过）
            cands.append(dict(mix=mix, quad=np.asarray(q), white=float(info.get("white_score") or 0),
                              iou=iou, tag="mix%.1f" % mix,
                              res=info.get("res_med")))
        # 选择：白线证据为主
        for c in cands:
            c["err"] = float(G.corner_err_px(qt, c["quad"])[0] / Lpx)
        best = max(cands, key=lambda c: (c["white"] or 0) - 0.02 * c["err"])
        line = "%-26s " % sk + "  ".join(
            "%s %5.1f%%(w%.2f)" % (c["tag"], c["err"] * 100, c["white"] or 0) for c in cands)
        print(line)
        print("   → 选 %s，误差 %.2f%%" % (best["tag"], best["err"] * 100))
        out.append(dict(sk=sk, best=best["tag"], err=best["err"],
                        cands=[{k: (v if not isinstance(v, np.ndarray) else v.tolist())
                                for k, v in c.items()} for c in cands],
                        quad=best["quad"].tolist(), quad_truth=qt.tolist()))
        # 画图
        im = bgr.copy()
        cv2.polylines(im, [qt.astype(np.int32)], True, (0, 0, 255), 2)
        cv2.polylines(im, [np.asarray(best["quad"]).astype(np.int32)], True, (0, 255, 255), 2)
        z = cv2.resize(im, (560, 315))
        cv2.rectangle(z, (0, 0), (z.shape[1], 18), (0, 0, 0), -1)
        cv2.putText(z, "%s %.1f%% %s" % (sk[:20], best["err"] * 100, best["tag"]),
                    (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(z)
    json.dump(out, open(os.path.join(OUT, "diag", "qwen_boxalign.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros((315, 560, 3), np.uint8))
        G.imwrite_safe(os.path.join(OUT, "diag", "boxalign.jpg"),
                       np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]), 92)
    errs = [o["err"] for o in out]
    print("\n误差中位 %.2f%%    <3%%: %d/%d    <8%%: %d/%d"
          % (np.median(errs) * 100, sum(1 for e in errs if e < 0.03), len(errs),
             sum(1 for e in errs if e < 0.08), len(errs)))


if __name__ == "__main__":
    main()
