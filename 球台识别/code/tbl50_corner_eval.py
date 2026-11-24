# -*- coding: utf-8 -*-
"""任务-050 角点评测（负责人 11-22 口径）。

主指标：四角位置误差 e_i = 100·‖p_i − g_i‖ / L，L = 参考四边形最长边。
  · 配对：相邻关系保持，四个起点 × 两个绕行方向，取总欧氏距离最小；
  · 每帧报：四角平均、最差角；跨帧报：中位、九十分位、最差角九十分位、四角全 ≤5% 的帧数；
  · 有效性：非凸 / 自交 / 非有限 单列为端到端失败；
  · 辅助：线误差（组员线最长线段作分母）+ 切向/法向分解。
CLI 只做「一个预测文件 vs 一份参考帧集合」，批量见 tbl50_corner_batch.py。
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl50_lineeval import frame_err  # noqa: E402

A = "/gemini/data-1/tbl50_human_all"
THR = 5.0            # 对照刻度（%）
W, H = 960.0, 540.0  # 标注图像系（labels_ext 的 W/H 可能不同，逐帧取）


def pair(p, g):
    """4 起点 × 2 绕向，返回 (配对的 p, 配对的 g)。"""
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            ggg = np.roll(gg, s, axis=0)
            d = float(np.sum(np.linalg.norm(p - ggg, axis=1)))
            if best is None or d < best[0]:
                best = (d, p, ggg)
    return best[1], best[2]


def valid_quad(q):
    q = np.asarray(q, float)
    if q.shape != (4, 2) or not np.all(np.isfinite(q)):
        return False
    # 凸性 + 不自交：叉积同号
    cr = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        cr.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    cr = np.array(cr)
    if not (np.all(cr > 0) or np.all(cr < 0)):
        return False
    # 面积不能是 0
    area = abs(0.5 * ((q[:, 0] * np.roll(q[:, 1], -1)).sum() - (np.roll(q[:, 0], -1) * q[:, 1]).sum()))
    return area > 1.0


def decompose(p, g):
    """每个预测角到最近参考边的法向/切向偏差（% L），返回 (法向中位, 切向中位, 切向>5% 的角数)。"""
    Ls = max(float(np.linalg.norm(g[i] - g[(i + 1) % 4])) for i in range(4))
    na, ta = [], []
    for pt in p:
        best = None
        for i in range(4):
            a, b = g[i], g[(i + 1) % 4]
            d = b - a
            ln = float(np.linalg.norm(d))
            if ln < 1e-6:
                continue
            u = d / ln
            t = float(np.clip((pt - a) @ u, 0.0, ln))
            off = pt - (a + t * u)
            nrm = abs(float(off @ np.array([-u[1], u[0]])))
            tan = abs(float(off @ u))
            if best is None or nrm < best[0]:
                best = (nrm, tan)
        if best:
            na.append(100 * best[0] / Ls)
            ta.append(100 * best[1] / Ls)
    if not na:
        return None, None, 0
    return float(np.median(na)), float(np.median(ta)), int(sum(1 for x in ta if x > THR))


def frame_metrics(pred, gt, lines):
    """单帧：返回 dict（line, mean, worst, e[4], valid, tangential...）。"""
    gt = np.asarray(gt, float).reshape(4, 2)
    L = max(float(np.linalg.norm(gt[i] - gt[(i + 1) % 4])) for i in range(4))
    out = dict(L=round(L, 2))
    pct, Lline, npts = frame_err(pred, lines)
    out["line"] = round(float(pct), 3) if pct is not None else None
    out["line_den"] = round(float(Lline), 2)
    p = np.asarray(pred, float).reshape(4, 2)
    ok = valid_quad(p)
    out["valid"] = bool(ok)
    if not ok:
        out["mean"] = out["worst"] = None
        out["e"] = None
        return out
    p2, g2 = pair(p, gt)
    e = 100.0 * np.linalg.norm(p2 - g2, axis=1) / max(L, 1e-6)
    out["e"] = [round(float(x), 2) for x in e]
    out["mean"] = round(float(e.mean()), 3)
    out["worst"] = round(float(e.max()), 3)
    nmed, tmed, tn = decompose(p2, g2)
    out["tan_med"] = round(tmed, 3) if tmed is not None else None
    out["nor_med"] = round(nmed, 3) if nmed is not None else None
    out["tan_over"] = tn
    return out


def agg(rows, key):
    v = np.array([r[key] for r in rows if r.get(key) is not None], float)
    if not len(v):
        return dict(n=0)
    return dict(n=len(v), median=round(float(np.median(v)), 2),
                p90=round(float(np.percentile(v, 90)), 2),
                mean=round(float(v.mean()), 2), max=round(float(v.max()), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--frames", default="", help="eval_*.json，取其中的 frame_id 作参考集合")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    GT = json.load(open(os.path.join(A, "gt_quad_all.json"), encoding="utf-8"))
    LAB = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))}
    P = json.load(open(a.pred, encoding="utf-8"))
    P = P["frames"] if isinstance(P, dict) and "frames" in P else P
    ref = ([r["frame_id"] for r in json.load(open(a.frames, encoding="utf-8"))]
           if a.frames else list(GT))
    rows, miss = [], []
    for fid in ref:
        if fid not in GT or fid not in LAB:
            continue
        if fid not in P:
            miss.append(fid)
            continue
        rows.append(dict(frame_id=fid, video_id=str(LAB[fid]["video_id"]),
                         **frame_metrics(P[fid], GT[fid], LAB[fid]["lines"])))

    ok = [r for r in rows if r.get("mean") is not None]
    bad = [r for r in rows if r.get("mean") is None]
    res = dict(tag=a.tag or os.path.basename(a.pred), pred=a.pred, frames=a.frames,
               n_ref=len(ref), n_paired=len(rows), n_missing=len(miss), missing=miss[:20],
               n_invalid=len(bad), invalid=[r["frame_id"] for r in bad][:20],
               line=agg(rows, "line"), mean=agg(ok, "mean"), worst=agg(ok, "worst"),
               tan=agg(ok, "tan_med"), nor=agg(ok, "nor_med"),
               all_le5=int(sum(1 for r in ok if r["worst"] <= THR)),
               worst_le5=int(sum(1 for r in ok if r["worst"] <= THR)),
               rows=rows)
    print("== %s ==" % res["tag"])
    print("  参考 %d 帧；配对 %d；缺失 %d；无效四边形 %d"
          % (res["n_ref"], res["n_paired"], res["n_missing"], res["n_invalid"]))
    print("  线误差：中位 %s%%（n=%d）" % (res["line"].get("median"), res["line"].get("n", 0)))
    print("  四角平均：中位 %s%%  p90 %s%%" % (res["mean"].get("median"), res["mean"].get("p90")))
    print("  最差角：中位 %s%%  p90 %s%%" % (res["worst"].get("median"), res["worst"].get("p90")))
    print("  四角全 ≤%.0f%%：%d/%d 帧" % (THR, res["all_le5"], len(ok)))
    print("  切向中位 %s%%、法向中位 %s%%" % (res["tan"].get("median"), res["nor"].get("median")))
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("  -> %s" % a.out)


if __name__ == "__main__":
    main()
