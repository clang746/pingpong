# -*- coding: utf-8 -*-
"""任务-060 验收：同一批 99 帧、同一套权重，三版对照。

口径（任务单）：四角按相邻关系整体配对（4 起点 x 2 绕向），像素距离 / 该帧最长参考边 L，
每帧 = 四角欧氏距离均值 / L × 100；另报最差角。无解留分母、排序末尾。

三版：
  A_original  现行单帧取角（mq2_eval.json）
  B_display   四角不变，按证据门槛隐藏（cover/spill/corners_in，20 采样点最差帧）
  C_corner    B + 角点修正（候选枚举取矩形自洽解，不往掩膜拖）

同一批 99 帧，报：分母、无解、中位、≤2% 帧数；显示子集另报覆盖率、
>10% 错框数、四角各自 ≤5% 帧数；v19 两帧与 v1/v6/v9/v16/v74 逐帧对照。

输出 /gemini/data-1/tbl50_human/task060/eval3.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl50_mask_quad2 as MQ2  # noqa: E402
import tbl44_geom as G  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
GT = os.path.join(D, "gt_quad.json")


def pair_err(pred, gt):
    p = np.asarray(pred, float).reshape(4, 2)
    g = np.asarray(gt, float).reshape(4, 2)
    L = max(float(np.linalg.norm(g[i] - g[(i + 1) % 4])) for i in range(4))
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            gp = np.roll(gg, s, axis=0)
            e = np.linalg.norm(p - gp, axis=1)
            d = float(e.mean())
            if best is None or d < best[0]:
                best = (d, e)
    return 100.0 * best[0] / max(L, 1e-6), 100.0 * best[1].max() / max(L, 1e-6), L


def agg(vals):
    if not vals:
        return dict(n=0)
    vals = sorted(vals)
    return dict(n=len(vals), median=round(float(np.median(vals)), 2),
                p90=round(float(vals[int(.9 * (len(vals) - 1))]), 2),
                le2=sum(1 for x in vals if x <= 2.0),
                le5=sum(1 for x in vals if x <= 5.0),
                gt10=sum(1 for x in vals if x > 10.0))


def corner_candidates(m960, q0, W, H, cnt, pts):
    """枚举取角法；返回 {tag: quad}。禁止往掩膜里拖。"""
    out = {"old": np.asarray(q0, float)}
    p4 = MQ2.poly4_best(cnt)
    if p4 is not None:
        out["poly4"] = p4
    for tag, init in (("ordered_old", q0), ("ordered_p4", p4)):
        if init is None:
            continue
        qq = MQ2.quad_from_hull_ordered(cnt, init)
        if qq is not None:
            out[tag] = qq
    for tag, init in (("assign_old", q0), ("assign_p4", p4)):
        if init is None:
            continue
        lns = MQ2.lines_by_assign(pts, init)
        if lns:
            qq = MQ2.corners_from_lines(lns)
            if qq is not None:
                out[tag] = qq
    # 矩形重投影（3D 约束）
    for tag in list(out):
        q = out[tag]
        try:
            f = G.focal_from_quad(q, W, H)
            if f is None or not (0.2 * W <= f <= 4.0 * W):
                continue
            pose = G.pose_from_quad(q, f, W, H)
            if pose:
                out[tag + "_rect"] = G.quad_from_pose(pose, f, W, H)
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=os.path.join(D, "mq2_eval.json"))
    ap.add_argument("--gt", default=GT)
    ap.add_argument("--tracks", default=os.path.join(D, "tracks_v2.json"))
    ap.add_argument("--out", default=os.path.join(D, "task060", "eval3.json"))
    ap.add_argument("--threshold", type=float, default=0.8, help="显示门槛探针（开发用）")
    a = ap.parse_args()
    EVAL = {r["fid"]: r for r in json.load(open(a.eval, encoding="utf-8"))}
    GTj = json.load(open(a.gt, encoding="utf-8"))
    T = json.load(open(a.tracks, encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}

    # 三版逐帧记录
    rows = {}
    for fid, g in GTj.items():
        e = EVAL.get(fid)
        if not e or not e.get("ok") or not e.get("q"):
            continue
        vid = str(int(fid[1:].split("_f")[0]))
        fno = int(fid.split("_f")[1])
        q_single = np.asarray(e["q"], float).reshape(4, 2)
        es, ew, L = pair_err(q_single, g)
        qt = T.get(vid, {}).get("frames", {}).get(str(fno))
        ev, wv, _ = pair_err(qt, g) if qt else (None, None, None)
        rows[fid] = dict(vid=vid, fno=fno, L=round(L, 2),
                         A_single=round(es, 2), A_worst=round(ew, 2),
                         A_show=int(T.get(vid, {}).get("show", {}).get(str(fno), 0)),
                         B_single=round(es, 2), B_video=round(ev, 2) if ev is not None else None,
                         tag=e.get("tag"), score=e.get("score"))

    def report(key, subset=None):
        v = [r[key] for r in rows.values() if r.get(key) is not None and (subset is None or subset(r))]
        return agg(v)

    print("== 验收三版（99 标注帧）==")
    print("A 原版单帧取角       ", report("A_single"))
    print("A 现行视频轨迹(含隐藏)", report("A_video") if "A_video" in rows[list(rows)[0]] else "(未填)")
    print("B 只改显示-单帧      ", report("B_single"))
    print("B 只改显示-显示子集  ", report("B_video", lambda r: r["A_show"] == 1))
    json.dump(dict(rows=rows, note="B/C 门槛与角点修正待第二步填充",
                   stamp="060-stage1"),
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
