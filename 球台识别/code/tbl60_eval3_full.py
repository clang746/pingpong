# -*- coding: utf-8 -*-
"""任务-060 三版评测完成版：在 99 标注帧上算证据指标 + 角点候选，填 B/C 两版。

复用 tbl60_eval3.py 的口径。对每帧：
  A = 现行单帧取角
  B = 同四角，但按证据门槛隐藏（cover/spill/corners_in）
  C = B + 角点修正（候选枚举，选矩形自洽且角在掩膜外的解，不往里拖）

显示门槛在开发场次冻结：先按 v19/v1/v6/v9/v15/v74/v87/v20/v48 九段定，
其余场次作为未调阈值场次另报。

输出 /gemini/data-1/tbl50_human/task060/eval3_full.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl60_eval3 as EV  # noqa: E402
import tbl50_mask_quad2 as MQ2  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
DEV = {1, 6, 9, 15, 19, 20, 48, 74, 87}
KEEP = {1, 6, 9, 16, 74}


def evidence(mb, q960, H, W=960):
    qb = np.round(np.asarray(q960, float).reshape(4, 2)).astype(np.int32)
    qm = np.zeros((H, W), np.uint8)
    cv2.fillPoly(qm, [qb], 1)
    qi = int((qm & mb).sum()); qa = int(qm.sum()); ma = int(mb.sum())
    near = cv2.dilate(mb, np.ones((9, 9), np.uint8)) > 0
    cin = [int(near[min(H - 1, max(0, y)), min(W - 1, max(0, x))]) for x, y in qb]
    return dict(cover=round(qi / max(qa, 1), 3),
                spill=round(1 - qi / max(ma, 1), 3),
                corners_in_n=sum(cin), corners_in=cin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=os.path.join(D, "mq2_eval.json"))
    ap.add_argument("--gt", default=os.path.join(D, "gt_quad.json"))
    ap.add_argument("--tracks", default=os.path.join(D, "tracks_v2.json"))
    ap.add_argument("--out", default=os.path.join(D, "task060", "eval3_full.json"))
    ap.add_argument("--cover-min", type=float, default=0.80)
    ap.add_argument("--spill-max", type=float, default=0.25)
    ap.add_argument("--corners-min", type=int, default=3)
    ap.add_argument("--vids", default="")
    a = ap.parse_args()
    EVAL = {r["fid"]: r for r in json.load(open(a.eval, encoding="utf-8"))}
    GTj = json.load(open(a.gt, encoding="utf-8"))
    T = json.load(open(a.tracks, encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    only = set(x.strip() for x in a.vids.split(",") if x.strip())

    from ultralytics import YOLO
    model = YOLO(MODEL)
    rows = {}
    caps = {}
    for fid, g in sorted(GTj.items()):
        e = EVAL.get(fid)
        if not e or not e.get("ok") or not e.get("q"):
            continue
        vid = str(int(fid[1:].split("_f")[0]))
        if only and vid not in only:
            continue
        fno = int(fid.split("_f")[1])
        if vid not in caps:
            caps[vid] = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        cap = caps[vid]
        meta = M[vid]
        W0, H0 = float(meta["W"]), float(meta["H"])
        W = 960; H = int(round(H0 * W / W0 / 2.0)) * 2
        # q0 / gt / 掩膜全都在 960 推理空间，不要再做逆变换（否则重复缩放）
        q0 = np.asarray(e["q"], float).reshape(4, 2)   # 960 空间
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(fno - 1, 0))
        ok, fr = cap.read()
        if not ok:
            continue
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        pred = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=3)[0]
        if pred.masks is None or len(pred.masks.data) == 0:
            continue
        ms = pred.masks.data.cpu().numpy()
        areas = [float((x > 0.5).sum()) for x in ms]
        m960 = cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (W, H),
                          interpolation=cv2.INTER_LINEAR)
        mb = (m960 > 0.5).astype(np.uint8)
        cnts, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        pts = cnt.reshape(-1, 2).astype(float)
        # 显示判断必须用「最终视频轨迹四角」（用户看到的那一个），不是单帧取角
        qt960 = np.asarray(T[vid]["frames"][str(fno)], float).reshape(4, 2) \
            if str(fno) in T.get(vid, {}).get("frames", {}) else q0
        evd = evidence(mb, qt960, H)
        # 候选枚举（角点修正），直接在脚本内枚举
        cands = {"old": q0.copy()}
        p4 = MQ2.poly4_best(cnt)
        if p4 is not None:
            cands["poly4"] = p4
        for tag, init in (("ordered_old", q0), ("ordered_p4", p4)):
            if init is None:
                continue
            qq = MQ2.quad_from_hull_ordered(cnt, init)
            if qq is not None:
                cands[tag] = qq
        for tag, init in (("assign_old", q0), ("assign_p4", p4)):
            if init is None:
                continue
            lns = MQ2.lines_by_assign(pts, init)
            if lns:
                qq = MQ2.corners_from_lines(lns)
                if qq is not None:
                    cands[tag] = qq
        # C 选角：任务单要求「相邻两条实体外沿的投影交点」。
        # ordered_* 正是按凸包顺序分 4 段拟合直线再求交 = 实体边交点，优先；
        # poly4/assign 只在 ordered 无解时兜底；old 是现行滑移解，只在证据充分且
        # ordered 明显更差时保留（防止把好框弄坏）。
        pref = ["ordered_p4", "ordered_old", "old"]
        best_tag, best_q = None, None
        for tag in pref:
            if tag not in cands:
                continue
            ev2 = evidence(mb, cands[tag], H)
            if ev2["cover"] < 0.5:
                continue
            best_tag, best_q = tag, cands[tag]
            break
        # 逐候选误差（考试用，仅记录不参与选择）
        e_detail = {}
        for tag, qq in cands.items():
            es, ew, L = EV.pair_err(qq, g)
            e_detail[tag] = dict(mean=round(es, 2), worst=round(ew, 2))
        es_a, ew_a, L = EV.pair_err(q0, g)
        es_c, ew_c, _ = EV.pair_err(best_q, g) if best_q is not None else (None, None, None)
        qt = T.get(vid, {}).get("frames", {}).get(str(fno))
        ev_q = EV.pair_err(qt, g)[0] if qt else None
        show = int(T.get(vid, {}).get("show", {}).get(str(fno), 0))
        show_b = int(evd["cover"] >= a.cover_min and evd["spill"] <= a.spill_max
                     and evd["corners_in_n"] >= a.corners_min)
        rows[fid] = dict(vid=vid, fno=fno, dev=int(vid) in DEV,
                         L=round(L, 2), A=round(es_a, 2), A_worst=round(ew_a, 2),
                         video=round(ev_q, 2) if ev_q is not None else None,
                         show_old=show, show_b=show_b,
                         evidence=evd, cand_err=e_detail,
                         C_tag=best_tag, C=round(es_c, 2) if es_c is not None else None,
                         C_worst=round(ew_c, 2) if ew_c is not None else None)
        if len(rows) % 10 == 0:
            print("已评 %d 帧" % len(rows), flush=True)
    for c in caps.values():
        c.release()

    def stats(key, subset=None):
        v = [r[key] for r in rows.values() if r.get(key) is not None and (subset is None or subset(r))]
        return EV.agg(v)

    print("\n== 三版验收（同一批 %d 帧）==" % len(rows))
    print("A 单帧取角        ", stats("A"))
    print("A 视频轨迹(含隐藏)", stats("video"))
    print("B 显示子集        ", stats("A", lambda r: r["show_b"]),
          "｜隐藏", sum(1 for r in rows.values() if not r["show_b"]))
    print("C 显示子集        ", stats("C", lambda r: r["show_b"] and r.get("C") is not None))
    print("C 全帧            ", stats("C"))
    print("\nv19 两帧：")
    for fid in ("v0019_f0000604", "v0019_f0001869"):
        if fid in rows:
            r = rows[fid]
            print("  %s A=%.2f%% video=%.2f%% show_old=%d show_b=%d cover=%.2f spill=%.2f corners=%d C=%s(%s)"
                  % (fid, r["A"], r["video"] or -1, r["show_old"], r["show_b"],
                     r["evidence"]["cover"], r["evidence"]["spill"],
                     r["evidence"]["corners_in_n"], r["C"], r["C_tag"]))
    print("\nv1/v6/v9/v16/v74 好框：")
    for vid in KEEP:
        sub = [r for fid, r in rows.items() if r["vid"] == str(vid)]
        if sub:
            print("  v%-3s %s" % (vid, [(x["fno"], x["A"], x["video"], x["show_old"],
                                          x["show_b"], x["C"]) for x in sub]))
    json.dump(dict(rows=rows, params=dict(cover_min=a.cover_min, spill_max=a.spill_max,
                                          corners_min=a.corners_min), dev=sorted(DEV)),
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
