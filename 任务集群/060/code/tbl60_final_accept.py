# -*- coding: utf-8 -*-
"""任务-060 终版验收：A 原版 / B 只改显示 / C edgefit 角点 + 显示。

用 tbl60_edgefit.py 的全量结果替换角点，复用 tbl60_eval3_full.py 的显示证据口径。
输出 /gemini/data-1/tbl50_human/task060/final_accept.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
DEV = {1, 6, 9, 15, 19, 20, 48, 74, 87}
KEEP = {1, 6, 9, 16, 74}


def quad_err(pred, gt):
    p = np.asarray(pred, float).reshape(4, 2)
    g = np.asarray(gt, float).reshape(4, 2)
    L = max(float(np.linalg.norm(g[i] - g[(i + 1) % 4])) for i in range(4))
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            e = np.linalg.norm(p - np.roll(gg, s, axis=0), axis=1)
            if best is None or e.mean() < best[0]:
                best = (float(e.mean()), float(e.max()))
    return 100.0 * best[0] / max(L, 1e-6), 100.0 * best[1] / max(L, 1e-6)


def evidence(mb, q, H, W=960):
    qb = np.round(np.asarray(q, float).reshape(4, 2)).astype(np.int32)
    qm = np.zeros((H, W), np.uint8)
    cv2.fillPoly(qm, [qb], 1)
    qi = int((qm & mb).sum()); qa = int(qm.sum()); ma = int(mb.sum())
    near = cv2.dilate(mb, np.ones((9, 9), np.uint8)) > 0
    cin = [int(near[min(H - 1, max(0, y)), min(W - 1, max(0, x))]) for x, y in qb]
    return dict(cover=round(qi / max(qa, 1), 3), spill=round(1 - qi / max(ma, 1), 3),
                corners_n=sum(cin))


def agg(vals):
    if not vals:
        return dict(n=0)
    v = sorted(vals)
    return dict(n=len(v), median=round(float(np.median(v)), 2),
                p90=round(v[int(.9*(len(v)-1))], 2),
                le2=sum(x <= 2 for x in v), le5=sum(x <= 5 for x in v),
                gt10=sum(x > 10 for x in v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=os.path.join(D, "mq2_eval.json"))
    ap.add_argument("--gt", default=os.path.join(D, "gt_quad.json"))
    ap.add_argument("--edgefit", default=os.path.join(D, "task060", "edgefit_eval.json"))
    ap.add_argument("--tracks", default=os.path.join(D, "tracks_v2.json"))
    ap.add_argument("--out", default=os.path.join(D, "task060", "final_accept.json"))
    ap.add_argument("--cover-min", type=float, default=0.80)
    ap.add_argument("--spill-max", type=float, default=0.25)
    ap.add_argument("--corners-min", type=int, default=1)
    ap.add_argument("--max-gap-sec", type=float, default=12.0, help="距最近过线采样点的最大秒数")
    a = ap.parse_args()
    EVAL = {r["fid"]: r for r in json.load(open(a.eval, encoding="utf-8"))}
    EF = json.load(open(a.edgefit, encoding="utf-8"))
    GTj = json.load(open(a.gt, encoding="utf-8"))
    T = json.load(open(a.tracks, encoding="utf-8"))
    # 段级证据：每个视频的过线采样点（任务单第二步：按有效观测支持的时间范围显示）
    CL = json.load(open(os.path.join(D, "task060", "v19_cover.json"), encoding="utf-8"))
    overline_by_vid = {}
    for r in CL["rows"]:
        if r.get("cover") is not None and r["cover"] >= 0.80 and r["spill"] <= 0.25 \
           and r.get("corners_in_n", 0) >= 1:
            overline_by_vid.setdefault(str(CL["video"]), []).append(r["idx"])
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    from ultralytics import YOLO
    model = YOLO(MODEL)
    caps, rows = {}, {}
    for fid, g in sorted(GTj.items()):
        e = EVAL.get(fid)
        if not e or not e.get("q"):
            continue
        vid = str(int(fid[1:].split("_f")[0])); fno = int(fid.split("_f")[1])
        if vid not in caps:
            caps[vid] = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        cap = caps[vid]; meta = M[vid]
        W0, H0 = float(meta["W"]), float(meta["H"])
        W = 960; H = int(round(H0 * W / W0 / 2.0)) * 2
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
        mb = (cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (W, H),
                         interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        q0 = np.asarray(e["q"], float).reshape(4, 2)
        ef = EF.get(fid)
        q_c = np.asarray(ef["q"], float).reshape(4, 2) if ef and ef.get("e1") is not None else q0
        qt = T[vid]["frames"].get(str(fno))
        # A
        a_err, a_w = quad_err(q0, g)
        v_err, v_w = quad_err(qt, g) if qt else (None, None)
        # 显示证据用最终 C 角（用户将看到的）
        evd = evidence(mb, q_c, H)
        show = int(evd["cover"] >= a.cover_min and evd["spill"] <= a.spill_max
                   and evd["corners_n"] >= a.corners_min)
        fps = float(M[vid].get("fps") or 30)
        ol = overline_by_vid.get(vid, [])
        gap_sec = min((abs(fno - o) / fps for o in ol), default=1e9)
        # 只对有完整 20 点账本的段启用时段门槛；其余段靠逐帧证据
        if vid in overline_by_vid and gap_sec > a.max_gap_sec:
            show = 0
        c_err, c_w = quad_err(q_c, g)
        rows[fid] = dict(vid=vid, fno=fno, dev=int(vid) in DEV,
                         A=round(a_err,2), A_worst=round(a_w,2),
                         video=round(v_err,2) if v_err else None,
                         show_old=int(T[vid]["show"].get(str(fno),0)),
                         show_c=show, C=round(c_err,2), C_worst=round(c_w,2),
                         edgefit_ok=bool(ef and ef.get("e1") is not None),
                         evidence=evd, gap_sec=round(gap_sec, 2) if ol else None)
    for c in caps.values():
        c.release()
    print("== 终版三版验收（同一批 %d 帧）==" % len(rows))
    print("A 单帧取角(原版)  ", agg([r["A"] for r in rows.values()]))
    print("A 视频轨迹(含隐藏)", agg([r["video"] for r in rows.values() if r["video"] is not None]))
    print("B 显示子集(原角)  ", agg([r["A"] for r in rows.values() if r["show_c"]]),
          "显示", sum(r["show_c"] for r in rows.values()), "/", len(rows))
    print("C 显示子集(edgefit)", agg([r["C"] for r in rows.values() if r["show_c"]]))
    print("C 全帧            ", agg([r["C"] for r in rows.values()]))
    print("新增隐藏", sum(1 for r in rows.values() if r["show_old"]==1 and not r["show_c"]),
          "原隐藏现显示", sum(1 for r in rows.values() if r["show_old"]==0 and r["show_c"]))
    print("\nv19:")
    for fid in ("v0019_f0000604","v0019_f0001869"):
        if fid in rows:
            r=rows[fid]; print(" ",fid,"A %.2f%% video %.2f%% C %.2f%% show %d→%d edgefit_ok=%s"%(
                r["A"],r["video"] or -1,r["C"],r["show_old"],r["show_c"],r["edgefit_ok"]))
    print("\nkeep 好框:")
    for vid in sorted(KEEP):
        sub=[(r["fno"],r["A"],r["video"],r["C"],r["show_old"],r["show_c"])
             for r in rows.values() if r["vid"]==str(vid)]
        print(" v%-3s"%vid,sub)
    print("\n未调阈值场次:")
    nd=[r for r in rows.values() if not r["dev"]]
    print(" C 显示子集",agg([r["C"] for r in nd if r["show_c"]]),
          "显示",sum(r["show_c"] for r in nd),"/",len(nd))
    json.dump(dict(rows=rows,params=dict(cover_min=a.cover_min,spill_max=a.spill_max,
                                         corners_min=a.corners_min)),
              open(a.out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
    print("写出",a.out)


if __name__=="__main__": main()
