# -*- coding: utf-8 -*-
"""050：多帧掩膜投票 —— 用「台面不动、人在动」把遮挡溢出洗掉。

v8 的问题很具体：YOLO 分割把灰衣人的肩膀也当成台面（掩膜溢出），
于是 minAreaRect / 轮廓拟合的右边落在人身上（684 vs 真值 852）。
但同一个人在不同帧姿势不同，溢出区域也跟着变；而球台在静止机位下不动。
逐像素投票（>40% 帧判为台面）就能把溢出洗掉、把台面留住。

之后从投票掩膜提四边形：轮廓点按粗四边形四条边分配 → 每条边拟合直线 → 求交。

用法
  python tbl50_mask_vote.py --vids 8,12,16 --n 24 --out /gemini/data-1/tbl50_human/mv
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl50_mask_quad as MQ  # noqa: E402
from tbl56_calib import pose_from_quad  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
OUTW = 960


def longest(q):
    return max(float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4))


def pair_to(q, ref):
    best, bq = None, None
    for rev in (False, True):
        qq = q[::-1] if rev else q
        for s in range(4):
            c = np.roll(qq, s, axis=0)
            d = float(np.sum(np.linalg.norm(c - ref, axis=1)))
            if best is None or d < best:
                best, bq = d, c
    return bq


def corner_err(q, g):
    q = np.asarray(q, float).reshape(4, 2)
    g = np.asarray(g, float).reshape(4, 2)
    bq = pair_to(q, g)
    return 100.0 * float(np.mean(np.linalg.norm(bq - g, axis=1))) / max(longest(g), 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vids", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--vote", type=float, default=0.40)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_human/mv")
    ap.add_argument("--json", default="")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--still-only", action="store_true", help="只跑静止机位段（整段投票对运动段无意义）")
    a = ap.parse_args()
    vids = [x.strip() for x in a.vids.split(",") if x.strip()]
    T = json.load(open(os.path.join(D, "tracks_stab.json"), encoding="utf-8"))
    T = T.get("videos", T)
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    from ultralytics import YOLO
    model = YOLO(MODEL)
    os.makedirs(a.out, exist_ok=True)
    results = {}
    STILL = {}
    if a.still_only:
        _p = os.path.join(D, "stab_clean.json")
        if os.path.exists(_p):
            STILL = {k: bool(v.get("still")) for k, v in json.load(open(_p, encoding="utf-8")).items()}
    for vid in vids:
        if a.still_only and not STILL.get(vid, False):
            print("v%s 跳过（运动机位）" % vid)
            continue
        v = T[vid]
        n = int(v["n"])
        frames = v["frames"]
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        W0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        H0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        W = OUTW
        H = int(round(H0 * W / W0 / 2.0)) * 2
        ks = np.linspace(0, n - 1, a.n).astype(int)
        imgs, good_ks = [], []
        for k in ks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(k) - 1, 0))
            ok, fr = cap.read()
            if ok:
                imgs.append(cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA))
                good_ks.append(int(k))
        cap.release()
        if not imgs:
            continue
        acc = np.zeros((H, W), np.float32)
        cnt = 0
        for i in range(0, len(imgs), a.bs):
            batch = imgs[i:i + a.bs]
            res = model.predict(batch, imgsz=960, conf=0.10, verbose=False, device=0, max_det=4)
            for r in res:
                if r.masks is None or len(r.masks.data) == 0:
                    continue
                ms = r.masks.data.cpu().numpy()
                areas = [float((x > 0.5).sum()) for x in ms]
                mk = (ms[int(np.argmax(areas))] > 0.5).astype(np.float32)
                mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_LINEAR)
                acc += (mk > 0.5).astype(np.float32)
                cnt += 1
        if cnt < 5:
            print("v%s 有效帧太少 %d" % (vid, cnt))
            continue
        vote = (acc / cnt >= a.vote).astype(np.uint8) * 255
        # 开闭运算清碎点
        vote = cv2.morphologyEx(vote, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        vote = cv2.morphologyEx(vote, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(vote, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            print("v%s 投票后无掩膜" % vid)
            continue
        cnt_c = max(cnts, key=cv2.contourArea)
        # 初值 = 整段合法帧的中位框
        q0s = [np.asarray(frames[str(k)], float) for k in good_ks if str(k) in frames]
        q0s = [pair_to(q, q0s[0]) for q in q0s]
        q0 = np.median(np.array(q0s), axis=0) if q0s else cv2.boxPoints(cv2.minAreaRect(cnt_c)).astype(float)
        # 掩膜已经干净：先试「凸包逼近 4 点」（最直接），再试「按粗边分配拟合」，
        # 按长宽比是否接近球台 + PnP 是否通过来选。
        cands = []
        qb = MQ.poly4_from_hull(cnt_c)
        if qb is not None:
            cands.append(("poly4", np.asarray(qb, float)))
        lns = MQ.support_lines(cnt_c, q0)
        qs_ = MQ.corners_from_lines(lns) if lns else None
        if qs_ is not None:
            cands.append(("support", np.asarray(qs_, float)))
        from tbl56_calib import rect_aspect as _ra
        pick, pick_sc = None, 1e9
        for name, qc in cands:
            rr, _ff = _ra(qc, W, H)
            if rr is None:
                continue
            ar = max(rr, 1.0 / rr)
            sc = abs(ar - 2.74 / 1.525)
            if sc < pick_sc:
                pick, pick_sc = (name, qc), sc
        if pick is None:
            q = qs_
        else:
            q = pick[1]
        po = pose_from_quad(q, W, H) if q is not None else None
        if pick is not None:
            print("  选 %s（长宽比偏差 %.3f）" % (pick[0], pick_sc))
        rec = dict(vid=vid, n_used=cnt, vote=a.vote,
                   mask_area=round(float(cv2.contourArea(cnt_c)) / (W * H), 3),
                   q0=q0.round(1).tolist(), q=None if q is None else np.asarray(q).round(1).tolist(),
                   pnp=None if po is None else dict(f=round(po["f"], 1), err=round(po["err_corner"], 2),
                                                    cam_z=po["cam_z"], a=po["a"]))
        gts = [(fid, g) for fid, g in GT.items() if int(fid[1:].split("_f")[0]) == int(vid)]
        rec["err"] = []
        for fid, g in gts:
            e0 = corner_err(q0, g)
            e1 = None if q is None else corner_err(q, g)
            rec["err"].append(dict(fid=fid, before=round(e0, 2), after=None if e1 is None else round(e1, 2)))
        results[vid] = rec
        print("v%-3s 帧%d 掩膜面积%.3f  PnP=%s" % (vid, cnt, rec["mask_area"],
              "拒绝" if po is None else "f=%.0f err=%.2f camZ=%.2f a=%.3f" % (po["f"], po["err_corner"], po["cam_z"], po["a"])))
        for e in rec["err"]:
            print("   %s  %.1f%% → %s" % (e["fid"], e["before"], "-" if e["after"] is None else "%.1f%%" % e["after"]))
        # 叠加图：投票掩膜 + 旧框 + 新框 + GT
        mid = good_ks[len(good_ks) // 2]
        base = imgs[len(imgs) // 2].copy()
        overlay = base.copy()
        overlay[vote > 0] = (0.5 * overlay[vote > 0] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
        vis = cv2.addWeighted(overlay, 0.6, base, 0.4, 0)
        cv2.polylines(vis, [np.asarray(q0, np.int32).reshape(-1, 1, 2)], True, (60, 200, 60), 2)
        if q is not None:
            cv2.polylines(vis, [np.asarray(q, np.int32).reshape(-1, 1, 2)], True, (0, 220, 255), 2)
        for fid, g in gts:
            cv2.polylines(vis, [np.asarray(g, np.int32).reshape(-1, 1, 2)], True, (255, 0, 255), 2)
        cv2.putText(vis, "v%s vote-mask  green=old yellow=new magenta=gt" % vid, (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(a.out, "mask_v%s.png" % vid), vote)
        dst = os.path.join(a.out, "mv_v%s.jpg" % vid)
        cv2.imwrite(dst, vis)
        print("   写出", dst)
    if a.json:
        json.dump(results, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
