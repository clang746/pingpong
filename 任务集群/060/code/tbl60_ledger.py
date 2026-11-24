# -*- coding: utf-8 -*-
"""任务-060 第一步：v19 逐点记账（同一次推理，20 采样点 + 2 标注帧）。

把每一个显示决策的证据链记成数字：解码帧号/时间、选中主台实例、
缩放与补边的逆变换、该实例掩膜、四边支持、单帧角、视频轨迹角、是否画框及原因。
全部换回同帧原图像素系（左上原点，u 右 v 下）。参考只在考试时算。

输出 /gemini/data-1/tbl50_human/task060/v19_ledger.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl50_mask_quad2 as MQ2  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
OUTW = 960
GT = os.path.join(D, "gt_quad.json")
META = os.path.join(D, "vid_meta.json")


def quad_err(pred, gt):
    """四角整体配对后的平均像素距离 / 最长参考边（%）。"""
    p = np.asarray(pred, float).reshape(4, 2)
    g = np.asarray(gt, float).reshape(4, 2)
    L = max(float(np.linalg.norm(g[i] - g[(i + 1) % 4])) for i in range(4))
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            d = float(np.mean(np.linalg.norm(p - np.roll(gg, s, axis=0), axis=1)))
            if best is None or d < best:
                best = d
    return 100.0 * best / max(L, 1e-6), L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vid", default="19")
    ap.add_argument("--frames", default="", help="额外帧号，逗号分隔（标注帧）")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(D, "task060", "v19_ledger.json"))
    ap.add_argument("--conf", type=float, default=0.10)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    M = {str(x["video_id"]): x for x in json.load(open(META, encoding="utf-8"))}
    meta = M[a.vid]
    n = int(meta["n"]); W0, H0 = float(meta["W"]), float(meta["H"]); fps = float(meta["fps"] or 30)
    # 同帧原图坐标：960 推理空间 → 原图
    sx, sy = W0 / OUTW, H0 / (int(round(float(meta["H"]) * OUTW / W0 / 2.0)) * 2)
    H = int(round(H0 * OUTW / W0 / 2.0)) * 2
    sx, sy = W0 / OUTW, H0 / H

    tracks = json.load(open(os.path.join(D, "tracks_v2.json"), encoding="utf-8"))
    render = json.load(open(os.path.join(D, "tracks_v2_render.json"), encoding="utf-8"))
    tv, rv = tracks[a.vid], render[a.vid]
    GTj = json.load(open(GT, encoding="utf-8"))

    plan = [int(round(i * (n - 1) / float(a.n - 1))) for i in range(a.n)]
    extra = [int(x) for x in a.frames.split(",") if x.strip()]
    ks = sorted(set(plan + extra))
    print("v%s 记账 %d 点（计划 %d + 额外 %d）逆变换 sx=%.4f sy=%.4f"
          % (a.vid, len(ks), len(plan), len(extra), sx, sy), flush=True)

    from ultralytics import YOLO
    model = YOLO(MODEL)
    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % a.vid))
    ledger = []
    for k in ks:
        row = dict(idx=k, t_sec=round(k / fps, 3), in_plan=(k in plan), in_extra=(k in extra))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
        ok, fr = cap.read()
        if not ok:
            row.update(decoded=None, why="解码失败")
            ledger.append(row); continue
        row["decoded_frame"] = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        fr960 = cv2.resize(fr, (OUTW, H), interpolation=cv2.INTER_AREA)
        r = model_predict = model.predict(fr960, imgsz=960, conf=a.conf,
                                          verbose=False, device=0, max_det=3)[0]
        row["instances"] = []
        if r.masks is None or len(r.masks.data) == 0:
            row.update(why="无掩膜实例")
            ledger.append(row); continue
        ms = r.masks.data.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.ones(len(ms))
        areas = [float((x > 0.5).sum()) for x in ms]
        order = sorted(range(len(ms)), key=lambda i: -areas[i])
        for i in order:
            row["instances"].append(dict(i=i, conf=round(float(confs[i]), 4),
                                         area_960=int(areas[i]),
                                         area_pct=round(areas[i] / (OUTW * H), 4)))
        pick = order[0]   # 面积最大 = 近处主台（现行口径）
        row["picked"] = pick
        m960 = cv2.resize(ms[pick].astype(np.float32), (OUTW, H), interpolation=cv2.INTER_LINEAR)
        mk = (m960 > 0.5).astype(np.uint8)
        ys, xs = np.nonzero(mk)
        if len(xs) == 0:
            row.update(why="选中实例掩膜空")
            ledger.append(row); continue
        row["mask_960"] = dict(bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                               area=int(len(xs)),
                               centroid_orig=[round(float(xs.mean()) * sx, 2), round(float(ys.mean()) * sy, 2)])
        q0 = tv["frames"].get(str(k))
        if q0 is None:
            row.update(why="无初值 q0")
            ledger.append(row); continue
        q, sc, tag, info = MQ2.quad_from_mask(m960, q0, OUTW, H)
        if q is None:
            row.update(why="quad_from_mask 无解", score=sc, tag=tag, info=info)
            ledger.append(row); continue
        q_orig = (np.asarray(q, float) * np.array([sx, sy])).tolist()
        q0_orig = (np.asarray(q0, float) * np.array([sx, sy])).tolist()
        row.update(single_960=np.asarray(q, float).round(2).tolist(),
                   single_orig=[[round(x, 2), round(y, 2)] for x, y in q_orig],
                   init_orig=[[round(x, 2), round(y, 2)] for x, y in q0_orig],
                   edge_score_px=round(float(sc), 2), tag=tag,
                   per_edge=info.get("per_edge"), cand_ratio=info.get("ratio"),
                   cand_area=info.get("area"))
        qt = rv["frames"].get(str(k))
        row["video_orig"] = (np.asarray(qt, float) * np.array([sx, sy])).round(2).tolist() if qt else None
        row["show"] = int(rv["show"].get(str(k), 0))
        row["conf_seg"] = rv.get("conf"); row["mode_seg"] = rv.get("mode")
        # 考试：标注帧参考（与实际检测分开，只在有真值时算）
        fid = "v%04d_f%07d" % (int(a.vid), k)
        g = GTj.get(fid)
        if g is not None:
            e_single, L = quad_err(q_orig, g)
            e_video = quad_err(row["video_orig"], g)[0] if row["video_orig"] else None
            row["exam"] = dict(fid=fid, L_orig=round(L * sx, 2),
                               single_err_pct=round(e_single, 2),
                               video_err_pct=None if e_video is None else round(e_video, 2),
                               gt_orig=[[round(x, 2), round(y, 2)] for x, y in np.asarray(g, float) * np.array([sx, sy])])
        ledger.append(row)
        print("k=%-6d t=%7.2fs pick=%d score=%6.2f tag=%-12s show=%d %s"
              % (k, k / fps, pick, sc, tag, row["show"],
                 ("err %.2f%%→%.2f%%" % (e_single, e_video)) if g is not None else ""), flush=True)
    cap.release()
    json.dump(dict(video=a.vid, n=n, fps=fps, orig_wh=[W0, H0], inv_scale=[sx, sy],
                   plan=plan, extra=extra, ledger=ledger),
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
