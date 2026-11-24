# -*- coding: utf-8 -*-
"""任务-061 §11.3 步骤2：v58 局部大变化核验、v61 目标错位核验、D 候选传递窗口连续性。

只做三项测量，不做发布：
  1) 逐 0.1 秒相位相关（480 宽，保留 response 与帧差能量）：找突变、算累计位移。
  2) 从一个来源帧的台面掩膜内部撒点，逐步 LK 跟踪到目标帧：存活点数、正向/反向残差。
  3) v58/v61 的掩膜轨迹（1 秒格）与人工四角的相对位置：是否换到另一张台。
输出 /gemini/data-1/tbl50_human/task061/continuity.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
AW = 480


def motion_series(vid, meta, step=3):
    W = AW
    H = int(round(float(meta["H"]) * W / float(meta["W"]) / 2.0)) * 2
    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
    prev = None
    rows = []
    idx = 0
    win = cv2.createHanningWindow((W, H), cv2.CV_32F)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            g = cv2.cvtColor(cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None:
                (dx, dy), resp = cv2.phaseCorrelate(prev, g, win)
                diff = float(np.mean(np.abs(g - prev)))
                rows.append(dict(k=idx, dx=round(float(dx), 2), dy=round(float(dy), 2),
                                 resp=round(float(resp), 4), diff=round(diff, 2)))
            prev = g
        idx += 1
    cap.release()
    return dict(W=W, H=H, step=step, rows=rows)


def track_window(vid, meta, k_from, k_to, thr=1.2):
    """来源帧掩膜内撒点，逐步 LK 跟到目标帧；返回存活点与正反向误差。"""
    W = 960
    H = int(round(float(meta["H"]) * W / float(meta["W"]) / 2.0)) * 2
    from ultralytics import YOLO
    model = YOLO(MODEL)
    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))

    def grab(k):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
        ok, fr = cap.read()
        return cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA) if ok else None

    f0 = grab(k_from)
    if f0 is None:
        cap.release()
        return dict(ok=False, why="读帧失败")
    p = model.predict(f0, imgsz=960, conf=0.10, verbose=False, device=0, max_det=6)[0]
    if p.masks is None or len(p.masks.data) == 0:
        cap.release()
        return dict(ok=False, why="来源帧无掩膜")
    arr = p.masks.data.cpu().numpy()
    areas = [float((x > 0.5).sum()) for x in arr]
    m = (cv2.resize(arr[int(np.argmax(areas))].astype(np.float32), (W, H),
                    interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
    ys, xs = np.where(m > 0)
    if len(xs) < 50:
        cap.release()
        return dict(ok=False, why="掩膜太小")
    pick = np.random.RandomState(0).choice(len(xs), size=min(160, len(xs)), replace=False)
    pts = np.stack([xs[pick], ys[pick]], 1).astype(np.float32).reshape(-1, 1, 2)
    g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    prev_g = g0
    alive = np.ones(len(pts), bool)
    total_res = 0.0
    n_step = 0
    k = k_from
    gth = max(1, int(meta.get("fps") or 30) // 10)     # 0.1 秒一步
    direction = 1 if k_to >= k_from else -1
    while (k < k_to) if direction > 0 else (k > k_to):
        k2 = min(k + gth, k_to) if direction > 0 else max(k - gth, k_to)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(k2 - 1, 0))
        ok, fr = cap.read()
        if not ok:
            break
        g2 = cv2.cvtColor(cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2GRAY)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, g2, pts, None,
                                              winSize=(21, 21), maxLevel=3)
        if nxt is None:
            break
        back, st2, _ = cv2.calcOpticalFlowPyrLK(g2, prev_g, nxt, None,
                                                winSize=(21, 21), maxLevel=3)
        fb = np.linalg.norm((back - pts).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < thr)
        alive &= good
        if alive.sum() < 8:
            break
        total_res += float(np.median(fb[good])) if good.sum() else 0.0
        n_step += 1
        pts = nxt.reshape(-1, 1, 2)
        prev_g = g2
        k = k2
    # 目标帧：与来源帧同名点是否落在目标帧掩膜里
    ft = grab(k_to)
    hit = None
    if ft is not None:
        p2 = model.predict(ft, imgsz=960, conf=0.10, verbose=False, device=0, max_det=6)[0]
        if p2.masks is not None and len(p2.masks.data):
            a2 = p2.masks.data.cpu().numpy()
            ar2 = [float((x > 0.5).sum()) for x in a2]
            m2 = (cv2.resize(a2[int(np.argmax(ar2))].astype(np.float32), (W, H),
                             interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
            ps = pts.reshape(-1, 2)[alive]
            if len(ps):
                inb = [int(m2[min(H - 1, int(y)), min(W - 1, int(x))]) for x, y in ps]
                hit = round(float(np.mean(inb)), 3)
    cap.release()
    return dict(ok=True, n_start=len(pts), n_alive=int(alive.sum()), n_step=n_step,
                mean_fb=round(total_res / max(n_step, 1), 2),
                frac_in_target_mask=hit, k_end=k)


def mask_traj(vid, meta, gt, model):
    """1 秒格：最大掩膜与人工四角的相对位置（只对有 GT 的段看错位）。"""
    W = 960
    H = int(round(float(meta["H"]) * W / float(meta["W"]) / 2.0)) * 2
    n = int(meta["n"])
    fps = float(meta.get("fps") or 30)
    gtf = {int(f.split("_f")[1]): np.asarray(g, float).reshape(4, 2)
           for f, g in gt.items() if f.startswith("v%04d_f" % int(vid))}
    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
    rows = []
    idx = 0
    step = max(1, int(round(fps)))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            p = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=6)[0]
            rec = dict(k=idx, sec=round(idx / fps, 1), n_inst=0)
            if p.masks is not None and len(p.masks.data):
                a = p.masks.data.cpu().numpy()
                ar = [float((x > 0.5).sum()) for x in a]
                m = (cv2.resize(a[int(np.argmax(ar))].astype(np.float32), (W, H),
                                interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
                ys, xs = np.where(m > 0)
                rec.update(n_inst=len(a), area=int(m.sum()),
                           cx=round(float(xs.mean()), 1), cy=round(float(ys.mean()), 1),
                           bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
                # 与同一秒最近 GT 帧比（GT 稀疏，只作参考）
                if gtf:
                    kg = min(gtf, key=lambda t: abs(t - idx))
                    if abs(kg - idx) <= step:
                        g = gtf[kg]
                        gm = np.zeros((H, W), np.uint8)
                        cv2.fillPoly(gm, [np.round(g).astype(np.int32)], 1)
                        inter = int((m & gm).sum())
                        rec.update(gt_key="v%04d_f%07d" % (int(vid), kg),
                                   iou_gt=round(inter / max(int((m | gm).sum()), 1), 3),
                                   gt_cov=round(inter / max(int(gm.sum()), 1), 3),
                                   area_ratio=round(int(m.sum()) / max(int(gm.sum()), 1), 3),
                                   gt_bbox=[int(g[:, 0].min()), int(g[:, 1].min()),
                                            int(g[:, 0].max()), int(g[:, 1].max())])
            rows.append(rec)
        idx += 1
    cap.release()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vids", default="1,16,17,18,22,39,45,53,55,58,61")
    ap.add_argument("--refs", default=os.path.join(D, "task061", "d_compare.json"))
    ap.add_argument("--out", default=os.path.join(D, "task061", "continuity.json"))
    ap.add_argument("--traj-vids", default="58,61")
    ap.add_argument("--windows-only", action="store_true")
    a = ap.parse_args()
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    M = {str(x["video_id"]): x for x in
         json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    REF = json.load(open(a.refs, encoding="utf-8")) if os.path.exists(a.refs) else {}
    from ultralytics import YOLO
    model = YOLO(MODEL)
    out = {}
    for vid in [x.strip() for x in a.vids.split(",") if x.strip()]:
        meta = M[vid]
        mo = None if a.windows_only else motion_series(vid, meta)
        rows = (mo or {}).get("rows") or []
        mag = np.array([np.hypot(r["dx"], r["dy"]) for r in rows]) if rows else np.zeros(1)
        resp = np.array([r["resp"] for r in rows]) if rows else np.zeros(1)
        order = np.argsort(-mag)[:5]
        item = dict(n=len(rows), med=round(float(np.median(mag)), 3),
                    p90=round(float(np.percentile(mag, 90)), 3),
                    mx=round(float(mag.max()), 2),
                    mx_at=[dict(k=rows[i]["k"], dx=rows[i]["dx"], dy=rows[i]["dy"],
                                resp=rows[i]["resp"], diff=rows[i]["diff"]) for i in order] if rows else [],
                    low_resp=int((resp < 0.10).sum()))
        # 累计位移范围（整段）
        if rows:
            dxs = np.cumsum([r["dx"] for r in rows])
            dys = np.cumsum([r["dy"] for r in rows])
            item["cum_range"] = [round(float(dxs.min()), 1), round(float(dxs.max()), 1),
                                 round(float(dys.min()), 1), round(float(dys.max()), 1)]
            # 最大 1 秒窗口位移（0.1 秒 10 步）
            win = 10
            if len(mag) > win:
                d1 = np.array([np.hypot(dxs[i + win] - dxs[i], dys[i + win] - dys[i])
                               for i in range(len(mag) - win)])
                j = int(np.argmax(d1))
                item["max_1s"] = round(float(d1[j]), 2)
                item["max_1s_at_sec"] = round(rows[j]["k"] / float(meta.get("fps") or 30), 1)
        # D 候选的传递窗口连续性
        if vid in REF and REF[vid].get("gt"):
            wins = []
            for key, row in REF[vid]["gt"].items():
                kt = int(key.split("_f")[1])
                fr = (REF[vid].get("frames") or {}).get(str(kt)) or {}
                it = fr.get("M3") or {}
                if not it.get("ref"):
                    continue
                tr = track_window(vid, meta, int(it["ref"]), kt)
                wins.append(dict(target=kt, target_sec=row["sec"], ref=it["ref"],
                                 ref_sec=it.get("ref_sec"), ref_mot=it.get("ref_mot"),
                                 ref_miou=it.get("ref_miou"),
                                 gt_err=(row.get("M3") or {}).get("err"),
                                 m1_err=(row.get("M1") or {}).get("err"),
                                 transfer_ev=it.get("ev"),
                                 track=tr))
            item["windows"] = wins
        # v58/v61 掩膜轨迹
        if (not a.windows_only) and vid in [x.strip() for x in a.traj_vids.split(",") if x.strip()]:
            item["traj"] = mask_traj(vid, meta, GT, model)
        out[vid] = item
        print("v%-3s 窗口 %d" % (vid, len(item.get("windows") or [])), flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("写出", a.out)


if __name__ == "__main__":
    main()
