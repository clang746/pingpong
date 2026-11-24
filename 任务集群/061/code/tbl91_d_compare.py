# -*- coding: utf-8 -*-
"""任务-061 §11.3 步骤1：六段 D 候选 + 三个对照的同源帧四方法对照。

口径（逐条对应技术负责人 §11.3-1）：
  - 同一检测输出：每帧一次 YOLO（conf 0.10，imgsz 960，max_det 6），所有方法共用。
  - 同一取角器：tbl60_edgefit.edgefit，band 按短边收紧（对四种方法完全一致）。
  - 同一源帧：所有方法都在标注帧的原帧号上评估，GT 为 960 宽图像系。
四种方法：
  M1 单帧最大块            —— 现用基线做法
  M2 同帧候选合并          —— IoU(与最大块)>=0.35 的实例取像素并集（疑多桌不并入）
  M3 自动选一个可靠参考帧  —— 只用「掩膜未被边缘截断 + 掩膜填满四边形 + 邻近时刻一致」
                              三条自身信号选参考，禁止读 GT/低覆盖清单/事后早帧号
  M4 跨帧像素掩膜合并      —— 同帧组合固定为 M2，跨帧按 IoU>=0.30 聚成同一张台后并集
输出：/gemini/data-1/tbl50_human/task061/d_compare.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl60_edgefit as EF  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
OUTW = 960


def order_quad(pts):
    p = np.asarray(pts, float)
    c = p.mean(0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(ang)]
    s = p[:, 0] + p[:, 1]
    return np.roll(p, -int(np.argmin(s)), axis=0)


def approx4(mask):
    """凸包 + 多边形近似取 4 顶点：作为 edgefit 的初值（minAreaRect 在 6:1 扁台上必失败）。"""
    cnts = cv2.findContours((mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    per = cv2.arcLength(hull, True)
    best = None
    for eps in (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1):
        ap = cv2.approxPolyDP(hull, eps * per, True).reshape(-1, 2)
        if len(ap) == 4:
            d = float(np.linalg.norm(ap - np.roll(ap, 1, axis=0), axis=1).sum())
            if best is None or d > best[0]:
                best = (d, ap)
    return None if best is None else order_quad(best[1])


def fit_quad(mask_f, W, H, min_area=400):
    """掩膜 -> 四角。四种方法完全同一口径（已用 v1/v16/v18/v22/v53/v55 标定）。

    初值优先 approx4；band0=0.14 与 H 发布版一致，再退 0.10，最后退 minAreaRect。
    """
    m = (mask_f > 0.5).astype(np.uint8)
    cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cnts:
        return None, dict(fit="none", why="无轮廓")
    cnt = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(cnt) < min_area:
        return None, dict(fit="none", why="面积过小")
    q0 = approx4(mask_f)
    init = "approx4"
    if q0 is None:
        q0 = order_quad(cv2.boxPoints(cv2.minAreaRect(cnt)))
        init = "rect"
    for band in (0.14, 0.10):
        q, info = EF.edgefit(mask_f, q0, W, H, band0=band)
        if q is not None:
            return q, dict(fit="edgefit", init=init, band=band, nk=info.get("nk"))
    return q0, dict(fit=init, why="edgefit 失败")


def evidence(mb, q, H, W=OUTW):
    qb = np.round(np.asarray(q, float).reshape(4, 2)).astype(np.int32)
    qm = np.zeros((H, W), np.uint8)
    cv2.fillPoly(qm, [qb], 1)
    qi = int((qm & mb).sum())
    qa = int(qm.sum())
    ma = int(mb.sum())
    near = cv2.dilate(mb, np.ones((9, 9), np.uint8)) > 0
    cin = [int(near[min(H - 1, max(0, int(y))), min(W - 1, max(0, int(x)))]) for x, y in qb]
    return dict(cover=round(qi / max(qa, 1), 4), spill=round(1 - qi / max(ma, 1), 4),
                corners_n=sum(cin))


def poly_metrics(pred, gt, W, H):
    def m(q):
        a = np.zeros((H, W), np.uint8)
        cv2.fillPoly(a, [np.round(np.asarray(q)).astype(np.int32)], 1)
        return a
    a, b = m(pred), m(gt)
    inter = int((a & b).sum())
    return dict(cov=round(inter / max(int(b.sum()), 1), 4),
                prec=round(inter / max(int(a.sum()), 1), 4))


def iou_mask(a, b):
    inter = int((a & b).sum())
    un = int((a | b).sum())
    return inter / max(un, 1)


def build_union(masks, ref_mask):
    uni = np.zeros_like(ref_mask)
    used = 0
    for m in masks:
        if iou_mask(m, ref_mask) >= 0.30:
            uni |= m
            used += 1
    if used:
        uni = cv2.morphologyEx(uni, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return uni, used


def run(vid, args, model, M, GTj):
    meta = M[vid]
    W0, H0 = float(meta["W"]), float(meta["H"])
    W = OUTW
    H = int(round(H0 * W / W0 / 2.0)) * 2
    n = int(meta["n"])
    fps = float(meta.get("fps") or 30)
    step = max(1, int(round(fps)))                      # ~1 秒一格
    gtf = sorted(int(f.split("_f")[1]) for f in GTj if f.startswith("v%04d_f" % int(vid)))
    grid = sorted(set(list(range(0, n, step)) + gtf))
    need = set(grid)

    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
    per = {}
    g480 = {}
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx not in need:
            idx += 1
            continue
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        g480[idx] = cv2.cvtColor(cv2.resize(fr, (480, H // 2),
                                            interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        p = model.predict(fr, imgsz=960, conf=args.conf, verbose=False,
                          device=args.device, max_det=6)[0]
        inst = []
        if p.masks is not None and len(p.masks.data) > 0:
            arr = p.masks.data.cpu().numpy()
            confs = p.boxes.conf.cpu().numpy() if p.boxes is not None else np.ones(len(arr))
            for i, mm in enumerate(arr):
                mk = (cv2.resize(mm.astype(np.float32), (W, H),
                                 interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
                a = int(mk.sum())
                if a < 500:
                    continue
                ys, xs = np.where(mk > 0)
                inst.append(dict(mask=mk, area=a, conf=float(confs[i]),
                                 bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))
        per[idx] = inst
        idx += 1
    cap.release()

    # 画面位移（480 宽，直接两帧相位相关，带缓存）：参考帧/并集帧必须与目标帧基本没动
    han = cv2.createHanningWindow((480, H // 2), cv2.CV_32F)
    _mc = {}

    def mot(a, b):
        key = (a, b) if a < b else (b, a)
        if key in _mc:
            return _mc[key]
        if a not in g480 or b not in g480:
            _mc[key] = 1e9
            return 1e9
        try:
            (dx, dy), _ = cv2.phaseCorrelate(g480[a].astype(np.float32),
                                             g480[b].astype(np.float32), han)
            v = float(np.hypot(dx, dy))
        except cv2.error:
            v = 1e9
        _mc[key] = v
        return v

    # 每帧 M1/M2
    base = {}
    for k in grid:
        inst = per.get(k) or []
        if not inst:
            base[k] = dict(n_inst=0, M1=None, M2=None)
            continue
        big = max(inst, key=lambda x: x["area"])
        m1 = big["mask"]
        q1, i1 = fit_quad(m1.astype(np.float32), W, H)
        # 同帧候选合并：与最大块 IoU>=0.35（疑多桌不并入，只并同一张台的兄弟块）
        keep = [x for x in inst if iou_mask(x["mask"], m1) >= 0.35]
        m2 = m1.copy()
        for x in keep:
            m2 |= x["mask"]
        if len(keep) > 1:
            m2 = cv2.morphologyEx(m2, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        q2, i2 = fit_quad(m2.astype(np.float32), W, H)
        base[k] = dict(
            n_inst=len(inst),
            merge_n=len(keep),
            extra_inst=bool(len(inst) > 1 and len(keep) < len(inst)),
            bbox=big["bbox"],
            M1=dict(q=None if q1 is None else np.round(q1, 2).tolist(),
                    ev=None if q1 is None else evidence(m1, q1, H),
                    fit=i1.get("fit"), why=i1.get("why"),
                    mask_area=int(m1.sum())),
            M2=dict(q=None if q2 is None else np.round(q2, 2).tolist(),
                    ev=None if q2 is None else evidence(m2, q2, H),
                    fit=i2.get("fit"), why=i2.get("why"),
                    mask_area=int(m2.sum())),
            _m2=m2,
        )

    valid = [k for k in grid if base[k].get("M2") and base[k]["M2"]["q"]]
    # 自动选参考帧：三条自身信号，不读 GT
    ref_choice = {}
    for k in valid:
        cand = []
        for j in valid:
            if abs(j - k) < 2 * step:
                continue
            b = base[j]["M2"]
            ev = b["ev"]
            bb = base[j]["bbox"]
            touch = (bb[0] <= 2 or bb[1] <= 2 or bb[2] >= W - 3 or bb[3] >= H - 3)
            quad = np.asarray(b["q"], float)
            qa = abs(cv2.contourArea(quad.astype(np.float32)))
            fill = base[j]["M2"]["mask_area"] / max(qa, 1.0)
            # 邻近时刻一致：与前后 1 格四角的平均位移 / 画面宽
            st = []
            for jj in (j - step, j + step):
                if jj in base and base[jj].get("M2") and base[jj]["M2"]["q"]:
                    st.append(float(np.mean(np.linalg.norm(
                        np.asarray(base[jj]["M2"]["q"], float) - quad, axis=1))) / W)
            if not st:
                continue
            stab = max(st)
            miou = iou_mask(base[j]["_m2"], base[k]["_m2"])
            dmot = mot(j, k)
            ok = (ev["cover"] >= 0.88 and ev["spill"] <= 0.18 and ev["corners_n"] >= 1
                  and not touch and 0.80 <= fill <= 1.25 and stab <= 0.025
                  and miou >= 0.35 and dmot <= 4.0)
            if not ok:
                continue
            score = ev["cover"] - ev["spill"] - 1.5 * stab - 0.25 * dmot
            cand.append((score, j, ev, stab, fill, miou, dmot))
        if not cand:
            ref_choice[k] = None
        else:
            cand.sort(key=lambda x: -x[0])
            s, j, ev, stab, fill, miou, dmot = cand[0]
            ref_choice[k] = dict(ref=j, score=round(s, 3), cover=ev["cover"],
                                 spill=ev["spill"], stab=round(stab, 4),
                                 fill=round(fill, 3), miou=round(miou, 3),
                                 mot=round(dmot, 2), n_cand=len(cand))

    # 跨帧合并：只允许「目标帧 ±15 秒」且画面基本没动、且与目标掩膜重叠的同台帧
    vk = [k for k in valid]
    small = []
    for k in vk:
        sm = cv2.resize(base[k]["_m2"], (W // 4, H // 4), interpolation=cv2.INTER_NEAREST)
        small.append(sm.reshape(-1).astype(np.float32))
    SM = np.asarray(small) if small else np.zeros((0, 1), np.float32)
    if len(SM):
        inter = SM @ SM.T
        area = SM.sum(1)
        un = area[:, None] + area[None, :] - inter
        IOU = inter / np.maximum(un, 1.0)
    else:
        IOU = np.zeros((0, 0), np.float32)
    idx_of = {k: i for i, k in enumerate(vk)}
    win = int(15 * fps)
    union_of = {}
    for k in vk:
        i = idx_of[k]
        pick = []
        for j in vk:
            if abs(j - k) > win:
                continue
            if IOU[i, idx_of[j]] < 0.30:
                continue
            if mot(j, k) > 4.0:
                continue
            pick.append(j)
        if k not in pick:
            pick.append(k)
        uni = np.zeros((H, W), np.uint8)
        for j in pick:
            uni |= base[j]["_m2"]
        uni = cv2.morphologyEx(uni, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        med_a = float(np.median([base[j]["M2"]["mask_area"] for j in pick]))
        union_ratio = uni.sum() / max(med_a, 1.0)
        union_of[k] = (uni, len(pick), union_ratio)

    out = {}
    for k in grid:
        rec = base.get(k)
        if not rec or not rec.get("M1"):
            out[str(k)] = dict(sec=round(k / fps, 2), n_inst=0)
            continue
        item = dict(sec=round(k / fps, 2), n_inst=rec["n_inst"], merge_n=rec["merge_n"],
                    extra_inst=rec.get("extra_inst", False), bbox=rec["bbox"])
        for tag in ("M1", "M2"):
            item[tag] = dict(q=rec[tag]["q"], ev=rec[tag]["ev"], fit=rec[tag]["fit"],
                             why=rec[tag]["why"], area=rec[tag]["mask_area"])
        # M3
        rc = ref_choice.get(k)
        if rc is None:
            item["M3"] = dict(q=None, ref=None, why="无合格参考帧")
        else:
            qr = base[rc["ref"]]["M2"]["q"]
            mm = base[k]["_m2"]
            item["M3"] = dict(q=qr, ev=evidence(mm, qr, H), ref=rc["ref"],
                              ref_sec=round(rc["ref"] / fps, 2),
                              ref_score=rc["score"], ref_stab=rc["stab"],
                              ref_fill=rc["fill"], ref_miou=rc["miou"],
                              ref_mot=rc["mot"], n_cand=rc["n_cand"])
        # M4（同帧组合固定为 M2；局部窗口 + 越界自检）
        uni, used, uratio = union_of.get(k, (base[k]["_m2"], 1, 1.0))
        q4, i4 = fit_quad(uni.astype(np.float32), W, H)
        why = i4.get("why")
        fill = None
        if q4 is not None:
            qa = abs(cv2.contourArea(np.asarray(q4, float).astype(np.float32)))
            fill = float(uni.sum() / max(qa, 1.0))
            if uratio > 1.55:
                why = "并集越界 %.2fx" % uratio
                q4 = None
            elif fill < 0.78:
                why = "并集填不满四边形 %.2f" % fill
                q4 = None
        item["M4"] = dict(q=None if q4 is None else np.round(q4, 2).tolist(),
                          ev=None if q4 is None else evidence(uni, q4, H),
                          fit=i4.get("fit"), why=why,
                          n_frame=used, area=int(uni.sum()),
                          union_ratio=round(uratio, 3),
                          fill=None if fill is None else round(fill, 3))
        out[str(k)] = item

    # GT 帧指标
    gts = {}
    for k in gtf:
        key = "v%04d_f%07d" % (int(vid), k)
        if key not in GTj:
            continue
        g = np.asarray(GTj[key], float).reshape(4, 2)
        row = dict(sec=round(k / fps, 2))
        for tag in ("M1", "M2", "M3", "M4"):
            it = out.get(str(k), {}).get(tag)
            if not it or not it.get("q"):
                row[tag] = dict(err=None, why=(it or {}).get("why") or "无四边形")
                continue
            e, ew = EF.quad_err(it["q"], g)
            pm = poly_metrics(it["q"], g, W, H)
            ev = it.get("ev") or {}
            # 与 H 发布版显示门逐字一致：cover>=0.80, spill<=0.25, corners_n>=1
            show = int(ev.get("cover", 0) >= 0.80 and ev.get("spill", 1) <= 0.25
                       and ev.get("corners_n", 0) >= 1)
            row[tag] = dict(err=round(e, 2), errw=round(ew, 2), cov=pm["cov"],
                            prec=pm["prec"], show=show)
        gts[key] = row

    # 每方法最长连续缺框（1 秒格）
    gaps = {}
    for tag in ("M1", "M2", "M3", "M4"):
        run, best = 0, 0
        for k in grid:
            it = out.get(str(k), {}).get(tag)
            ev = (it or {}).get("ev") or {}
            ok = bool(it and it.get("q") and ev.get("cover", 0) >= 0.80
                      and ev.get("spill", 1) <= 0.25 and ev.get("corners_n", 0) >= 1)
            run = 0 if ok else run + 1
            best = max(best, run)
        gaps[tag] = dict(max_run=best, max_sec=round(best * step / fps, 1))
    return dict(vid=vid, W=W, H=H, n=n, fps=fps, step=step, grid=grid,
                frames=out, gt=gts, gaps=gaps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vids", default="1,16,17,18,22,39,45,53,55")
    ap.add_argument("--gt", default=os.path.join(D, "gt_quad.json"))
    ap.add_argument("--out", default=os.path.join(D, "task061", "d_compare.json"))
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    GTj = json.load(open(a.gt, encoding="utf-8"))
    M = {str(x["video_id"]): x for x in
         json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    from ultralytics import YOLO
    model = YOLO(MODEL)
    res = {}
    for vid in [x.strip() for x in a.vids.split(",") if x.strip()]:
        r = run(vid, a, model, M, GTj)
        res[vid] = r
        print("v%-3s 网格 %3d 帧  GT帧 %2d  缺框 H? M1 %s M2 %s M3 %s M4 %s" % (
            vid, len(r["grid"]), len(r["gt"]),
            r["gaps"]["M1"]["max_sec"], r["gaps"]["M2"]["max_sec"],
            r["gaps"]["M3"]["max_sec"], r["gaps"]["M4"]["max_sec"]), flush=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("写出", a.out)


if __name__ == "__main__":
    main()
