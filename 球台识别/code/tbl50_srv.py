# -*- coding: utf-8 -*-
"""任务-050 服务器版：推理（模型→掩膜→044 几何→四角）与统一评分（SAMA2 验证 + 白线精配准）。

为什么放服务器：本机页面文件打满（15.3GB 剩不到 2GB），torch 一启动就 WinError 1455；
我们的视频本来就在服务器上（用户 11-17 明确放开画面），服务器有 A40 + 24 核 + 大内存。

子命令：
  run  ：对 20 个场次跑模型 → quads_<tag>.json（和本机 tbl50_run 同格式）
  eval ：quads_<tag>.json → 精配准 + SAM2 验证 IoU + 门控 → eval_<tag>.json
用法（服务器，GPU 拿锁）：
  flock -x /gemini/code/zoo/gpu_big.lock /gemini/code/envs/tbl36/bin/python \
      /gemini/code/zoo/tbl50/tbl50_srv.py run --model <ckpt> --tag mv3
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G        # noqa: E402
import tbl44_maskfit as MF    # noqa: E402
import tbl44_maskline as ML   # noqa: E402
import tbl44_pipeline as PL   # noqa: E402

EPS = (0.006, 0.010, 0.015, 0.022, 0.032, 0.045, 0.065, 0.09)


def quad_poly(mk):
    """掩膜 → 凸包 → approxPolyDP 到 4 点（从 tbl44_sam2 原样抄，去掉对 ultralytics 的依赖）。"""
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    if peri < 40:
        return None
    best = None
    for eps in EPS:
        ap = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2)
        if len(ap) != 4 or not cv2.isContourConvex(ap.astype(np.int32)):
            continue
        m2 = np.zeros(mk.shape, np.uint8)
        cv2.fillConvexPoly(m2, ap.astype(np.int32), 1)
        inter = float((m2 & (mk > 0)).sum())
        union = float((m2 | (mk > 0)).sum())
        if union < 1:
            continue
        iou = inter / union
        if best is None or iou > best[0]:
            best = (iou, canon(ap.astype(float)))
    return best

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"
FRAMES = "/gemini/data-1/tbl50_frames"
OUT = "/gemini/data-1/tbl50_srv"
IN_H, IN_W = 360, 640
GATE_IOU, GATE_RES = 0.85, 2.0


def canon(q):
    """四角规范顺序（和 tbl44_index.canon 同义）：近左/近右/远右/远左。"""
    q = np.asarray(q, np.float64)
    s = q.sum(1)
    d = np.diff(q, axis=1).ravel()
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]])


def frames_of(sk, idx, n=5, width=960):
    """从视频均匀抽 n 帧缓存（本机 load_grays 的服务器等价物）。"""
    d = os.path.join(FRAMES, sk.replace("__", "-"))
    fs = sorted(f for f in os.listdir(d) if f.startswith("f")) if os.path.isdir(d) else []
    if len(fs) >= n:
        return [cv2.imread(os.path.join(d, f)) for f in fs[:n]]
    vp = os.path.join(VIDEOS, "v%s.mp4" % idx[sk]["ref_video_id"])
    cap = cv2.VideoCapture(vp)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    targets = set(int(x) for x in np.linspace(int(nf * 0.15), int(nf * 0.85), n))
    os.makedirs(d, exist_ok=True)
    out, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in targets:
            s = width / fr.shape[1] if fr.shape[1] > width else 1.0
            im = cv2.resize(fr, (int(fr.shape[1] * s), int(fr.shape[0] * s)),
                            interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(d, "f%02d.jpg" % i), im,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            out.append(im)
        i += 1
    cap.release()
    return out


def model_mask(model, bgr, dev, torch):
    H, W = bgr.shape[:2]
    portrait = H > W
    cw, ch = (IN_W, IN_H) if not portrait else (IN_H, IN_W)
    s = min(cw / W, ch / H)
    nw, nh = int(round(W * s)), int(round(H * s))
    canvas = np.zeros((ch, cw, 3), np.uint8)
    im = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = (cw - nw) // 2, (ch - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = im
    x = torch.from_numpy(canvas[:, :, ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    with torch.no_grad():
        logit = model(x.to(dev))
    logit = torch.nn.functional.interpolate(logit, size=(ch, cw), mode="bilinear",
                                            align_corners=False)
    p = torch.sigmoid(logit)[0, 0].cpu().numpy()
    p = p[y0:y0 + nh, x0:x0 + nw]
    return cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR)


def clean_mask(mk, keep=0.15):
    n, lab = cv2.connectedComponents(mk, connectivity=8)
    if n <= 2:
        return mk
    areas = [(int((lab == i).sum()), i) for i in range(1, n)]
    areas.sort(reverse=True)
    keepids = [i for a, i in areas if a >= keep * areas[0][0]]
    return np.isin(lab, keepids).astype(np.uint8)


def fit_one(bgr, gray, mask, W, H):
    out = []
    r = quad_poly(mask)
    if r is not None:
        out.append(("poly", r[1], r[0]))
    mk2 = ML.strip_legs(mask, k_frac=0.012)
    pts = MF.mask_edge_points(mk2, n=320)
    if pts is None:
        return out
    seeds = [q for _, q, _ in out]
    if not seeds:
        cnts, _ = cv2.findContours(mk2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return out
        seeds = [canon(cv2.boxPoints(cv2.minAreaRect(max(cnts, key=cv2.contourArea))))]
    for q_s in seeds:
        b = quad_to_pose(q_s, W, H)
        if b is None:
            continue
        _, pose0, f0 = b
        for fix in (True, False):
            pose, f, info = MF.fit_pose_to_mask(pts, f0, W, H, pose0, fix_f=fix)
            q = G.quad_from_pose(pose, f, W, H)
            iou = ML.quad_fill(q, mk2)
            cov = ML.quad_cover(q, mk2)
            out.append(("fit%d" % int(fix), q, iou, f, info, cov))
            sw = scale_sweep(pose, f, mk2, W, H)
            if sw is not None:
                q2 = sw[1]
                out.append(("fit%d+s%.2f" % (int(fix), sw[3]), q2,
                            ML.quad_fill(q2, mk2), f, dict(med=info["med"]),
                            ML.quad_cover(q2, mk2)))
    return out


def quad_to_pose(q, W, H):
    best = None
    f0 = G.focal_from_quad(q, W, H)
    for f_try in ([f0] if f0 else []) + [0.55 * max(W, H), 0.75 * max(W, H),
                                         1.0 * max(W, H), 1.3 * max(W, H),
                                         1.75 * max(W, H), 2.3 * max(W, H)]:
        cs = G.pose_candidates(q, f_try, W, H, G.L_TABLE, G.W_TABLE, top_n=1)
        if not cs or not np.isfinite(cs[0]["rms"]):
            continue
        if best is None or cs[0]["rms"] < best[0]:
            best = (float(cs[0]["rms"]), dict(rvec=cs[0]["rvec"], tvec=cs[0]["tvec"]), f_try)
    return best


def scale_sweep(pose, f, mk, W, H, lo=0.80, hi=1.22, n=43):
    best = None
    t0 = np.asarray(pose["tvec"], float).copy()
    for sc in np.linspace(lo, hi, n):
        t = t0.copy()
        t[2] += (1.0 - sc) * abs(t0[2])
        if t[2] <= 0.05:
            continue
        q = G.quad_from_pose(dict(rvec=pose["rvec"], tvec=t), f, W, H)
        iou = ML.quad_fill(q, mk)
        if best is None or iou > best[0]:
            best = (iou, q, dict(rvec=pose["rvec"], tvec=t), sc)
    return best


def cmd_run(a):
    import torch
    from tbl50_net import UNet34
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sd = torch.load(a.model, map_location=dev, weights_only=True)
    model = UNet34(attn=any(k.startswith("g1.") for k in sd)).to(dev).eval()
    model.load_state_dict(sd)
    idx = json.load(open(INDEX, encoding="utf-8"))
    sks = a.session or sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    print("%-26s %6s %4s %6s %10s" % ("场次", "掩膜%", "候选", "白线", "方式"), flush=True)
    for sk in sks:
        fs = frames_of(sk, idx)
        if not fs:
            rows.append(dict(sk=sk, ok=False, reason="无帧"))
            continue
        bgr = fs[0]
        H, W = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mk = clean_mask((model_mask(model, bgr, dev, torch) > 0.5).astype(np.uint8))
        frac = float(mk.mean())
        cands = fit_one(bgr, gray, mk, W, H) if frac > 0.002 else []
        if not cands:
            rows.append(dict(sk=sk, ok=False, reason="掩膜出不了四边形", mask_frac=frac, W=W, H=H))
            print("%-26s %6.3f    0" % (sk, frac), flush=True)
            continue
        best = None
        for c in cands:
            q = c[1]
            iou = c[2]
            cov = c[5] if len(c) > 5 else 1.0
            ws = G.white_score(gray, q)
            sc = iou + 0.3 * cov + 0.4 * float(ws)
            if best is None or sc > best[0]:
                best = (sc, c, ws)
        how, q = best[1][0], best[1][1]
        rows.append(dict(sk=sk, ok=True, W=W, H=H, mask_frac=frac, how=how,
                         iou_mask=float(best[1][2]), white=float(best[2]),
                         quad=q.tolist(), n_cand=len(cands)))
        print("%-26s %6.3f %4d %6.2f %10s" % (sk, frac, len(cands), best[2], how), flush=True)
    os.makedirs(OUT, exist_ok=True)
    pj = os.path.join(OUT, "quads_%s.json" % a.tag)
    json.dump(rows, open(pj, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("SRV_RUN_OK %d/%d → %s" % (sum(1 for r in rows if r.get("ok")), len(rows), pj))


def cmd_eval(a):
    idx = json.load(open(INDEX, encoding="utf-8"))
    rows_in = json.load(open(os.path.join(OUT, "quads_%s.json" % a.tag), encoding="utf-8"))
    quads = {r["sk"]: (np.asarray(r["quad"], float) if r.get("ok") else None) for r in rows_in}
    # SAM2 验证（sam2 包，不是 ultralytics）
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    sam2 = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                      "/gemini/code/zoo/sam28/weights/sam2.1_hiera_large.pt", device="cuda")
    pred = SAM2ImagePredictor(sam2)

    def verify(bgr, q, W, H):
        x0, y0 = float(q[:, 0].min()), float(q[:, 1].min())
        x1, y1 = float(q[:, 0].max()), float(q[:, 1].max())
        bh = y1 - y0
        best = (None, None, None)
        for tag, bb in (("box", [x0, y0, x1, y1]), ("box_up", [x0, y0, x1, y0 + 0.62 * bh])):
            pred.set_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            ms, sc, _ = pred.predict(box=np.array(bb, np.float32), multimask_output=True)
            for mk in ms:
                mk = clean_mask((mk > 0.5).astype(np.uint8))
                if mk.sum() < 0.002 * H * W:
                    continue
                m2 = np.zeros((H, W), np.uint8)
                cv2.fillConvexPoly(m2, np.round(q).astype(np.int32), 1)
                inter = float((m2 & mk).sum())
                iou = inter / max(float(m2.sum()) + float(mk.sum()) - inter, 1.0)
                cov = inter / max(float(mk.sum()), 1.0)
                if best[0] is None or iou > best[0]:
                    best = (iou, cov, tag)
        return best

    sks = a.session or sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    print("%-26s %4s %6s %6s %8s %6s" % ("场次", "过门", "IoU", "覆盖", "边残差", "白线"), flush=True)
    for sk in sks:
        gs = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_of(sk, idx)]
        if not gs:
            rows.append(dict(sk=sk, ok=False, reason="无帧"))
            continue
        q0 = quads.get(sk)
        if q0 is None:
            rows.append(dict(sk=sk, ok=False, reason="链路没给四角"))
            continue
        H, W = gs[0].shape
        ff = G.fit_pose_f(gs[0], q0, W, H)
        f0 = ff["f"] if ff is not None else None
        if f0 is None:
            b = quad_to_pose(q0, W, H)
            f0 = b[2] if b else None
        q, pose, info, f2 = PL.refine_from_quad(gs, q0, f0, multi=True)
        if q is None:
            rows.append(dict(sk=sk, ok=False, reason="精配准失败"))
            continue
        iou, cov, tag = verify(cv2.cvtColor(gs[0], cv2.COLOR_GRAY2BGR), q, W, H)
        res = info.get("res_med")
        src = "refine"
        if res is None or not np.isfinite(res) or res >= 998:
            rr, ww, _ = G.edge_residuals(gs[0], q)
            mm = ww > 0
            res = float(np.median(np.abs(rr[mm]))) if mm.any() else None
            src = "direct"
        gate = bool(iou is not None and iou >= GATE_IOU and res is not None and res <= GATE_RES)
        rows.append(dict(sk=sk, ok=True, W=W, H=H, quad=q.tolist(), f=float(f2),
                         iou=iou, cov=cov, res_med=res, res_src=src,
                         white=info.get("white_score"), ok_ratio=info.get("ok_ratio"),
                         conf=info.get("conf"), pose={k: np.asarray(pose[k]).tolist()
                                                       for k in ("rvec", "tvec")},
                         gate_pass=gate))
        print("%-26s %4s %6s %6s %8s %6s" % (
            sk, "✔" if gate else "✘",
            "-" if iou is None else "%.3f" % iou,
            "-" if cov is None else "%.3f" % cov,
            "-" if res is None else "%.2f" % res,
            "-" if info.get("white_score") is None else "%.2f" % info["white_score"]),
            flush=True)
    passed = sum(1 for r in rows if r.get("gate_pass"))
    ious = [r["iou"] for r in rows if r.get("iou") is not None]
    ress = [r["res_med"] for r in rows if r.get("res_med") is not None]
    summary = dict(tag=a.tag, n=len(rows), passed=passed,
                   iou_ge_085=sum(1 for x in ious if x >= 0.85),
                   res_le_2=sum(1 for x in ress if x <= 2.0),
                   iou_median=(float(np.median(ious)) if ious else None),
                   res_median=(float(np.median(ress)) if ress else None))
    json.dump(dict(summary=summary, rows=rows),
              open(os.path.join(OUT, "eval_%s.json" % a.tag), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("SRV_EVAL_OK 过门 %d/%d  IoU中位 %s  res中位 %s"
          % (passed, len(rows), summary["iou_median"], summary["res_median"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--session", nargs="*", default=None)
    e = sub.add_parser("eval")
    e.add_argument("--tag", required=True)
    e.add_argument("--session", nargs="*", default=None)
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    else:
        cmd_eval(a)


if __name__ == "__main__":
    main()
