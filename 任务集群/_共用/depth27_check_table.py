#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检查一：球台是平的 —— 用已知尺寸的台面当尺子，量深度模型靠不靠谱。

    python analysis/depth27_check_table.py --model dav2_s
    python analysis/depth27_check_table.py --model dav2_l --sessions 14,73

## 原理

台面是 2.74 × 1.525 米的平面，四角有人工点击。用 PnP 求出相机位姿后，
台面上每个像素对应的真实三维点（因而真实深度 Z）是**算得出来的**。
深度模型给的数只差一个倍数和偏移：

    相对反深度:  pred ≈ a·(1/Z) + b     →  Z' = a / (pred − b)
    米制:        Z ≈ s·Z_pred            →  Z' = s·Z_pred（s 最小二乘）

拿 Z' 把台面像素反投回三维、用 SVD 拟平面，台面应该落回一个平面上。
拟合不好 = 这个模型在我们画面上靠不住。报四个数：
  1. 平面残差 RMS（厘米）
  2. 拟合平面法向 vs 真法向(0,0,1) 的夹角（度）
  3. R²
  4. 近端/远端方向对不对（反深度：近端 pred 更大；米制：近端 pred 更小）

## 相机参数

用 `_wb_011/session_pnp.json` 的 focal / R / t / size，主点取画面中心。
世界坐标约定和 `pnp_long_edge.py` 一样：台面 z=0，角点从"左上"起顺时针，
0→1 边沿 x 轴，0→3 边沿 y 轴（`long01` 决定哪条是 2.74）。
`cam = X @ R.T + t`；反变换 `X = (J − t) @ R`。

每场先用 `pnp_long_edge.py` 同一套算法（ring → rect_aspect → solvePnP IPPE 两种
假设×两种手性）复算一次，和 json 的 err_px 比。差超过 10 px 就判"标定不可信"，
只报方向，其余留空（任务单兜底规矩）。

## 输入

  - 库（只读）: table_calib 的四角
  - `_wb_011/session_pnp.json`、`_wb_011/clips/<id>_kp.npz`（排除被人体挡住的像素）
  - `platform/table_bg/<id>.jpg` 标定背景图 + 标定帧前后各 10 帧
  - 权重/仓库：同 depth27_run.py（默认服务器 /gemini/code/zoo/depth27）

## 输出（`<DATA_ROOT>/_wb_027\\`）

  - `表平面检查.csv`      每个 (场次, 模型, 图) 一行
  - `表平面检查_汇总.csv` 每个 (场次, 模型) 的中位数汇总
  - `pnp复算.csv`         json vs 复算 的误差
"""
import argparse
import csv
import io
import json
import os
import sqlite3
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import table_detect as TD            # noqa: E402
import depth27_run as R              # noqa: E402
import depth27_paths as P            # noqa: E402

DB = P.db_path()
WB11 = P.wb11()
BG = os.path.join(P.DATA, "platform", "table_bg")
OUT = P.out_dir()
L, W = TD.TABLE_L, TD.TABLE_W
NET_HALF = 0.15          # 网两侧各 0.15 m 不算
EDGE_BAND = 0.15         # 近/远端取多宽的一条
PERSON_PAD = 20          # 人框外扩像素


def ring(pts):
    p = np.asarray(pts, float)
    c = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p[:, 0] + p[:, 1])), axis=0)


def pnp_recompute(q, w, h):
    """→ dict(f, err, h, long01, R, t) 或 None（退化）"""
    a, f = TD.rect_aspect(q, w, h)
    if a is None:
        return None
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
    best = None
    for long01 in (True, False):
        e1, e2 = (L, W) if long01 else (W, L)
        for s in (1.0, -1.0):
            obj = np.array([[0, 0, 0], [e1, 0, 0], [e1, s * e2, 0], [0, s * e2, 0]], float)
            ok, rv, tv = cv2.solvePnP(obj, q.astype(np.float64), K, None,
                                      flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                continue
            Rm, _ = cv2.Rodrigues(rv)
            cam = (-Rm.T @ tv).ravel()
            if cam[2] <= 0:
                continue
            pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
            err = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - q, axis=1)))
            if best is None or err < best["err"]:
                best = dict(f=float(f), err=err, h=float(cam[2]), long01=long01,
                            R=Rm, t=np.asarray(tv, float).ravel(),
                            obj=obj)
    return best


def ray_plane(points_uv, f, Rm, t, cx, cy):
    """像素 → 台面 z=0 上的世界点。返回 (X( N,3), Z(N) 相机系纵深)。"""
    C = -Rm.T @ t
    d_cam = np.stack([(points_uv[:, 0] - cx) / f,
                      (points_uv[:, 1] - cy) / f,
                      np.ones(len(points_uv))], axis=1)
    d_w = d_cam @ Rm          # 行向量: (R^T d)^T = d^T R
    s = -C[2] / d_w[:, 2]
    X = C[None, :] + s[:, None] * d_w
    Z = (X @ Rm.T + t)[:, 2]
    return X, Z


def plane_fit(X):
    """SVD 拟平面 → (rms_cm, angle_deg, r2, normal)"""
    c = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X - c, full_matrices=False)
    n = Vt[2]
    d = (X - c) @ n
    rms = float(np.sqrt(np.mean(d ** 2)))
    ss_res = float(np.sum(d ** 2))
    ss_tot = float(np.sum(((X - c) ** 2).sum(axis=1)))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    ang = float(np.degrees(np.arccos(min(1.0, abs(float(n[2])) / max(np.linalg.norm(n), 1e-12)))))
    return rms * 100.0, ang, r2, n


def fit_depth(pred, Z, kind):
    """→ (Z_fit, a, b, s, ok, note)"""
    if kind == "rel_inverse":
        A = np.stack([1.0 / Z, np.ones_like(Z)], axis=1)
        coef, *_ = np.linalg.lstsq(A, pred, rcond=None)
        a, b = float(coef[0]), float(coef[1])
        den = pred - b
        if a <= 0:
            return None, a, b, None, False, "反深度斜率 a<=0（方向反了）"
        bad = den <= 1e-9
        Zf = np.full_like(Z, np.nan)
        Zf[~bad] = a / den[~bad]
        if np.mean(~bad) < 0.5:
            return None, a, b, None, False, "过半像素 pred−b<=0"
        return Zf, a, b, None, True, ""
    else:
        s = float(np.sum(Z * pred) / max(np.sum(pred ** 2), 1e-12))
        return s * pred, None, None, s, True, ""


def load_clips():
    """clips.csv（第 1 步产物）→ {vid: 行}。服务器上没有库，就用它当元数据。"""
    p = os.path.join(P.out_dir(), "clips.csv")
    if not os.path.isfile(p):
        p = os.path.join(P.OUT, "clips.csv")
    rows = {}
    if os.path.isfile(p):
        with io.open(p, "r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rows[int(r["id"])] = r
    return rows


def session_setup(vid, c):
    """→ 每场一次的东西: 四角环、json pnp、复算、帧数"""
    sk = c["session"]
    corners = json.loads(c["corners"])
    pnp = json.load(io.open(os.path.join(WB11, "session_pnp.json"), encoding="utf-8"))
    p = pnp.get(sk)
    if not p:
        return None
    w, h = int(float(c["width"])), int(float(c["height"]))
    nfr = int(float(c["n_frames"]))
    q = ring(corners)
    rec = pnp_recompute(q, w, h)
    info = dict(vid=vid, sk=sk, corners=q, json=p, w=w, h=h, n_frames=nfr, rec=rec)
    return info


def kp_bbox_near(vid, frame, tol=15):
    """骨架框(外扩 PERSON_PAD)。找 ±tol 帧内最近的骨架帧。没有 → None"""
    p = os.path.join(WB11, "clips", "%d_kp.npz" % vid)
    if not os.path.isfile(p):
        return None, None
    d = np.load(p, allow_pickle=True)
    if "kpts" not in d:
        return None, None
    frames = np.asarray(d["frames"]).astype(int)
    kpts = d["kpts"]
    sc = d["scores"] if "scores" in d else np.ones(kpts.shape[:2])
    idx = int(np.argmin(np.abs(frames - frame)))
    if abs(int(frames[idx]) - frame) > tol:
        return None, int(frames[idx])
    pts = kpts[idx][sc[idx] > 0.3]
    if len(pts) < 3:
        return None, int(frames[idx])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return (int(x0) - PERSON_PAD, int(y0) - PERSON_PAD,
            int(x1) + PERSON_PAD, int(y1) + PERSON_PAD), int(frames[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(R.MODELS))
    ap.add_argument("--sessions", default="", help="视频id逗号分隔，默认 14,71,73,74,66")
    ap.add_argument("--every", type=int, default=4, help="台面每几个像素取一点")
    ap.add_argument("--input-size", type=int, default=518)
    ap.add_argument("--max-images", type=int, default=0, help="调试：每场最多几张图")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    ids = [int(x) for x in a.sessions.split(",")] if a.sessions else [14, 71, 73, 74, 66]
    os.makedirs(a.out, exist_ok=True)

    import torch
    if torch.cuda.is_available():
        fb, tb = torch.cuda.mem_get_info()
        print("GPU %s 空闲 %.2f/%.2f GB" % (torch.cuda.get_device_name(0),
                                          fb / 1e9, tb / 1e9))
    dev = "cuda"
    model, ckpt, kind, extra = R.build_model(a.model, dev)
    print("模型 %s  kind=%s  %s" % (a.model, kind, extra))

    rows, agg_rows, pnp_rows = [], [], []
    clips = load_clips()
    for vid in ids:
        c = clips.get(vid)
        if c is None:
            print("[跳] v%d 不在 clips.csv" % vid)
            continue
        info = session_setup(vid, c)
        if info is None:
            print("[跳] v%d 缺四角/pnp/视频" % vid)
            continue
        p, rec = info["json"], info["rec"]
        # PnP 复算对比
        if rec is None:
            pnp_rows.append(dict(vid=vid, session=info["sk"], json_err=p.get("err_px"),
                                 recomputed_err="", f_json=p.get("focal"), f_recalc="",
                                 delta_px="", verdict="复算退化"))
            calib_ok = False
        else:
            delta = abs(rec["err"] - float(p.get("err_px", 0)))
            ok = delta <= 10.0
            pnp_rows.append(dict(vid=vid, session=info["sk"], json_err=p.get("err_px"),
                                 recomputed_err=round(rec["err"], 2),
                                 f_json=p.get("focal"), f_recalc=round(rec["f"], 2),
                                 delta_px=round(delta, 2),
                                 verdict="一致" if ok else "标定不可信"))
            calib_ok = ok
        Rm = np.asarray(p["R"], float)
        t = np.asarray(p["t"], float)
        f = float(p["focal"])
        cx, cy = info["w"] / 2.0, info["h"] / 2.0
        long01 = bool(p.get("long01", True))
        e1, e2 = (L, W) if long01 else (W, L)
        net_c = e1 / 2.0 if long01 else e2 / 2.0

        # 目标图：标定背景图 + 标定帧 ±10
        calib_frame = int(float(c["calib_frame"])) if c.get("calib_frame") else None
        images = []          # (名字, 图 RGB uint8 或 None, 帧号)
        bgp = os.path.join(BG, "%d.jpg" % vid)
        if os.path.isfile(bgp):
            im = cv2.imread(bgp)
            if im is not None:
                images.append(("bg", im[:, :, ::-1].copy(), None))
        if calib_frame is not None:
            fids = [fr for fr in range(calib_frame - 10, calib_frame + 11)
                    if 0 <= fr < info["n_frames"]]
            vp = P.video_path(vid, c.get("path"))
            if vp and os.path.isfile(vp):
                frames, fps, hw, got = R.read_frames(vp, fids)
                for fid, fr in zip(got, frames):
                    images.append(("f%d" % fid, fr, fid))
        if not images:
            print("[跳] v%d 没有可用图" % vid)
            continue
        if a.max_images:
            images = images[:a.max_images]
        print("v%d %s  图 %d 张  相机高 %.2f m  long01=%s"
              % (vid, info["sk"], len(images), p.get("cam_z", float("nan")), long01))

        # 采样网格（每个会话只要一次）
        mask = np.zeros((info["h"], info["w"]), np.uint8)
        cv2.fillPoly(mask, [info["corners"].astype(np.int32)], 1)
        ys, xs = np.mgrid[0:info["h"]:a.every, 0:info["w"]:a.every]
        sel = mask[ys, xs] == 1
        uv = np.stack([xs[sel], ys[sel]], axis=1).astype(np.float64)
        if len(uv) < 200:
            print("[跳] v%d 台面像素太少 %d" % (vid, len(uv)))
            continue
        X, Z = ray_plane(uv, f, Rm, t, cx, cy)
        # 用四个角点建立台面 (u,v) 归一化坐标（PnP 的手性可能让 y 为负，
        # 所以不能直接拿 X[:,1] 判边界，必须投影到 0→1、0→3 两条边上）
        X4, _Z4 = ray_plane(info["corners"], f, Rm, t, cx, cy)
        X0, X1, X2, X3 = X4
        e1v, e2v = X1 - X0, X3 - X0
        e1n2, e2n2 = float(e1v @ e1v), float(e2v @ e2v)
        dX = X - X0
        uu = (dX @ e1v) / max(e1n2, 1e-9) * e1     # 归一化到 [0, e1]
        vv = (dX @ e2v) / max(e2n2, 1e-9) * e2     # 归一化到 [0, e2]
        inside = ((uu >= -0.02) & (uu <= e1 + 0.02)
                  & (vv >= -0.02) & (vv <= e2 + 0.02))
        uv, X, Z, uu, vv = uv[inside], X[inside], Z[inside], uu[inside], vv[inside]
        zpos = Z > 0.3
        uv, X, Z, uu, vv = uv[zpos], X[zpos], Z[zpos], uu[zpos], vv[zpos]
        # 网带（长边中点两侧各 0.15 m）
        netc = uu if long01 else vv
        keep = np.abs(netc - net_c) > NET_HALF
        uv, X, Z, uu, vv, netc = (uv[keep], X[keep], Z[keep], uu[keep], vv[keep],
                                  netc[keep])
        # 近远端：两条短边的中点，比谁离相机中心近
        C = -Rm.T @ t
        if long01:
            M0, M1 = (X0 + X3) / 2.0, (X1 + X2) / 2.0   # u=0 与 u=e1 两条短边
        else:
            M0, M1 = (X0 + X1) / 2.0, (X3 + X2) / 2.0   # v=0 与 v=e2 两条短边
        near_zero = bool(np.linalg.norm(C - M0) < np.linalg.norm(C - M1))
        lo, hi = (uu, e1) if long01 else (vv, e2)
        band_near = (lo < EDGE_BAND) if near_zero else (lo > hi - EDGE_BAND)
        band_far = (lo > hi - EDGE_BAND) if near_zero else (lo < EDGE_BAND)
        print("    采样 %d 点（去网带后），近端是 %s 那条边"
              % (len(uv), ("0→1 起点端" if near_zero else "0→1 终点端") if long01
                 else ("0→3 起点端" if near_zero else "0→3 终点端")))

        # 视频版：整段帧一次送进去。单张调用内部会补到 32 帧，比批量慢约 10 倍。
        pred_cache = {}
        if MODELS_FAMILY(a.model) not in ("dav2", "dav2m", "depthpro"):
            vfps = float(c.get("fps") or 30.0)
            batch = [(n, rgb) for (n, rgb, fid) in images
                     if fid is not None and rgb.shape[:2] == (info["h"], info["w"])]
            if batch:
                arr = np.stack([rgb for _n, rgb in batch]).astype(np.uint8)
                dd, _ = model.infer_video_depth(arr, vfps, input_size=a.input_size,
                                                device=dev, fp32=False)
                for k, (n, _rgb) in enumerate(batch):
                    pred_cache[n] = np.asarray(dd[k], np.float32)
                print("    视频版批量: %d 帧一次调用" % len(batch))
            for (n, rgb, fid) in images:
                if n in pred_cache:
                    continue
                if rgb.shape[:2] != (info["h"], info["w"]):
                    continue
                dd, _ = model.infer_video_depth(rgb[None].astype(np.uint8), vfps,
                                                input_size=a.input_size, device=dev,
                                                fp32=False)
                pred_cache[n] = np.asarray(dd[0], np.float32)

        # 人框按帧缓存
        bb_cache = {}
        for name, rgb, fid in images:
            if rgb.shape[0] != info["h"] or rgb.shape[1] != info["w"]:
                print("    [跳] %s 尺寸 %s 和视频 %s 不一致"
                      % (name, rgb.shape[:2], (info["h"], info["w"])))
                continue
            if fid is not None:
                if fid not in bb_cache:
                    bb_cache[fid] = kp_bbox_near(vid, fid)
                bb, kpf = bb_cache[fid]
            else:
                bb, kpf = None, None
            keep2 = np.ones(len(uv), bool)
            if bb is not None:
                x0, y0, x1, y1 = bb
                keep2 = ~((uv[:, 0] >= x0) & (uv[:, 0] <= x1)
                          & (uv[:, 1] >= y0) & (uv[:, 1] <= y1))
            if keep2.sum() < 200:
                print("    [跳] %s 去人后点太少 %d" % (name, keep2.sum()))
                continue

            if MODELS_FAMILY(a.model) in ("dav2", "dav2m", "depthpro"):
                pred = model.infer_image(rgb.astype(np.float32) / 255.0, a.input_size)
            else:
                pred = pred_cache.get(name)
                if pred is None:
                    print("    [跳] %s 没有视频版深度" % name)
                    continue
            pred = np.asarray(pred, np.float32)
            pv = pred[uv[keep2, 1].astype(int), uv[keep2, 0].astype(int)].astype(np.float64)
            Zv = Z[keep2]
            Xv = X[keep2]
            Zf, aa, bb_, s, ok, note = fit_depth(pv, Zv, kind)
            if not ok:
                rows.append(dict(vid=vid, session=info["sk"], model=a.model, image=name,
                                 n=int(keep2.sum()), rms_cm="", normal_deg="", r2="",
                                 dir_ok="", near_mean=round(float(np.median(pv[band_near[keep2]])), 4)
                                 if band_near[keep2].any() else "",
                                 far_mean=round(float(np.median(pv[band_far[keep2]])), 4)
                                 if band_far[keep2].any() else "",
                                 ratio_med="", a="", s="", note=note))
                continue
            # 方向
            if kind == "rel_inverse":
                dir_ok = bool(aa > 0)
            else:
                dir_ok = bool(np.median(pv[band_near[keep2]]) <
                              np.median(pv[band_far[keep2]]))
            good = np.isfinite(Zf)
            note2 = note
            if good.sum() < 200:
                rms = ang = r2 = float("nan")
                note2 = (note2 + " 有效深度点不足").strip()
            else:
                Xf = np.stack([(uv[keep2, 0][good] - cx) / f * Zf[good],
                               (uv[keep2, 1][good] - cy) / f * Zf[good],
                               Zf[good]], axis=1)
                Xw = (Xf - t) @ Rm
                rms, ang, r2, _n = plane_fit(Xw)
            if calib_ok:
                rows.append(dict(
                    vid=vid, session=info["sk"], model=a.model, image=name,
                    n=int(keep2.sum()),
                    rms_cm=round(rms, 2) if np.isfinite(rms) else "",
                    normal_deg=round(ang, 2) if np.isfinite(ang) else "",
                    r2=round(r2, 4) if np.isfinite(r2) else "",
                    dir_ok="是" if dir_ok else "否",
                    near_mean=round(float(np.median(pv[band_near[keep2]])), 4)
                    if band_near[keep2].any() else "",
                    far_mean=round(float(np.median(pv[band_far[keep2]])), 4)
                    if band_far[keep2].any() else "",
                    ratio_med=round(float(np.median(pv / Zv)), 4) if kind == "metric_m" else "",
                    a=round(aa, 4) if aa is not None else "",
                    s=round(s, 4) if s is not None else "",
                    note=note2))
            else:
                rows.append(dict(vid=vid, session=info["sk"], model=a.model, image=name,
                                 n=int(keep2.sum()), rms_cm="", normal_deg="", r2="",
                                 dir_ok="是" if dir_ok else "否",
                                 near_mean="", far_mean="", ratio_med="",
                                 a="", s="", note="标定不可信，只报方向"))
            print("    %-5s n=%5d rms=%6s deg=%5s r2=%6s dir=%s"
                  % (name, keep2.sum(),
                     ("%.1f" % rms) if np.isfinite(rms) else "-",
                     ("%.1f" % ang) if np.isfinite(ang) else "-",
                     ("%.3f" % r2) if np.isfinite(r2) else "-",
                     "OK" if dir_ok else "反"))

    # 汇总
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        if r["dir_ok"] in ("是", "否"):
            g[(r["vid"], r["session"])].append(r)
    for (vid, sk), rs in sorted(g.items()):
        def med(k):
            vals = [float(x[k]) for x in rs if x[k] not in ("", None)]
            return round(float(np.median(vals)), 3) if vals else ""
        agg_rows.append(dict(vid=vid, session=sk, model=a.model, n_images=len(rs),
                             rms_cm_med=med("rms_cm"), normal_deg_med=med("normal_deg"),
                             r2_med=med("r2"),
                             dir_ok="%d/%d" % (sum(1 for x in rs if x["dir_ok"] == "是"),
                                               len(rs)),
                             ratio_med=med("ratio_med")))

    def wcsv(name, data):
        if not data:
            return
        p = os.path.join(a.out, name)
        with io.open(p, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
        print("写出", p)

    suffix = "" if not a.sessions else "_" + a.sessions.replace(",", "-")
    wcsv("表平面检查%s_%s.csv" % (suffix, a.model), rows)
    wcsv("表平面检查_汇总%s_%s.csv" % (suffix, a.model), agg_rows)
    wcsv("pnp复算%s_%s.csv" % (suffix, a.model), pnp_rows)
    return 0


def MODELS_FAMILY(name):
    return R.MODELS[name][0]


if __name__ == "__main__":
    sys.exit(main())
