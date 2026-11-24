# -*- coding: utf-8 -*-
"""任务-049 · 公开数据 12 场的相机标定（只用数据集自带的台面掩膜，不需要人标）。

为什么：我们的 3D 链条（2D → M2 → F → H）必须要相机（focal + R,t）。我们自己的 6 个场次
是靠用户手标球台四角拿到的 `session_pnp.json`；公开数据没有这个文件，但它**每帧都带台面掩膜**
（c0 通道），所以可以从掩膜里取台面四角 + 真实尺寸（2.74 × 1.525 m）做 PnP。

做法：
  1. 每场抽 24 帧掩膜，取 c0 通道，找最大连通域外轮廓 → approxPolyDP 成 4 角；
     掩膜是 128×320，按视频尺寸放大（×6.0 / ×8.4375）；
  2. 4 角按“近左、近右、远右、远左”排序，对应台面坐标 (∓1.37, ∓0.7625, 0)；
  3. 焦距未知：在 [400, 4000] 上扫，每个焦距做 cv2.solvePnP(IPPE，四点共面)，取重投影 RMS 最小的；
  4. 自检（自带真值）：所有 `bounce` 帧的球心按标定反投影到 z=0 平面，应落在台面矩形内；
     报命中率、落点到台面中心的距离分布、以及相机相对台面的高度。

用法（服务器）：
  python hum49_calib_opentt.py --zips /gemini/data-1/openttgames --json /tmp/opentt_json \
      --out /gemini/code/zoo/rv49/out/opentt_calib.json
"""
import argparse
import glob
import io
import json
import os
import zipfile

import cv2
import numpy as np

L, W = 2.74, 1.525          # 台面长、宽（米）
HL, HW = L / 2, W / 2
OBJ = np.array([[-HL, -HW, 0], [HL, -HW, 0], [HL, HW, 0], [-HL, HW, 0]], np.float64)  # 近左/近右/远右/远左
N_MASK = 24


def mask_corners(zf, names):
    """多帧掩膜取众数多边形，返回 (4,2) 视频像素坐标 或 None。"""
    polys = []
    for n in names:
        im = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3:
            continue
        # ⚠ cv2.imdecode 给的是 BGR；PIL 里"台面=R 通道"，到 cv2 就是第 2 通道（0=记分牌，1=人）
        tab = (im[:, :, 2] > 0).astype(np.uint8)
        if tab.sum() < 200:
            continue
        cnts, _ = cv2.findContours(tab, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea).astype(np.float32)
        peri = cv2.arcLength(c, True)
        quad = None
        for eps in np.arange(0.01, 0.13, 0.01):
            ap = cv2.approxPolyDP(c, float(eps) * peri, True)
            if len(ap) == 4:
                quad = ap.reshape(4, 2).astype(np.float64)
                break
        if quad is None:                                  # 薄片轮廓常常给不出 4 点，退回最小外接矩形
            (cx, cy), (w, h), ang = cv2.minAreaRect(c)
            quad = cv2.boxPoints(((cx, cy), (w, h), ang)).astype(np.float64)
        polys.append(quad)
    if not polys:
        return None
    # 众数：取和所有多边形平均距离最小的那个
    A = np.stack([p.ravel() for p in polys])
    med = np.median(A, 0)
    i = int(np.argmin(np.abs(A - med).sum(1)))
    return polys[i]


def order_corners(p):
    """按 y 分上下两组（远/近），组内按 x 排序 → 近左,近右,远右,远左。"""
    p = p[np.argsort(p[:, 1])]
    top, bot = p[:2], p[2:]                      # 图像 y 小=远
    top = top[np.argsort(top[:, 0])]             # 远左, 远右
    bot = bot[np.argsort(bot[:, 0])]             # 近左, 近右
    return np.array([bot[0], bot[1], top[1], top[0]], np.float64)


def solve_focal(img_pts, size, ball_uv):
    """扫焦距，每个焦距取 IPPE 的两解；**按重投影误差选**，再用“球在台面上方”当否决票。

    为什么这么定序：台面在图像里几乎是薄片，IPPE 两个解的重投影误差往往一样好，
    单看误差挑不出对错；但错的那个会让球有大半时间在台面以下，所以拿它当**否决**而不是主目标
    （先前把“球在台上方”当主目标，结果把焦距推到边界 4000、重投影 50 px，明显过头）。
    """
    cands = []
    for f in np.arange(400, 4001, 25.0):
        K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]], np.float64)
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(OBJ, img_pts, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok or rvecs is None:
            continue
        for rvec, tvec in zip(rvecs, tvecs):
            R, _ = cv2.Rodrigues(rvec)
            proj, _ = cv2.projectPoints(OBJ, rvec, tvec, K, None)
            err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts) ** 2, 1))))
            zs = [ray_plane(K, R, tvec, uv) for uv in ball_uv]
            zs = [X[2] for X in zs if X is not None]
            frac = float(np.mean([z > -0.05 for z in zs])) if zs else 0.0
            cam_z = float((-R.T @ np.asarray(tvec).reshape(3))[2])
            cands.append(dict(err=err, f=float(f), rvec=rvec, tvec=tvec, K=K, frac=frac, cam_z=cam_z))
    if not cands:
        return None
    emin = min(c["err"] for c in cands)
    pool = [c for c in cands if c["err"] <= max(emin * 1.3, emin + 0.5)]
    good = [c for c in pool if c["frac"] >= 0.9 and 0.5 < c["cam_z"] < 4.0]
    if good:
        return min(good, key=lambda c: c["err"])          # 误差够小 + 球都在台上方 → 取误差最小
    pool.sort(key=lambda c: (-c["frac"], c["err"]))        # 否则退而求其次：球在台上方优先
    return pool[0]


def ray_plane(K, R, t, uv):
    """像素 → 相机系射线 → 与 z=0 平面交点（台面坐标系）。"""
    t = np.asarray(t, np.float64).reshape(3)   # solvePnP 给的是 (3,1)，不压平会广播成 3×3
    d = np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0])
    d = R.T @ d                                # 世界方向
    o = -R.T @ t                               # 世界原点位置
    if abs(d[2]) < 1e-9:
        return None
    s = -o[2] / d[2]
    if s <= 0:
        return None
    return o + s * d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", default="/gemini/data-1/openttgames")
    ap.add_argument("--json", default="/tmp/opentt_json")
    ap.add_argument("--out", default="/gemini/code/zoo/rv49/out/opentt_calib.json")
    ap.add_argument("--sizes", default=None, help="可选：覆盖视频尺寸")
    a = ap.parse_args()
    out = {}
    for zp in sorted(glob.glob(os.path.join(a.zips, "*.zip"))):
        v = os.path.basename(zp)[:-4]
        zf = zipfile.ZipFile(zp)
        names = [n for n in zf.namelist() if n.endswith(".png")]
        names = names[:: max(1, len(names) // N_MASK)][:N_MASK]
        p = mask_corners(zf, names)
        if p is None:
            print("%-8s 掩膜里找不到四边形台面" % v, flush=True)
            continue
        size = (1920, 1080)
        s = np.array([size[0] / 320.0, size[1] / 128.0])
        pts = order_corners(p * s)
        ball_all = [(float(q["x"]), float(q["y"]))
                    for q in json.load(open(os.path.join(a.json, v + "_ball.json"))).values()
                    if float(q.get("x", -1)) >= 0]
        best = solve_focal(pts, size, ball_all[::3])
        if best is None:
            print("%-8s PnP 失败" % v, flush=True)
            continue
        err, f, rvec, tvec, K = best["err"], best["f"], best["rvec"], best["tvec"], best["K"]
        R, _ = cv2.Rodrigues(rvec)
        # 自检：bounce 帧球心反投影到台面
        ball = {int(k): (float(q["x"]), float(q["y"]))
                for k, q in json.load(open(os.path.join(a.json, v + "_ball.json"))).items()
                if float(q.get("x", -1)) >= 0}
        ev = {int(k): s2 for k, s2 in json.load(open(os.path.join(a.json, v + "_events.json"))).items()}
        inside, dist, n = 0, [], 0
        for fr, kind in ev.items():
            if kind != "bounce" or fr not in ball:
                continue
            X = ray_plane(K, R, tvec, ball[fr])
            n += 1
            if X is None:
                continue
            ok = abs(X[0]) <= HL and abs(X[1]) <= HW
            inside += int(ok)
            dist.append(float(np.hypot(X[0] / HL, X[1] / HW)))
        cam_z = float((-R.T @ tvec.reshape(3))[2])
        out[v] = dict(focal=float(f), err_px=round(err, 2), ball_above=round(best["frac"], 3),
                      corners=pts.round(1).tolist(),
                      n_bounce=n, inside=inside, inside_rate=(inside / n if n else None),
                      cam_z=round(cam_z, 2), R=R.tolist(), t=tvec.reshape(3).tolist())
        print("%-8s f=%6.0f 重投影 %.2f px | bounce %d，落台面内 %d（%.0f%%）| 相机高 %.2f m | 球在台上方 %.0f%%"
              % (v, f, err, n, inside, 100.0 * inside / max(n, 1), cam_z, 100 * best["frac"]), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), ensure_ascii=False)
    if not out:
        print("没有任何一场标定成功")
        return
    ok = [d for d in out.values() if d["inside_rate"] is not None]
    print("\n汇总：%d 场标定；中位重投影 %.2f px；bounce 落台面命中率中位 %.0f%%；相机高 %.2f–%.2f m → %s"
          % (len(out), np.median([d["err_px"] for d in out.values()]),
             100 * np.median([d["inside_rate"] for d in ok]),
             min(d["cam_z"] for d in out.values()), max(d["cam_z"] for d in out.values()), a.out))
    print("CALIB_OK")


if __name__ == "__main__":
    main()
