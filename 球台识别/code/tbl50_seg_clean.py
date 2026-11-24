# -*- coding: utf-8 -*-
"""050：把「逐帧独立四角」收成「整段一个几何解」，并诊断能救回多少段。

背景（用户 11-22：只有一个视频的框一直贴着台子）
----
逐帧解 f + 四角 = 每帧一组自由参数，单帧四角 ±2px 就能让 f 差几十个百分点（056 实测
predict 反推 f 与 056 比值中位 0.545）。于是框逐帧飘、大段出画。而球台是刚体，
同一段视频里 f 不变、（静止机位下）位姿也不变 —— 用整段几百帧去定一个解，噪声自然被压掉。

做法
----
1. 只保留「形状说得过去」的帧（凸、四角在画面内、面积 1.5–45%）；
2. 判机位是否静止（合法帧质心离散 <2% 对角线 且 面积比 <1.15）；
3. 静止：取合法帧的**加权逐点中位**（权重=面积，偏近处主台）→ 一个 Q；
4. 用 Q 走 tbl56 的 rect_aspect + IPPE PnP（长宽比守卫），得到 f 与位姿；
5. 用这个 f 对全段每帧重做 PnP，报重投影残差 —— 检验「一个 f 能不能解释全段」。

输出 /gemini/data-1/tbl50_human/stab_clean.json + 控制台表
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl56_calib import pose_from_quad, rect_aspect  # noqa: E402

D = "/gemini/data-1/tbl50_human"
W0, H0 = 960.0, 540.0
DIAG = (W0 ** 2 + H0 ** 2) ** 0.5


def order_like(q, ref):
    """把 q 的起点/绕向调成和 ref 最接近（8 种），返回对齐后的 q。"""
    best, bq = None, None
    for rev in (False, True):
        qq = q[::-1] if rev else q
        for s in range(4):
            cand = np.roll(qq, s, axis=0)
            d = float(np.sum(np.linalg.norm(cand - ref, axis=1)))
            if best is None or d < best:
                best, bq = d, cand
    return bq


def area_norm(q):
    s = 0.0
    for i in range(4):
        x1, y1 = q[i]
        x2, y2 = q[(i + 1) % 4]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0 / (W0 * H0)


def convex(q):
    cr = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        cr.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return (all(x > 0 for x in cr) or all(x < 0 for x in cr))


def legal(q):
    q = np.asarray(q, float)
    if q.shape != (4, 2) or not np.all(np.isfinite(q)):
        return False
    if np.any(q[:, 0] < -0.02 * W0) or np.any(q[:, 0] > 1.02 * W0):
        return False
    if np.any(q[:, 1] < -0.02 * H0) or np.any(q[:, 1] > 1.02 * H0):
        return False
    a = area_norm(q)
    return 0.015 <= a <= 0.45 and convex(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", default=os.path.join(D, "tracks_stab.json"))
    ap.add_argument("--out", default=os.path.join(D, "stab_clean.json"))
    a = ap.parse_args()
    d = json.load(open(a.tracks, encoding="utf-8"))
    T = d.get("videos", d)
    res = {}
    print("vid   nfr legal%  still  areaQ  f/W    errCorner  nPnP  resMed  建议")
    for vid in sorted(T, key=int):
        v = T[vid]
        if not v.get("ok"):
            continue
        fr = v.get("frames") or {}
        ks = sorted(fr, key=int)
        Qs, cents, areas = [], [], []
        ref = None
        for k in ks:
            q = np.asarray(fr[k], float)
            if not legal(q):
                continue
            if ref is None:
                ref = q
            q = order_like(q, ref)
            Qs.append((q, k))
            areas.append(area_norm(q))
            cents.append(q.mean(axis=0))
        n = len(ks)
        if len(Qs) < 8:
            res[vid] = dict(ok=False, legal=len(Qs), n=n, why="legal<8")
            print("%3s %5d %5.1f%%  --   --    --     --        --   --   需重跑" % (vid, n, 100.0 * len(Qs) / max(n, 1)))
            continue
        A = np.array(areas)
        Cn = np.array(cents)
        spread = float(np.max(np.linalg.norm(Cn - np.median(Cn, axis=0), axis=1))) / DIAG
        aratio = float(np.percentile(A, 90) / max(np.percentile(A, 10), 1e-9))
        still = spread < 0.02 and aratio < 1.15
        # 面积加权中位：偏向近处大台（用户口径：近处的台子一定是主台）
        thr = float(np.median(A))
        sel = [q for q, ar in zip((x[0] for x in Qs), A) if ar >= thr * 0.85]
        Q = np.median(np.array(sel), axis=0)
        po = pose_from_quad(Q, W0, H0)
        if po is None:
            res[vid] = dict(ok=False, legal=len(Qs), n=n, still=still,
                            areaQ=round(area_norm(Q), 4), why="pose none")
            print("%3s %5d %5.1f%%  %s  %.3f  --     --        --   --   PnP拒绝"
                  % (vid, n, 100.0 * len(Qs) / max(n, 1), "Y" if still else "N", area_norm(Q)))
            continue
        # 固定 f，对全段每帧单独 PnP，看重投影残差
        import cv2
        f = po["f"]
        e1, e2 = (2.74, 1.525)
        K = np.array([[f, 0, W0 / 2], [0, f, H0 / 2], [0, 0, 1]], float)
        obj = po["obj"]
        errs = []
        for q, _k in Qs:
            try:
                okp, rv, tv = cv2.solvePnP(obj, q.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
            except Exception:
                continue
            if not okp:
                continue
            pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
            errs.append(float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - q, axis=1))))
        emed = float(np.median(errs)) if errs else -1
        ok = still and emed < 0.02 * W0 and 0.3 < f / W0 < 4.0
        tag = "冻结(用Q)" if ok else ("运动段" if not still else "残差大")
        res[vid] = dict(ok=bool(ok), legal=len(Qs), n=n, still=bool(still), Q=Q.round(2).tolist(),
                        areaQ=round(area_norm(Q), 4), f=round(f, 1), f_over_W=round(f / W0, 3),
                        err_corner=round(po["err_corner"], 2), cam_z=po["cam_z"],
                        area_long_ratio=round(float(po["a"]), 3),
                        pnp_res_med=round(emed, 2), tag=tag)
        print("%3s %5d %5.1f%%  %s   %.3f  %.3f  %7.2f  %4d %6.2f  %s"
              % (vid, n, 100.0 * len(Qs) / max(n, 1), "Y" if still else "N",
                 area_norm(Q), f / W0, po["err_corner"], len(errs), emed, tag))
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    good = [k for k, r in res.items() if r.get("ok")]
    print("\n可直接冻结（整段一个解 + 残差小）%d 段：%s" % (len(good), good))


if __name__ == "__main__":
    main()
