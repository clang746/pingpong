"""第 2 步：出「带尺度 k」的 PnP 结果（新文件，不动 pnp_long_edge.py / session_pnp.py）。

流程（和 session_pnp.py 一致的部分完全照抄，保证新旧两套能并排比）：
1. 四角按绕质心排环 → `table_detect.rect_aspect` 反算焦距 → 固定 K；
2. 两种长边假设 × 两种手性各跑 `solvePnP(IPPE)`，取「相机在台面上方」且残差最小的；
3. **新增**：在相机坐标系里给这个人所有关节乘一个 k（以相机为中心放大），
   使「每帧两只脚里低的那只」的脚底中位 = 地面 −0.76。
   k 用网格搜 0.80–1.50、步长 0.005（任务单指定），每个 k 都重新乘 R、t 算低脚中位。

为什么在相机坐标系里乘：乘的是同一条视线上的深度，所以**投到画面上的 2D 位置一点不变**，
关节角度也不变（所有边长同比例），只是人"变大一号、同时站远一点"。

产物：`<DATA_ROOT>/_wb_012\\pnp2.json`
用法：python analysis/session_pnp2.py
"""
import json
import os
import sqlite3
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")      # table_detect / pnp_long_edge 在主目录

import table_detect as TD            # noqa: E402

IN = DATA_ROOT + "/_wb_011"     # 上一轮的输入，只读
OUT = DATA_ROOT + "/_wb_012"
DB = DATA_ROOT + "/platform\pingpong.db"
L, W = TD.TABLE_L, TD.TABLE_W
FLOOR = -0.76
ANKLE_H = 0.07
R_ANK, L_ANK, NOSE = 11, 14, 0       # BODY_25
SESSIONS = [
    "ball_trajectory__front_side", "matches__001_e6d12a", "matches__002_7fa8c6",
    "matches__006_944c3d", "matches__007_c93429", "matches__008_6f0887",
    "matches__009_8dc3d0", "matches__010_d3938c",
]


def ring(c):
    """左上起、图像坐标顺时针排成一环。"""
    c = np.asarray(c, float)
    tl = c[np.lexsort((c[:, 0], c[:, 1]))[0]]
    ang = np.arctan2(c[:, 1] - c[:, 1].mean(), c[:, 0] - c[:, 0].mean())
    order = c[np.argsort(ang)]
    k = int(np.argmin(np.linalg.norm(order - tl, axis=1)))
    return np.roll(order, -k, axis=0)


def solve(q, K):
    """两种长边假设 × 两种手性，取「相机在台面上方」且残差最小。→ (R, t, err, long01, handed)"""
    best = None
    for long01 in (True, False):
        e1, e2 = (L, W) if long01 else (W, L)
        for sg in (1.0, -1.0):
            obj = np.array([[0, 0, 0], [e1, 0, 0], [e1, sg * e2, 0], [0, sg * e2, 0]], np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj, q.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                continue
            R, _ = cv2.Rodrigues(rvec)
            t = tvec.ravel()
            if (-R.T @ t)[2] <= 0:          # 相机必须在台面上方
                continue
            proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
            err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - q, axis=1)))
            if best is None or err < best[2]:
                best = (R, t, err, long01, int(sg))
    return best


def to_world(J, R, t):
    return ((J.reshape(-1, 3) - t) @ R).reshape(J.shape)


def low_sole(X):
    return (np.stack([X[:, R_ANK, 2], X[:, L_ANK, 2]], 1) - ANKLE_H).min(1)


def main():
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row
    rows = []
    print("%-28s %6s %8s %7s %7s %7s %8s" % ("场次", "帧", "焦距", "残差px", "k", "身高m", "脚底中位"))
    for sk in SESSIONS:
        r = con.execute("SELECT corners, ref_video_id FROM table_calib WHERE session_key=?", (sk,)).fetchone()
        if not r:
            print("%-28s 没有标定" % sk)
            continue
        c = r["corners"]
        c = np.array(json.loads(c) if isinstance(c, str) else c, float)
        v = con.execute("SELECT width, height FROM videos WHERE id=?", (r["ref_video_id"],)).fetchone()
        Wi, Hi = int(v["width"] or 1920), int(v["height"] or 1080)
        q = ring(c)
        asp, f = TD.rect_aspect(q, Wi, Hi)
        if asp is None or f is None:
            print("%-28s 退化（对边平行，焦距反算不出）" % sk)
            continue
        K = np.array([[f, 0, Wi / 2.0], [0, f, Hi / 2.0], [0, 0, 1]], float)
        R, t, err, long01, handed = solve(q, K)

        # 3D 关节（上一轮跑好的，相机坐标）
        vid = None
        for cand in range(1, 300):
            p3 = os.path.join(IN, "clips", "%d_3d.npz" % cand)
            if os.path.exists(p3):
                try:
                    _d = np.load(p3)
                except Exception:
                    continue
                if os.path.exists(os.path.join(IN, "clips", "%d_kp.npz" % cand)):
                    pass
        # 视频号从 session_pnp.json 取（同一次跑出来的，最稳）
        sp = json.load(open(os.path.join(IN, "session_pnp.json"), encoding="utf-8"))
        vid = int(sp[sk]["video"])
        J = np.load(os.path.join(IN, "clips", "%d_3d.npz" % vid))["joints3d"].astype(np.float64)
        ok = np.isfinite(J[:, 0, 0])
        J = J[ok]

        # 网格搜 k（0.80–1.50，步长 0.005）
        grid = np.arange(0.80, 1.5001, 0.005)
        med = []
        for k in grid:
            med.append(np.median(low_sole(to_world(J * k, R, t))))
        med = np.array(med)
        k = float(grid[int(np.argmin(np.abs(med - FLOOR)))])

        X0, X1 = to_world(J, R, t), to_world(J * k, R, t)
        h0 = float(np.median(np.linalg.norm(X0[:, NOSE] - 0.5 * (X0[:, R_ANK] + X0[:, L_ANK]), axis=1)))
        h1 = float(np.median(np.linalg.norm(X1[:, NOSE] - 0.5 * (X1[:, R_ANK] + X1[:, L_ANK]), axis=1)))

        def ang(a, b, cc):
            u, w = a - b, cc - b
            return np.degrees(np.arccos(np.clip((u * w).sum(-1) /
                     (np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1) + 1e-9), -1, 1)))
        d_elbow = float(np.max(np.abs(ang(X0[:, 2], X0[:, 3], X0[:, 4]) - ang(X1[:, 2], X1[:, 3], X1[:, 4]))))
        d_sh = float(np.max(np.abs(ang(X0[:, 8], X0[:, 2], X0[:, 3]) - ang(X1[:, 8], X1[:, 2], X1[:, 3]))))

        rows.append(dict(session=sk, video=vid, frames=int(ok.sum()),
                         focal=round(float(f), 1), aspect=round(float(asp), 3),
                         repr_err_px=round(float(err), 2), long01=bool(long01), handed=handed,
                         k=round(k, 3), height_before=round(h0, 3), height_after=round(h1, 3),
                         foot_before=round(float(np.median(low_sole(X0))), 3),
                         foot_after=round(float(np.median(low_sole(X1))), 3),
                         foot_p5=round(float(np.percentile(low_sole(X1), 5)), 3),
                         foot_p95=round(float(np.percentile(low_sole(X1), 95)), 3),
                         elbow_maxdiff_deg=d_elbow, shoulder_maxdiff_deg=d_sh,
                         k_ok=bool(1.05 <= k <= 1.25),
                         height_ok=bool(1.45 <= h1 <= 1.65),
                         corners=q.tolist(), R=R.tolist(), t=[float(x) for x in t],
                         size=[Wi, Hi]))
        print("%-28s %6d %8.1f %7.2f %7.3f %7.2f %8.2f" % (
            sk, ok.sum(), f, err, k, h1, np.median(low_sole(X1))))

    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, "pnp2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    ks = [r["k"] for r in rows]
    print("\nk %.3f–%.3f（任务单要求 1.05–1.25）：%d/%d 个合格" % (
        min(ks), max(ks), sum(r["k_ok"] for r in rows), len(rows)))
    hs = [r["height_after"] for r in rows]
    print("身高 %.2f–%.2f m（要求 1.45–1.65）：%d/%d 个合格" % (
        min(hs), max(hs), sum(r["height_ok"] for r in rows), len(rows)))
    print("肘角/肩角逐帧最大差 %.1e / %.1e 度（要求 <0.01）" % (
        max(r["elbow_maxdiff_deg"] for r in rows), max(r["shoulder_maxdiff_deg"] for r in rows)))
    print("写出", os.path.join(OUT, "pnp2.json"))


if __name__ == "__main__":
    main()
