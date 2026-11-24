"""任务-011：键 8 个场次的 PnP 解（朝向 + 焦距 + R/t），写成 json 供后续对齐用。

朝向判定沿用 Claude 的 pnp_long_edge.py：角点先排环 → rect_aspect 反算焦距 → 固定 K，
两种长边假设 × 两种手性各跑一次，用「相机必须在台面上方」筛，取残差最小的解。

输出：<DATA_ROOT>/_wb_011\\session_pnp.json
"""
import json
import os
import sqlite3
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
import pnp_long_edge as P            # noqa: E402
import table_detect as TD            # noqa: E402

DB = DATA_ROOT + "/platform\pingpong.db"
OUT = DATA_ROOT + "/_wb_011\session_pnp.json"
L, W = TD.TABLE_L, TD.TABLE_W

SESSIONS = ["ball_trajectory__front_side", "matches__001_e6d12a", "matches__002_7fa8c6",
            "matches__006_944c3d", "matches__007_c93429", "matches__008_6f0887",
            "matches__009_8dc3d0", "matches__010_d3938c"]


def solve(q, K, long01):
    """两种手性都试，只保留相机在台面上方的解。"""
    e1, e2 = (L, W) if long01 else (W, L)
    best = None
    for s in (1.0, -1.0):
        obj = np.array([[0, 0, 0], [e1, 0, 0], [e1, s * e2, 0], [0, s * e2, 0]], float)
        ok, rv, tv = cv2.solvePnP(obj, q.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rv)
        t = tv.ravel()
        cam = -R.T @ t
        if cam[2] <= 0:
            continue
        pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
        err = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - q, axis=1)))
        if best is None or err < best["err"]:
            best = {"err": err, "R": R, "t": t, "cam_z": float(cam[2]), "handed": s}
    return best


def main():
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row
    out = {}
    print("%-28s %8s %7s %-10s %9s %8s" % ("场次", "长宽比", "焦距", "长边", "残差px", "相机高m"))
    for sk in SESSIONS:
        r = con.execute("SELECT corners,ref_video_id FROM table_calib WHERE session_key=?", (sk,)).fetchone()
        if r is None:
            print("%-28s 无标定" % sk)
            continue
        c = np.array(json.loads(r["corners"]) if isinstance(r["corners"], str) else r["corners"], float)
        v = con.execute("SELECT width,height FROM videos WHERE id=?", (r["ref_video_id"],)).fetchone()
        Wi, Hi = int(v["width"]), int(v["height"])
        q = P.ring(c)
        asp, f = TD.rect_aspect(q, Wi, Hi)
        if asp is None or f is None:
            print("%-28s 退化（焦距反算不出）" % sk)
            continue
        K = np.array([[f, 0, Wi / 2.0], [0, f, Hi / 2.0], [0, 0, 1.0]])
        best = None
        for long01 in (True, False):
            got = solve(q, K, long01)
            if got and (best is None or got["err"] < best["err"]):
                best = dict(got, long01=long01)
        if best is None:
            print("%-28s 无可行解" % sk)
            continue
        out[sk] = {
            "video": int(r["ref_video_id"]), "size": [Wi, Hi],
            "focal": float(f), "aspect": float(asp),
            "long01": bool(best["long01"]), "handed": best["handed"],
            "err_px": round(best["err"], 2), "cam_z": round(best["cam_z"], 2),
            "R": best["R"].tolist(), "t": [float(x) for x in best["t"]],
            "corners": q.tolist(),
        }
        print("%-28s %8.3f %7.0f %-10s %9.2f %8.2f" %
              (sk, asp, f, "0→1" if best["long01"] else "0→3", best["err"], best["cam_z"]))
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", OUT, "共", len(out), "个场次")


if __name__ == "__main__":
    main()
