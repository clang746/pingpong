"""任务-011：12 个固定机位场次的 PnP + 朝向。

按用户 2026-11-02 的更正重写：
- **不假设标注顺序**：四个角怎么点的都行，只知道"这四个点是球台四角"。
  先把它们按凸包（绕质心角度）排成环，再定方向。
- **不假设"人站两头"**：跟踪的人可能沿台边走，这条判据作废（俯视图已证实）。
- 朝向用两条纯几何的判据：
  a. `rect_aspect` 反算长宽比：得到 1.797 的那条边就是长边（2.74）；
  b. **靠下的点离摄像头更近**（用户给的物理前提，不会从桌下拍）：
     用 PnP 后的相机位置验算——图像里最靠下的角，到相机的距离必须最小。
"""
import argparse, glob, json, os, sqlite3, sys
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, r"E:/乒乓球动作识别/analysis")

import table_detect as TD          # noqa: E402
import table_pose3d as TP          # noqa: E402

DB = DATA_ROOT + "/platform/pingpong.db"
OUT_DIR = DATA_ROOT + "/_wb_011"
TABLE_L, TABLE_W = TD.TABLE_L, TD.TABLE_W
RATIO = TABLE_L / TABLE_W

SESSIONS = [
    "ball_trajectory__side", "联调测试", "ball_trajectory__back", "ball_trajectory__front_side",
    "matches__009_8dc3d0", "matches__010_d3938c", "matches__007_c93429", "matches__006_944c3d",
    "matches__002_7fa8c6", "matches__008_6f0887", "matches__001_e6d12a", "lessons__023_35fdd2",
]


def ro():
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row
    return con


def convex_order(c):
    """四个角按绕质心的角度排成环 —— 不依赖用户点击顺序。"""
    ctr = c.mean(axis=0)
    ang = np.arctan2(c[:, 1] - ctr[1], c[:, 0] - ctr[0])
    return c[np.argsort(ang)]


def pnp(q, K):
    R, t = TP.extrinsics(q, K, 0)
    return R, t, TP.reproject_error(q, K, R, t, 0)


def camera_check(corners_img, K, R, t):
    """相机应该**在台面上方**，且图像里最靠下的角**离相机最近**（不会从桌下拍）。"""
    C = -R.T @ t                                   # 相机在球台系的位置
    above = bool(C[2] > 0)
    # 四个角在球台系（z=0）的三维坐标 → 到相机的距离
    obj = np.hstack([np.array([[0, 0], [TABLE_L, 0], [TABLE_L, TABLE_W], [0, TABLE_W]], float),
                     np.zeros((4, 1))])
    d = np.linalg.norm(obj - C, axis=1)
    lowest = int(np.argmax(corners_img[:, 1]))     # 图像里最靠下的角
    nearest = int(np.argmin(d))
    return above, bool(lowest == nearest), round(float(C[2]), 2), lowest, nearest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default="")
    args = ap.parse_args()
    targets = args.sessions.split(",") if args.sessions else SESSIONS

    con = ro()
    rows, problems = [], []
    for sk in targets:
        r = con.execute("SELECT corners, flip, center_score, ref_video_id FROM table_calib"
                        " WHERE session_key=?", (sk,)).fetchone()
        if not r:
            problems.append("%s：库里没有标定" % sk); continue
        c = r["corners"]
        c = np.array(json.loads(c) if isinstance(c, str) else c, float)
        v = con.execute("SELECT id, width, height FROM videos WHERE id=?",
                        (r["ref_video_id"],)).fetchone()
        if v is None:
            problems.append("%s：参考视频不在库里" % sk); continue
        W, H = int(v["width"] or 1920), int(v["height"] or 1080)

        base = convex_order(c)
        K, _asp0, fsrc = TP.intrinsics(base, W, H)

        # 两个方向各试一次（环的方向决定长边落在 0-1 还是 0-3）
        cand = []
        for tag, q in (("cw", base), ("ccw", base[::-1])):
            R, t, err = pnp(q, K)
            asp, f = TD.rect_aspect(q, W, H)
            above, nearest_ok, cz, low, near = camera_check(q, K, R, t)
            cand.append({"dir": tag, "q": q, "R": R, "t": t, "err": err,
                         "aspect": asp, "above": above, "nearest": nearest_ok,
                         "cam_z": cz, "low": low, "near": near})

        # 选：长宽比≈1.797 优先；退化了就看"相机在上方 + 最下的角最近"
        pick, why = None, ""
        by_asp = [x for x in cand if x["aspect"] is not None and abs(x["aspect"] - RATIO) < 0.35]
        if by_asp:
            by_asp.sort(key=lambda x: abs(x["aspect"] - RATIO))
            pick, why = by_asp[0], "长宽比"
        else:
            ok = [x for x in cand if x["above"] and x["nearest"]]
            if len(ok) == 1:
                pick, why = ok[0], "深度前提"
        if pick is None:
            pick = cand[0]
            why = "未定"

        rows.append({
            "session": sk, "video": v["id"], "size": [W, H],
            "focal": round(float(K[0, 0]), 1), "focal_src": fsrc,
            "flip_db": int(r["flip"] or 0), "dir": pick["dir"], "why": why,
            "aspect": None if pick["aspect"] is None else round(float(pick["aspect"]), 3),
            "err_px": round(float(pick["err"]), 2),
            "above": pick["above"], "nearest": pick["nearest"], "cam_z": pick["cam_z"],
            "cand": [{"dir": x["dir"],
                      "aspect": None if x["aspect"] is None else round(float(x["aspect"]), 3),
                      "err": round(float(x["err"]), 2), "above": x["above"],
                      "nearest": x["nearest"], "cam_z": x["cam_z"]} for x in cand],
            "corners": pick["q"].tolist(), "R": pick["R"].tolist(),
            "t": [float(x) for x in pick["t"]],
        })

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "pnp_orient.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "problems": problems}, f, ensure_ascii=False, indent=1)

    print("%-26s %5s %6s %6s %4s %-8s %-6s %-6s %s" %
          ("场次", "视频", "长宽比", "残差px", "方向", "定朝向靠", "相机在上", "最下最近", ""))
    for r in rows:
        print("%-26s %5d %6s %6.2f %4s %-8s %-6s %-6s" %
              (r["session"][:26], r["video"],
               "-" if r["aspect"] is None else "%.3f" % r["aspect"],
               r["err_px"], r["dir"], r["why"],
               "是" if r["above"] else "否", "是" if r["nearest"] else "否"))
    for p in problems:
        print("  问题:", p)
    print("写出", os.path.join(OUT_DIR, "pnp_orient.json"))


if __name__ == "__main__":
    main()
