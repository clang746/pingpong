"""任务-011 PnP（按 Claude 11-02 核对意见重写）。

关键更正：`rect_aspect` **能**判长边。
角点先按环排好（左上起、图像里顺时针），它返回 (0→1 边)÷(0→3 边) 的真实长度比：
  ≈1.797 → 0→1 是长边；≈0.556 → 0→3 是长边。
用反算出的焦距固定 K，再按两种长边假设各跑一次 solvePnP(IPPE)，误差小者胜（差一到两个数量级）。
"""
import json, os, sqlite3, sys
import numpy as np, cv2
sys.path.insert(0, r"E:/乒乓球动作识别/analysis")
import table_detect as TD

DB = r"E:/pingpong_data/platform/pingpong.db"
OUT = r"E:/pingpong_data/_wb_011/pnp_v2.json"
L, W = TD.TABLE_L, TD.TABLE_W          # 2.74, 1.525
RATIO = L / W

SESSIONS = ["ball_trajectory__side", "联调测试", "ball_trajectory__back",
            "ball_trajectory__front_side", "matches__009_8dc3d0", "matches__010_d3938c",
            "matches__007_c93429", "matches__006_944c3d", "matches__002_7fa8c6",
            "matches__008_6f0887", "matches__001_e6d12a", "lessons__023_35fdd2"]


def ring(c):
    """左上起、图像坐标（y 向下）顺时针排成一环。"""
    c = np.asarray(c, float)
    tl = c[np.lexsort((c[:, 0], c[:, 1]))[0]]        # y 最小、x 最小
    ang = np.arctan2(c[:, 1] - c[:, 1].mean(), c[:, 0] - c[:, 0].mean())
    order = c[np.argsort(ang)]                       # 按角度成环
    k = int(np.argmin(np.linalg.norm(order - tl, axis=1)))
    order = np.roll(order, -k, axis=0)
    # 图像 y 向下：角度增大是顺时针，直接用
    return order


def solve(q, K, long01):
    if long01:
        dst = np.array([[0, 0], [L, 0], [L, W], [0, W]], np.float64)
    else:
        dst = np.array([[0, 0], [0, L], [W, L], [W, 0]], np.float64)
    obj = np.hstack([dst, np.zeros((4, 1))]).astype(np.float64)
    img = q.astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None, None, 1e9
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)))
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.reshape(3), err


def main():
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row
    rows = []
    print("%-27s %7s %7s %10s %10s %8s %s" %
          ("场次", "长宽比", "焦距", "0→1当长边", "0→1当短边", "选", "相机高(m)"))
    for sk in SESSIONS:
        r = con.execute("SELECT corners, ref_video_id FROM table_calib WHERE session_key=?", (sk,)).fetchone()
        if not r:
            print("%-27s 无标定" % sk[:27]); continue
        c = r["corners"]
        c = np.array(json.loads(c) if isinstance(c, str) else c, float)
        v = con.execute("SELECT width,height FROM videos WHERE id=?", (r["ref_video_id"],)).fetchone()
        Wi, Hi = int(v["width"] or 1920), int(v["height"] or 1080)
        q = ring(c)
        asp, f = TD.rect_aspect(q, Wi, Hi)
        if asp is None or f is None:
            print("%-27s %7s %7s   退化（对边平行，焦距反算不出）" % (sk[:27], "-", "-"))
            rows.append({"session": sk, "aspect": None, "degenerate": True})
            continue
        K = np.array([[f, 0, Wi / 2.0], [0, f, Hi / 2.0], [0, 0, 1.0]])
        Ra, ta, ea = solve(q, K, True)
        Rb, tb, eb = solve(q, K, False)
        long01 = ea <= eb
        R, t, err = (Ra, ta, ea) if long01 else (Rb, tb, eb)
        C = -R.T @ t
        rows.append({"session": sk, "aspect": round(float(asp), 3), "focal": round(float(f), 1),
                     "err_long01": round(ea, 2), "err_short01": round(eb, 2),
                     "long01": bool(long01), "err": round(err, 2),
                     "cam_height": round(float(C[2]), 2),
                     "corners": q.tolist(), "R": R.tolist(), "t": [float(x) for x in t],
                     "size": [Wi, Hi]})
        print("%-27s %7.3f %7.0f %10.2f %10.2f %8s %8.2f" %
              (sk[:27], asp, f, ea, eb, "长01" if long01 else "长03", C[2]))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rows, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", OUT)


if __name__ == "__main__":
    main()
