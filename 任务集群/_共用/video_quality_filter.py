"""任务-011 第 1 步：筛掉"被跟踪的人根本不在打球"的视频（只读，不改库）。

三条判据（都不依赖球台朝向）：
1. **贴台**：脚的地面点到球台中心的距离，中位数要小（人在台边/台头），
   全片"贴台帧"占比要高；
2. **站位集中**：地面轨迹的最大跨度（米级，PnP 定的尺度）不能太大 ——
   沿台边走的轨迹会拉出一条长线；
3. **有挥拍**：`*_angles.csv` 里腕速峰的数量。

输出：<DATA_ROOT>/_wb_011//视频质量候选.csv
"""
import csv, glob, json, os, sqlite3, sys
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, r"E:/乒乓球动作识别/analysis")
import table_pose3d as TP      # noqa: E402
from compare_to_reference import find_contacts, infer_fps, read_angle_csv  # noqa: E402

DB = DATA_ROOT + "/platform/pingpong.db"
OUT = DATA_ROOT + "/_wb_011/视频质量候选.csv"
CENTER = np.array([1.37, 0.7625])


def ro():
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row
    return con


def find_file(work_dir, vid, session, kind):
    for pat in ("%d_%s" % (vid, kind), "%s_%s" % (session, kind), "*_%s" % kind):
        g = sorted(glob.glob(os.path.join(work_dir or "", pat)))
        if g:
            return g[0]
    return None


def main():
    con = ro()
    rows = []
    vids = [r[0] for r in con.execute(
        "SELECT DISTINCT v.id FROM videos v JOIN labels l ON l.video_id=v.id"
        " WHERE l.deleted_at IS NULL AND l.technique IS NOT NULL AND l.technique<>''"
        " ORDER BY v.id")]
    for vid in vids:
        v = con.execute("SELECT id,session_key,work_dir,stored_path,width,height FROM videos"
                        " WHERE id=?", (vid,)).fetchone()
        sk = v["session_key"] or ""
        cal = con.execute("SELECT corners FROM table_calib WHERE session_key=?", (sk,)).fetchone()
        rec = {"video": vid, "session": sk, "n_label": 0, "npz": 0, "贴台占比": "",
               "离台中心中位数m": "", "轨迹跨度m": "", "腕速峰": "", "轨迹数": "",
               "判定": "", "理由": ""}
        rec["n_label"] = con.execute(
            "SELECT COUNT(*) FROM labels WHERE video_id=? AND deleted_at IS NULL"
            " AND technique IS NOT NULL AND technique<>''", (vid,)).fetchone()[0]

        kpz = find_file(v["work_dir"], vid, sk, "keypoints.npz")
        if not kpz:
            rec["判定"] = "无骨架"
            rec["理由"] = "找不到 keypoints.npz"
            rows.append(rec); continue
        d = np.load(kpz)
        kpts, sc = d["kpts"], d["scores"]
        rec["npz"] = len(kpts)

        if cal is None:
            rec["判定"] = "无标定"
            rec["理由"] = "这个场次没标球台，量不出米级距离"
            rows.append(rec); continue

        c = np.array(json.loads(cal["corners"]) if isinstance(cal["corners"], str) else cal["corners"], float)
        W, H = int(v["width"] or 1920), int(v["height"] or 1080)
        K, _, _ = TP.intrinsics(c, W, H)
        R, t = TP.extrinsics(c, K, 0)
        C = -R.T @ t

        # 脚 → 地面点（台面下 0.76 m）
        pts = []
        for i in range(len(kpts)):
            if sc[i][15] > 0.3 and sc[i][16] > 0.3:
                u = (kpts[i][15] + kpts[i][16]) / 2.0
                d_cam = np.linalg.inv(K) @ np.array([u[0], u[1], 1.0])
                dw = R.T @ d_cam
                if abs(dw[2]) < 1e-9:
                    continue
                s = (-0.76 - C[2]) / dw[2]
                p = C + s * dw
                pts.append(p[:2])
        if len(pts) < 20:
            rec["判定"] = "脚点太少"
            rec["理由"] = "只有 %d 帧脚踝可信" % len(pts)
            rows.append(rec); continue
        P = np.array(pts)
        dist = np.linalg.norm(P - CENTER, axis=1)
        spread = float(np.max(np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)))
        near = float(np.mean(dist < 2.2))

        ang = find_file(v["work_dir"], vid, sk, "angles.csv")
        peaks = ""
        if ang:
            try:
                cols = read_angle_csv(ang)
                fps = infer_fps(cols)
                peaks = len(find_contacts(cols["wrist_speed_px_s"], fps))
            except Exception:
                peaks = ""

        pers = find_file(v["work_dir"], vid, sk, "persons.npz")
        ntr = ""
        if pers:
            try:
                pd = np.load(pers, allow_pickle=True)
                ntr = int(pd["n_tracks"])
            except Exception:
                ntr = ""

        rec.update({"贴台占比": round(near, 2), "离台中心中位数m": round(float(np.median(dist)), 2),
                    "轨迹跨度m": round(spread, 2), "腕速峰": peaks, "轨迹数": ntr})

        bad = []
        if near < 0.5:
            bad.append("贴台帧只占 %.0f%%" % (near * 100))
        if float(np.median(dist)) > 2.2:
            bad.append("离台中心中位数 %.1f m" % float(np.median(dist)))
        if spread > 2.2 and near < 0.75:
            bad.append("沿台边走了 %.1f m" % spread)
        rec["判定"] = "疑似垃圾" if bad else "保留"
        rec["理由"] = "；".join(bad)
        rows.append(rec)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    bad = [r for r in rows if r["判定"] == "疑似垃圾"]
    print("视频数", len(rows), "| 疑似垃圾", len(bad), "| 无骨架", sum(1 for r in rows if r["判定"] == "无骨架"))
    print("%-6s %-26s %6s %6s %8s %7s %5s %s" % ("视频", "场次", "标注", "贴台", "离台中位", "跨度", "峰", "判定"))
    for r in rows:
        print("%-6s %-26s %6s %6s %8s %7s %5s %s %s" %
              (r["video"], (r["session"] or "")[:26], r["n_label"], r["贴台占比"],
               r["离台中心中位数m"], r["轨迹跨度m"], r["腕速峰"], r["判定"], r["理由"][:30]))
    print("写出", OUT)


if __name__ == "__main__":
    main()
