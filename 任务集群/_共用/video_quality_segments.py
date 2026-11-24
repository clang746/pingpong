"""任务-011：分段质量 + 旋转判定（只读，不改库）。

用户 2026-11-02 的判断给了两个新要求：
- #94 是"前半段打球、后半段讲解" → 质量要**按时段**算，不能整条一刀切；
- #68 需要逆时针转 90° → 有的视频本身是旋转的，PnP 之前要先判。

分段：每 15 秒一段（约 450 帧），段内算：
  span/W  —— 脚在画面里的轨迹跨度 ÷ 画面宽
  h/H     —— 髋到脚踝 ÷ 画面高（人越大越近）
  n_ank   —— 段内脚踝可信帧数
判一段"好"：h/H ≥ 0.30（人够大就可用）。跨度只作参考——用户确认 #19 跨度 1.02 仍是好视频。
旋转：人的包围盒中位高宽比 < 1.1 → 疑似转了 90°。

输出：<DATA_ROOT>/_wb_011//分段质量.csv
"""
import csv, glob, os, sqlite3, sys
import numpy as np
from paths import DATA_ROOT

DB = DATA_ROOT + "/platform/pingpong.db"
OUT = DATA_ROOT + "/_wb_011/分段质量.csv"
SEG = 450          # 15 秒 @30fps


def main():
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row
    vids = [r[0] for r in con.execute(
        "SELECT DISTINCT v.id FROM videos v JOIN labels l ON l.video_id=v.id"
        " WHERE l.deleted_at IS NULL AND l.technique IS NOT NULL AND l.technique<>'' ORDER BY v.id")]
    rows = []
    for vid in vids:
        v = con.execute("SELECT id,session_key,work_dir,width,height FROM videos WHERE id=?",
                        (vid,)).fetchone()
        sk = v["session_key"] or ""
        W, H = int(v["width"] or 1920), int(v["height"] or 1080)
        g = sorted(glob.glob(os.path.join(v["work_dir"] or "", "*_keypoints.npz")))
        if not g:
            continue
        d = np.load(g[0])
        kp, sc = d["kpts"], d["scores"]
        n = len(kp)
        aspects = []
        for i in range(0, n, 15):
            ok = sc[i] > 0.3
            if ok.sum() < 6:
                continue
            xs, ys = kp[i][ok, 0], kp[i][ok, 1]
            w = xs.max() - xs.min()
            h = ys.max() - ys.min()
            if w > 20 and h > 20:
                aspects.append(h / w)
        rot = "疑似转90" if aspects and float(np.median(aspects)) < 1.1 else "正常"

        good_segs, total = [], max(1, n // SEG)
        for s in range(max(1, n // SEG)):
            a, b = s * SEG, min((s + 1) * SEG, n)
            idx = [i for i in range(a, b) if sc[i][15] > 0.3 and sc[i][16] > 0.3]
            if len(idx) < 20:
                continue
            P = np.array([(kp[i][15] + kp[i][16]) / 2.0 for i in idx])
            span = float(np.max(np.linalg.norm(P[:, None] - P[None], axis=2))) / W
            hh = [abs(kp[i][0][1] - float(np.mean([kp[i][15][1], kp[i][16][1]])))
                  for i in idx if sc[i][0] > 0.3]
            h = float(np.median(hh)) / H if hh else 0.0
            if h >= 0.30:            # 用户 09:05：跨度大本身不是问题，人够大就行（#19 跨度 1.02 仍算好）
                good_segs.append(round(s * SEG / 30.0, 1))
        rows.append({"video": vid, "session": sk, "frames": n, "segs": total,
                     "good_segs": len(good_segs), "good_ratio": round(len(good_segs) / total, 2),
                     "rot": rot, "person_aspect": round(float(np.median(aspects)), 2) if aspects else "",
                     "first_good_s": good_segs[0] if good_segs else ""})

    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print("视频", len(rows))
    print("疑似转了 90° 的：", [(r["video"], r["person_aspect"]) for r in rows if r["rot"] != "正常"])
    whole = [r for r in rows if r["good_ratio"] >= 0.99]
    part = [r for r in rows if 0 < r["good_ratio"] < 0.99]
    none_ = [r for r in rows if r["good_ratio"] == 0]
    print("整条都好:", len(whole), "| 部分好:", len(part), "| 全烂:", len(none_))
    print("\n部分好的（前 8 个）：")
    for r in part[:8]:
        print("  %-6s %-24s 好段 %d/%d = %.2f  从 %.0fs 开始" %
              (r["video"], r["session"][:24], r["good_segs"], r["segs"], r["good_ratio"], r["first_good_s"]))
    print("\n全烂的：", [r["video"] for r in none_])
    print("写出", OUT)


if __name__ == "__main__":
    main()
