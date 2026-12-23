#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-020 第 1 步：挑这次要补传的拍（以正手为主）。

口径：
- 标注用 `harvest_db()`（和 013/019 同一条路），只取正手/反手。
- **已经有 3D 的不再传**：判据是出现在任务-019 的 `feat3d_all.csv` 里（那 50 拍）。
  另有 2 拍（#70/#361、#74/#393）虽然没进 3D，但击球帧在片头、源视频里没有「击球前 0.3 秒」，
  传了也出不了特征，排除。
- **场次规矩**（任务清单第 15 行）：只保留在 `table_calib` 或 `table_unusable` 里的场次。
- 先放**全部对得上规矩的正手**，再从**同一批视频**里补反手，补到正手数的 0.5–1 倍。
- 估算大小：按 019 实测 0.21 MB/拍（重叠窗口会合并，实际只会更小）。

产物：`_wb_020\\pick.csv`（每拍一行，含 `role` = 正手/陪考反手）
"""

import csv
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))

OUT = r"E:\pingpong_data\_wb_020"
DB = r"E:/pingpong_data/platform/pingpong.db"
HAVE_3D = r"E:\pingpong_data\_wb_019\feat3d_all.csv"
MB_PER_STROKE = 0.21
LIMIT_MB = 30.0


def ro():
    con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    return con


def main():
    os.makedirs(OUT, exist_ok=True)
    import retrain_with_labels as R
    import technique_taxonomy as TX

    R.harvest_db()
    con = ro()
    calib = {r[0] for r in con.execute("SELECT session_key FROM table_calib")}
    unus = {r[0] for r in con.execute("SELECT session_key FROM table_unusable")}
    vinfo = {r["id"]: dict(r) for r in con.execute(
        "SELECT id, orig_name, session_key, work_dir, stored_path, fps FROM videos")}
    con.close()
    allowed = calib | unus

    have = set()
    if os.path.exists(HAVE_3D):
        have = {r["label_id"] for r in csv.DictReader(open(HAVE_3D, encoding="utf-8-sig"))}
    # 片头那两拍：没进 3D，但传了也出不了特征（前 0.3 秒不存在）
    dead = {("70", "361"), ("74", "393")}

    import glob
    noskel = {vid for vid, v in vinfo.items()
              if not glob.glob(os.path.join(v.get("work_dir") or "", "*_keypoints.npz"))}
    rows, dropped = [], {"已有3D": 0, "片头取不到": 0, "场次不合规矩": 0,
                         "发球/组合": 0, "没有骨架文件": 0}
    for m in R.DB_MANIFEST:
        cat = TX.group_of(m["slug"])
        if cat not in ("正手", "反手"):
            dropped["发球/组合"] += 1
            continue
        vid = m["video_id"]
        v = vinfo.get(vid, {})
        sk = v.get("session_key") or ""
        if str(m["label_id"]) in have:
            dropped["已有3D"] += 1
            continue
        if (str(vid), str(m["label_id"])) in dead:
            dropped["片头取不到"] += 1
            continue
        if sk not in allowed:
            dropped["场次不合规矩"] += 1
            continue
        if vid in noskel:
            dropped["没有骨架文件"] += 1
            continue
        t = m.get("matched") if isinstance(m.get("matched"), (int, float)) else m.get("used")
        rows.append({"label_id": m["label_id"], "video_id": vid, "video": m["video"],
                     "session_key": sk, "group": m["group"], "t": round(float(t), 3),
                     "cat": cat, "slug": m["slug"],
                     "fps": v.get("fps") or "",
                     "calib": int(sk in calib), "unusable": int(sk in unus),
                     "work_dir": v.get("work_dir") or ""})

    fh = [r for r in rows if r["cat"] == "正手"]
    bh = [r for r in rows if r["cat"] == "反手"]

    # 单个视频的正手最多 12 拍。只有视频 90（students__011，1080p、30 拍挤在 43 秒里）
    # 会撞上这条：它的片段一段就 6 MB，全放会把 30 MB 预算吃光、一个反手都补不进来。
    CAP_PER_VIDEO = 12
    kept, capped = [], {}
    cnt = {}
    for r in fh:
        cnt[r["video_id"]] = cnt.get(r["video_id"], 0) + 1
        if cnt[r["video_id"]] <= CAP_PER_VIDEO:
            kept.append(r)
        else:
            capped[r["video_id"]] = capped.get(r["video_id"], 0) + 1
    fh = kept
    fh_videos = {r["video_id"] for r in fh}

    # 从「同一批视频」里补反手：按视频轮流取，别让一段视频占满。
    # 同一 MB 预算下 720p 能放的反手是 1080p 的 3 倍，所以 720p 的视频先取。
    pool = {}
    for r in bh:
        if r["video_id"] in fh_videos:
            pool.setdefault(r["video_id"], []).append(r)
    hh = {vid: int(vinfo[vid].get("height") or 720) for vid in pool}
    order_v = sorted(pool, key=lambda v: (hh[v], v))
    target_lo, target_hi = int(round(0.5 * len(fh))), len(fh)
    picked_b, k = [], 0
    while len(picked_b) < target_hi:
        got = False
        for vid in order_v:
            if k < len(pool[vid]) and len(picked_b) < target_hi:
                picked_b.append(pool[vid][k])
                got = True
        if not got:
            break
        k += 1

    # 大小估算与上限
    est = (len(fh) + len(picked_b)) * MB_PER_STROKE
    if est > LIMIT_MB:
        # 先砍反手（不打乱正手）
        keep = max(0, int(LIMIT_MB / MB_PER_STROKE) - len(fh))
        picked_b = picked_b[:keep]
        est = (len(fh) + len(picked_b)) * MB_PER_STROKE

    for r in fh:
        r["role"] = "正手"
    for r in picked_b:
        r["role"] = "陪考反手"
    out = fh + picked_b
    out.sort(key=lambda r: (r["video_id"], float(r["t"])))

    with open(os.path.join(OUT, "pick.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    print("=== 候选池 ===")
    print("丢掉：%s" % dropped)
    print("对得上规矩、还没有 3D 的：正手 %d / 反手 %d" % (len(fh), len(bh)))
    print("陪考反手（同一批视频里轮流挑）：%d（目标 %d–%d）"
          % (len(picked_b), target_lo, target_hi))
    if capped:
        print("因「单视频 ≤%d 拍」截掉的：%s" % (CAP_PER_VIDEO, capped))
    print()
    print("=== 本次要补 ===")
    print("合计 %d 拍（正手 %d / 反手 %d），来自 %d 段视频、%d 个分组，预计 %.1f MB"
          % (len(out), len(fh), len(picked_b), len({r["video_id"] for r in out}),
             len({r["group"] for r in out}), est))
    print()
    print("=== 每个分组的正手数 ===")
    byg = {}
    for r in fh:
        byg[r["group"]] = byg.get(r["group"], 0) + 1
    tot = max(len(fh), 1)
    for g, n in sorted(byg.items(), key=lambda kv: -kv[1]):
        print("  %-30s 正手 %3d  (%.0f%%)%s"
              % (g, n, 100.0 * n / tot, "   <-- 超过 35%" if n / tot > 0.35 else ""))
    print()
    print("=== 每个视频 ===")
    byv = {}
    for r in out:
        d = byv.setdefault(r["video_id"], [0, 0])
        d[0 if r["cat"] == "正手" else 1] += 1
    for v, (a, b) in sorted(byv.items(), key=lambda kv: -kv[1][0]):
        print("  视频#%-3d 正 %2d 反 %2d" % (v, a, b))
    print()
    print("场次来源：标了四角 %d 个、记了标不了 %d 个"
          % (len({r["group"] for r in out if r["calib"]}),
             len({r["group"] for r in out if r["unusable"]})))
    print("写出 %s" % os.path.join(OUT, "pick.csv"))


if __name__ == "__main__":
    main()
