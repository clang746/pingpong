# -*- coding: utf-8 -*-
"""任务-049：盘点"新标了球台、且已有多人骨架"的视频，定这次能补哪几段 H。

只读，不改任何东西。
"""
import glob
import json
import os
import sqlite3
import sys

import numpy as np
from paths import DATA_ROOT

DB = "file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro"
ROOT = DATA_ROOT
EXT = os.path.join(ROOT, "_wb_011", "session_pnp_ext.json")
HNPZ = os.path.join(ROOT, "_wb_040", "npz")
GOOD = 5.0          # 残差超过这个就不用（和 extend_pnp 的标记一致）


def work_dir(v):
    wd = v["work_dir"] if "work_dir" in v.keys() else None
    return wd or os.path.join(ROOT, "platform", "processed", str(v["id"]))


def main():
    con = sqlite3.connect(DB, uri=True)
    con.row_factory = sqlite3.Row
    pnp = json.load(open(EXT, encoding="utf-8"))

    # 已有 H 的视频
    done = set()
    for f in glob.glob(os.path.join(HNPZ, "H_hum40_*.npz")):
        st = json.loads(str(np.load(f, allow_pickle=True)["settings"]))
        done.add(int(st["video_id"]))
    print("已有 H 的片段 %d 个，涉及视频 %s"
          % (len(glob.glob(os.path.join(HNPZ, "H_hum40_*.npz"))), sorted(done)))
    print()

    print("%-26s %6s %-5s %4s %5s %5s %5s  %s"
          % ("场次", "err", "新?", "视频", "有骨架", "已跑H", "可加", "备注"))
    total_add = 0
    plan = []
    for sk, d in sorted(pnp.items()):
        err = d["err_px"]
        is_new = sk in ("lessons__023_35fdd2", "matches__004_17961f", "school_team__closeup",
                        "students__009_aa5f3f", "students__010_95227e",
                        "students__013_318c14")
        vids = list(con.execute("SELECT * FROM videos WHERE session_key=?", (sk,)))
        npers = 0
        cand = []
        for v in vids:
            wd = work_dir(v)
            if glob.glob(os.path.join(wd, "*_persons.npz")):
                npers += 1
                if int(v["id"]) not in done:
                    cand.append((int(v["id"]), wd))
        n_done = sum(1 for v in vids if int(v["id"]) in done)
        ok = err <= GOOD
        total_add += len(cand) if ok else 0
        if ok and cand:
            plan.append((sk, d, cand))
        print("%-26s %6.2f %-5s %4d %5d %5d %5d  %s"
              % (sk, err, "新" if is_new else "", len(vids), npers, n_done,
                 len(cand) if ok else 0,
                 "" if ok else "残差大，跳过"))
    print()
    print("== 可补的候选（场次 → 视频） ==")
    for sk, d, cand in plan:
        print("  %-26s err %.2f  focal %.0f  → 视频 %s"
              % (sk, d["err_px"], d["focal"], [c[0] for c in cand][:8]))
    print()
    print("合计可补 %d 个视频（每个视频可以先切 1–2 段）" % total_add)
    return 0


if __name__ == "__main__":
    sys.exit(main())
