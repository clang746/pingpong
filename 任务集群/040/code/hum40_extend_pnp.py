# -*- coding: utf-8 -*-
"""任务-049：给**新标了球台四角**的场次补 PnP，写一个新文件，不动 `_wb_011/session_pnp.json`。

为什么要新文件：那份是 040 那 13 段的输入，改它会让已有结果不可复现（判据 md5 会变）。
这里把旧的 8 个原样抄过来、只补新的，产出 `session_pnp_ext.json`；
下游要用的换成这个路径即可，旧的还能照常跑。

算法与 `session_pnp.py` **完全一致**（直接 import 它的 solve / ring / rect_aspect），
保证新旧两套 PnP 能并排比。

用法：python analysis/hum40_extend_pnp.py
"""
import json
import os
import sqlite3
import sys

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import session_pnp as SP           # 复用它的 solve；它自己有 __main__ 保护，import 不会跑

DB = DATA_ROOT + "/platform\pingpong.db"
OLD = DATA_ROOT + "/_wb_011\session_pnp.json"
OUT = DATA_ROOT + "/_wb_011\session_pnp_ext.json"


def main():
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row

    old = json.load(open(OLD, encoding="utf-8")) if os.path.exists(OLD) else {}
    out = dict(old)                    # 旧的原样保留（含 R/t，一字不改）
    sessions = [r["session_key"] for r in con.execute(
        "SELECT session_key FROM table_calib ORDER BY session_key")]

    print("%-28s %8s %7s %-9s %9s %8s  %s"
          % ("场次", "长宽比", "焦距", "长边", "残差px", "相机高m", "状态"))
    for sk in sessions:
        if sk in out:
            print("%-28s %8.3f %7.0f %-9s %9.2f %8.2f  已有"
                  % (sk, out[sk]["aspect"], out[sk]["focal"],
                     "0→1" if out[sk]["long01"] else "0→3",
                     out[sk]["err_px"], out[sk]["cam_z"]))
            continue
        r = con.execute("SELECT corners,ref_video_id FROM table_calib WHERE session_key=?",
                        (sk,)).fetchone()
        c = np.array(json.loads(r["corners"]) if isinstance(r["corners"], str) else r["corners"],
                     float)
        v = con.execute("SELECT width,height FROM videos WHERE id=?",
                        (r["ref_video_id"],)).fetchone()
        if v is None or not v["width"]:
            print("%-28s 参考视频缺失或没有尺寸，跳过" % sk)
            continue
        Wi, Hi = int(v["width"]), int(v["height"])
        q = SP.P.ring(c)
        asp, f = SP.TD.rect_aspect(q, Wi, Hi)
        if asp is None or f is None:
            print("%-28s 退化（焦距反算不出）" % sk)
            continue
        K = np.array([[f, 0, Wi / 2.0], [0, f, Hi / 2.0], [0, 0, 1.0]])
        best = None
        for long01 in (True, False):
            got = SP.solve(q, K, long01)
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
        flag = "" if best["err"] <= 5.0 else "  ← 残差偏大，先别用"
        print("%-28s %8.3f %7.0f %-9s %9.2f %8.2f  新%s"
              % (sk, asp, f, "0→1" if best["long01"] else "0→3",
                 best["err"], best["cam_z"], flag))

    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("共 %d 个场次（旧 %d + 新 %d）→ %s"
          % (len(out), len(old), len(out) - len(old), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
