# -*- coding: utf-8 -*-
"""任务-051 损失分解汇总：读 指标_051.json（F/H 峰）+ varc_all.json（B/C 峰）→
采样损失 / 处理损失 / 每类技术 H峰/C峰 中位与 p10。输出 损失_051.json。

排除段（第 0 步叠图+IoU 定的）：game_3_005396（双重错位+F 重投影×7）、
game_1_012548（M2 与投票不同人，身份存疑）。game_2_005791 投票选到裁判但
M2 骨架确实在 lob 球员身上（叠图确认），F/H 峰保留、B/C 相位链另行把关。
"""
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

W51 = DATA_ROOT + "/_wb_051"
EXCLUDE = {"game_3_005396", "game_1_012548"}


def med(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)])
    return (float(np.median(v)), float(np.percentile(v, 10)), int(len(v))) if len(v) \
        else (None, None, 0)


def main():
    M = json.load(open(os.path.join(W51, "指标_051.json"), encoding="utf-8"))
    V = json.load(open(os.path.join(W51, "varc_all.json"), encoding="utf-8"))
    segs, techs = {}, {}
    for tag, r in V["segments"].items():
        if tag in EXCLUDE or tag in V.get("person_flag", {}):
            continue
        m = M["segments"].get(tag)
        if not m or m.get("peak_100ms_impact") is None:
            continue
        row = {"tech": r["tech"],
               "peak_b": r["peak_b_100ms"], "peak_c": r["peak_c_100ms"],
               "ratio_c_b": r["ratio_100ms"],
               "peak_f": m["F"]["peak_100ms_impact"] if "F" in m else None,
               "peak_h": m["peak_100ms_impact"],
               "peak_h_raw": m["peak_raw"]}
        row["ratio_h_f"] = (row["peak_h"] / row["peak_f"]) if row["peak_f"] else None
        row["ratio_h_c"] = row["peak_h"] / row["peak_c"] if row["peak_c"] else None
        segs[tag] = row
        techs.setdefault(r["tech"], []).append(row)

    out = {"n": len(segs), "exclude": sorted(EXCLUDE),
           "person_flag_varc": V.get("person_flag", {}),
           "segments": segs, "tech": {}}
    print("%-8s %3s  %7s  %7s  %7s  %7s  %7s" %
          ("tech", "n", "C/B中位", "H/F中位", "H/C中位", "H/C-p10", "H峰中位"))
    for t, rows in sorted(techs.items()):
        cb = med([r["ratio_c_b"] for r in rows])
        hf = med([r["ratio_h_f"] for r in rows])
        hc = med([r["ratio_h_c"] for r in rows])
        hp = med([r["peak_h"] for r in rows])
        out["tech"][t] = {"n": len(rows), "cb_med": cb[0], "hf_med": hf[0],
                          "hc_med": hc[0], "hc_p10": hc[1], "h_peak_med": hp[0]}
        print("%-8s %3d  %7.2f  %7.2f  %7.2f  %7.2f  %7.2f" %
              (t, len(rows), cb[0], hf[0], hc[0], hc[1], hp[0]))
    cb = med([r["ratio_c_b"] for r in segs.values()])
    hf = med([r["ratio_h_f"] for r in segs.values()])
    hc = med([r["ratio_h_c"] for r in segs.values()])
    out["all"] = {"cb_med": cb[0], "hf_med": hf[0], "hc_med": hc[0], "hc_p10": hc[1]}
    print("ALL    %3d  %7.2f  %7.2f  %7.2f  %7.2f" %
          (len(segs), cb[0], hf[0], hc[0], hc[1]))
    print("采样损失(1-B/C)=%.0f%%   处理损失(1-H/F)=%.0f%%   总(1-H/C)=%.0f%%" %
          (100 * (1 - cb[0]), 100 * (1 - hf[0]), 100 * (1 - hc[0])))
    json.dump(out, open(os.path.join(W51, "损失_051.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("写出 损失_051.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
