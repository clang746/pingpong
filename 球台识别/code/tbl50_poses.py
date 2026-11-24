# -*- coding: utf-8 -*-
"""任务-050 · 3D 导出：把评分后的位姿导成 044 `3d/poses.json` 同款格式（不覆盖 _wb_044）。

位姿来自 tbl50_eval 的精配准结果（rows.pose + f），3D 量直接调 044 的 table_3d，
保证和 044 的产物口径完全一致、能被同一段下游代码读。
"""
import argparse
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = r"E:/乒乓球动作识别"
for p in (MAIN + "/analysis", os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import tbl44_pipeline as PL  # noqa: E402

OUT50 = DATA_ROOT + "/_wb_050"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="model")
    a = ap.parse_args()
    ev = json.load(open(os.path.join(OUT50, "eval", "eval_%s.json" % a.tag), encoding="utf-8"))
    out = {}
    for r in ev["rows"]:
        if not r.get("ok") or not r.get("pose"):
            continue
        pose = dict(rvec=np.asarray(r["pose"]["rvec"], float),
                    tvec=np.asarray(r["pose"]["tvec"], float))
        d3 = PL.table_3d(pose, float(r["f"]), int(r["W"]), int(r["H"]))
        cam_floor = float(d3["cam_in_table"][2] + 0.76)
        out[r["sk"]] = dict(
            cam_in_table=[round(float(x), 4) for x in d3["cam_in_table"]],
            cam_height_above_table=round(float(d3["cam_in_table"][2]), 4),
            cam_height_above_floor=round(cam_floor, 4),
            center_dist=round(float(d3.get("center_dist", 0)), 3),
            normal_cam=[round(float(x), 5) for x in d3["normal_cam"]],
            corners_cam=[[round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)]
                         for c in d3["corners_cam"]],
            focal_px=round(float(r["f"]), 1),
            focal_norm=round(float(r["f"]) / max(int(r["W"]), int(r["H"])), 4),
            img_wh=[int(r["W"]), int(r["H"])],
            n_frames=5,
            err_px=None,                     # 不算相对人标的误差（人标是坏的，044 §3.2）
            err_pct_table=None,
            edge_res=(None if r.get("res_med") is None else round(float(r["res_med"]), 2)),
            conf=r.get("conf"),
            phys_ok=bool(1.0 <= cam_floor <= 3.0),
            gate_pass=bool(r.get("gate_pass")),
        )
    od = os.path.join(OUT50, "3d")
    os.makedirs(od, exist_ok=True)
    pj = os.path.join(od, "poses_%s.json" % a.tag)
    json.dump(out, open(pj, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("POSES_OK %d 场 → %s（044 poses.json 同款字段；err_px 留空：人标不可当标准）" % (len(out), pj))


if __name__ == "__main__":
    main()
