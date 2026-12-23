# -*- coding: utf-8 -*-
"""任务-047 第二轮：把多档/多方案的抖动与质量指标汇成一张表。

全部口径与 `hum47_jitter_check.py` 一致（直接调它的 one()），另从 CSV 里取 D 项
（重投影、ankle_max_clean、all_p95_clean、骨长/限位/反关节）。

用法：
  python analysis/hum47_r2_table.py --dirs pz=E:/pingpong_data/_wb_047/pz \
      s0.5=E:/pingpong_data/_wb_047/r2_sweep2/velmap_s0.50 ... [--csv xxx.csv]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hum47_jitter_check as J            # noqa: E402

SHOW = [("acc_握拍臂_静", "握拍臂 静 加速度"), ("zig_握拍臂_静", "握拍臂 静 之字形"),
        ("acc_腿_静", "腿 静 加速度"), ("zig_腿_静", "腿 静 之字形"),
        ("acc_头躯干_静", "头躯干 静 加速度"), ("zig_头躯干_静", "头躯干 静 之字形"),
        ("acc_另一臂_静", "另一臂 静 加速度"), ("zig_另一臂_静", "另一臂 静 之字形")]


def stat(d):
    names = sorted(os.path.basename(p)[2:] for p in
                   __import__("glob").glob(os.path.join(d, "H_hum40_*.npz")))
    R = {nm: J.one(nm, d) for nm in names}
    out = {"n": len(names), "names": names, "R": R}
    for k in [k for k in SHOW if k[0] in next(iter(R.values()))]:
        vals = np.array([R[n][k[0]] for n in names if k[0] in R[n]])
        # 与 hum47_jitter_check.py 一致：中位数之比（不是逐段比值再取中位）
        o, nw = float(np.median(vals[:, 0])), float(np.median(vals[:, 1]))
        out[k[0]] = (nw / max(o, 1e-9) - 1) * 100
    for k in ("peak", "amp"):
        vals = np.array([R[n][k] for n in names if k in R[n]])
        out[k] = float(np.median(vals[:, 1]))
        out[k + "_min"] = float(vals[:, 1].min())
    if any("short_cm" in R[n] for n in names):
        v = [R[n]["short_cm"][1] for n in names if "short_cm" in R[n]]
        out["short_cm"] = float(np.median(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="名字=路径")
    ap.add_argument("--csv", default=None, help="hum47_fit_r2 写的 csv（取 D 项）")
    a = ap.parse_args()
    rows = []
    for item in a.dirs:
        name, path = item.split("=", 1)
        s = stat(path)
        s["name"] = name
        rows.append(s)
    cols = [k for k, _ in SHOW]
    print("\n%-8s %4s " % ("方案", "段数") + " ".join("%9s" % c.replace("acc_", "a_").replace("zig_", "z_") for c in cols)
          + " %7s %7s %7s" % ("peak", "amp", "short"))
    for s in rows:
        print("%-8s %4d " % (s["name"], s["n"]) + " ".join("%+8.0f%%" % s.get(c, float("nan")) for c in cols)
              + " %7.3f %7.3f %7.2f" % (s.get("peak", np.nan), s.get("amp", np.nan), s.get("short_cm", np.nan)))
    print("\n（上表：静止/挥拍时的中位涨幅，相对旧 H；peak/amp 是相对 F 的中位；short 是往回收的厘米数）")
    print("peak 最差段：", ", ".join("%s %.2f" % (s["name"], s.get("peak_min", np.nan)) for s in rows))

    if a.csv and os.path.exists(a.csv):
        import csv as _csv
        import collections
        by = collections.defaultdict(list)
        with open(a.csv, encoding="utf-8-sig") as fh:
            for r in _csv.DictReader(fh):
                by[r["variant"] if r["variant"] != "velmap" else ("s%.2f" % float(r["s0"]))].append(r)
        base = {}
        print("\nD 项（中位）：")
        for k, rs in by.items():
            def med(f):
                return float(np.median([float(x[f]) for x in rs if x[f] not in ("", "nan")]))
            print("  %-6s 重投影 %.2f px | ankle %.2f | all_p95_clean %.2f | 骨长 %.1f mm | 限位 %d | 反关节 %d"
                  % (k, med("reproj_px"), med("ankle_max_clean"), med("all_p95_clean"),
                     max(float(x["bone_all_mm"]) for x in rs),
                     max(int(x["limit_viol"]) for x in rs), max(int(x["bend_viol"]) for x in rs)))


if __name__ == "__main__":
    main()
