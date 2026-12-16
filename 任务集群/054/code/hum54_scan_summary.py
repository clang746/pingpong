# -*- coding: utf-8 -*-
"""任务-054 · 扫参汇总：对 scan/<组名>/*.npz 逐段算误差 + 发力特征，拼成一张表。

口径同 hum54_eval.py：MPJPE(mm)/PA、C 系三分量中位、腕速峰比、acc p95、骨长 std、穿地帧。
额外按任务-054 取舍原则算"发力特征保留"：腕速峰比、发力链时刻差。
"""
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.expanduser(r"~/miniconda3/envs/Pose2SimGPU/python.exe")
EVAL = os.path.join(HERE, "hum54_eval.py")
GT = os.path.join(HERE, "local", "gtall")
SEQS = ["38_mvs_a", "41_indoor_jogging_workout", "42_indoor_dancing", "43_indoor_drink_water"]
GROUPS = ["base", "w2d0", "w2d025", "w2d10", "vel04", "vel16", "acc12"]
SETMAP = {"base": "w_2d=0.5", "w2d0": "w_2d=0.0", "w2d025": "w_2d=0.25", "w2d10": "w_2d=1.0",
          "vel04": "w_vel=0.4", "vel16": "w_vel=1.6", "acc12": "w_acc=1.2"}


def main():
    rows = []
    for g in GROUPS:
        d = os.path.join(HERE, "scan", g)
        for s in SEQS:
            ps = glob.glob(os.path.join(d, "*__" + s + ".npz"))
            if not ps:
                continue
            p = ps[0]
            q = subprocess.run([PY, EVAL, "--dir", d, "--gt-dir", GT, "--who", "P5",
                                "--pattern", os.path.basename(p)], capture_output=True, text=True)
            lines = [l for l in (q.stdout or "").splitlines() if "MPJPE" in l]
            if not lines:
                print("ERR", g, s, (q.stderr or "")[:100], flush=True)
                continue
            ls = lines[-1]
            import re
            m = re.search(r"MPJPE\s+([\d.]+)\s+mm\s+PA\s+([\d.]+)", ls)
            ax = re.search(r"轴\(x,y,z\)\s+([\d./\s]+?)\s+腕速峰比", ls)
            vr = re.search(r"腕速峰比\s+([\d.]+)", ls)
            if not m:
                print("PARSE ERR", ls[:120], flush=True)
                continue
            rows.append(dict(group=g, set=SETMAP[g], seq=s, mpjpe=float(m.group(1)), pa=float(m.group(2)),
                             axis=ax.group(1).strip() if ax else "", velratio=float(vr.group(1)) if vr else None))
            print("%-8s %-26s MPJPE %6.1f PA %6.1f  轴 %s  腕速比 %s" %
                  (g, s, rows[-1]["mpjpe"], rows[-1]["pa"], rows[-1]["axis"], rows[-1]["velratio"]), flush=True)
    out = os.path.join(HERE, "scan_summary.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写了", out, "共", len(rows), "行", flush=True)


if __name__ == "__main__":
    main()
