# -*- coding: utf-8 -*-
"""复现 058 核对件里的旧口径（41 帧 / 四模型角点中位 / 9 帧高分歧），
与本轮「area+lock 最终选台」逐项对照。

用法：
  /gemini/code/envs/zs10/bin/python tbl50_oldalarm.py
"""
import json

import numpy as np

A = "/gemini/data-1/tbl50_human_all"
D = "/gemini/data-1/tbl50_cv"
E = json.load(open(D + "/ens_report.json", encoding="utf-8"))


def stat(v, tag):
    v = np.array([x for x in v if x is not None])
    return "%-28s n=%3d 中位 %5.2f%% ≤5%% %3d（%3.0f%%）均值 %6.2f%%" % (
        tag, len(v), np.median(v), (v <= 5).sum(), 100.0 * (v <= 5).mean(), v.mean())


print("ens_report 共 %d 帧" % len(E))
print(stat([r["pct_ens"] for r in E], "四模型中位（旧口径）"))
for N in (0, 10, 20, 30):
    print(stat([r["pct_single"][str(N)] if str(N) in r["pct_single"] else r["pct_single"].get(N) for r in E],
               "单模型 N=%d" % N))

# 按角点散布取最差的 9 帧
E2 = [r for r in E if r.get("spread_pct") is not None]
E2.sort(key=lambda r: -r["spread_pct"])
top9 = E2[:9]
rest = E2[9:]
print("\n=== 角点分歧最大的 9 帧 ===")
for r in top9:
    s30 = r["pct_single"].get("30") or r["pct_single"].get(30)
    print("  %-20s 散布 %9.1f%%  四模型中位 %7.2f%%  N=30 %7.2f%%  %s"
          % (r["frame_id"], r["spread_pct"], r["pct_ens"], s30 if s30 else -1,
             "都不过" if (r["pct_ens"] > 5 and (s30 or 0) > 5) else
             ("四模型过" if r["pct_ens"] <= 5 else "") + ("/N30过" if (s30 or 99) <= 5 else "")))


def rate(rows, key):
    v = [r[key] for r in rows]
    return sum(1 for x in v if x <= 5), len(v)


print("\n9 帧：四模型中位 ≤5%% 的 %d/9；N=30 单模型 ≤5%% 的 %d/9"
      % (rate(top9, "pct_ens")[0], sum(1 for r in top9 if (r["pct_single"].get("30") or r["pct_single"].get(30) or 99) <= 5)))
print("余下 %d 帧：四模型中位 %s；N=30 %s"
      % (len(rest), "%d/%d" % rate(rest, "pct_ens"),
         "%d/%d" % (sum(1 for r in rest if (r["pct_single"].get("30") or r["pct_single"].get(30) or 99) <= 5), len(rest))))
