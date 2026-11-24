# -*- coding: utf-8 -*-
"""任务-050 第九轮：合并三片抽帧结果 + 统一四角编号口径。

三片（g2_a/b/c.json）是 `tbl50_selfkp2.py` 并行跑出来的，标签是**旧口径**
（从最长边起点）。第九轮把口径换成「极角排序 + x+y 最小的角当起点」（见
`tbl50_kptrain.canon` 里的原因），这里统一重排一遍，写出 `groups_self3.json`。

同时打印每场帧数与来源，留出 4 场单独标出来（只进验证，不进训练）。

用法：
  /gemini/code/envs/tbl36/bin/python tbl50_selfmerge.py
"""
import glob
import json
import os

import numpy as np

KP = "/gemini/data-1/tbl50_kp"
HOLDOUT = ["联调测试", "students__009_aa5f3f", "matches__007_c93429", "students__013_318c14"]


def canon(q):
    q = np.asarray(q, float).reshape(4, 2)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    return np.roll(q, -int(np.argmin(q[:, 0] + q[:, 1])), axis=0)


def main():
    files = sorted(glob.glob(os.path.join(KP, "g2_*.json")))
    if not files:
        print("没有 g2_*.json")
        return
    seen, groups = set(), []
    for f in files:
        for g in json.load(open(f, encoding="utf-8")):
            if g["name"] in seen:
                continue
            seen.add(g["name"])
            # 去重：候选帧是从全片均匀撒的，短片（如 623 帧）会撒出重复帧号，
            # 通过了质检就会把同一帧写两遍——不删会让该场权重凭空翻倍。
            fr, qs, used = [], [], set()
            for fn, qq in zip(g["frames"], g["quads"]):
                if fn in used:
                    continue
                used.add(fn)
                fr.append(fn)
                qs.append(qq)
            g["frames"], g["quads"] = fr, qs
            g["quads"] = [canon(x).tolist() for x in g["quads"]]
            g["quad"] = canon(g["quad"]).tolist()
            g["holdout"] = g["name"] in HOLDOUT
            g["n"] = len(g["frames"])
            groups.append(g)
    order = {h: i for i, h in enumerate(HOLDOUT)}
    groups.sort(key=lambda g: (g.get("holdout", False), g["name"]))
    out = os.path.join(KP, "groups_self3.json")
    json.dump(groups, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("%-26s %-6s %5s %s" % ("场次", "机位", "帧数", "用途"))
    print("-" * 50)
    for g in groups:
        print("%-26s %-6s %5d %s" % (g["name"][:26], g.get("kind"), g["n"],
                                      "留出(只验证)" if g["holdout"] else "训练"))
    tr = sum(g["n"] for g in groups if not g["holdout"])
    va = sum(g["n"] for g in groups if g["holdout"])
    print()
    print("MERGE_OK %d 场 / %d 帧（训练 %d，留出 %d）→ %s"
          % (len(groups), tr + va, tr, va, out))


if __name__ == "__main__":
    main()
