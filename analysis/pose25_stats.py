#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-025 第 4 步：辅助数字（只当参考，以用户看图为准）。

每个模型、每一类画面报三个代理量：
    平均置信度   关键点 5–16（肩/肘/腕/髋/膝/踝）的中位置信度
    逐帧抖动     连续 1 秒里相邻帧关节位移的中位数，按躯干长归一
    漏检率       没有检出人、或关键点里 ≥11 个置信度 < 0.3 的帧占比

**置信度高不等于点得准** —— 这几个数只用来发现"明显坏掉"的模型，
结论以人眼看的对比网页为准。

产物：`_wb_025\\stats.json`、`_wb_025\\stats.md`
"""

import csv
import glob
import json
import os

import numpy as np

OUT = r"E:\pingpong_data\_wb_025"
MODELS = ["balanced", "performance", "wholebody"]
KEY = list(range(5, 17))


def load(dirs, name):
    for d in dirs:
        p = os.path.join(d, "%s.npz" % name)
        if os.path.exists(p):
            d2 = np.load(p, allow_pickle=True)
            return {"k": d2["kpts"], "s": d2["scores"], "files": [str(x) for x in d2["files"]]}
    return None


def conf_med(r, idx):
    s = r["s"][idx]
    if s.shape[0] < 17:
        return np.nan
    return float(np.median(s[KEY]))


def missed(r, idx):
    s = r["s"][idx]
    if s.shape[0] == 0 or s.max() < 0.3:
        return True
    return int((s[KEY] < 0.3).sum()) >= 11


def jitter(r, files, order):
    """order: [(k, file)] 连续帧序列。返回中位归一化位移。"""
    idx = {f: i for i, f in enumerate(r["files"])}
    vals = []
    for (k1, f1), (k2, f2) in zip(order, order[1:]):
        if f1 not in idx or f2 not in idx:
            continue
        a, b = idx[f1], idx[f2]
        if missed(r, a) or missed(r, b):
            continue
        s = r["s"][a]
        # 躯干长统一用「两肩中点 → 两髋中点」：26 点和 133 点两套编号里
        # 5/6/11/12 都是肩和髋，18/19 只在 Halpe26 里是颈和髋中（133 点里是脸）
        if s[5] < 0.3 or s[6] < 0.3 or s[11] < 0.3 or s[12] < 0.3:
            continue
        tl = float(np.linalg.norm((r["k"][a, 5] + r["k"][a, 6]) / 2
                                  - (r["k"][a, 11] + r["k"][a, 12]) / 2))
        if tl < 5:
            continue
        d = np.linalg.norm(r["k"][b, KEY] - r["k"][a, KEY], axis=1)
        ok = (r["s"][a, KEY] > 0.3) & (r["s"][b, KEY] > 0.3)
        if ok.sum() < 4:
            continue
        vals.append(float(np.median(d[ok])) / tl)
    return float(np.median(vals)) if vals else float("nan")


def main():
    frames = list(csv.DictReader(open(os.path.join(OUT, "frames", "index.csv"),
                                      encoding="utf-8-sig")))
    seq = list(csv.DictReader(open(os.path.join(OUT, "seq", "index.csv"),
                                   encoding="utf-8-sig")))
    res = {}
    for m in MODELS:
        dirs = ([os.path.join(OUT, "res_platform")] if m == "balanced"
                else [os.path.join(OUT, "res_local")])
        r = load(dirs, m)
        if r:
            res[m] = r
    seq_res = {}
    for m in MODELS:
        dirs = ([os.path.join(OUT, "res_platform_seq")] if m == "balanced"
                else [os.path.join(OUT, "res_local_seq")])
        r = load(dirs, m)
        if r:
            seq_res[m] = r
    out = {"models": list(res), "single": {}, "seq": {}, "notes": []}

    for m, r in res.items():
        idx = {f: i for i, f in enumerate(r["files"])}
        for cat in sorted({f["category"] for f in frames}):
            rows = [f for f in frames if f["category"] == cat and f["file"] in idx]
            if not rows:
                continue
            cs = [conf_med(r, idx[f["file"]]) for f in rows]
            ms = [missed(r, idx[f["file"]]) for f in rows]
            out["single"].setdefault(cat, {})[m] = {
                "n": len(rows),
                "conf_median": float(np.nanmedian(cs)),
                "miss_rate": float(np.mean(ms))}

    for m, r in seq_res.items():
        for cat in sorted({f["category"] for f in seq}):
            rows = [f for f in seq if f["category"] == cat]
            order = [(int(f["k"]), f["file"]) for f in rows]
            order.sort()
            out["seq"].setdefault(cat, {})[m] = {
                "n": len(order), "jitter": jitter(r, None, order)}

    # 打印
    lines = []
    lines.append("| 类别 | 模型 | 帧数 | 平均置信度 | 逐帧抖动(归一) | 漏检率 |")
    lines.append("|---|---|---|---|---|---|")
    for cat in sorted(out["single"]):
        for m in res:
            d = out["single"][cat].get(m)
            j = out["seq"].get(cat, {}).get(m, {}).get("jitter", float("nan"))
            if not d:
                continue
            lines.append("| %s | %s | %d | %.3f | %s | %.0f%% |"
                         % (cat, m, d["n"], d["conf_median"],
                            "%.4f" % j if j == j else "—", 100 * d["miss_rate"]))
    md = "\n".join(lines)
    print(md)
    with open(os.path.join(OUT, "stats.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    with open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n写出 stats.json / stats.md")


if __name__ == "__main__":
    main()
