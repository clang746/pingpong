#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-034 第 6 步：模型判断 vs 用户判断（一致率、Wilson 区间、Cohen κ、覆盖率、混淆矩阵）。

先自测：
    python analysis/judge34_agree.py --self-test
自测过了才跑真数据。看结果之前，规则已经写死在 analysis/judge34_cfg_pose025.json 里。

真数据：
    python analysis/judge34_agree.py --cfg analysis/judge34_cfg_pose025.json \
        --model V:qwen3vl=<DATA_ROOT>/_wb_034\\judge_V_qwen3vl.csv \
        --model T：teacher=<DATA_ROOT>/_wb_034\\judge_T.csv \
        --out <DATA_ROOT>/_wb_034\\一致率
"""

import argparse
import collections
import csv
import json
import math
import os
import random
import sys
from paths import DATA_ROOT


def wilson_lower(k, n, z=1.96):
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half)


def cohen_kappa(a, b):
    """a,b 是两组标签。任一方向只有一种取值 -> 返回 None（不适用）。"""
    if not a or len(a) != len(b):
        return None
    ua, ub = set(a), set(b)
    if len(ua) < 2 or len(ub) < 2:
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa = collections.Counter(a); pb = collections.Counter(b)
    pe = sum(pa[k] * pb.get(k, 0) for k in pa) / (n * n)
    if pe >= 1:
        return None
    return (po - pe) / (1 - pe)


def bootstrap_kappa(a, b, n_boot=2000, seed=34):
    rng = random.Random(seed)
    vals = []
    skipped = 0
    n = len(a)
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        aa = [a[i] for i in idx]; bb = [b[i] for i in idx]
        k = cohen_kappa(aa, bb)
        if k is None:
            skipped += 1
        else:
            vals.append(k)
    if not vals:
        return None, None, skipped
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    return lo, hi, skipped


def self_test():
    ok = True
    cases = [((5, 5), 0.566), ((30, 35), 0.706), ((30, 34), 0.734),
             ((29, 34), 0.699), ((11, 11), 0.741)]
    for (k, n), want in cases:
        got = wilson_lower(k, n)
        flag = abs(round(got, 3) - want) <= 0.0015
        ok &= flag
        print("Wilson %2d/%2d -> %.4f（期望 %.3f）%s" % (k, n, got, want, "OK" if flag else "✗"))
    a = list("aaaaabbbbb")
    b = list("aaaabbbbba")
    k = cohen_kappa(a, b)
    flag = k is not None and abs(k - 0.6) < 1e-9
    ok &= flag
    print("κ 手算例 -> %s（期望 0.6）%s" % (k, "OK" if flag else "✗"))
    k2 = cohen_kappa(["a"] * 5, ["a"] * 5)
    flag2 = k2 is None
    ok &= flag2
    print("用户只有一种答案 -> %s（期望「不适用」）%s" % (k2, "OK" if flag2 else "✗"))
    lo, hi, sk = bootstrap_kappa(a, b, 200, 34)
    print("bootstrap κ 例：%.3f..%.3f（跳过 %d）" % (lo, hi, sk))
    print("自测", "通过" if ok else "不过，不许往下跑")
    return 0 if ok else 1


def load_csv(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def key_of(r):
    return (r["category"], str(r["video_id"]), str(int(float(r["frame"]))))


def load_user(paths):
    """多份用户答案，同一帧以后修改时间更晚的那份为准。"""
    paths = [p for p in paths if os.path.isfile(p)]
    paths.sort(key=lambda p: os.path.getmtime(p))
    user = {}
    src = {}
    for p in paths:
        for r in load_csv(p):
            c = (r.get("choice") or "").strip()
            if not c:
                continue
            user[key_of(r)] = c
            src[key_of(r)] = os.path.basename(p)
    return user, src, paths


def load_model(path):
    out = {}
    for r in load_csv(path):
        c = (r.get("choice") or "").strip()
        out[key_of(r)] = c or "abstain"
    return out


def summarize(user, model, label, blind=None):
    """返回一组指标。blind: None=全体 / '1' / '0'。"""
    common = [k for k in user if k in model]
    if blind is not None:
        common = [k for k in common if str(model.get("__blind__", {}).get(k, "")) == blind]
    ys = [user[k] for k in common]
    ms = [model[k] for k in common]
    answered = [(y, m) for y, m in zip(ys, ms) if m not in ("abstain", "", None)]
    n_ans = len(answered)
    hit = sum(1 for y, m in answered if y == m)
    cov = (n_ans / len(common)) if common else None
    agr = (hit / n_ans) if n_ans else None
    wl = wilson_lower(hit, n_ans) if n_ans else None
    kap = cohen_kappa([y for y, _ in answered], [m for _, m in answered]) if n_ans else None
    blo, bhi, bskip = (bootstrap_kappa([y for y, _ in answered], [m for _, m in answered])
                       if n_ans else (None, None, 0))
    conf = collections.Counter((y, m) for y, m in answered)
    return {"label": label, "n_user": len(common), "n_answered": n_ans, "hit": hit,
            "agreement": agr, "wilson_lower": wl, "kappa": kap,
            "kappa_ci": [blo, bhi], "kappa_skip": bskip, "coverage": cov,
            "confusion": dict(conf)}


def fmt(x, nd=3):
    return "" if x is None else (("%." + str(nd) + "f") % x)


def verdict(row, rules):
    if row["agreement"] is None:
        return "不放行：没有答过的帧"
    bad = []
    if row["agreement"] < rules["agreement_min"]:
        bad.append("一致率 %.3f < %.2f" % (row["agreement"], rules["agreement_min"]))
    if row["wilson_lower"] is None or row["wilson_lower"] < rules["wilson_lower_min"]:
        bad.append("Wilson 下界 %s < %.2f" % (fmt(row["wilson_lower"]), rules["wilson_lower_min"]))
    if row["kappa"] is None:
        bad.append("κ 不适用（用户答案只有一种）")
    elif row["kappa"] < rules["kappa_min"]:
        bad.append("κ %.3f < %.2f" % (row["kappa"], rules["kappa_min"]))
    if row["coverage"] is None or row["coverage"] < rules["coverage_min"]:
        bad.append("覆盖率 %s < %.2f" % (fmt(row["coverage"]), rules["coverage_min"]))
    return "放行" if not bad else "不放行：" + "；".join(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--cfg", default=os.path.join(os.path.dirname(__file__), "judge34_cfg_pose025.json"))
    ap.add_argument("--model", action="append", default=[], help="名字=路径，可多次")
    ap.add_argument("--out", default=DATA_ROOT + "/_wb_034/一致率")
    args = ap.parse_args()
    if args.self_test:
        return self_test()

    cfg = json.load(open(args.cfg, encoding="utf-8"))
    rules = cfg["rules_preregistered"]["route_credible"]     # 门槛写死在这块
    user, src, ups = load_user(cfg["inputs"]["user_csv"])
    print("用户答案：%d 帧，来自 %s" % (len(user), [os.path.basename(p) for p in ups]))
    if not args.model:
        print("没有 --model，只报用户答案统计")
        return 0

    models = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        if os.path.isfile(path):
            models[name] = load_model(path)
            print("模型 %s：%d 帧" % (name, len(models[name])))

    rows = []
    for name, m in models.items():
        rows.append(summarize(user, m, name))
        for cat in sorted({k[0] for k in user}):
            sub_u = {k: v for k, v in user.items() if k[0] == cat}
            sub_m = {k: v for k, v in m.items() if k[0] == cat}
            if sub_u:
                rows.append(summarize(sub_u, sub_m, "%s / %s" % (name, cat)))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["路线/类别", "用户判过", "答过", "对上", "一致率", "Wilson下界",
                    "κ", "κ下界", "κ上界", "覆盖率", "判定"])
        for r in rows:
            w.writerow([r["label"], r["n_user"], r["n_answered"], r["hit"],
                        fmt(r["agreement"]), fmt(r["wilson_lower"]), fmt(r["kappa"]),
                        fmt(r["kappa_ci"][0]), fmt(r["kappa_ci"][1]), fmt(r["coverage"]),
                        verdict(r, rules)])
    md = ["# 任务-034 一致率", "",
          "用户判过 %d 帧。每类只有约 5 张，按类的数只能看有没有明显翻车，证明不了可信。" % len(user),
          "", "| 路线/类别 | 用户判过 | 答过 | 对上 | 一致率 | Wilson 下界 | κ | κ 95%% | 覆盖率 | 判定 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| %s | %d | %d | %d | %s | %s | %s | %s..%s | %s | %s |" % (
            r["label"], r["n_user"], r["n_answered"], r["hit"], fmt(r["agreement"]),
            fmt(r["wilson_lower"]), fmt(r["kappa"]), fmt(r["kappa_ci"][0]),
            fmt(r["kappa_ci"][1]), fmt(r["coverage"]), verdict(r, rules)))
    open(args.out + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
