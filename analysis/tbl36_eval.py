#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-036 第 5 步：把提议和人标的四角比。

**这个文件是"真值侧"**（另一个是 `tbl36_inputs.py`）。出提议那一侧不许 import 它。

`--self-test` 先核计算本身：
  1. 8 种对应取最小：四角打乱顺序后误差为 0；
  2. px@1920：1280 宽的 10 px 要算成 15；
  3. Wilson 下界：9/9 = 0.701、7/9 = 0.453（±0.002）；
  4. grep 自查：出提议那一侧的文件里不出现真值字样、不 import 禁用的旧模块。
"""
import argparse
import csv
import glob
import json
import math
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tbl36_geom as G

OUT = r"E:\pingpong_data\_wb_036"
PROPOSE_SIDE = ["tbl36_propose.py", "tbl36_quad.py", "tbl36_geom.py",
                "tbl36_sam.py", "tbl36_depth.py", "tbl36_run.py", "tbl36_server.py"]
BAD_WORDS = ["table_calib", "table_corners", "table_unusable", "session_pnp",
             "truth_summary", "inputs_check", "sqlite3"]
BAD_IMPORTS = ["pnp_long_edge", "depth27_check_table", "tbl2_"]


def corner_err(pred, truth, W, H):
    """8 种对应取最小。→ (每对角误差数组 px@原图, 用了几号对应)"""
    p = np.asarray(pred, float)
    t = np.asarray(truth, float)
    best, bi = None, None
    for s in range(4):
        c = np.roll(t, s, axis=0)
        for rev in (False, True):
            cc = c[::-1] if rev else c
            d = np.linalg.norm(p - cc, axis=1)
            if best is None or d.mean() < best.mean():
                best, bi = d, (s, rev)
    return best, bi


def px1920(d, W, H):
    return G.px_at_1920(d, W, H)


def wilson_lower(k, n, z=1.96):
    if n <= 0:
        return float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre - half) / den)


def grep_self_check():
    root = os.path.dirname(os.path.abspath(__file__))
    bad = []
    for f in PROPOSE_SIDE:
        p = os.path.join(root, f)
        if not os.path.exists(p):
            bad.append((f, "文件不存在"))
            continue
        if f.endswith(".sh"):
            continue
        src = open(p, encoding="utf-8").read()
        # tbl36_server.py 允许 import sqlite3？不允许：它只读 sessions.json
        for w in BAD_WORDS:
            if w in src:
                bad.append((f, "出现真值字样 " + w))
        for m in BAD_IMPORTS:
            if ("import " + m) in src or ("from " + m) in src:
                bad.append((f, "import 了禁用模块 " + m))
    return bad


def self_test():
    ok = True

    def rep(name, cond, extra=""):
        nonlocal ok
        print("%-44s %s %s" % (name, "PASS" if cond else "FAIL", extra))
        ok = ok and cond

    t = [[100, 100], [300, 110], [310, 260], [90, 250]]
    perm = [t[1], t[2], t[3], t[0]]
    d, _ = corner_err(perm, t, 640, 480)
    d2, _ = corner_err([t[3], t[2], t[1], t[0]], t, 640, 480)
    rep("1 四角旋转/反转顺序：误差为 0",
        float(d.max()) < 1e-9 and float(d2.max()) < 1e-9,
        "旋转 max=%.2e 反转 max=%.2e" % (d.max(), d2.max()))

    rep("2 px@1920：1280 宽的 10 px → 15",
        abs(px1920(10, 1280, 720) - 15.0) < 1e-9, "%.3f" % px1920(10, 1280, 720))

    w99, w79 = wilson_lower(9, 9), wilson_lower(7, 9)
    rep("3 Wilson 下界 9/9≈0.701、7/9≈0.453",
        abs(w99 - 0.701) < 0.002 and abs(w79 - 0.453) < 0.002,
        "%.3f / %.3f" % (w99, w79))

    bad = grep_self_check()
    rep("4 grep：出提议一侧无真值字样/禁用 import", not bad, str(bad[:3]))

    print("\n%s" % ("自测全部通过" if ok else "自测有失败项"))
    return ok


# ---------------- 两个基线 ----------------

def baseline_mean_shape(sk, truth, W, H):
    """留一平均台形：其余 19 个场次的角按 W、H 归一化后取平均，再放大到本场次。"""
    acc = []
    for k, v in truth.items():
        if k == sk or not v.get("corners"):
            continue
        ws = json.load(open(os.path.join(OUT, "sessions.json"), encoding="utf-8"))[k]
        w, h = ws["W"], ws["H"]
        if not w or not h:
            continue
        q = G.ring(np.array(v["corners"], float))
        acc.append(q / np.array([w, h], float))
    if not acc:
        return None
    m = np.mean(np.stack(acc), axis=0) * np.array([W, H], float)
    return m


def baseline_detect_table(ref, W, H):
    """detect_table 在背景帧上的结果（给不出的算失败）。"""
    import table_detect as TD
    p = os.path.join(r"E:\pingpong_data\platform\table_bg", "%d.jpg" % ref)
    if not os.path.exists(p):
        return None
    try:
        r = TD.detect_table(p)
    except Exception:
        return None
    if not r or not r.get("corners"):
        return None
    return np.array(r["corners"], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--user", action="store_true", help="汇总用户判断（第 6 步产物）")
    a = ap.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if a.user:
        return user_summary()

    T = json.load(open(os.path.join(OUT, "truth_summary.json"), encoding="utf-8"))
    S = json.load(open(os.path.join(OUT, "sessions.json"), encoding="utf-8"))
    cfg = json.load(open(os.path.join(OUT, "tbl36_cfg.json"), encoding="utf-8"))
    truth, groups = T["truth"], T["groups"]
    rows = []
    for p in sorted(glob.glob(os.path.join(OUT, "proposals", "*.json"))):
        r = json.load(open(p, encoding="utf-8"))
        sk = r["session_key"]
        t = truth.get(sk, {})
        W, H = S[sk]["W"], S[sk]["H"]
        rec = {"session_key": sk, "category": t.get("category"),
               "group": ("调参" if sk in groups["tune"] else
                         "测试" if sk in groups["test"] else
                         "标不了" if t.get("category") == "标不了" else "动镜头"),
               "status": r["status"], "confidence": r.get("confidence"),
               "reason": r.get("unusable_reason"), "long_edge": r.get("long_edge"),
               "W": W, "H": H}
        if r["status"] == "提议" and t.get("corners"):
            d, _ = corner_err(r["corners"], t["corners"], W, H)
            rec["err_px"] = [round(float(x), 1) for x in d]
            rec["err_max_px1920"] = round(float(px1920(d.max(), W, H)), 1)
            rec["err_med_px1920"] = round(float(px1920(np.median(d), W, H)), 1)
            rec["pass"] = bool(px1920(d.max(), W, H) <= cfg["rules"]["pass_px1920"])
            rec["severe"] = bool(r.get("confidence") in ("高", "中")
                                 and px1920(d.max(), W, H) > cfg["rules"]["severe_px1920"])
            if t.get("pnp", {}).get("valid"):
                rec["long_ok"] = (r.get("long_edge") == t["pnp"]["long_edge"])
        elif r["status"] == "标不了":
            rec["pass"] = None
            rec["severe"] = bool(t.get("category") != "标不了")
        rows.append(rec)

    # 基线（只在测试组的固定机位场次上算）
    base_mean, base_det = {}, {}
    for sk in groups["test"]:
        t, W, H = truth[sk], S[sk]["W"], S[sk]["H"]
        q = baseline_mean_shape(sk, truth, W, H)
        if q is not None:
            d, _ = corner_err(q, t["corners"], W, H)
            base_mean[sk] = round(float(px1920(np.median(d), W, H)), 1)
        ref = S[sk]["video_id"]
        q2 = baseline_detect_table(ref, W, H)
        if q2 is not None:
            d, _ = corner_err(q2, t["corners"], W, H)
            base_det[sk] = round(float(px1920(np.median(d), W, H)), 1)

    # 汇总
    test_rows = [r for r in rows if r["group"] == "测试"]
    tune_rows = [r for r in rows if r["group"] == "调参"]
    mov_rows = [r for r in rows if r["group"] == "动镜头"]
    una_rows = [r for r in rows if r["group"] == "标不了"]

    def summarize(rs):
        ok = [r for r in rs if r.get("pass") is True]
        errs = [e for r in rs if "err_px" in r for e in r["err_px"]]
        sev = sum(1 for r in rs if r.get("severe"))
        return dict(n=len(rs), passed=len(ok), severe=sev,
                    med=(round(float(np.median(errs)), 1) if errs else None),
                    n_corners=len(errs))

    st, su, sm = summarize(test_rows), summarize(tune_rows), summarize(mov_rows)
    n_test = len(test_rows)
    verdict_ok = (st["med"] is not None and st["med"] <= cfg["rules"]["median_px1920"]
                  and st["passed"] >= cfg["rules"]["pass_min_count"]
                  and st["severe"] == 0
                  and all(r["status"] == "标不了" or r.get("confidence") == "低"
                          for r in una_rows)
                  and sum(1 for r in test_rows if r["status"] == "标不了") <= 2)

    # 写 csv
    cols = ["session_key", "category", "group", "status", "confidence", "reason",
            "err_max_px1920", "err_med_px1920", "pass", "severe", "long_ok", "long_edge"]
    with open(os.path.join(OUT, "误差.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    L = ["# 任务-036 误差表（第 5 步）", "",
         "口径：每个角到人标对应角的像素距离 ×1920/max(W,H)，8 种对应取最小。", "",
         "## 测试组（%d 个，只跑一次）" % n_test, "",
         "| 场次 | 状态 | 置信度 | 最大角误差 px@1920 | 中位 | 过(≤15) | 严重错(>30) | 长边一致 |",
         "|---|---|---|---|---|---|---|---|"]
    for r in test_rows:
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["session_key"], r["status"], r.get("confidence", "—"),
            r.get("err_max_px1920", "—"), r.get("err_med_px1920", "—"),
            "✅" if r.get("pass") else ("—" if r.get("pass") is None else "❌"),
            "⚠" if r.get("severe") else "否",
            "—" if "long_ok" not in r else ("是" if r["long_ok"] else "否")))
    L += ["", "测试组合计：%d 个场次，过 %d，严重错 %d，36 个角里中位误差 %s px@1920。"
          % (st["n"], st["passed"], st["severe"], st["med"]), ""]
    L += ["## 两个基线（同样 9 个测试场次、中位误差 px@1920）", "",
          "| 场次 | 本方法 | 平均台形 | detect_table |", "|---|---|---|---|"]
    for r in test_rows:
        sk = r["session_key"]
        L.append("| %s | %s | %s | %s |" % (sk, r.get("err_med_px1920", "—"),
                                            base_mean.get(sk, "失败"), base_det.get(sk, "失败")))
    L += ["", "## 标不了那 9 个", "",
          "| 场次 | 我们的结论 | 置信度 | 原因 |", "|---|---|---|---|"]
    for r in una_rows:
        L.append("| %s | %s | %s | %s |" % (r["session_key"], r["status"],
                                            r.get("confidence", "—"), r.get("reason", "—")))
    L += ["", "## 调参组（只作参考）", ""]
    L.append("过 %d/%d，中位误差 %s px@1920。" % (su["passed"], su["n"], su["med"]))
    L += ["", "## 动镜头 8 个（不计分）", ""]
    L.append("出提议 %d 个，中位误差 %s px@1920。" % (sum(1 for r in mov_rows if r["status"] == "提议"), sm["med"]))
    L += ["", "## 结论", "",
          "**%s拿给用户看。**" % ("可以" if verdict_ok else "不可以"),
          "", "按事先写死的规则（测试组中位 ≤ %d、9 个里 ≥ %d 过、严重错 0、标不了的都说标不了）：%s"
          % (cfg["rules"]["median_px1920"], cfg["rules"]["pass_min_count"],
             "五条全满足" if verdict_ok else "有条款没满足，见上表"),
          "", "注意：9 个全过时 Wilson 下界只有 %.3f、7/9 只有 %.3f —— 这只说明「没有明显翻车」，"
          "不等于「验证可靠了」。" % (wilson_lower(9, 9), wilson_lower(7, 9))]
    open(os.path.join(OUT, "误差.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:40]))
    print("\n写出 误差.csv / 误差.md")


def user_summary():
    """读核对页导出的判断，把甲乙翻回来。"""
    p = os.path.join(OUT, "核对页", "判断_自动保存.json")
    m = os.path.join(OUT, "甲乙对应.json")
    if not os.path.exists(p):
        print("还没有用户判断文件：", p)
        return
    ans = json.load(open(p, encoding="utf-8"))
    key = json.load(open(m, encoding="utf-8")) if os.path.exists(m) else {}
    n = {"提议": 0, "人标": 0, "一样": 0, "都不准": 0}
    for k, v in ans.items():
        sel = v.get("sel") or ""
        if not sel:
            continue
        who = key.get(str(k), {})
        if sel == "甲更准":
            n[who.get("甲", "提议")] += 1
        elif sel == "乙更准":
            n[who.get("乙", "人标")] += 1
        elif sel == "一样准":
            n["一样"] += 1
        elif sel == "都不准":
            n["都不准"] += 1
    print("用户判断：", n)


if __name__ == "__main__":
    main()
