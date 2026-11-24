# -*- coding: utf-8 -*-
"""任务-014 第 2 步：球台四角的几何验证器，先拿 20 条人标真值校准门槛。

原理：真球台是 2.74 × 1.525 的矩形（长宽比 1.797）。
  - table_detect.rect_aspect(环, W, H) 能从四个角反算真实长宽比 a 和焦距 f；
  - 焦距固定以后 PnP 只剩 6 个位姿自由度，4 个角给 8 个约束，
    假的四边形（错的长宽比、错的角位置）残差就对不上。
任何来源的提议（模型给的、跟踪出来的）都必须过这一关。

check(corners, W, H) → dict：
  a        反算的长宽比（None=退化）
  f        反算的焦距（像素）
  dev      min(|a/1.797-1|, |a*1.797-1|)，a 是 1.797 还是 1/1.797 都算贴近
  err      两种长边假设各跑一次 pnp_long_edge.fit，取小的那个，px@1280
  verdict  「过」/「不过」/「说不准」

判法（任务单写死，不为了让数字好看去调）：
  rect_aspect 返回 None，或 f/max(W,H) 不在 0.35–2.0 → 「说不准」
  dev ≤ 0.12 且 err ≤ 5 px@1280                → 「过」
  其余                                          → 「不过」

用法：python analysis/tbl2_check.py            # 打 20 条真值的表
      python analysis/tbl2_check.py --weak     # 顺带打 7 条弱真值
"""
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table_detect as TD  # noqa: E402
from pnp_long_edge import ring, fit  # noqa: E402

ASPECT = TD.ASPECT          # 1.797
OUT = DATA_ROOT + "/_wb_014"


def check(corners, W, H):
    """四角（任意顺序，图像像素）→ 几何自检结果 dict。"""
    q = ring(np.asarray(corners, float).reshape(4, 2))
    a, f = TD.rect_aspect(q, W, H)
    d = dict(a=a, f=f, dev=None, err=None, verdict="说不准", q=q.tolist(),
             f_over_max=None, err_long01=None, err_long03=None)
    if a is None or f is None or not np.isfinite(f) or f <= 0:
        return d
    d["f_over_max"] = float(f) / max(W, H)
    d["dev"] = float(min(abs(a / ASPECT - 1.0), abs(a * ASPECT - 1.0)))
    K = np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]], float)
    e1, h1 = fit(q, K, True)      # 0→1 当长边
    e3, h3 = fit(q, K, False)     # 0→3 当长边
    s = 1280.0 / max(W, H)        # 统一尺子
    d["err_long01"] = float(e1 * s)
    d["err_long03"] = float(e3 * s)
    d["err"] = float(min(e1, e3) * s)
    d["cam_h"] = float(h1 if e1 <= e3 else h3) if min(e1, e3) < float("inf") else None
    if not (0.35 <= d["f_over_max"] <= 2.0):
        d["verdict"] = "说不准"
    elif d["dev"] <= 0.12 and d["err"] <= 5.0:
        d["verdict"] = "过"
    else:
        d["verdict"] = "不过"
    return d


def main():
    samples = json.load(open(os.path.join(OUT, "samples.json"), encoding="utf-8"))
    rows = samples["samples"]
    if "--weak" in sys.argv:
        rows = rows + samples["weak_truth"]
    print("%-28s %6s %6s %6s %7s %8s  %s" % (
        "场次", "a", "f", "f/长边", "dev", "err@1280", "判定"))
    stat = {}
    out = []
    for s in rows:
        c = check(s["corners"], s["W"], s["H"])
        s2 = dict(session_key=s["session_key"], W=s["W"], H=s["H"], **c)
        out.append(s2)
        stat[c["verdict"]] = stat.get(c["verdict"], 0) + 1
        print("%-28s %6s %6s %6s %7s %8s  %s" % (
            s["session_key"],
            "  None" if c["a"] is None else "%6.3f" % c["a"],
            "  None" if c["f"] is None else "%6.0f" % c["f"],
            "  None" if c["f_over_max"] is None else "%6.2f" % c["f_over_max"],
            "   None" if c["dev"] is None else "%7.3f" % c["dev"],
            "    None" if c["err"] is None else "%8.2f" % c["err"],
            c["verdict"]))
    print("\n统计:", stat)
    fs = [r["f_over_max"] for r in out if r["f_over_max"] is not None]
    if fs:
        print("f/最长边范围: %.2f – %.2f" % (min(fs), max(fs)))
    with open(os.path.join(OUT, "check_truth.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
