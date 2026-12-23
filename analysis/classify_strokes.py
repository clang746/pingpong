#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
挥拍技术识别 + 规范性评判(产品核心链路的推理端)。

输入: 任意已做姿态分析的视频(angles CSV,可选 ball CSV)
流程: 拆挥拍 → 每拍提特征 → 识别技术(低置信度标"不确定")
      → 有该技术基准时接规范性评判(触球肘角 vs 同技术基准)
输出: 逐拍表格 + 汇总

⚠️ 诚实边界:
    - 识别器只认识训练过的类(见模型内 classes);其他技术会被标"不确定"
      或误判——置信度阈值是唯一防线(默认取模型包里的推荐值,
      该值按'每个技术自信判错≤10%'反推),报告永远带概率。
    - 评判用的基准是"参考库测量-待校准"级,教练确认前仅供参考。
    - 视角混合基准(未指定 --view 时)误差更大。

用法:
    python classify_strokes.py 角度.csv [--ball 球.csv] [--view 侧面]
        [--conf 0.75] [--csv 输出.csv]
"""

import argparse
import csv
import glob
import os
import sys
from collections import Counter

import numpy as np

try:  # Windows GBK 控制台打不出 ✅/⚠️,别让打印崩掉正事
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from stroke_features import extract_strokes, impute  # noqa: E402
from technique_taxonomy import to_cn, group_of  # noqa: E402

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "models", "technique_clf.joblib")
RA = P.under("reference_analysis")
MIN_BASELINE_N = 3      # 少于这么多样本谈不上"分布",不给基准
MAX_BASELINE_STD = 25.0  # σ 超过这个数说明该视角几何失真,基准不可用
# **基准至少要来自这么多个不同视频。**
#
# 只查拍数挡不住"一个人的习惯":实测 (反手快攻, 正侧面) 有 29 拍、σ 只有
# 6.7 度,轻松过 3 拍的门槛 —— 但那 29 拍**全部来自同一个视频**。
# σ 小恰恰是因为同一个人、同一台摄像机,不是因为这个技术本来就稳定。
# 拿它当"标准动作"去判别人,量到的是那个人的习惯加那台机器的角度。
#
# 这不是理论担心。2026-09-05 实测,按 (技术, 机位) 分组之后:
#     视频**内** σ 中位 12.8 度
#     同机位类**跨视频** σ 中位 37.7 度      <- 2.9 倍
# 想检出的技术偏差量级只有 15 度左右,而单视频基准把 38 度的机位差异
# 全当成了"标准"。
#
# 和"单样本基准不给"是同一条道理的延伸:那条挡的是 n=1 拍,
# 这条挡的是 n=1 个视频。老的 _technique_stats.csv(按文件夹归类算的)
# 没有"视频数"这一列,来源不明,一律不收 —— 项目已有定论:标一句
# "仅供参考"拦不住下游把它当结论用,所以直接不给。
MIN_BASELINE_VIDEOS = 2

# 技术 → 借哪个技术目录的基准(某技术自己的基准还没建起来时)。
#
# 【曾经的错误做法,已撤销】一度因为"模型分不开正手攻球/拉球/推挡"就把它们
# 合并成一个 forehand_attack 类。用户纠正: 不同的动作就是不同的动作,
# 不能因为模型分不开就改动作定义 —— 那等于告诉教练这两板是同一板。
# 正确做法是分类表原样保留,模型没把握时输出"不确定"(实测弱类 93% 的拍
# 走的正是这条路,只有 5/76 会自信判错),而不是合并。
BASELINE_ALIAS = {}


def load_baseline(tech, view=None):
    """读该技术的聚合基准。返回 (mean, std, n, 视角说明) 或 None。

    优先读人工标注算出的基准(_technique_stats_labeled.csv,只用标了"规范"
    的挥拍),没有再退回按文件夹归类的 _technique_stats.csv。
    """
    tech = BASELINE_ALIAS.get(tech, tech)
    rows = []
    for fn, src in (("_technique_stats_labeled.csv", "人工标注"),
                    ("_technique_stats.csv", "文件夹归类")):
        p = os.path.join(RA, tech, fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8-sig") as f:
                rows = [dict(r, _src=src) for r in csv.DictReader(f)]
            if rows:
                break
    if not rows:
        return None

    def _n(r):
        try:
            return int(float(r.get("样本数") or 0))
        except ValueError:
            return 0

    def _std(r):
        try:
            return float(r.get("标准差") or 99)
        except ValueError:
            return 99.0

    def _nv(r):
        """这条基准来自几个不同视频。→ 整数(拿不到算 0)

        老的 _technique_stats.csv 没有这一列,拿不到就是 0,会被下面挡掉 ——
        **这是有意的**:来源不明的基准和单视频基准一样不能用来判别人。
        """
        try:
            return int(float(r.get("视频数") or 0))
        except (TypeError, ValueError):
            return 0

    # 单样本基准没有离散度,拿它判"偏差多少度"是无中生有 —— 一律不给。
    # (backhand_drive 曾只有 N=1/σ=0 的基准,若放行会让守卫全部失效。)
    # 三道门槛缺一不可:够多拍、有离散度、**来自够多视频**。
    # 第三道是 2026-09-05 补的,见 MIN_BASELINE_VIDEOS 的说明。
    rows = [r for r in rows if _n(r) >= MIN_BASELINE_N and _std(r) > 0
            and _nv(r) >= MIN_BASELINE_VIDEOS]
    if not rows:
        return None
    if view:
        for r in rows:
            if r["视角"] != view:
                continue
            # σ 太大 = 该视角几何上就测不准(前臂朝镜头缩短等),
            # 拿它当基准算出的"偏差多少度"没有意义,宁可不判。
            if _std(r) > MAX_BASELINE_STD:
                return None
            return (float(r["触球肘角均值"]), _std(r), _n(r),
                    f"{view}({r['_src']},{_nv(r)}个视频)")
        return None
    # 未指定视角时能不能自动挑一个?
    # 只有当各视角的基准值本来就差不多时才行。反手推挡实测:
    #   后方 29.9° / 正侧面 68.4° / 未标视角 119.1° —— 差 90°。
    # 这种情况下"自动选σ最小的那个"等于随手挑一个机位当标准,
    # 一个侧面拍的选手会被拿去和后方基准比,凭空得到 90° 的假偏差。
    # 差异这么大就必须由调用方说清视角,宁可不判。
    means = [float(r["触球肘角均值"]) for r in rows]
    if len(rows) > 1 and (max(means) - min(means)) > 25:
        return None
    usable = [r for r in rows if _std(r) <= MAX_BASELINE_STD]
    if not usable:
        # 【曾经的漏洞】这里原本有个"实在没有可用的就挑样本最多的,标注
        # '基准质量差仅供参考'"的兜底。实测它让 σ=32° 的正手弧圈基准照样上场,
        # 判出"偏屈42°"——42° 在 σ=32 的分布里只有 1.3σ,纯属噪声。
        # 标一句"仅供参考"拦不住下游把它当结论用,所以直接不给。
        return None
    r = min(usable, key=_std)
    return (float(r["触球肘角均值"]), _std(r), _n(r),
            f"{r['视角']}({r['_src']},{_nv(r)}个视频,自动选σ最小可用视角)")


def effective_tol(std, base_tol=15.0, k=1.5):
    """判"偏差算不算问题"的实际容差。

    固定 15° 是错的: 基准本身 σ=18° 时,17° 的偏差还在正常波动范围里,
    却会被判成缺陷。容差必须跟着基准的离散度走 —— 至少 1.5σ 才算真偏离。
    """
    try:
        return max(float(base_tol), k * float(std))
    except (TypeError, ValueError):
        return float(base_tol)


def main():
    ap = argparse.ArgumentParser(description="挥拍技术识别+评判")
    ap.add_argument("angles_csv")
    ap.add_argument("--ball", default=None)
    ap.add_argument("--view", default=None, help="视频视角(侧面/正侧面/后方…)")
    ap.add_argument("--conf", type=float, default=None,
                    help="置信度阈值(默认用模型包里的推荐值)")
    ap.add_argument("--tol", type=float, default=15.0, help="评判容差(度)")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    import joblib
    import technique_cert as _TC
    bundle = joblib.load(MODEL)
    clf, classes = bundle["model"], bundle["classes"]
    medians = bundle["medians"]
    # 门槛默认跟着模型走: 每个模型的安全工作点不一样,
    # 写死 0.65 会让新模型带着'整类被自信认错'的毛病上线
    if args.conf is None:
        args.conf = float(bundle.get("recommended_conf", 0.75))
        print(f"[门槛] 采用模型推荐置信度 {args.conf:.2f}"
              f"({bundle.get('recommended_conf_reason', '')})")

    X, times, fps = extract_strokes(args.angles_csv, args.ball)
    if len(X) == 0:
        sys.exit("[错误] 没检出挥拍")
    elbow_contact = X[:, 0].copy()  # 特征0 = 触球肘角(评判用)
    Xi, _ = impute(X, medians)
    proba = clf.predict_proba(Xi)

    baselines = {c: load_baseline(c, args.view) for c in classes}

    print("=" * 74)
    print(f"逐拍技术识别与评判  (模型跨视频准确率 "
          f"{bundle.get('cv_accuracy', 0)*100:.0f}%, 已知类: "
          f"{', '.join(to_cn(c) for c in classes)})")
    print("=" * 74)
    rows_out = []
    counts = Counter()
    for k in range(len(X)):
        p = proba[k]
        j = int(np.argmax(p))
        tech, conf = classes[j], float(p[j])
        # 认证闸门:类没认证过就一律走"不确定"那一支,不管概率多高
        _d = _TC.decide(tech, conf)
        if not _d["答了"]:
            # 没把握时给**候选**,不硬报一个技术。
            # (不同技术不能因为分不开就合并成一类,所以这里如实说
            #  "像这两个之一";大类一致时还能给出"至少是正手/反手"的结论。)
            top = np.argsort(-p)[:2]
            cands = "或".join(f"{to_cn(classes[i])}{p[i]*100:.0f}%" for i in top)
            grps = {group_of(classes[i]) for i in top}
            gtxt = f",可确定是{grps.pop()}类" if len(grps) == 1 else ""
            tech_disp = f"不确定(像{cands}{gtxt})"
            counts["不确定"] += 1
            verdict = "—"
        else:
            tech_disp = f"{to_cn(tech)} ({conf*100:.0f}%)"
            counts[tech] += 1
            b = baselines.get(tech)
            el = elbow_contact[k]
            if b is None or np.isnan(el):
                verdict = "无基准"
            else:
                mean, std, n_b, vdesc = b
                dev = el - mean
                tol = effective_tol(std, args.tol)
                if abs(dev) <= tol:
                    verdict = f"✅ 触球肘角{el:.0f}°合格(基准{mean:.0f}°±{std:.0f}°)"
                else:
                    d = "偏伸直" if dev > 0 else "偏屈"
                    verdict = (f"⚠️ 触球肘角{el:.0f}° {d}{abs(dev):.0f}°"
                               f"(基准{mean:.0f}°±{std:.0f}°,超出{tol:.0f}°容差)")
        print(f"  t={times[k]:6.1f}s  {tech_disp:<38} {verdict}")
        rows_out.append({"time_s": round(float(times[k]), 2), "技术": tech,
                         "置信度": round(conf, 3), "触球肘角": round(float(elbow_contact[k]), 1)
                         if not np.isnan(elbow_contact[k]) else "",
                         "评判": verdict})

    print("-" * 74)
    print("汇总: " + ", ".join(f"{to_cn(k)}×{v}" for k, v in counts.most_common()))
    for c in classes:
        b = baselines.get(c)
        if b and counts.get(c):
            print(f"  {to_cn(c)} 基准: {b[0]:.0f}°±{b[1]:.0f}° (N={b[2]}, 视角:{b[3]})")
    print("说明: 识别只认已知类;'不确定'的拍需要人工标注(反哺训练集)。")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
        print(f"结果已存: {args.csv}")


if __name__ == "__main__":
    main()
