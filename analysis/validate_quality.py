#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用人工标注**验证**规范性偏差画像——回答"我们量出来的偏差,和人眼看到的
不规范,是不是同一回事"。

这一步为什么必须在"训模型"之前做:
    现在全部人工标注 = 181 拍有"规范/不规范",其中**不规范只有 16 拍**,
    缺陷名分散在 8 类(每类 1~4 个)。这个量根本训不出监督分类器:
    模型只要永远输出"规范"就有 91% 准确率,看起来很好,实则一无所知。
    所以先做的不是训练,是**检验现有 13 个偏差维度到底抓不抓得住人眼判的错**。

检验方式(每个维度单独算 AUC):
    AUC = 随机拿一个"人判不规范"和一个"人判规范"的拍,
          该维度偏差更大的那个恰好是"不规范"的概率。
    0.5 = 完全没用(等于瞎猜);0.7+ = 有真实判别力;<0.5 = 方向反了。
    因为不规范只有 16 拍,同时给 bootstrap 置信区间——区间跨过 0.5 的
    一律当"证据不足",不许拿去当结论。

基准两种口径都算(单机位 2D 视角敏感,必须分开看):
    ① 视频内基准 —— 和这名选手自己的常态比。视角天然一致,最干净,
       但抓不到"他每一拍都一样错"的稳定毛病。
    ② 子集内基准 —— 和同子集所有人比。样本大,但混了视角,会有假偏差。

用法:
    python validate_quality.py                 # 全量验证 + 报告
    python validate_quality.py --dump 结果.csv  # 附带导出逐拍明细
"""

import argparse
import csv
import glob
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from quality_profile import (DIMS, DIM_CN, DIM_KEYS, DEFECT_MEASURABLE,  # noqa: E402
                             DEFECT_DIM, build_baseline, extract_quality,
                             z_profile)

RA = P.under("reference_analysis")
SCORING_SHEET = P.under("待打分", "打分表.csv")
BATCH_DIR = P.under("标注批次")
MATCH_TOL_S = 1.5     # 标注时间点与检出挥拍的最大容差
POS = {"n", "N", "不规范", "否", "no"}
NEG = {"y", "Y", "规范", "是", "yes"}


def read_any(path):
    if not os.path.exists(path):
        return []
    for enc in ("utf-8-sig", "gbk", "gb18030", "utf-8"):
        try:
            with open(path, encoding=enc) as f:
                return list(csv.DictReader(f))
        except (UnicodeDecodeError, LookupError):
            continue
    return []


def parse_sec(s):
    m = re.match(r"(\d+):(\d+)", str(s).strip())
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def harvest_labels():
    """收集所有"动作是否规范"标注 → [{subset, video, sec, bad, defect, tech}]。"""
    out = []
    sources = [(sub, os.path.join(RA, sub, "_label_queue.csv"))
               for sub in ("matches", "students")]
    sources.append((None, SCORING_SHEET))
    for sub, path in sources:
        for r in read_any(path):
            flag = (r.get("动作是否规范") or "").strip()
            if flag not in POS and flag not in NEG:
                continue
            v = (r.get("视频文件名") or "").strip()
            sec = parse_sec(r.get("时间点(分:秒)", ""))
            s = sub or (r.get("所属子集") or "").strip()
            if not (v and s and sec is not None):
                continue
            out.append({
                "subset": s, "video": v, "sec": sec,
                "bad": flag in POS,
                "defect": (r.get("缺陷类型") or "").strip(),
                "tech": (r.get("动作类型") or "").strip(),
            })
    return out


def harvest_batch(batch_dir=BATCH_DIR):
    """读新版标注批次(build_label_batch.py 产出)。

    新表把"身体姿态"和"球路/战术"拆成两列,这里只把**身体动作是否规范**
    当作规范性标签——上一轮就是因为两者混在一列,标签才没法用。
    合并取样台账,带上抽样类别(偏差大/随机对照/质控锚点)。
    """
    sheet = os.path.join(batch_dir, "标注表.csv")
    ledger = os.path.join(batch_dir, "_取样台账.csv")
    if not os.path.exists(sheet):
        return [], {}
    led = {}
    for r in read_any(ledger):
        led[(r.get("视频文件名", "").strip(), r.get("拍号", "").strip())] = r
    out = []
    n_blank = 0
    for r in read_any(sheet):
        v = (r.get("视频文件名") or "").strip()
        idx = (r.get("拍号") or "").strip()
        flag = (r.get("身体动作是否规范") or "").strip()
        if not v:
            continue
        if flag not in POS and flag not in NEG:
            n_blank += 1
            continue
        info = led.get((v, idx), {})
        sec = parse_sec(r.get("时间点(分:秒)", ""))
        try:
            sec = float(info.get("时间点秒") or sec)
        except (ValueError, TypeError):
            pass
        out.append({
            "subset": (info.get("子集") or "").strip(),
            "video": v, "sec": sec, "bad": flag in POS,
            "defect": (r.get("主要姿态缺陷") or "").strip(),
            "defect2": (r.get("次要姿态缺陷") or "").strip(),
            "nonpose": (r.get("非姿态问题") or "").strip(),
            "tech": "",
            "why": (info.get("抽样类别") or "").strip(),
            "anchor": (info.get("是否质控锚点") or "").strip() == "是",
        })
    return out, {"blank": n_blank}


def video_dir(subset, video):
    d = os.path.join(RA, subset, video)
    return d if os.path.isdir(d) else None


def load_video_strokes(subset, video, _cache={}):
    """视频 → 逐拍维度值(带缓存)。找不到返回 []。"""
    key = (subset, video)
    if key in _cache:
        return _cache[key]
    d = video_dir(subset, video)
    rows = []
    if d:
        ac = glob.glob(os.path.join(d, "*_angles.csv"))
        if ac:
            bc = os.path.join(d, f"{video}_ball.csv")
            try:
                rows = extract_quality(ac[0],
                                       bc if os.path.exists(bc) else None)[0]
            except Exception as e:
                print(f"  [跳过] {video}: {e}")
    _cache[key] = rows
    return rows


def auc(scores, labels):
    """Mann-Whitney U 形式的 AUC。labels: True=不规范(正类)。"""
    s = np.asarray(scores, float)
    y = np.asarray(labels, bool)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return np.nan, npos, nneg
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # 并列取平均秩
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(cnt))
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    u = ranks[y].sum() - npos * (npos + 1) / 2
    return u / (npos * nneg), npos, nneg


def auc_within_groups(scores, labels, groups):
    """**视频内**配对 AUC——只比较同一视频里的"规范 vs 不规范"。

    为什么必须有这一项(实测踩过): 直接算全局 AUC 时"膝角"得到 0.75 看似很强,
    但 16 个不规范里 15 个来自比赛转播、7 个来自同一个视频。全局 AUC 分开的
    其实是"比赛视频 vs 训练视频"(机位远近导致膝关键点质量不同),不是动作好坏。
    只在同一视频内配对比较,就把机位/选手/画质等视频级差异全部消掉了。

    返回 (AUC, 参与配对数, 有效视频数)。
    """
    s = np.asarray(scores, float)
    y = np.asarray(labels, bool)
    g = np.asarray(groups)
    conc = ties = total = 0.0
    n_grp = 0
    for gid in np.unique(g):
        m = (g == gid) & ~np.isnan(s)
        sp, sn = s[m & y], s[m & ~y]
        if len(sp) == 0 or len(sn) == 0:
            continue
        n_grp += 1
        for a in sp:
            conc += float(np.sum(a > sn))
            ties += float(np.sum(a == sn))
            total += len(sn)
    if total == 0:
        return np.nan, 0, 0
    return (conc + 0.5 * ties) / total, int(total), n_grp


def auc_ci(scores, labels, n_boot=2000, seed=0):
    """bootstrap 95% 区间——16 个正例时点估计毫无意义,必须看区间。"""
    rng = np.random.default_rng(seed)
    s = np.asarray(scores, float)
    y = np.asarray(labels, bool)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    if y.sum() < 2 or (~y).sum() < 2:
        return (np.nan, np.nan)
    vals = []
    idx_pos = np.where(y)[0]
    idx_neg = np.where(~y)[0]
    for _ in range(n_boot):
        p = rng.choice(idx_pos, len(idx_pos), replace=True)
        q = rng.choice(idx_neg, len(idx_neg), replace=True)
        sel = np.concatenate([p, q])
        a, _, _ = auc(s[sel], y[sel])
        if not np.isnan(a):
            vals.append(a)
    if not vals:
        return (np.nan, np.nan)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def lookup_defect(name):
    """缺陷名 → (维度, 类别)。类别 posture=姿态可测 / nonpose=测不了 / unknown。

    先查新固定词表(DEFECT_DIM),再查旧自由填写词的归并表(DEFECT_MEASURABLE),
    这样新旧两轮标注能用同一套判读。
    """
    if name in DEFECT_DIM:
        return DEFECT_DIM[name][0], "posture"
    if name.startswith(("球路-", "旋转-", "战术-", "步法-", "发球-")):
        return None, "nonpose"
    if name in DEFECT_MEASURABLE:
        dim = DEFECT_MEASURABLE[name]
        return (dim, "posture") if dim else (None, "nonpose")
    return None, "unknown"


def report_batch_design(matched):
    """新批次专属检查: 质控锚点 + 真实不规范率 + 系统挑拍的召回率。"""
    print("\n" + "=" * 74)
    print("批次质检(只有新版标注批次才能做)")
    print("=" * 74)

    anchors = [m for m in matched if m.get("anchor")]
    if anchors:
        a_bad = sum(m["bad"] for m in anchors)
        print(f"① 质控锚点(教练示范 {len(anchors)} 拍): "
              f"被标不规范 {a_bad} 拍")
        if a_bad == 0:
            print("   ✅ 示范动作全部判为规范 —— 标注尺度和'标准动作'一致。")
        elif a_bad <= max(1, len(anchors) // 5):
            print("   ○ 个别示范被判不规范,可能是那一拍确实不好或截图不清,可接受。")
        else:
            print(f"   ⚠️ {a_bad}/{len(anchors)} 的教练示范被判不规范 ——\n"
                  "      标注尺度比'标准动作'还严,或者这些示范拍本身不典型。\n"
                  "      **先和教练对齐尺度再往下做**,否则后面全是在学一把歪尺子。")

    ctrl = [m for m in matched if m.get("why") == "随机对照"]
    flag = [m for m in matched if m.get("why") == "偏差大"]
    if ctrl:
        rate = sum(m["bad"] for m in ctrl) / len(ctrl)
        print(f"\n② 真实不规范率(随机对照 {len(ctrl)} 拍): "
              f"{rate*100:.0f}% ({sum(m['bad'] for m in ctrl)} 拍)")
        print("   这是无偏估计 —— 因为这些拍是随机抽的,没看系统意见。")
    if flag:
        frate = sum(m["bad"] for m in flag) / len(flag)
        print(f"\n③ 系统挑的'偏差大'({len(flag)} 拍): "
              f"其中真不规范 {frate*100:.0f}% ({sum(m['bad'] for m in flag)} 拍)")
        if ctrl:
            base = sum(m["bad"] for m in ctrl) / len(ctrl)
            if base > 0:
                lift = frate / base
                print(f"   相对随机抽样的提升: {lift:.1f} 倍")
                if lift >= 1.5:
                    print("   ✅ 系统的偏差排序确实往'不规范'上集中,挑拍有效。")
                else:
                    print("   ⚠️ 系统挑的拍并不比随机抽的更容易是不规范 ——\n"
                          "      当前偏差排序对'规范性'没有指示作用。")
            elif frate > 0:
                print("   随机对照里一个不规范都没有,而系统挑的里有 —— "
                      "方向对,但需更多样本。")


def report_defect_agreement(matched, zs):
    """核心检验: 人说的毛病名,和我们量到的那个维度,是不是同一件事。

    这是"错在哪里"能不能自动说的判据 —— 只判"规不规范"不够,
    还得说对是哪个毛病,否则给教练的建议就是瞎猜。
    """
    print("\n" + "=" * 74)
    print("缺陷定位检验: 人说的毛病 vs 我们量到的偏差")
    print("=" * 74)
    pairs = [(m, z) for m, z in zip(matched, zs)
             if m.get("defect") and m["defect"] in DEFECT_DIM and z]
    if not pairs:
        print("(还没有用固定词表填写的姿态缺陷,无法检验)")
        return
    print("读法: 某个毛病被标出来时,它对应维度的偏差应当明显大于其他拍。")
    print(f"\n{'毛病名':<22}{'次数':>4}{'该维度偏差':>11}{'其他拍':>9}  判读")
    by_def = defaultdict(list)
    for i, (m, z) in enumerate(zip(matched, zs)):
        if m.get("defect") in DEFECT_DIM and z:
            by_def[m["defect"]].append(i)
    for name, idxs in sorted(by_def.items(), key=lambda kv: -len(kv[1])):
        dim, sign = DEFECT_DIM[name]
        mine = set(idxs)
        have = [zs[i][dim] * sign for i in idxs if dim in zs[i]]
        if not have:
            print(f"{name:<22}{len(idxs):>4}{'该维度不可测':>11}")
            continue
        others = [z[dim] * sign for i, z in enumerate(zs)
                  if z and dim in z and i not in mine]
        mo = float(np.median(others)) if others else float("nan")
        mh = float(np.median(have))
        if len(have) < 3:
            note = "样本太少,不判读"
        elif mh > mo + 1.0:
            note = "✅ 对得上"
        elif mh > mo + 0.3:
            note = "○ 方向对但不明显"
        else:
            note = "⚠️ 对不上(我们量的不是人看到的)"
        print(f"{name:<22}{len(have):>4}{mh:>11.2f}{mo:>9.2f}  {note}")
    print("\n注: 数值为该维度的稳健 z(已按方向取号,越大=越像这个毛病)。")


def main():
    ap = argparse.ArgumentParser(description="用人工标注验证规范性偏差画像")
    ap.add_argument("--dump", default=None, help="导出逐拍明细CSV")
    ap.add_argument("--tol", type=float, default=MATCH_TOL_S)
    ap.add_argument("--batch", action="store_true",
                    help="验证新版标注批次(标注批次\\标注表.csv)而非旧标注")
    ap.add_argument("--batch-dir", default=BATCH_DIR,
                    help="标注批次目录(默认 %(default)s)")
    args = ap.parse_args()

    print("=" * 74)
    print("规范性偏差画像 — 人工标注验证")
    print("=" * 74)
    if args.batch:
        labels, meta = harvest_batch(args.batch_dir)
        if not labels:
            sys.exit(f"[停止] {args.batch_dir}\\标注表.csv 里还没有填好的"
                     "『身体动作是否规范』。\n"
                     "       先按 标注说明.txt 填表,再跑本命令。")
        print(f"数据源: 新版标注批次 (已填 {len(labels)} 拍, "
              f"未填 {meta.get('blank', 0)} 拍)")
    else:
        labels = harvest_labels()
        print("数据源: 旧标注 (matches/students _label_queue + 待打分打分表)")
    n_bad = sum(l["bad"] for l in labels)
    print(f"人工标注总数: {len(labels)} 拍  "
          f"(规范 {len(labels)-n_bad}, 不规范 {n_bad})")
    by_sub = Counter(l["subset"] for l in labels)
    print(f"来源分布: {dict(by_sub)}")
    if n_bad < 30:
        print(f"\n⚠️ 关键前提: 不规范样本只有 {n_bad} 个。任何在此之上训练的\n"
              f"   监督模型都不可信(全猜'规范'即有 "
              f"{(len(labels)-n_bad)/max(1,len(labels))*100:.0f}% 准确率)。\n"
              f"   本脚本因此只做**检验**,不训模型。")

    # ---- 把标注挂到检出的挥拍上 -------------------------------------------
    print("\n" + "-" * 74)
    print("第一步: 标注 → 挥拍匹配")
    print("-" * 74)
    by_video = defaultdict(list)
    for l in labels:
        by_video[(l["subset"], l["video"])].append(l)

    matched, unmatched, novideo = [], 0, set()
    for (sub, vid), ls in sorted(by_video.items()):
        rows = load_video_strokes(sub, vid)
        if not rows:
            novideo.add(f"{sub}/{vid}")
            unmatched += len(ls)
            continue
        times = np.array([r["t"] for r in rows])
        for l in ls:
            i = int(np.argmin(np.abs(times - l["sec"])))
            if abs(times[i] - l["sec"]) <= args.tol:
                matched.append({**l, "row": rows[i], "stroke_idx": i,
                                "video_rows": rows})
            else:
                unmatched += 1
    m_bad = sum(m["bad"] for m in matched)
    print(f"成功匹配: {len(matched)} 拍 (不规范 {m_bad}, 规范 {len(matched)-m_bad})")
    print(f"未匹配:   {unmatched} 拍 "
          f"(标注时间点 ±{args.tol}s 内没有检出挥拍,或该视频未分析)")
    if novideo:
        print(f"缺分析结果的视频 {len(novideo)} 个: "
              f"{', '.join(sorted(novideo)[:4])}{' ...' if len(novideo) > 4 else ''}")
    if args.batch:
        report_batch_design(matched)

    if m_bad < 5:
        sys.exit("\n[停止] 匹配上的不规范样本 <5,无法做任何统计检验。"
                 "\n       下一步应先扩充'不规范'标注(见 build_label_batch.py)。")

    # ---- 两种基准口径 ------------------------------------------------------
    print("\n" + "-" * 74)
    print("第二步: 计算偏差(两种基准口径)")
    print("-" * 74)

    # ① 视频内基准
    zs_inner = []
    for m in matched:
        base = build_baseline(m["video_rows"], min_n=6)
        zs_inner.append(z_profile(m["row"], base) if base else {})
    n_inner = sum(1 for z in zs_inner if z)
    print(f"① 视频内基准: {n_inner}/{len(matched)} 拍可算 "
          f"(该视频检出挥拍≥6 才能建自身基准)")

    # ② 子集内基准(按子集汇总所有已分析视频)
    sub_rows = defaultdict(list)
    for (sub, vid) in by_video:
        sub_rows[sub].extend(load_video_strokes(sub, vid))
    sub_base = {s: build_baseline(r) for s, r in sub_rows.items()}
    zs_outer = [z_profile(m["row"], sub_base.get(m["subset"], {}))
                for m in matched]
    n_outer = sum(1 for z in zs_outer if z)
    print(f"② 子集内基准: {n_outer}/{len(matched)} 拍可算 "
          f"(样本 {({s: len(r) for s, r in sub_rows.items()})})")
    print("   ⚠️ 子集口径混了拍摄视角,偏差里含'视角差'成分,不能当纯动作偏差。")

    y = np.array([m["bad"] for m in matched], bool)
    grp = np.array([f"{m['subset']}/{m['video']}" for m in matched])

    # 不规范样本集中在哪几个视频? 集中度越高,全局 AUC 越可能是"视频差异"
    bad_by_vid = Counter(g for g, b in zip(grp, y) if b)
    top_v, top_c = bad_by_vid.most_common(1)[0]
    print(f"\n不规范样本分布在 {len(bad_by_vid)} 个视频,"
          f"最多的一个占 {top_c}/{int(y.sum())} ({top_v})")
    mixed_v = {g for g in np.unique(grp)
               if y[grp == g].any() and (~y[grp == g]).any()}
    print(f"同时含规范与不规范的视频 {len(mixed_v)} 个 —— "
          f"只有这些视频能做'视频内'比较。")

    for tag, zs in (("① 视频内基准", zs_inner), ("② 子集内基准", zs_outer)):
        print("\n" + "=" * 74)
        print(f"第三步 {tag}: 每个维度能不能分开'人判规范/不规范'")
        print("=" * 74)
        print("全局AUC = 所有拍混在一起比(会被'视频差异'污染)")
        print("视频内AUC = 只在同一视频里比(消掉机位/选手/画质差异,更可信)")
        print(f"\n{'维度':<18}{'全局AUC':>8}{'95%区间':>15}"
              f"{'视频内AUC':>10}{'配对数':>7}  判读")
        results = []
        for k in DIM_KEYS:
            s = np.abs(np.array([z.get(k, np.nan) for z in zs], float))
            if np.sum(~np.isnan(s)) < 20:
                continue
            a, npos, nneg = auc(s, y)     # |z| = 偏离标准的程度
            if np.isnan(a):
                continue
            lo, hi = auc_ci(s, y)
            wa, npair, ngrp = auc_within_groups(s, y, grp)
            # 两个口径都站得住才算数: 全局区间下限>0.5 且 视频内也>0.55
            useful = ((not np.isnan(lo) and lo > 0.5)
                      and (not np.isnan(wa) and wa > 0.55))
            if useful:
                verdict = "✅有判别力"
            elif not np.isnan(lo) and lo > 0.5:
                verdict = "⚠️疑似视频差异"
            else:
                verdict = "证据不足"
            results.append((a, k, lo, hi, wa, useful))
            wtxt = f"{wa:>10.2f}" if not np.isnan(wa) else f"{'—':>10}"
            print(f"{DIM_CN[k]:<18}{a:>8.2f}  [{lo:>4.2f}, {hi:>4.2f}]"
                  f"{wtxt}{npair:>7}  {verdict}")
        if not results:
            print("(没有维度可算)")
            continue

        # 综合规则: 最大偏差(实际产品里用的判定量)
        mx = np.array([max((abs(v) for v in z.values()), default=np.nan)
                       for z in zs], float)
        a, npos, nneg = auc(mx, y)
        lo, hi = auc_ci(mx, y)
        wa, npair, _ = auc_within_groups(mx, y, grp)
        print("-" * 74)
        wtxt = f"{wa:>10.2f}" if not np.isnan(wa) else f"{'—':>10}"
        print(f"{'【综合】最大偏差':<18}{a:>8.2f}  [{lo:>4.2f}, {hi:>4.2f}]"
              f"{wtxt}{npair:>7}  "
              f"{'✅有判别力' if (not np.isnan(lo) and lo > 0.5 and wa > 0.55) else '证据不足'}")
        good = [r for r in results if r[5]]
        if good:
            print(f"\n本口径下两种算法都站得住的维度: "
                  f"{', '.join(DIM_CN[r[1]] for r in sorted(good, reverse=True))}")
        else:
            print("\n本口径下**没有任何维度**同时通过两种算法——"
                  "现有偏差维度还证明不了\n能抓住人眼判的不规范。"
                  "另外注意: 一次测 13 个维度,按 5% 显著水平\n"
                  "平均就会有 0.65 个维度纯靠运气'显著',单看一个维度过关不能当数。")

    if args.batch:
        report_defect_agreement(matched, zs_inner)

    # ---- 缺陷名 vs 可测维度 -----------------------------------------------
    print("\n" + "=" * 74)
    print("第四步: 人工写的缺陷名,我们到底测不测得了")
    print("=" * 74)
    all_defects = Counter(l["defect"] for l in labels if l["bad"] and l["defect"])
    if not all_defects:
        print("(标注里没填缺陷类型)")
    else:
        print(f"{'缺陷名':<22}{'次数':>5}  单机位2D能否测量")
        n_meas = n_unmeas = n_unknown = 0
        for name, c in all_defects.most_common():
            dim, kind = lookup_defect(name)
            if kind == "posture":
                note = f"✓ 对应维度: {DIM_CN.get(dim, dim)}"
                n_meas += c
            elif kind == "nonpose":
                note = "✗ 测不了(超出单机位姿态能力)"
                n_unmeas += c
            else:
                note = "? 不在固定词表里,请改用词表里的词"
                n_unknown += c
            print(f"{name:<22}{c:>5}  {note}")
        print(f"\n可测 {n_meas} 条 / 测不了 {n_unmeas} 条 / 词表外 {n_unknown} 条。")
        if n_unmeas:
            print("测不了的原因: 摩擦(拍面朝向)、弧线/站位(需球台坐标系)、"
                  "决策(战术)\n均超出'单机位身体关节角度'的能力范围——"
                  "这不是 bug,是这条技术路线的边界。")
        if n_unknown:
            print("『词表外』的词请归并到 缺陷词表.txt 里已有的说法,"
                  "否则每类样本太少,统计不出任何东西。")

    # 新批次: 非姿态问题单列统计(证明拆列有效)
    nonpose = Counter(x.strip() for l in labels
                      for x in str(l.get("nonpose", "")).replace("、", ",")
                      .replace(";", ",").split(",") if x.strip())
    if nonpose:
        n_bad_np = sum(1 for l in labels
                       if l.get("nonpose", "").strip() and not l["bad"])
        print(f"\n【非姿态问题】共记录 {sum(nonpose.values())} 条: "
              f"{dict(nonpose.most_common(8))}")
        print(f"  其中 {n_bad_np} 条出现在『身体动作规范』的拍上 —— "
              "这些正是旧标注里\n  会被误记成'不规范'、把标签搞脏的那部分。"
              "拆成两列之后它们不再污染模型标签。")

    # ---- 逐拍明细 ----------------------------------------------------------
    if args.dump:
        with open(args.dump, "w", newline="", encoding="utf-8-sig") as f:
            cols = (["子集", "视频", "标注秒", "匹配拍秒", "人判", "缺陷"]
                    + [f"z_{DIM_CN[k]}" for k in DIM_KEYS])
            w = csv.writer(f)
            w.writerow(cols)
            for m, zi in zip(matched, zs_inner):
                w.writerow([m["subset"], m["video"], m["sec"], m["row"]["t"],
                            "不规范" if m["bad"] else "规范", m["defect"]]
                           + [round(zi[k], 2) if k in zi else ""
                              for k in DIM_KEYS])
        print(f"\n逐拍明细已存: {args.dump}")


if __name__ == "__main__":
    main()
