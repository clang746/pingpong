#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把用户标注喂进技术识别器,重训并与旧模型对比。

数据 = 系统自动标注(参考库,英文slug) + 用户标注(matches/students 的
      _label_queue.csv,中文→slug 映射,按 视频+时间 回查特征)。
GroupKFold 按视频分组防作弊。

诚实处理:
    - 中文标注里含义明确的才映射;模糊的(如"下旋""反手上旋""勾手侧上"发球类)
      本轮先排除,列出来等你确认。
    - 用户标注多来自 matches(远景转播视角),与参考库(近景训练视角)混合训练——
      会报告这个域混合的影响。
    - min-strokes 可调:想看新类出现就调低,但低样本类别不可靠(会明确标注)。

用法:
    python retrain_with_labels.py [--min-strokes 15] [--save]
"""

import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

try:  # Windows GBK 控制台打不出 ✅/⚠️ 等符号,别让打印崩掉正事
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from stroke_features import extract_strokes, impute, FEATURE_NAMES  # noqa: E402
from train_technique_classifier import harvest as harvest_auto  # noqa: E402
from video_dedup import canonical_id, is_canonical, duplicates_of  # noqa: E402
from excluded_videos import is_excluded  # noqa: E402
import video_identity as VI  # noqa: E402

RA = P.under("reference_analysis")
# 中英对照来自全项目唯一权威分类表(technique_taxonomy.py),不再各脚本各留一份
from technique_taxonomy import (CN2SLUG, PENDING_CN, SLUG2CN,  # noqa: E402
                                group_of, NOT_A_STROKE)

AMBIGUOUS = set(NOT_A_STROKE) | {"反手上旋"}
# 注: "正手推挡" 不在分类表里(见 PENDING_CN),本轮**不映射到任何已有类**——
# 归属是打球的问题不是编程的问题,需用户裁决,乱映射会污染 37 拍的标签。


def read_any(p):
    for enc in ("utf-8-sig", "gbk", "gb18030", "utf-8"):
        try:
            return list(csv.DictReader(open(p, encoding=enc)))
        except (UnicodeDecodeError, LookupError):
            continue
    return []


def parse_sec(s):
    m = re.match(r"(\d+):(\d+)", str(s).strip())
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    try:
        return int(round(float(s)))
    except (ValueError, TypeError):
        return None


SCORING_SHEET = os.path.join(P.SCORING, "打分表.csv")
# 逐拍标注工具(webapp/label_server.py)的产出。它的"时间点秒"是小数秒,
# 比旧表的 分:秒 精确得多 —— 标注者在哪一刻暂停,就记在哪一刻。
LABEL_TOOL_CSV = os.path.join(P.LABEL_TOOL, "标注结果.csv")
# 标注批次表(标注批次\标注表.csv)。它原本只问规范性,2026-08-30 用户
# 连技术一起标了,已补上"动作类型"列 —— 不读它就等于丢掉这 47 条技术标注。
BATCH_SHEET = os.path.join(P.LABEL_BATCH, "标注表.csv")


# 标注批次的抽样台账:这批标注是从哪个子集的哪段视频、哪一拍抽出来的,
# 当初逐条记在这里。**标注表的子集只能从这里取。**
#
# 为什么不能按名字反查:分析目录的 id 只哈希文件名(batch_reference.ascii_safe),
# 同名不同片的两段视频会拿到同一个目录名(见 项目现状.md「视频身份:两段不同的
# 片子共用一个 id」)。老代码按字母序取第一个匹配上的子集,于是把 11 条
# forehand_drive 的标注配到了 backhand_push_block 那段的骨架上 ——
# 错样本进了正式模型,而且一声不吭。
LEDGER = os.path.join(P.LABEL_BATCH, "_取样台账.csv")

# 本轮 harvest 跳过的标注,逐条记原因(main 里全部打出来)。
# 子集查不到就**跳过,不猜**:少一条样本是小事,把标注配到另一段视频的
# 骨架上是往训练集里掺假数据,而且事后查不出来。
SKIPS = []

# 每条进了训练集的样本来自哪张表、哪个子集、哪段视频的第几秒。
# 出了事要能一条一条倒查回源表(那 11 条串片就是这么查出来的)。
MANIFEST = []


# 用到的分析目录里,哪些是"同名多份"的 —— 出声提醒,别让它悄悄过去
NOTES = []


def _same_name_dirs():
    """安全名 -> {子集: 内容指纹或 None},只扫目录名和旁证,不读视频。"""
    out = {}
    ra = RA
    if not os.path.isdir(ra):
        return out
    for sub in sorted(os.listdir(ra)):
        d = os.path.join(ra, sub)
        if not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            if name.startswith("_") or not os.path.isdir(os.path.join(d, name)):
                continue
            sc = VI.read_sidecar(os.path.join(d, name)) or {}
            out.setdefault(name, {})[sub] = (
                sc.get("指纹") if not sc.get("内容存疑") else None)
    return {k: v for k, v in out.items() if len(v) > 1}


def _ledger():
    """抽样台账 -> ({(视频,拍号): 子集}, {视频: {子集,...}})。"""
    by_stroke, by_video = {}, {}
    for r in read_any(LEDGER):
        v = r.get("视频文件名", "").strip()
        s = r.get("子集", "").strip()
        if not (v and s):
            continue
        no = r.get("拍号", "").strip().lstrip("0")
        if no:
            by_stroke[(v, no)] = s
        by_video.setdefault(v, set()).add(s)
    return by_stroke, by_video


def _subset_for(row, sub, ledger):
    """这行标注属于哪个子集 -> (子集, 查不到时的原因)。

    三条路都是**查记录**,没有一条是猜的:
      队列表 _label_queue.csv —— 它自己就躺在子集目录下;
      打分表 —— 有"所属子集"列;
      标注表 —— 按(视频文件名, 拍号)查抽样台账。
    都查不到就返回 None,调用方跳过并报出来。
    """
    if sub:
        return sub, None
    s = row.get("所属子集", "").strip()
    if s:
        return s, None
    by_stroke, by_video = ledger
    v = row.get("视频文件名", "").strip()
    no = row.get("拍号", "").strip().lstrip("0")
    if (v, no) in by_stroke:
        return by_stroke[(v, no)], None
    subs = by_video.get(v)
    if subs and len(subs) == 1:
        # 台账里这段视频只出现在一个子集下,不存在配错的余地
        return next(iter(subs)), None
    if subs:
        return None, "台账里这段视频跨 %s 多个子集,拍号 %s 又对不上" % (
            "/".join(sorted(subs)), no or "(空)")
    return None, "没有所属子集列,抽样台账里也查不到这段视频"


def _skip(src, row, cn, why):
    SKIPS.append({"来源": src, "视频": row.get("视频文件名", "").strip(),
                  "拍号": row.get("拍号", "").strip(),
                  "时间": row.get("时间点秒") or row.get("时间点(分:秒)", ""),
                  "技术": cn, "原因": why})


def harvest_user():
    """从用户标注表收技术标注 -> (X, y_slug, groups, 跳过统计)。

    来源: matches/students 的 _label_queue.csv + 待打分的打分表.csv +
    标注工具的标注结果.csv + 标注批次的标注表.csv。
    **子集一律按记录取**(队列自身 / 所属子集列 / 抽样台账),
    查不到的跳过并在 SKIPS 里逐条记原因 —— 绝不按文件名反查。
    """
    X_all, y_all, g_all = [], [], []
    skipped = {}
    dup_skipped = {}   # 重复素材的非代表副本: {副本名: (标注数, 代表名)}
    del SKIPS[:]
    del MANIFEST[:]
    del NOTES[:]
    ledger = _ledger()
    same_name = _same_name_dirs()   # 同一个名字底下有几份分析目录
    # 分组用内容规范ID(与自动数据同一套 ID,同一段素材必然同组)
    sources = [(sub, os.path.join(RA, sub, "_label_queue.csv"))
               for sub in ["matches", "students"]]
    sources.append((None, SCORING_SHEET))    # 子集从"所属子集"列读
    sources.append((None, LABEL_TOOL_CSV))   # 逐拍标注工具的产出
    sources.append((None, BATCH_SHEET))      # 标注批次表,子集查台账
    for sub, p in sources:
        if not os.path.exists(p):
            continue
        srcname = os.path.basename(p)
        # 按(子集,视频)聚合用户标注 {(subset, video): [(sec, slug, 来源表)]}
        byvid = {}
        for r in read_any(p):
            cn = r.get("动作类型", "").strip()
            if cn in AMBIGUOUS:
                continue
            if cn not in CN2SLUG:
                skipped[cn] = skipped.get(cn, 0) + 1
                continue
            v = r.get("视频文件名", "").strip()
            sec = r.get("时间点秒")
            try:
                sec = float(sec) if sec not in (None, "") else None
            except ValueError:
                sec = None
            if sec is None:
                sec = parse_sec(r.get("时间点(分:秒)", ""))
            if not v:
                _skip(srcname, r, cn, "这行没有视频文件名")
                continue
            if sec is None:
                _skip(srcname, r, cn, "这行没有能用的时间点")
                continue
            s, why = _subset_for(r, sub, ledger)
            if not s:
                _skip(srcname, r, cn, why)
                continue
            byvid.setdefault((s, v), []).append((sec, CN2SLUG[cn], srcname))
        # 逐视频回查特征
        for (s, v), labels in byvid.items():
            # 重复视频只认"日期最靠后"那份的标注(用户定的裁决规则):
            # 同一段素材被当成两个视频分别标过,可能标出不同技术;
            # 同时也避免同一段素材的挥拍进两次训练集。
            if is_excluded(v):
                continue      # 素材层面不可用,见 excluded_videos.py
            if not is_canonical(v):
                dup_skipped[v] = (len(labels), canonical_id(v))
                continue
            vd = os.path.join(RA, s, v)
            # escape:目录名里的 [ ] 会被 glob 当字符集,匹配不到角度表
            ac = glob.glob(os.path.join(glob.escape(vd), "*_angles.csv"))
            if not ac:
                for sec, slug, sn in labels:
                    _skip(sn, {"视频文件名": v}, SLUG2CN.get(slug, slug),
                          "子集 %s 下没有这段视频的角度表" % s)
                continue
            bc = os.path.join(vd, f"{v}_ball.csv")
            try:
                X, times, fps = extract_strokes(ac[0],
                                                bc if os.path.exists(bc) else None)
            except Exception as e:
                for sec, slug, sn in labels:
                    _skip(sn, {"视频文件名": v}, SLUG2CN.get(slug, slug),
                          "挥拍切分失败(%s): %s" % (s, e))
                continue
            if len(X) == 0:
                for sec, slug, sn in labels:
                    _skip(sn, {"视频文件名": v}, SLUG2CN.get(slug, slug),
                          "这段视频一拍都没切出来(%s)" % s)
                continue
            gid = canonical_id(v)
            if v in same_name:
                where = same_name[v]
                tags = {t for t in where.values() if t}
                NOTES.append(
                    "%s 这个名字底下有 %d 份分析目录(%s);本轮 %d 条标注按记录"
                    "取的是 %s。%s" % (
                        v, len(where), "/".join(sorted(where)), len(labels), s,
                        "指纹确认是不同的片子,**取错子集就是配错视频**"
                        if len(tags) > 1 else
                        "指纹对不齐(有的目录源文件已不在),只能按记录认"))
            for sec, slug, sn in labels:
                # 找时间最近的一拍(±1.5s)
                di = np.argmin(np.abs(times - sec))
                if abs(times[di] - sec) <= 1.5:
                    X_all.append(X[di])
                    y_all.append(slug)
                    g_all.append(gid)
                    MANIFEST.append({"src": sn, "subset": s, "video": v,
                                     "sec": sec, "slug": slug,
                                     "matched": float(times[di]), "gid": gid})
                else:
                    _skip(sn, {"视频文件名": v}, SLUG2CN.get(slug, slug),
                          "%.2fs 前后 1.5s 内没有切出来的挥拍(最近一拍 %.2fs,%s)"
                          % (sec, times[di], s))
    if not X_all:
        return (np.empty((0, len(FEATURE_NAMES))), np.array([]), np.array([]),
                skipped, dup_skipped)
    return (np.vstack(X_all), np.array(y_all), np.array(g_all),
            skipped, dup_skipped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-strokes", type=int, default=15)
    ap.add_argument("--min-videos", type=int, default=2,
                    help="每类至少要有几段**内容不同**的视频。只有1段时"
                         "\n模型只能背那一段的画面,留出验证必然崩")
    ap.add_argument("--save", action="store_true", help="训练结果覆盖正式模型")
    ap.add_argument("--user-only", action="store_true",
                    help="只用人工标注训练,完全不用文件夹标签。实测文件夹标签"
                         "有 33%% 自相矛盾(同一段挂在多个技术下),"
                         "人工标注才是可信的那一份")
    ap.add_argument("--report-thresholds", type=float, nargs="+",
                    default=[0.65, 0.75, 0.85],
                    help="逐技术去向表要看哪几个置信度门槛")
    ap.add_argument("--exclude", default="",
                    help="排除的类别(逗号分隔)。样本够但召回太低的类别硬加进来"
                         "\n只会拖累其他类,不如先不认它、老实输出'不确定'")
    ap.add_argument("--merge", default="",
                    help="【慎用】合并类别,格式 A=B。**默认不要用**: 不同技术"
                         "\n就是不同技术,模型分不开时应输出'不确定'而不是宣称"
                         "\n它们是同一个动作。仅在教练确认两个代号指同一技术时才用")
    args = ap.parse_args()
    excluded = {c.strip() for c in args.exclude.split(",") if c.strip()}
    merges = {}
    for pair in args.merge.split(","):
        if "=" in pair:
            a, b = pair.split("=", 1)
            merges[a.strip()] = b.strip()

    if args.user_only:
        Xa = np.empty((0, len(FEATURE_NAMES)))
        ya = ga = np.array([])
        per_auto = {}
        print("[只用人工标注] 文件夹标签全部不用")
    else:
        Xa, ya, ga, per_auto = harvest_auto()
    Xu, yu, gu, skipped, dup_skipped = harvest_user()
    print(f"自动标注(参考库): {len(Xa)} 拍")
    print(f"用户标注(可用):   {len(Xu)} 拍")
    if dup_skipped:
        n = sum(v[0] for v in dup_skipped.values())
        print(f"\n重复素材去重: 跳过 {len(dup_skipped)} 份副本的 {n} 条标注")
        print("  (同一段视频被当成两个文件分别标过。按你定的规则,"
              "**日期靠后的那份说了算**)")
        for name, (cnt, canon) in sorted(dup_skipped.items()):
            print(f"    弃用 {name} 的 {cnt} 条 → 采用 {canon}")
    if NOTES:
        print(f"\n落在同名多份分析目录上的标注: {len(NOTES)} 段视频")
        for n in NOTES:
            print(f"    {n}")
    if SKIPS:
        print(f"\n配不上骨架、本轮跳过的标注: {len(SKIPS)} 条"
              "(宁可少一条,也不把标注配到别的视频上)")
        by_why = {}
        for s in SKIPS:
            key = re.sub(r"[\d.]+", "N", s["原因"])[:60]
            by_why[key] = by_why.get(key, 0) + 1
        for k, n in sorted(by_why.items(), key=lambda x: -x[1]):
            print(f"    {n:4d} 条: {k}")
        for s in SKIPS:
            print(f"      [{s['来源']}] {s['视频']} 拍{s['拍号'] or '-'} "
                  f"{s['时间']}s {s['技术']} -> {s['原因']}")
    if skipped:
        print("\n用户标注中分类表里没有的说法,本轮跳过(不乱归类):")
        for k, v in sorted(skipped.items(), key=lambda x: -x[1]):
            note = PENDING_CN.get(k, "分类表里没有,需确认归属或补进分类表")
            print(f"    {k}({v}拍): {note}")

    # 防重: 打分表纠正的拍可能已以"文件夹标签"进了自动集(同一拍两个标签)
    # → 特征向量完全相同的自动样本剔除,用户标签获胜
    if len(Xu):
        dup = np.zeros(len(Xa), dtype=bool)
        for xu in Xu:
            eq = np.all(np.isclose(Xa, xu, equal_nan=True), axis=1)
            dup |= eq
        if dup.any():
            print(f"用户标签覆盖自动标签: 剔除 {int(dup.sum())} 个重复自动样本")
            Xa, ya, ga = Xa[~dup], ya[~dup], ga[~dup]

    # 合并(group 现在是内容规范ID字符串,自动/用户两边共用同一套 → 同素材必同组)
    X = np.vstack([Xa, Xu]) if len(Xu) else Xa
    y = np.concatenate([ya, yu]) if len(Xu) else ya
    g = np.concatenate([ga.astype(str), gu.astype(str)]) if len(Xu) else ga.astype(str)
    is_user = np.concatenate([np.zeros(len(ya), bool), np.ones(len(yu), bool)]) \
        if len(Xu) else np.zeros(len(ya), bool)

    from collections import Counter
    if merges:
        y = np.array([merges.get(v, v) for v in y])
        print("\n已合并类别: " + ", ".join(f"{a}→{b}" for a, b in merges.items()))
    cnt = Counter(y)
    # 独立视频数(去重后)才是真正的证据量: 同一段素材连打 60 拍不等于 60 份证据。
    # 反手快攻曾有 76 拍看着够,其实全部来自 1 段视频,留出验证时召回为 0。
    vids = {k: len({g[i] for i in range(len(y)) if y[i] == k}) for k in cnt}
    keep = {k for k, v in cnt.items()
            if v >= args.min_strokes and vids[k] >= args.min_videos} - excluded
    print(f"\n各类样本(需 ≥{args.min_strokes}拍 且 ≥{args.min_videos}个独立视频):")
    for k, v in cnt.most_common():
        if k in excluded:
            mark = "⊘已排除"
        elif k in keep:
            mark = "✅参与"
        elif v < args.min_strokes:
            mark = "✗拍数不足"
        else:
            mark = f"✗只有{vids[k]}段独立素材(拍数够但都是同一段,学不出泛化)"
        u = int(np.sum((y == k) & is_user))
        print(f"    {SLUG2CN.get(k, k):<10}{k:<22}{v:>4}拍/{vids[k]:>2}段"
              f"  (含你标{u})  {mark}")
    if len(keep) < 2:
        sys.exit("参与类别不足2个")
    dropped = [k for k in cnt if k not in keep and k not in excluded]
    if dropped:
        print("\n以上未参与的技术**仍在分类表里**,只是暂时认不了 —— "
              "不是把它们并进别的类,\n是需要更多**不同视频**的素材。"
              f"缺素材的类: {', '.join(SLUG2CN.get(k, k) for k in dropped)}")

    m = np.isin(y, list(keep))
    X, y, g = X[m], y[m], g[m]
    Xi, medians = impute(X)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import accuracy_score

    clf = RandomForestClassifier(n_estimators=300, random_state=0,
                                 class_weight="balanced")
    n_groups = len(np.unique(g))
    nsplit = min(5, n_groups)
    pred = cross_val_predict(clf, Xi, y, groups=g, cv=GroupKFold(nsplit))
    acc = accuracy_score(y, pred)
    proba = cross_val_predict(clf, Xi, y, groups=g, cv=GroupKFold(nsplit),
                              method="predict_proba")
    conf = proba.max(axis=1)

    print(f"\n{'='*56}")
    print("重训结果 vs 旧模型")
    print(f"{'='*56}")
    print("旧模型: 3 类, 跨视频准确率 83.9% "
          "(⚠️该数字按**文件名**分组测得,数据集里有 9 组重复视频,虚高)")
    print(f"新模型: {len(keep)} 类, 跨视频准确率 {acc*100:.1f}% "
          "(按**内容**分组,重复视频已并为同组)")
    base = max(Counter(y).values()) / len(y)
    print(f"参照: 永远猜最大类 = {base*100:.1f}%")
    print(f"新增可识别类: {sorted(keep - {'backhand_push_block','forehand_drive','forehand_loop'})}")

    # 每类召回(看新类靠不靠谱)
    print("\n各类单独准确率(召回):")
    classes = sorted(keep)
    for c in classes:
        idx = y == c
        if idx.sum():
            r = accuracy_score(y[idx], pred[idx])
            tag = "  <-低样本,不可靠" if cnt[c] < 40 else ""
            # 瞎猜的水平随类数变化(2类=50%,3类=33%)。只走完"瞎猜→满分"
            # 这段距离的 30% 以内,就算没学到东西。
            chance = 1.0 / len(classes)
            if r < chance + (1 - chance) * 0.3:
                tag += "  <-离瞎猜太近,不该上线"
            print(f"    {c:<22} {r*100:>5.0f}%  (n={int(idx.sum())}){tag}")

    # 混淆矩阵: 召回低的类到底被认成了什么(决定该不该合并/剔除)
    print("\n混淆矩阵(行=真实, 列=预测, 跨视频交叉验证):")
    short = {c: c.replace("backhand", "bh").replace("forehand", "fh")
             for c in classes}
    hdr = "真实 \\ 预测"
    print(f"{hdr:<20}" + "".join(f"{short[c][:11]:>13}" for c in classes))
    for a in classes:
        idx = y == a
        line = f"{short[a]:<20}"
        for b in classes:
            n = int(np.sum(pred[idx] == b))
            line += f"{n:>13}" if n else f"{'.':>13}"
        print(line)
    print("\n读法: 某行除对角线外有个大数字 = 这两个技术模型分不开。")
    print("      **分不开不等于是同一个技术** —— 不要合并类别去把数字做好看,")
    print("      正确做法是让它输出'不确定'(或给出候选),再补该技术的素材。")

    # ---- 分层评估: 细类分不对,大类分对了没有? ----------------------------
    # 【为什么不合并类】不同技术就是不同技术。模型分不开是模型的局限,
    # 不能反过来宣称"正手攻球和正手拉球是同一个动作"——那是在改动作定义。
    # 正确做法: 分类表原样保留,这里额外报告"大类(正手/反手/发球)对不对"和
    # "正确答案在不在前2名候选里",让产品能诚实地说
    # "这拍是正手类,攻球还是拉球分不清",而不是硬报一个错技术。
    gy = np.array([group_of(v) for v in y])
    gp = np.array([group_of(v) for v in pred])
    print(f"\n分层准确率(不合并类,只是换个粒度看):")
    print(f"    细类(具体技术): {acc*100:.1f}%")
    print(f"    大类(正手/反手/发球): {accuracy_score(gy, gp)*100:.1f}%")
    order = np.argsort(-proba, axis=1)
    cls_arr = np.array(classes)
    top2 = np.array([y[i] in cls_arr[order[i, :2]] for i in range(len(y))])
    top3 = np.array([y[i] in cls_arr[order[i, :3]] for i in range(len(y))])
    print(f"    正确答案在前2名候选里: {top2.mean()*100:.1f}%")
    if len(classes) > 3:
        print(f"    正确答案在前3名候选里: {top3.mean()*100:.1f}%")
    print("  大类明显高于细类 = 模型认得出正手还是反手,但认不准是哪一板;")
    print("  前2名命中率高 = 可以输出'最像A或B'的候选,好过硬报一个。")

    # 产品里真正生效的是"没把握就说不确定"。看不同门槛下:
    # 还敢答多少拍(覆盖率),答了的对多少(答对率)。
    print("\n置信度门槛的取舍(产品里 <门槛 输出'不确定'):")
    print(f"{'门槛':>6}{'敢答比例':>10}{'细类准确率':>12}{'大类准确率':>12}")
    for th in (0.0, 0.5, 0.65, 0.75, 0.85):
        m2 = conf >= th
        if m2.sum() == 0:
            continue
        print(f"{th:>6.2f}{m2.mean()*100:>9.0f}%"
              f"{accuracy_score(y[m2], pred[m2])*100:>11.0f}%"
              f"{accuracy_score(gy[m2], gp[m2])*100:>11.0f}%")
    print("  覆盖率掉太快说明模型对多数拍都没把握;"
          "答对率升不上去说明特征本身分不开。")

    # ---- 产品真正该关心的: 会不会**自信地说错** ---------------------------
    # 弱类的危害不在"认不出",而在"认错了还很自信"——那会给教练假情报。
    # 认不出只要老实说"不确定",危害就小得多。
    for TH in args.report_thresholds:
        print(f"\n每个技术在门槛 {TH} 下的去向(这才是上线该看的表):")
        print(f"{'技术':<12}{'拍数':>5}{'认对':>7}{'说不确定':>9}{'自信判错':>9}  "
              f"自信判错时被认成了什么")
        n_wrong_total = 0
        for c in classes:
            idx = np.where(y == c)[0]
            if not len(idx):
                continue
            sure = conf[idx] >= TH
            right = sure & (pred[idx] == c)
            wrong = sure & (pred[idx] != c)
            n_wrong_total += int(wrong.sum())
            wc = Counter(pred[idx][wrong])
            wtxt = ", ".join(f"{SLUG2CN.get(k, k)}×{v}"
                             for k, v in wc.most_common(2))
            flag = "  ←不安全" if wrong.sum() > max(2, 0.1 * len(idx)) else ""
            print(f"{SLUG2CN.get(c, c):<12}{len(idx):>5}{right.sum():>7}"
                  f"{(~sure).sum():>9}{wrong.sum():>9}  {wtxt}{flag}")
        print(f"  自信判错合计 {n_wrong_total} 拍 "
              f"(占全部 {n_wrong_total/len(y)*100:.1f}%)")
    print("\n  『自信判错』越小越好 —— 认不出不可怕,认错还嘴硬才害人。")
    print("  选门槛的标准不是准确率最高,是**每个技术都安全失败**"
          "(认不出时说不确定,而不是自信地说成别的技术)。")

    if args.save:
        clf.fit(Xi, y)
        import joblib
        import shutil
        import time
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "models", "technique_clf.joblib")
        if os.path.exists(out):     # 新模型未必更好,旧的留一份能回滚
            bak = out.replace(".joblib",
                              f"_备份{time.strftime('%Y%m%d_%H%M')}.joblib")
            shutil.copy2(out, bak)
            print(f"\n旧模型已备份: {bak}")
        cov = {f"{th:.2f}": (round(float((conf >= th).mean()), 3),
                             round(float(accuracy_score(y[conf >= th],
                                                        pred[conf >= th])), 3))
               for th in (0.5, 0.65, 0.75, 0.85) if (conf >= th).any()}
        # 推荐门槛 = 让**每个**技术都安全失败的最低门槛。
        # 实测 0.65 时有 73 拍自信判错(反手快攻 36 拍里错 17),0.75 时降到 15 拍
        # 且每类都在 10% 以内 —— 选它不是因为准确率最高,是因为它不说假话。
        # 在 0.50~0.95 上自己搜,不用 --report-thresholds 那几个点:
        # 那几个点里可能一个安全值都没有,回落到写死的默认值会把不安全的
        # 门槛发上线(5类模型实测要 0.90 才安全,而默认 0.75 时反手快攻
        # 36 拍里 31 拍被自信判成反手推挡)。
        grid = [round(0.50 + 0.05 * i, 2) for i in range(10)]
        rec_th = None
        for th in grid:
            if all(int(((conf[y == c] >= th) & (pred[y == c] != c)).sum())
                   <= max(2, 0.1 * int((y == c).sum())) for c in classes):
                rec_th = th
                break
        if rec_th is None:
            rec_th = grid[-1]
            print(f"\n⚠️ 0.50~0.95 内找不到让每个技术都安全失败的门槛,"
                  f"取最高的 {rec_th}。\n   说明某个技术即使在高置信度下"
                  "也会被整类认错,该技术需要补素材后再上线。")
        else:
            print(f"\n推荐置信度门槛 {rec_th}(最低的'每类都安全失败'门槛)")
        joblib.dump({"model": clf, "features": FEATURE_NAMES,
                     "classes": sorted(keep), "medians": medians,
                     "cv_accuracy": acc,
                     "recommended_conf": rec_th,
                     "recommended_conf_reason":
                         "满足'每个技术自信判错≤10%'的最低门槛;"
                         "低于它会出现整类被自信认成别的技术",
                     "cv_grouping": "内容规范ID(重复视频已合并)",
                     "chance_level": round(float(base), 3),
                     "coverage_accuracy": cov,
                     "merges": merges, "excluded": sorted(excluded),
                     "trained": time.strftime("%Y-%m-%d %H:%M"),
                     "note": "准确率按内容分组测得。此前 83.9% 是按文件名分组、"
                             "数据集含 9 组重复视频时的虚高值,不可比。"}, out)
        print(f"已保存新模型: {out}")
        print(f"  类别: {sorted(keep)}")
        print(f"  跨视频准确率 {acc*100:.1f}% (瞎猜 {base*100:.1f}%)")
    else:
        print("\n(未保存。加 --save 才覆盖正式模型)")


if __name__ == "__main__":
    main()
