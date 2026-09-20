#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用人工标注重算"标准动作基准"——只拿标了**规范**的挥拍算。

为什么要重算:
    原来的 `_technique_stats.csv` 是按**文件夹归类**算的:某个视频被归到
    forehand_drive 目录,它全部挥拍就都进了正手攻球的基准。可那些视频里
    既有打得好的也有打得差的,等于用"好坏混合"的分布当"标准"。
    现在有了逐拍的技术 + 规范性标注,基准可以只用**标了规范的拍**来算,
    这才是"标准动作长什么样"的正确定义。

同时解决 backhand_drive 的基准荒:
    反手攻球此前只有 1 个参考样本(σ=0),做不了任何判定;
    本次标注给了它 70+ 拍,基准终于建得起来。

输出:
    reference_analysis\\<技术>\\_technique_stats_labeled.csv
    (列与 _technique_stats.csv 一致,classify_strokes.load_baseline 优先读它)

诚实边界:
    - 仍是单机位 2D 画面内角度,**按视角分开统计**,跨视角不可混用。
    - 本轮标注是"整段视频级"的(一个文件夹名管一整段),不是逐拍复核,
      所以"规范"的含义是"这段整体打得规范",个别拍可能仍有瑕疵。
    - 样本 <3 的组不输出(单样本没有离散度,给不出容差)。

用法:
    python baseline_from_labels.py            # 重算并写入
    python baseline_from_labels.py --dry-run  # 只看结果
"""

import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from stroke_features import extract_strokes  # noqa: E402
from retrain_with_labels import CN2SLUG, read_any, parse_sec  # noqa: E402
from video_dedup import canonical_id, confirmed_duplicate  # noqa: E402
from excluded_videos import is_excluded  # noqa: E402

RA = P.under("reference_analysis")
SCORING_SHEET = P.under("待打分", "打分表.csv")
MIN_N = 3
EN2CN_VIEW = {"side": "侧面", "back": "后方", "front_side": "正侧面",
              "front": "正面", "closeup": "特写", "wide": "全景"}
COLS = ["技术动作", "视角", "样本数", "视频数", "触球肘角均值", "标准差",
        "拍间标准差", "视频间标准差", "最小", "最大",
        "候选下限", "候选上限", "来源", "备注"]
MIN_VIDEOS = 3      # 至少几个不同视频才敢当基准
MIN_STROKES = 8


def parse_view(name):
    for tok in name.split("__")[1:]:
        if tok in EN2CN_VIEW:
            return EN2CN_VIEW[tok]
    return "未标视角"


def find_video_dir(video, subset_hint=None):
    """视频名 → 某个含 *_angles.csv 的分析目录(视频常被链到多个技术子集)。"""
    cands = []
    if subset_hint:
        cands.append(os.path.join(RA, subset_hint, video))
    cands += [d for d in glob.glob(os.path.join(RA, "*", video))]
    for d in cands:
        if os.path.isdir(d) and glob.glob(os.path.join(d, "*_angles.csv")):
            return d
    return None


def harvest():
    """所有标注源 → [{video, subset, idx, sec, slug, ok}]。只保留技术可映射的。"""
    out = []
    srcs = [(None, SCORING_SHEET)]
    srcs += [(s, os.path.join(RA, s, "_label_queue.csv"))
             for s in ("matches", "students")]
    for sub, path in srcs:
        for r in read_any(path):
            cn = (r.get("动作类型") or "").strip()
            slug = CN2SLUG.get(cn)
            if not slug:
                continue
            video = (r.get("视频文件名") or "").strip()
            if not video:
                continue
            idx = (r.get("关键帧#") or "").strip()
            out.append({
                "video": video,
                "subset": sub or (r.get("所属子集") or "").strip() or None,
                "idx": int(idx) if idx.isdigit() else None,
                "sec": parse_sec(r.get("时间点(分:秒)", "")),
                "slug": slug,
                "ok": (r.get("动作是否规范") or "").strip() in ("y", "Y", "规范"),
            })
    return out


def main():
    ap = argparse.ArgumentParser(description="用人工标注重算技术基准")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--include-all", action="store_true",
                    help="连标为不规范的拍也算进基准(默认只用规范的)")
    args = ap.parse_args()

    labels = harvest()
    print("=" * 74)
    print("用人工标注重算标准动作基准")
    print("=" * 74)
    print(f"可用标注 {len(labels)} 拍 "
          f"(其中标规范 {sum(l['ok'] for l in labels)} 拍)")
    if not args.include_all:
        labels = [l for l in labels if l["ok"]]
        print("只用标了『规范』的拍建基准 —— 基准的定义就是'标准动作长什么样'。")

    # 逐视频取触球肘角
    by_video = defaultdict(list)
    for l in labels:
        by_video[(l["subset"], l["video"])].append(l)

    groups = defaultdict(list)
    n_hit = n_miss = n_dup = 0
    novid = []
    for (sub, video), items in sorted(by_video.items()):
        if is_excluded(video):
            continue          # 素材层面不可用,见 excluded_videos.py
        # 只跳过**指纹证实**是同一份字节的副本 —— 那种情况下计两次会让 σ
        # 假性变小。判不了的留着:拿没验证的重复判定删数据,已经错过一次
        # (2026-09-20 查出 9 组断言里 2 组是错的,见 video_dedup.py)
        if confirmed_duplicate(sub, video):
            n_dup += len(items)
            continue
        vd = find_video_dir(video, sub)
        if not vd:
            novid.append(video)
            n_miss += len(items)
            continue
        ac = glob.glob(os.path.join(vd, "*_angles.csv"))[0]
        bc = os.path.join(vd, f"{video}_ball.csv")
        try:
            X, times, _fps = extract_strokes(ac,
                                             bc if os.path.exists(bc) else None)
        except Exception as e:
            print(f"  [跳过] {video}: {e}")
            n_miss += len(items)
            continue
        if len(X) == 0:
            n_miss += len(items)
            continue
        view = parse_view(video)
        for l in items:
            k = None
            # 优先按关键帧序号对位(打分表的序号就是检出顺序)
            if l["idx"] and 1 <= l["idx"] <= len(X):
                k = l["idx"] - 1
                if l["sec"] is not None and abs(times[k] - l["sec"]) > 1.5:
                    k = None            # 序号对不上时间 → 改用时间就近
            if k is None and l["sec"] is not None:
                j = int(np.argmin(np.abs(times - l["sec"])))
                k = j if abs(times[j] - l["sec"]) <= 1.5 else None
            if k is None:
                n_miss += 1
                continue
            el = X[k, 0]                # elbow_contact
            if np.isnan(el):
                n_miss += 1
                continue
            groups[(l["slug"], view)].append((video, float(el)))
            n_hit += 1

    print(f"成功取到触球肘角 {n_hit} 拍,失败 {n_miss} 拍"
          + (f",重复素材副本跳过 {n_dup} 拍" if n_dup else "")
          + (f";{len(novid)} 个视频找不到分析结果" if novid else ""))

    # 汇总并写文件
    #
    # 为什么要按"视频数"而不只看"拍数":
    #   反手攻球 侧面 有 62 拍、σ 只有 3.4° —— 看着精度极高,可这 62 拍全来自
    #   2 个视频。同一机位下同一个人连打 30 拍当然像,这个 σ 描述的是
    #   "同一台相机的重复性",不是"换个人换台相机还准不准"。
    #   判一个**新视频**时真正要面对的不确定度是**视频之间**的差异,
    #   所以容差取 拍间σ 与 视频间σ 的较大者,并要求至少 3 个视频。
    print("\n" + "-" * 76)
    print(f"{'技术':<21}{'视角':<7}{'拍数':>5}{'视频':>5}{'触球肘角':>9}"
          f"{'拍间σ':>7}{'视频间σ':>8}  可用性")
    print("-" * 76)
    out_rows = defaultdict(list)
    for (slug, view), pairs in sorted(groups.items()):
        arr = np.array([v for _, v in pairs], float)
        # 按**内容规范ID**归并: 数据集里有 9 组内容相同、文件名不同的视频,
        # 按文件名数会把同一段素材当成多个独立证据(反手攻球的"2个视频"其实是
        # 同一段),基准精度看着高实则无据。
        vids = defaultdict(list)
        for name, v in pairs:
            vids[canonical_id(name)].append(v)
        n, nv = len(arr), len(vids)
        mean = float(arr.mean())
        sd_in = float(arr.std(ddof=1)) if n > 1 else 0.0
        vmeans = np.array([np.mean(v) for v in vids.values()], float)
        sd_bt = float(vmeans.std(ddof=1)) if nv > 1 else float("nan")
        std = max(sd_in, sd_bt) if nv > 1 else sd_in

        reasons = []
        if nv < MIN_VIDEOS:
            reasons.append(f"视频数<{MIN_VIDEOS}")
        if n < MIN_STROKES:
            reasons.append(f"拍数<{MIN_STROKES}")
        if std > 25:
            reasons.append("σ>25°(该视角几何失真)")
        usable = not reasons
        bt = f"{sd_bt:>8.1f}" if nv > 1 else f"{'—':>8}"
        print(f"{slug:<21}{view:<7}{n:>5}{nv:>5}{mean:>9.1f}{sd_in:>7.1f}{bt}  "
              + ("✅ 可用" if usable else "✗ " + "、".join(reasons)))
        if not usable and (nv < MIN_VIDEOS or n < MIN_STROKES):
            continue        # 样本结构就不够,连记录都不记,免得被误用
        out_rows[slug].append({
            "技术动作": slug, "视角": view, "样本数": n, "视频数": nv,
            "触球肘角均值": round(mean, 1), "标准差": round(std, 1),
            "拍间标准差": round(sd_in, 1),
            "视频间标准差": round(sd_bt, 1) if nv > 1 else "",
            "最小": round(float(arr.min()), 1), "最大": round(float(arr.max()), 1),
            "候选下限": round(mean - 1.5 * std), "候选上限": round(mean + 1.5 * std),
            "来源": "人工标注-规范拍",
            "备注": ("σ>25°该视角不可用;" if std > 25 else "")
                    + f"容差取拍间σ与视频间σ的较大者;"
                    + "整段视频级标注,视角不同勿混用",
        })

    if args.dry_run:
        print("\n(--dry-run,未写文件)")
        return
    print()
    for slug, rows in sorted(out_rows.items()):
        d = os.path.join(RA, slug)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "_technique_stats_labeled.csv")
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
        print(f"已写: {p}  ({len(rows)} 个视角)")
    print("\nclassify_strokes.load_baseline 会优先读这些文件"
          "(读不到才退回按文件夹归类的旧基准)。")


if __name__ == "__main__":
    main()
