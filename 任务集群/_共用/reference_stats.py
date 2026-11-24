#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
参考库统计聚合:把 batch_reference 产出的逐视频分析,按技术动作聚合成统计量,
输出可作为"参考库测量"来源的候选阈值。

流程:
    读 reference_analysis/<子集>/_index.csv(每视频一行,含触球肘角均值)
      → 按文件名关键词归类到技术动作(正手攻球/反手快攻/弧圈/发球/搓球…)
      → 每类聚合: N、触球肘角 均值±标准差、范围
      → 输出候选阈值(均值±1.5σ 作为区间),标 来源=参考库测量-待校准

⚠️ 诚实边界:
    - 这些是"单机位 2D 画面内角度"的统计,视角不同的视频之间不可直接混合。
      本工具会把不同视角(侧面/后方/正面…)分开统计,不硬凑。
    - 样本量小(每类可能就几个视频)时,统计量不稳定,只能当"心里有谱",
      不能当定论。输出会标注样本量,N<5 的打上"样本偏少"警告。
    - 正式阈值仍需我方多机位标定 + 教练确认。

用法:
    python reference_stats.py DATA_ROOT + "/reference_analysis\\wang_all"
        [--out 汇总.csv]
"""

import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from paths import DATA_ROOT

# 技术动作关键词 → 归类(顺序敏感:先匹配更具体的)
TECH_RULES = [
    ("正手前冲弧圈", ["前冲弧圈"]),
    ("正手高吊弧圈", ["高吊弧圈"]),
    ("正手弧圈球", ["正手", "弧圈"]),
    ("反手弧圈球", ["反手", "弧圈"]),
    ("正手拉球", ["正手拉", "拉球", "拉攻"]),
    ("侧身正手攻", ["侧身"]),
    ("正手滑板攻", ["滑板"]),
    ("正手扣杀", ["正手", "扣杀"]),
    ("反手扣杀", ["反手", "扣杀"]),
    ("正手快攻", ["正手", "快攻"]),
    ("反手快攻", ["反手", "快攻"]),
    ("反手快拨", ["快拨"]),
    ("反手远攻", ["反手", "远攻"]),
    ("正手攻球", ["正手攻", "正手快攻"]),
    ("反手推挡", ["反手推挡", "推挡", "反手快攻"]),
    ("正手快搓", ["正手", "搓"]),
    ("反手慢搓", ["反手", "搓"]),
    ("正手发球", ["正手", "发球"]),
    ("反手发球", ["反手", "发球"]),
    ("左推右攻", ["左推右攻"]),
]

# 视角关键词(单机位视角不同不能混统)
VIEW_RULES = [("侧面", ["侧面"]), ("后方", ["后方", "背面"]),
              ("正侧面", ["正侧面"]), ("正面", ["正面"]), ("特写", ["特写"]),
              ("全景", ["全景"])]


def classify(name, rules, default="其他"):
    for label, kws in rules:
        if all(kw in name for kw in kws) or any(kw == name for kw in kws):
            # 需全部关键词命中(and)——对多词规则更精确
            if all(kw in name for kw in kws):
                return label
    for label, kws in rules:
        if any(kw in name for kw in kws):
            return label
    return default


def load_index(subset_dir):
    rows = []
    # 用 set 去重文件路径: `**` 递归通配会匹配到顶层 _index.csv,
    # 若再显式加一次会导致每行被读两遍(N 翻倍、std 假性为 0)。
    idx_files = set(glob.glob(os.path.join(subset_dir, "**", "_index.csv"),
                              recursive=True))
    idx_files.add(os.path.join(subset_dir, "_index.csv"))
    for idx in sorted(idx_files):
        if not os.path.exists(idx):
            continue
        with open(idx, encoding="utf-8-sig") as f:
            rows.extend(list(csv.DictReader(f)))
    if not rows:
        rows = reconstruct_index(subset_dir)
    return rows


def reconstruct_index(subset_dir):
    """index 缺失时(批处理中断)的兜底: 扫每视频 *_angles.csv 现算触球肘角。"""
    import numpy as np
    from scipy.signal import find_peaks
    rows = []
    for csv_path in glob.glob(os.path.join(subset_dir, "*", "*_angles.csv")):
        cols = {}
        with open(csv_path, encoding="utf-8-sig") as f:
            data = list(csv.DictReader(f))
        if not data:
            continue
        for k in data[0]:
            vals = []
            for r in data:
                try:
                    vals.append(float(r[k]))
                except (ValueError, TypeError):
                    vals.append(np.nan)
            cols[k] = np.array(vals)
        t = cols.get("time_s")
        fps = 1.0 / np.nanmedian(np.diff(t)) if t is not None and len(t) > 1 else 30.0
        sp = np.nan_to_num(cols.get("wrist_speed_px_s", np.array([])))
        if sp.size < 5:
            continue
        peaks, _ = find_peaks(sp, distance=max(1, int(0.6 * fps)),
                              height=np.nanpercentile(sp, 80))
        elbows = []
        for p in peaks:
            seg = cols["elbow_interior_deg"][max(0, p - 2): p + 3]
            seg = seg[~np.isnan(seg)]
            if seg.size:
                elbows.append(float(seg.mean()))
        if elbows:
            rows.append({"原文件名": os.path.basename(os.path.dirname(csv_path)),
                         "触球肘角均值": round(float(np.mean(elbows)), 1)})
    if rows:
        print(f"[兜底] _index.csv 缺失,已从 {len(rows)} 个视频的角度CSV重建统计。")
    return rows


def parse_english_view(name):
    """从英文数据集名 `source__view__NNN.mp4` 解析视角。无则 None。"""
    m = re.findall(r"__([a-z_]+)__", name)
    en2cn = {"side": "侧面", "back": "后方", "front_side": "正侧面",
             "front": "正面", "closeup": "特写", "wide": "全景"}
    for token in m:
        if token in en2cn:
            return en2cn[token]
    return None


def main():
    ap = argparse.ArgumentParser(description="参考库统计聚合")
    ap.add_argument("subset_dir", help="reference_analysis 下的子集目录")
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default=None,
                    help="强制指定技术名(用于英文数据集目录,文件名不含技术词时)")
    args = ap.parse_args()

    rows = load_index(args.subset_dir)
    if not rows:
        print(f"[错误] {args.subset_dir} 下没找到 _index.csv。先跑 batch_reference。")
        return

    # 按 (技术, 视角) 分组收集触球肘角
    groups = defaultdict(list)
    for r in rows:
        name = r.get("原文件名", "")
        if r.get("错误"):
            continue
        val = r.get("触球肘角均值", "")
        try:
            val = float(val)
        except (ValueError, TypeError):
            continue
        # 技术: 优先 --label(英文数据集);否则从中文文件名判定
        tech = args.label or classify(name, TECH_RULES)
        # 视角: 先试英文数据集命名,再试中文关键词
        view = parse_english_view(name) or classify(name, VIEW_RULES,
                                                     default="未标视角")
        groups[(tech, view)].append(val)

    print("=" * 72)
    print("参考库触球肘角统计(单机位 2D 画面内角度,按技术×视角分组)")
    print("=" * 72)
    out_rows = []
    for (tech, view), vals in sorted(groups.items()):
        arr = np.array(vals)
        n = len(arr)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if n > 1 else 0.0
        print(f"\n{tech} / {view}  (N={n})")
        if n == 1:
            print(f"  触球肘角: {mean:.1f}°  ——【单样本,只是一个示范,不能当标准区间】")
            note = "单样本,仅记录不可当标准,需更多示范"
            lo = hi = round(mean)
        else:
            lo, hi = round(mean - 1.5 * std), round(mean + 1.5 * std)
            warn = " ⚠️样本仍偏少(<5)" if n < 5 else ""
            print(f"  触球肘角: {mean:.1f}° ± {std:.1f}°  "
                  f"范围[{arr.min():.0f}, {arr.max():.0f}]{warn}")
            print(f"  → 候选阈值区间(均值±1.5σ): [{lo}, {hi}]°")
            note = ("样本偏少,仅供参考;" if n < 5 else "") + "视角不同勿混用"
        out_rows.append({
            "技术动作": tech, "视角": view, "样本数": n,
            "触球肘角均值": round(mean, 1), "标准差": round(std, 1),
            "最小": round(float(arr.min()), 1), "最大": round(float(arr.max()), 1),
            "候选下限": lo, "候选上限": hi,
            "来源": "参考库测量-待校准", "备注": note,
        })

    out = args.out or os.path.join(args.subset_dir, "_technique_stats.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\n汇总已存: {out}")
    print("\n提示:这些是候选值,填入阈值登记表时来源标『参考库测量-待校准』、"
          "重要程度先给『参考』,待多机位校准+教练确认后再升级。")


if __name__ == "__main__":
    main()
