#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成"下一批人工标注"——专门修掉现有标注的三个致命毛病。

validate_quality.py 实测发现(2026-08-29):
    毛病① 不规范样本只有 16 个,其中 15 个来自比赛转播、7 个来自同一个视频。
          → 全局统计分开的其实是"视频差异"(机位远近),不是动作好坏。
    毛病② 16 个缺陷名里 12 个是单机位姿态**根本测不了**的
          (未抛球/弧线过高/摩擦不够/决策错误/站位错误…),
          它们混在同一个"是否规范"里,把标签变成了模型学不了的东西。
    毛病③ 旧打分表把"模型识别""系统评判"印在标注人眼前 → 锚定效应,
          人会跟着系统走,标出来的标签就没法再用来验证系统。

本脚本的对策:
    ① 只从**近景训练视频**取样(姿态可靠),不取比赛转播;
       每个视频既取"偏差大"的拍也取"随机对照"的拍,打乱后混排
       → 同一视频内部同时有正负样本,可做"视频内配对"检验。
    ② 表格把问题**拆成两列**:
         身体动作是否规范 —— 只看身体姿态,这一列才喂模型
         非姿态问题       —— 球路/旋转/战术/步法/发球违例,单独记,不污染上一列
       缺陷名改成固定词表(见同目录 缺陷词表.txt),不再自由填写。
    ③ 表里**不写**模型识别与系统评判,消除锚定。
    ④ 混入若干"教练示范"拍(不标记出来)当质控锚点:
       如果这些也被标成不规范,说明标注尺度需要先和教练对齐。

用法:
    python build_label_batch.py                    # 生成标注批次(不出图,快)
    python build_label_batch.py --keyframes        # 顺带导出关键帧截图(慢)
    python build_label_batch.py --n 120 --seed 1   # 指定批量大小
"""

import argparse
import csv
import glob
import os
import random
import sys
from collections import Counter

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from quality_profile import build_baseline, extract_quality, z_profile  # noqa: E402

RA = P.under("reference_analysis")
OUT = P.LABEL_BATCH

# 姿态可靠的近景训练素材(比赛转播 matches 明确排除: 远景+域漂移,姿态最不可靠)
SOURCE_SUBSETS = ["students", "forehand_drive", "backhand_push_block",
                  "forehand_loop", "lessons"]
ANCHOR_SUBSET = "wang_all"        # 教练/教师示范 = 质控锚点

# 固定缺陷词表 —— 姿态类(单机位 2D 能测,这些才喂模型)
POSTURE_DEFECTS = [
    ("触球点过远(手臂过伸)", "触球时手臂几乎伸直,球在身体外侧太远"),
    ("触球点过近(手臂过屈)", "球贴着身体打,手臂夹住,发不上力"),
    ("引拍不足", "向后引拍幅度太小,没有蓄力距离"),
    ("动作幅度过大", "引拍或随挥过大,收不住"),
    ("随挥不收拍", "打完手臂甩出去,没有回收还原"),
    ("抬肘架臂", "肘部抬得过高,用大臂抡"),
    ("手臂僵硬", "肩肘几乎不动,只靠手腕"),
    ("站得过直", "上身没有前倾迎球"),
    ("弯腰过度", "上身压得过低,重心前扑"),
    ("重心过高(不屈膝)", "两腿基本伸直,没有屈膝"),
    ("重心不稳(晃动)", "击球过程中身体明显晃/抖"),
    ("不转体(只用手臂)", "腰髋不转,纯手臂发力"),
    ("不蹬腿", "下肢没有参与发力"),
    ("挥拍速度不足", "整体挥拍偏慢,发力不够"),
    ("发力不集中", "全程匀速推送,不是短促加速"),
]
# 非姿态问题 —— 单机位身体姿态测不了,单独一列记录,不进"是否规范"
NON_POSTURE = [
    "球路-弧线过高", "球路-弧线过低", "球路-下网", "球路-出界",
    "旋转-摩擦不够", "旋转-转不转判断错",
    "战术-决策错误", "战术-落点选择差",
    "步法-移动过慢", "步法-站位错误", "步法-没有还原",
    "发球-未抛球", "发球-遮挡",
]

COLS = ["视频文件名", "时间点(分:秒)", "拍号", "关键帧图",
        "身体动作是否规范", "主要姿态缺陷", "次要姿态缺陷",
        "非姿态问题", "备注"]
FILL_COLS = COLS[4:]   # 人工填写的列(重跑时要继承)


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


def link_source_videos(batch):
    """把用到的源视频硬链进批次目录 —— 说明书让用户"打开同名视频拖到时间点",
    文件夹里就得真有那个视频。硬链不占额外磁盘(E盘只剩约10GB)。"""
    import make_scoring_package as msp
    out = os.path.join(OUT, "视频")
    os.makedirs(out, exist_ok=True)
    n_ok = n_miss = 0
    for sub, vid in sorted({(b["subset"], b["video"]) for b in batch}):
        src = msp.resolve_source(sub, vid)
        if not src:
            n_miss += 1
            continue
        dst = os.path.join(out, vid + os.path.splitext(src)[1].lower())
        if os.path.exists(dst):
            n_ok += 1
            continue
        try:
            os.link(src, dst)
            n_ok += 1
        except OSError:      # 跨盘/权限 → 退回复制会吃满磁盘,宁可跳过
            n_miss += 1
    print(f"源视频硬链接: {n_ok} 个已就位于 {out}"
          + (f",{n_miss} 个找不到源文件" if n_miss else ""))


def load_video_rows(vd):
    name = os.path.basename(vd.rstrip("\\/"))
    ac = glob.glob(os.path.join(vd, "*_angles.csv"))
    if not ac:
        return name, []
    bc = os.path.join(vd, f"{name}_ball.csv")
    try:
        rows, _ = extract_quality(ac[0], bc if os.path.exists(bc) else None)
    except Exception as e:
        print(f"  [跳过] {name}: {e}")
        return name, []
    return name, rows


def score_video(rows):
    """视频内基准 → 每拍最大偏差。基准建不起来(拍数<6)返回 None。"""
    base = build_baseline(rows, min_n=6)
    if not base:
        return None
    out = []
    for r in rows:
        z = z_profile(r, base)
        out.append(max((abs(v) for v in z.values()), default=0.0) if z else 0.0)
    return out


def pick_from_video(rows, scores, n_flagged, n_control, rng):
    """偏差最大的 n_flagged 拍 + 其余里随机 n_control 拍。

    为什么要随机对照: 只标"系统觉得可疑"的拍,标出来的数据是有偏的——
    永远不知道系统漏掉了多少(假阴性),也无法估计真实不规范率。
    """
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    flagged = order[:n_flagged]
    rest = order[n_flagged:]
    control = rng.sample(rest, min(n_control, len(rest))) if rest else []
    return ([(i, "偏差大") for i in flagged]
            + [(i, "随机对照") for i in control])


def main():
    ap = argparse.ArgumentParser(description="生成下一批人工标注")
    ap.add_argument("--n", type=int, default=100, help="目标标注拍数")
    ap.add_argument("--flagged", type=int, default=4, help="每视频取几拍偏差大的")
    ap.add_argument("--control", type=int, default=3, help="每视频取几拍随机对照")
    ap.add_argument("--anchors", type=int, default=8,
                    help="混入几拍教练示范作质控锚点(不告诉标注人)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keyframes", action="store_true", help="导出关键帧截图(慢)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(OUT, exist_ok=True)

    # ---- 候选视频 ----------------------------------------------------------
    cands = []
    seen = set()
    for sub in SOURCE_SUBSETS:
        for vd in sorted(glob.glob(os.path.join(RA, sub, "*"))):
            name = os.path.basename(vd)
            if os.path.isdir(vd) and name not in seen:
                seen.add(name)
                cands.append((sub, vd))
    rng.shuffle(cands)
    print("=" * 72)
    print("生成人工标注批次")
    print("=" * 72)
    print(f"候选素材: {len(cands)} 个近景训练视频 "
          f"(来自 {', '.join(SOURCE_SUBSETS)})")
    print("明确排除 matches(比赛转播): 远景 + 域漂移,姿态最不可靠,"
          "\n            旧标注里 15/16 个不规范都出自这里,是上轮验证失败的主因。")

    # ---- 逐视频取样 --------------------------------------------------------
    picked = []
    for sub, vd in cands:
        if len(picked) >= args.n:
            break
        name, rows = load_video_rows(vd)
        if len(rows) < args.flagged + args.control + 2:
            continue
        scores = score_video(rows)
        if scores is None:
            continue
        for i, why in pick_from_video(rows, scores, args.flagged,
                                      args.control, rng):
            picked.append({"subset": sub, "video": name, "idx": i + 1,
                           "t": rows[i]["t"], "why": why,
                           "maxz": round(scores[i], 2), "anchor": False})

    # ---- 质控锚点: 教练示范 -----------------------------------------------
    anchors = []
    adirs = [d for d in sorted(glob.glob(os.path.join(RA, ANCHOR_SUBSET, "*")))
             if os.path.isdir(d)]
    rng.shuffle(adirs)
    for vd in adirs:
        if len(anchors) >= args.anchors:
            break
        name, rows = load_video_rows(vd)
        if len(rows) < 3:
            continue
        for i in rng.sample(range(len(rows)), min(2, len(rows))):
            if len(anchors) >= args.anchors:
                break
            anchors.append({"subset": ANCHOR_SUBSET, "video": name,
                            "idx": i + 1, "t": rows[i]["t"],
                            "why": "质控锚点", "maxz": "", "anchor": True})
    batch = picked + anchors
    rng.shuffle(batch)          # 打乱: 标注人看不出哪条是系统挑的、哪条是锚点

    n_v = len({b["video"] for b in batch})
    print(f"\n本批 {len(batch)} 拍,来自 {n_v} 个视频:")
    print(f"  偏差大   {sum(1 for b in batch if b['why']=='偏差大')} 拍"
          "  (系统认为可疑 → 大概率能标出'不规范',快速补齐负样本)")
    print(f"  随机对照 {sum(1 for b in batch if b['why']=='随机对照')} 拍"
          "  (不看系统意见随机抽 → 用来估真实不规范率、算假阴性)")
    print(f"  质控锚点 {sum(1 for b in batch if b['anchor'])} 拍"
          "  (教练示范,混在里面不标出来)")
    print("  三类已随机打乱混排,表里不写是哪类,避免标注被系统带偏。")

    # ---- 写表(重跑不丢已填标注) -------------------------------------------
    sheet = os.path.join(OUT, "标注表.csv")
    prior = {}
    for r in read_any(sheet):
        key = ((r.get("视频文件名") or "").strip(), (r.get("拍号") or "").strip())
        if key[0] and any((r.get(c) or "").strip() for c in FILL_COLS):
            prior[key] = {c: r.get(c, "") for c in FILL_COLS}
    if prior:
        print(f"\n从现有标注表继承 {len(prior)} 条已填记录(重跑不丢分)")
        import shutil
        try:
            shutil.copy2(sheet, os.path.join(OUT, "标注表_上次备份.csv"))
        except OSError:
            pass
    try:
        f = open(sheet, "w", newline="", encoding="utf-8-sig")
    except PermissionError:
        sheet = os.path.join(OUT, "标注表_新.csv")
        f = open(sheet, "w", newline="", encoding="utf-8-sig")
        print("⚠️ 标注表.csv 被占用(还在 Excel/WPS 里开着?),改写到 标注表_新.csv")
    with f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for b in batch:
            row = {
                "视频文件名": b["video"],
                "时间点(分:秒)": f"{int(b['t']//60):02d}:{int(b['t']%60):02d}",
                "拍号": f"{b['idx']:03d}",
                "关键帧图": f"关键帧/{b['video']}/stroke_{b['idx']:03d}_t{b['t']:.1f}s.jpg",
                "身体动作是否规范": "", "主要姿态缺陷": "", "次要姿态缺陷": "",
                "非姿态问题": "", "备注": "",
            }
            row.update(prior.get((b["video"], f"{b['idx']:03d}"), {}))
            w.writerow(row)
    # 取样台账(标注人别看;验证时用它算偏差-真值关系与假阴性)
    ledger = os.path.join(OUT, "_取样台账.csv")
    with open(ledger, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["视频文件名", "拍号", "时间点秒",
                                          "子集", "抽样类别", "最大偏差σ",
                                          "是否质控锚点"])
        w.writeheader()
        for b in batch:
            w.writerow({"视频文件名": b["video"], "拍号": f"{b['idx']:03d}",
                        "时间点秒": b["t"], "子集": b["subset"],
                        "抽样类别": b["why"], "最大偏差σ": b["maxz"],
                        "是否质控锚点": "是" if b["anchor"] else "否"})

    link_source_videos(batch)
    write_vocab(os.path.join(OUT, "缺陷词表.txt"))
    write_readme(os.path.join(OUT, "标注说明.txt"), len(batch), n_v)
    print(f"\n已生成:\n  {sheet}\n  {os.path.join(OUT, '缺陷词表.txt')}"
          f"\n  {os.path.join(OUT, '标注说明.txt')}\n  {ledger} (标注时别看)")

    if args.keyframes:
        export_all_keyframes(batch, args.device)
    else:
        print("\n(未导出关键帧。加 --keyframes 出截图,慢但标注方便得多)")


def write_vocab(path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("【缺陷词表】填表时**只用下面这些词**,不要自由发挥。\n")
        f.write("同一个毛病每次用同一个词,统计才有意义"
                "(上一轮 16 条缺陷散在 8 个不同写法里,每类只有 1~4 条,\n"
                " 少到任何模型都学不出来)。\n\n")
        f.write("=" * 64 + "\n")
        f.write("一、姿态缺陷 —— 填在『主要姿态缺陷』『次要姿态缺陷』列\n")
        f.write("    (这些是摄像头能从身体姿态直接量出来的,是模型要学的东西)\n")
        f.write("=" * 64 + "\n")
        for name, desc in POSTURE_DEFECTS:
            f.write(f"  {name}\n      {desc}\n")
        f.write("\n" + "=" * 64 + "\n")
        f.write("二、非姿态问题 —— 填在『非姿态问题』列\n")
        f.write("    单机位只看身体关节角度**测不出来**这些,但仍值得记录:\n")
        f.write("    球路要靠球轨迹模块,旋转要拍面朝向(2D 测不了),\n")
        f.write("    站位/落点要球台坐标系,战术属于比赛判断。\n")
        f.write("    ⚠️关键: 这些**不要**影响『身体动作是否规范』那一列的判断。\n")
        f.write("      一拍可以是「身体动作规范 + 战术决策错误」,分开记。\n")
        f.write("=" * 64 + "\n")
        for name in NON_POSTURE:
            f.write(f"  {name}\n")


def write_readme(path, n_rows, n_videos):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"""【本批标注说明】共 {n_rows} 拍,来自 {n_videos} 个视频。

■ 为什么重做一批,而不是接着填旧的打分表
  旧标注已有 181 拍,但实测检验下来**没法用来训模型**,三个原因:
    1) 标了"不规范"的只有 16 拍,其中 15 拍来自比赛转播视频、
       7 拍出自同一个视频 —— 统计上分开的是"哪个视频",不是"动作好坏"。
    2) 那 16 条缺陷里 12 条(未抛球/弧线过高/摩擦不够/决策错误/站位错误…)
       是单机位摄像头**测不出来**的东西。它们和姿态问题混在同一列里,
       模型看着关节角度学"未抛球",当然学不会。
    3) 旧表把系统判断印在你眼前,你会不自觉跟着系统走,
       标出来的结果就不能再拿去验证系统了(循环论证)。

■ 这批表的三处改动
    1) 只取近景训练视频(姿态测得准),不取比赛转播。
    2) 拆成两列:『身体动作是否规范』只看身体;
       球路/旋转/战术/步法的问题一律填到『非姿态问题』列。
    3) 表里不写模型识别、不写系统评判 —— 请按你自己看到的判断。

■ 怎么填(每行都填前 5 列)
  身体动作是否规范 —— 填 y(规范) 或 n(不规范)
      只问一件事: **单看这个人的身体姿态**,这一拍打得规不规范。
      球出界了、判断失误了、旋转不够 —— 那些不在这一列,别因为它们填 n。
      拿不准就填 y 并在备注写"拿不准",不要猜。
  主要姿态缺陷   —— 填 n 时必填,从『缺陷词表.txt』第一部分里挑一个词。
                     一拍最明显的那个毛病填这里。
  次要姿态缺陷   —— 可选,同样从词表里挑。
  非姿态问题     —— 看到球路/旋转/战术/步法的问题填这里
                     (从词表第二部分挑),没有就留空。
                     这一列**不影响**是否规范的判断。
  备注           —— 随意。骨架画错人了、看不清、拿不准,都写在这。

■ 怎么找到这一拍
  关键帧图列给的是截图路径,就在本文件夹的 关键帧\ 里,双击即可。
  想看连续动作: 打开 视频\ 里的同名视频,拖到"时间点"那一秒。
  注意截图上若出现红字 CHECK PERSON,表示骨架可能画在了旁边的人身上,
  这种请对照视频确认,拿不准就在备注里写一句。

■ 标完之后
  存成 CSV,然后跑:
      python analysis\\validate_quality.py --batch
  它会告诉你: 这批新标注能不能把"规范/不规范"分开、
  哪些姿态维度真的有判别力、系统漏判了多少。

■ 关于表里混着的几拍
  本批里混入了少量"已知标准"的示范拍,没有标出来是哪几条。
  这是用来检查标注尺度的 —— 如果这些也被标成不规范,
  说明判断标准需要先和教练对齐,再往下做。请照常按你的判断填。
""")


def export_all_keyframes(batch, device):
    """复用 make_scoring_package 的关键帧导出(带选人指纹校验)。"""
    from collections import defaultdict
    import make_scoring_package as msp
    from rtmlib import BodyWithFeet

    by_vid = defaultdict(list)
    for b in batch:
        by_vid[(b["subset"], b["video"])].append(b)

    print(f"\n导出关键帧({len(batch)} 张,加载姿态模型...)")
    model = BodyWithFeet(mode="balanced", backend="onnxruntime", device=device)
    n_ok = n_suspect = n_novideo = 0
    for (sub, vid), items in sorted(by_vid.items()):
        src = msp.resolve_source(sub, vid)
        if not src:
            n_novideo += 1
            continue
        src = msp.ascii_video(src, vid)
        ac = glob.glob(os.path.join(RA, sub, vid, "*_angles.csv"))
        if not ac:
            continue
        fa = msp.load_frame_angles(ac[0])
        recs = [{"idx": b["idx"], "t": b["t"], "elbow": None, "tech": ""}
                for b in items]
        out_dir = os.path.join(OUT, "关键帧", vid)
        a, b_ = msp.export_keyframes(src, recs, out_dir, model, fa)
        n_ok += a
        n_suspect += b_
    print(f"关键帧导出完成: {n_ok} 张"
          + (f",其中 {n_suspect} 张标了 CHECK PERSON(骨架可能跟错人,"
             "标注时请留意)" if n_suspect else "")
          + (f";{n_novideo} 个视频找不到源文件" if n_novideo else ""))


if __name__ == "__main__":
    main()
