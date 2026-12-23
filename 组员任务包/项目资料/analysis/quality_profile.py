#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
动作规范性"偏差画像"——回答两个问题:
    ① 这一拍规不规范?
    ② 不规范的话,**错在哪里**(用教练听得懂的话说出来)。

与之前 compare_to_reference 的区别:
    旧: 只看"触球那一瞬的肘角"一个数 → 只能说"偏伸直/偏屈"。
    新: 一拍拆成 13 个**有教练含义的维度**(引拍幅度、随挥收拍、躯干晃动、
        屈膝高低、发力集中度……),每个维度各自和"标准分布"比,
        偏得最狠的那个维度 = 这一拍的主要毛病。

为什么不是"直接拿人工标签训分类器":
    人工标注目前 181 拍里只有 16 拍标了"不规范",且缺陷名分散在 8 类
    (每类 1~4 个)。这个量训不出监督模型——模型会学会"永远猜规范"就有 91%
    准确率。所以这里先用**无监督偏差画像**(不需要标签就能跑),
    人工标签的用途改为**验证和校准**(见 validate_quality.py)。

诚实边界:
    - 全部来自单机位 2D 画面内角度,视角不同不可混比(实测同动作不同视角
      触球肘角能差一倍)。基准必须同技术 + 同视角。
    - 关键点缺失(膝被球台挡住等)的维度返回 NaN,报告里写"不可测",
      **绝不插值后当结论输出**——那是在编造毛病。
    - 旋转/摩擦类毛病(如"摩擦不够")单机位 2D 测不了,见 DEFECT_MEASURABLE。
"""

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_to_reference import (read_angle_csv, find_contacts, infer_fps,  # noqa: E402
                                  load_ball_hits)

# ---------------------------------------------------------------------------
# 维度定义: key, 中文名, 偏高时的毛病, 偏低时的毛病
#   毛病名为 None = 该方向不算毛病(只是风格差异),不报。
# ---------------------------------------------------------------------------
DIMS = [
    ("contact_elbow", "触球肘角",
     "触球时手臂过伸(击球点偏远,靠甩不靠收前臂)",
     "触球时手臂过屈(击球点离身体太近,发不上力)"),
    ("elbow_rom", "肘部活动幅度",
     "挥拍动作幅度过大(引拍或随挥收不住)",
     "引拍不充分、动作幅度过小(发力距离不够)"),
    ("elbow_start", "引拍时肘角",
     "引拍时手臂过直(没有屈肘蓄力)",
     "引拍时手臂过屈(引拍夹得太紧)"),
    ("elbow_end", "随挥收拍肘角",
     "随挥没收住、手臂甩直(动作没有回收)",
     "随挥收得过死(动作僵硬、没有跟随)"),
    ("contact_shoulder", "触球时肩角",
     "抬肘抬臂过高(肩部动作过大)",
     "手臂夹住身体没打开(肩部动作过小)"),
    ("shoulder_rom", "肩部活动幅度",
     "肩部摆动过大(用大臂抡而非前臂收)",
     "肩部几乎不动(手臂僵硬,只有手腕动)"),
    ("trunk_lean", "躯干前倾",
     "上身前倾过多(压得太低、重心前扑)",
     "上身站得过直(没有前倾迎球)"),
    ("trunk_rom", "躯干转动幅度",
     "上身晃动过大(重心不稳)",
     "身体不转、只用手臂打(没有用腰腿发力)"),
    ("trunk_jitter", "躯干抖动(稳定性)",
     "击球过程中身体明显抖动、重心不稳", None),
    ("knee_angle", "膝角(重心高低)",
     "腿伸得过直、重心过高(没有屈膝)",
     "蹲得过低(重心过低,还原慢)"),
    ("knee_rom", "屈膝/蹬腿幅度",
     "腿部起伏过大(上下起伏影响击球稳定)",
     "几乎不蹬腿(没有下肢发力)"),
    ("speed_peak", "挥拍峰值速度",
     None, "挥拍速度不足(发力不够)"),
    ("accel_spread", "发力集中度",
     "发力不集中,整段匀速推送(不是鞭打式加速)",
     None),
]
DIM_KEYS = [d[0] for d in DIMS]
DIM_CN = {d[0]: d[1] for d in DIMS}

# 固定缺陷词表 → (维度, 方向)。方向 +1 = 该维度偏高时出现这个毛病。
# build_label_batch.py 的 POSTURE_DEFECTS 用的就是这些词,两边必须一致:
# 有了它才能检验"人说的毛病"和"我们量到的偏差"是不是同一件事。
DEFECT_DIM = {
    "触球点过远(手臂过伸)": ("contact_elbow", +1),
    "触球点过近(手臂过屈)": ("contact_elbow", -1),
    "引拍不足": ("elbow_rom", -1),
    "动作幅度过大": ("elbow_rom", +1),
    "随挥不收拍": ("elbow_end", +1),
    "抬肘架臂": ("contact_shoulder", +1),
    "手臂僵硬": ("shoulder_rom", -1),
    "站得过直": ("trunk_lean", -1),
    "弯腰过度": ("trunk_lean", +1),
    "重心过高(不屈膝)": ("knee_angle", +1),
    "重心不稳(晃动)": ("trunk_jitter", +1),
    "不转体(只用手臂)": ("trunk_rom", -1),
    "不蹬腿": ("knee_rom", -1),
    "挥拍速度不足": ("speed_peak", -1),
    "发力不集中": ("accel_spread", +1),
}

# 单机位 2D 能不能测出这个毛病(给人工标注的缺陷词表对表用)
DEFECT_MEASURABLE = {
    "肘部过伸": "contact_elbow", "伸肘过远": "contact_elbow",
    "触球点过远": "contact_elbow", "击球点太近": "contact_elbow",
    "动幅过大": "elbow_rom", "动作过大": "elbow_rom",
    "引拍不足": "elbow_rom", "动作幅度小": "elbow_rom",
    "随挥不足": "elbow_end", "没收拍": "elbow_end",
    "抬肘": "contact_shoulder", "架肘": "contact_shoulder",
    "站立不稳": "trunk_jitter", "重心不稳": "trunk_jitter",
    "身体晃动": "trunk_rom", "不转体": "trunk_rom",
    "站得太直": "trunk_lean", "没有前倾": "trunk_lean",
    "重心过高": "knee_angle", "没屈膝": "knee_angle",
    "不蹬腿": "knee_rom",
    "发力不足": "speed_peak", "挥拍慢": "speed_peak",
    # 以下是人工标注里出现过、但单机位 2D **测不了**的
    "摩擦不够": None,     # 旋转/拍面摩擦 —— 需要拍面朝向,2D 单机位不可测
    "弧线过高": None,     # 属球轨迹(球路),不是身体动作;需球轨迹模块另算
    "决策错误": None,     # 战术选择,与动作规范性无关
    "站位错误": None,     # 需要球台坐标系(单应变换)才能判位置
    "未抛球": None,       # 发球规则违例,需要球轨迹 + 规则判定
}

HALF_WIN_S = 0.5


def _seg(x, a, b):
    s = np.asarray(x[a:b], float)
    return s[~np.isnan(s)]


def _stat(x, a, b, fn, min_n=3):
    s = _seg(x, a, b)
    return float(fn(s)) if s.size >= min_n else np.nan


def extract_quality(angles_csv, ball_csv=None, ball_tol_s=0.3):
    """一个视频 → 每拍一份原始维度值。

    返回 (rows, fps),rows 为 [{"t": 秒, "contact_elbow": .., ...}]。
    ball_csv 存在时只保留有球印证的挥拍(剔除捡球/走动的假挥拍)。
    """
    cols = read_angle_csv(angles_csv)
    fps = infer_fps(cols)
    speed = cols["wrist_speed_px_s"]
    contacts = find_contacts(speed, fps)

    if ball_csv and os.path.exists(ball_csv):
        hits = load_ball_hits(ball_csv)
        if hits is not None and len(hits):
            contacts = [c for c in contacts
                        if np.min(np.abs(hits - c / fps)) <= ball_tol_s]

    el = cols["elbow_interior_deg"]
    sh = cols["shoulder_deg"]
    kn = cols["knee_interior_deg"]
    tr = cols["trunk_lean_deg"]
    n = len(el)
    hw = max(3, int(HALF_WIN_S * fps))

    rows = []
    for c in contacts:
        a, b = max(0, c - hw), min(n, c + hw + 1)
        if b - a < 8:
            continue
        sp = np.nan_to_num(np.asarray(speed[a:b], float))
        sp_pk = float(sp.max()) if sp.size else 0.0
        rows.append({
            "t": round(c / fps, 2),
            "frame": int(c),
            "contact_elbow": _stat(el, max(0, c - 2), c + 3, np.mean, 1),
            "elbow_rom": _rom(el, a, b),
            "elbow_start": _stat(el, a, a + max(3, hw // 3), np.mean),
            "elbow_end": _stat(el, b - max(3, hw // 3), b, np.mean),
            "contact_shoulder": _stat(sh, max(0, c - 2), c + 3, np.mean, 1),
            "shoulder_rom": _rom(sh, a, b),
            "trunk_lean": _stat(tr, a, b, np.mean),
            "trunk_rom": _rom(tr, a, b),
            "trunk_jitter": _jitter(tr, a, b),
            "knee_angle": _stat(kn, a, b, np.mean),
            "knee_rom": _rom(kn, a, b),
            "speed_peak": sp_pk if sp_pk > 0 else np.nan,
            # 发力集中度: 速度超过峰值一半的时长占窗口比例。
            # 小 = 短促鞭打;大 = 全程匀速推。
            "accel_spread": (float((sp > 0.5 * sp_pk).sum()) / len(sp)
                             if sp_pk > 0 else np.nan),
        })
    return rows, fps


def _rom(x, a, b):
    s = _seg(x, a, b)
    return float(s.max() - s.min()) if s.size >= 4 else np.nan


def _jitter(x, a, b):
    """抖动 = 逐帧变化的绝对中位数(慢速大幅转体不算抖,来回哆嗦才算)。"""
    s = np.asarray(x[a:b], float)
    d = np.diff(s)
    d = d[~np.isnan(d)]
    return float(np.median(np.abs(d))) if d.size >= 4 else np.nan


# ---------------------------------------------------------------------------
# 视角(基准必须同视角,否则结论是垃圾)
# ---------------------------------------------------------------------------
KNOWN_VIEWS = ("front_side", "side", "back", "front", "closeup", "wide")


def parse_view(name):
    """从数据集命名 `source__view__NNN_hash` 解析视角。解析不出返回 None。

    为什么必须有: 实测同一个正手攻球,侧面视角触球肘角 56°、正侧面 117°——
    差一倍。跨视角比对会把正常动作判成重度不规范(本模块首测就踩过)。
    """
    parts = str(name).split("__")
    for p in parts[1:]:
        p = p.strip().lower()
        if p in KNOWN_VIEWS:
            return p
    return None


def collect_rows(technique_dir, view=None, exclude=None):
    """收集某技术目录下(可限定视角)所有视频的逐拍维度值。

    exclude: 要排除的视频目录名(评一个视频时把它自己从基准里剔除,
             否则"自己和含自己的分布比"会低估偏差)。
    返回 (rows, 参与视频数)。
    """
    import glob
    rows, n_vid = [], 0
    for vd in sorted(glob.glob(os.path.join(technique_dir, "*"))):
        if not os.path.isdir(vd):
            continue
        name = os.path.basename(vd.rstrip("\\/"))
        if exclude and name == exclude:
            continue
        if view is not None and parse_view(name) != view:
            continue
        r = _load_rows_from_dir(vd)
        if r:
            rows.extend(r)
            n_vid += 1
    return rows, n_vid


def build_baseline(rows, min_n=8):
    """一批"标准动作"挥拍 → 每维度的稳健中心与离散度。

    用中位数 + MAD 而不是均值 + 标准差: 参考库里混进个别不规范动作时,
    中位数/MAD 不会被带跑偏(均值会)。
    返回 {dim: {"center":..,"scale":..,"n":..}},样本不足的维度不入表。
    """
    base = {}
    for k in DIM_KEYS:
        v = np.array([r[k] for r in rows if r.get(k) is not None], float)
        v = v[~np.isnan(v)]
        if len(v) < min_n:
            continue
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med))) * 1.4826
        if mad < 1e-6:  # 全同值 → 退回标准差,再兜底给个小正数
            mad = float(np.std(v)) or 1.0
        base[k] = {"center": round(med, 3), "scale": round(mad, 3),
                   "n": int(len(v))}
    return base


def z_profile(row, baseline):
    """一拍 → {dim: z}。基准缺该维 / 该维 NaN → 不出现在结果里(不编造)。"""
    z = {}
    for k, b in baseline.items():
        v = row.get(k)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        z[k] = (v - b["center"]) / b["scale"]
    return z


def name_defects(z, thresh=2.0, top=3):
    """z 画像 → 教练语言的毛病列表,偏得最狠的排前面。

    thresh=2.0: 偏离标准分布 2 个稳健标准差以上才算毛病
    (正态下约 5% 的正常动作会被误判,这是可接受的提醒率)。
    """
    out = []
    for k, _cn, hi_name, lo_name in DIMS:
        if k not in z:
            continue
        zv = z[k]
        if zv >= thresh and hi_name:
            out.append({"dim": k, "z": round(zv, 2), "defect": hi_name})
        elif zv <= -thresh and lo_name:
            out.append({"dim": k, "z": round(zv, 2), "defect": lo_name})
    out.sort(key=lambda d: -abs(d["z"]))
    return out[:top]


def judge_stroke(row, baseline, thresh=2.0):
    """一拍的完整判定。"""
    z = z_profile(row, baseline)
    defects = name_defects(z, thresh)
    covered = len(z)
    missing = [DIM_CN[k] for k in baseline if k not in z]
    return {
        "t": row["t"],
        "z": {k: round(v, 2) for k, v in z.items()},
        "defects": defects,
        "verdict": "不规范" if defects else "规范",
        "max_abs_z": round(max((abs(v) for v in z.values()), default=0.0), 2),
        "dims_used": covered,
        "dims_missing": missing,
    }


# ---------------------------------------------------------------------------
# 命令行: 给一个视频出偏差画像
# ---------------------------------------------------------------------------
def _load_rows_from_dir(video_dir):
    import glob
    ac = glob.glob(os.path.join(video_dir, "*_angles.csv"))
    if not ac:
        return None
    name = os.path.basename(video_dir.rstrip("\\/"))
    bc = os.path.join(video_dir, f"{name}_ball.csv")
    return extract_quality(ac[0], bc if os.path.exists(bc) else None)[0]


def main():
    import argparse
    import glob
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="动作规范性偏差画像")
    ap.add_argument("--video-dir", required=True,
                    help="reference_analysis 下某个视频的分析目录")
    ap.add_argument("--baseline-dir", default=None,
                    help="基准技术目录(如 .../reference_analysis/forehand_drive);"
                         "缺省时用被测视频自身分布当基准(只能查'组内异常拍')")
    ap.add_argument("--view", default=None,
                    help="视角(side/back/front_side/front);缺省从被测视频名解析")
    ap.add_argument("--thresh", type=float, default=2.0)
    args = ap.parse_args()

    rows = _load_rows_from_dir(args.video_dir)
    if not rows:
        sys.exit(f"[错误] {args.video_dir} 下没有 *_angles.csv")

    me = os.path.basename(args.video_dir.rstrip("\\/"))
    if args.baseline_dir:
        view = args.view or parse_view(me)
        if view is None:
            sys.exit(f"[拒绝比对] 被测视频 {me} 的拍摄视角无法从文件名解析。\n"
                     "  单机位 2D 角度强依赖视角(同动作侧面 56° / 正侧面 117°),\n"
                     "  跨视角比对会把正常动作判成重度不规范。\n"
                     "  请用 --view side|back|front_side|front 指定实际视角。")
        ref_rows, n_vid = collect_rows(args.baseline_dir, view, exclude=me)
        if n_vid == 0:
            sys.exit(f"[拒绝比对] 基准库里没有 {view} 视角的同技术视频,无法建基准。")
        src = (f"{os.path.basename(args.baseline_dir)} / 视角={view} "
               f"({n_vid}个视频 {len(ref_rows)}拍,已剔除被测视频自身)")
    else:
        ref_rows = rows
        src = "被测视频自身(只能找组内异常拍,不是标准动作基准)"

    baseline = build_baseline(ref_rows)
    if not baseline:
        sys.exit("[错误] 基准样本不足(每维至少 8 拍)")

    print("=" * 70)
    print("动作规范性偏差画像")
    print("=" * 70)
    print(f"被测: {os.path.basename(args.video_dir)}  共 {len(rows)} 拍")
    print(f"基准: {src}")
    print(f"可用维度 {len(baseline)}/{len(DIM_KEYS)}: "
          f"{', '.join(DIM_CN[k] for k in baseline)}")
    miss = [DIM_CN[k] for k in DIM_KEYS if k not in baseline]
    if miss:
        print(f"缺失维度(关键点被遮挡/样本不足,本次不判): {', '.join(miss)}")
    print("-" * 70)

    judged = [judge_stroke(r, baseline, args.thresh) for r in rows]
    bad = [j for j in judged if j["defects"]]
    print(f"判定: 规范 {len(judged)-len(bad)} 拍, 有问题 {len(bad)} 拍\n")

    from collections import Counter
    cnt = Counter(d["defect"] for j in bad for d in j["defects"])
    if cnt:
        print("【这名选手的主要毛病】(按出现次数)")
        for name, c in cnt.most_common(6):
            print(f"  ×{c:<3} {name}")
    print(f"\n【最需要看的 {min(6, len(bad))} 拍】")
    for j in sorted(bad, key=lambda x: -x["max_abs_z"])[:6]:
        head = f"  t={j['t']:6.1f}s  "
        print(head + f"主要问题: {j['defects'][0]['defect']} "
                     f"(偏离 {j['defects'][0]['z']:+.1f}σ)")
        for d in j["defects"][1:]:
            print(" " * len(head) + f"兼有: {d['defect']} ({d['z']:+.1f}σ)")
    print("-" * 70)
    print("说明: 单机位 2D,基准与被测须同视角;σ 为稳健标准差(MAD)。")
    print("      本判定是'与标准分布的偏离',不是教练最终结论。")


if __name__ == "__main__":
    main()
