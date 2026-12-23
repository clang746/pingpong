#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
挥拍特征提取(技术识别器与训练器共用)。

从单视频角度CSV(batch_reference 产出)提取"每次挥拍一行"的特征向量:
    以腕速峰为锚点,取 ±0.5s 窗口,统计肘/肩/躯干/膝角度形态 + 速度形态。
特征全部来自 2D 画面内角度——因此识别器学到的是"该技术在常见拍摄视角下的
形态签名",训练数据混合了多个视角,有助于泛化,但完全陌生的视角仍可能失准。
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_to_reference import (read_angle_csv, find_contacts, infer_fps,
                                  load_ball_hits)  # noqa: E402

FEATURE_NAMES = [
    "elbow_contact", "elbow_min", "elbow_max", "elbow_rom", "elbow_mean",
    "elbow_start", "elbow_end",
    "shoulder_contact", "shoulder_rom",
    "trunk_mean", "trunk_rom",
    "knee_mean",
    "speed_peak", "speed_mean", "dur_above_half_s",
]


def _win_stat(series, a, b, fn, default=np.nan):
    seg = series[a:b]
    seg = seg[~np.isnan(seg)]
    return float(fn(seg)) if seg.size else default


# 球文件可信的下限:击球数 ÷ 挥拍数。**低于它就不拿球文件去否决任何挥拍。**
#
# 2026-09-24(任务 18B/19)量出来:37 段有球文件的视频里,16 段的球轨迹
# 几乎是空的(#268 两分钟只检出 2 次击球,#12 只有 1 次),球验证于是把
# 其中 96% 的**真挥拍**当成"没击球"扔掉了 —— 占全部被筛掉的拍的 52%。
# 那是球没检出来,不是挥拍不真;前提不成立时,这道验证删的是好数据。
#
# 门槛怎么来的(按比值从小到大排这 37 段,找断口,不拍脑袋):
#     0.000 x7, 0.013, 0.032, 0.038, 0.062, 0.065, 0.089, 0.110, 0.125, 0.130
#     ——— 跳 0.115 ———
#     0.245, 0.250, 0.274
#     ——— 跳 0.226 ———
#     0.500, 0.507, ...
# 取在**第一个断口**里:正好圈住那 16 段"毫无争议"的(七八拍才检出一次击球)。
# 第二个断口会多拉进 3 段(#13/#9/#7,比值 0.25~0.27),那是"球检出得少"
# 的中间档,方向规划定了**先不动**:等人工逐拍标注在那几段里量出误杀率再说。
# 用比值不用"每秒几次":各视频挥拍节奏不同,比值不受视频长短和节奏影响。
BALL_TRUST_MIN_RATIO = 0.2


def ball_info(ball_csv, n_contacts):
    """球文件的情况 → {有球文件, 击球数, 比值, 可信}。

    可信 = 击球数 ÷ 挥拍数 >= BALL_TRUST_MIN_RATIO。没有球文件时"可信"为 None
    (不是 False —— 没有文件就谈不上信不信,也不做验证)。
    """
    if not ball_csv or not os.path.exists(ball_csv):
        return {"有球文件": False, "击球数": 0, "比值": None, "可信": None,
                "hits": None}
    hits = load_ball_hits(ball_csv)
    n = 0 if hits is None else len(hits)
    ratio = n / max(1, n_contacts)
    return {"有球文件": True, "击球数": n, "比值": round(ratio, 3),
            "可信": ratio >= BALL_TRUST_MIN_RATIO, "hits": hits}


def features_at(cols, c, hw, fps=None):
    """以第 c 帧为锚点、取 ±hw 帧窗口，算这一拍的一行特征。→ list(15) / None

    **从 extract_strokes_ex 里原样抽出来的**（任务-008）：窗口怎么取、14 个统计量
    怎么算，一个字没动，输出逐字节不变（用 5 段视频的前后快照比过）。
    新加的 features_at_time() 也走这里 —— "按标注时刻切的一拍"和"按检出拍切的
    一拍"必须是同一套算法，不然训练样本会因为来源不同而带上系统性差异。

    hw 是**帧数**（= half_win_s × fps）。窗口短于 6 帧返回 None，
    和原来 `if b - a < 6: continue` 等价。fps 不传就从表里推。
    """
    if fps is None:
        fps = infer_fps(cols)
    speed = cols["wrist_speed_px_s"]
    el, sh = cols["elbow_interior_deg"], cols["shoulder_deg"]
    tr, kn = cols["trunk_lean_deg"], cols["knee_interior_deg"]
    n = len(el)
    a, b = max(0, c - hw), min(n, c + hw + 1)
    if b - a < 6:
        return None
    e_min = _win_stat(el, a, b, np.min)
    e_max = _win_stat(el, a, b, np.max)
    sp_pk = _win_stat(speed, a, b, np.max, 0.0)
    seg_sp = np.nan_to_num(speed[a:b])
    return [
        _win_stat(el, max(0, c - 2), c + 3, np.mean),          # elbow_contact
        e_min, e_max,
        (e_max - e_min) if not (np.isnan(e_min) or np.isnan(e_max)) else np.nan,
        _win_stat(el, a, b, np.mean),
        _win_stat(el, a, a + 3, np.mean),                       # elbow_start
        _win_stat(el, b - 3, b, np.mean),                       # elbow_end
        _win_stat(sh, max(0, c - 2), c + 3, np.mean),
        _win_stat(sh, a, b, lambda s: np.max(s) - np.min(s)),
        _win_stat(tr, a, b, np.mean),
        _win_stat(tr, a, b, lambda s: np.max(s) - np.min(s)),
        _win_stat(kn, a, b, np.mean),
        sp_pk,
        float(seg_sp.mean()),
        float((seg_sp > 0.5 * sp_pk).sum() / fps) if sp_pk > 0 else 0.0,
    ]


def features_at_time(angles_csv, t_sec, snap_s=0.25, half_win_s=0.5):
    """按标注时刻切一拍的特征。→ (特征 list/None, 实际用的时刻, 是否吸附到峰)

    组员标了的时刻就是真的一拍（用户 2026-10-29）。系统没检出、或者被球验证
    删了，错的是系统 —— 那就按标注时刻自己切窗口，**绝不拿隔壁那一拍的特征
    去凑**（拿邻拍的动作配这条技术，是错样本）。

    吸附：标注时刻和检出腕速峰的中位数差 0.265 秒，不吸附的话窗口中心和检出拍
    对不齐。所以在 ±snap_s 内找最近的腕速峰当锚点；找不到就用标注时刻本身
    （仍算一拍，只是没对齐到峰）。

    返回的第三项就是"有没有吸附上"，调用方要如实记进样本清单。
    """
    cols = read_angle_csv(angles_csv)
    fps = infer_fps(cols)
    speed = cols["wrist_speed_px_s"]
    contacts = find_contacts(speed, fps)
    c = int(round(t_sec * fps))
    snapped = False
    if len(contacts):
        cf = np.asarray(contacts, dtype=float)
        k = int(np.argmin(np.abs(cf - t_sec * fps)))
        if abs(cf[k] - t_sec * fps) <= snap_s * fps:
            c, snapped = int(cf[k]), True
    feats = features_at(cols, c, int(half_win_s * fps), fps)
    return feats, c / fps, snapped


def extract_strokes_ex(angles_csv, ball_csv=None, half_win_s=0.5,
                       ball_match_tol=0.3):
    """全部检出的挥拍 + 每拍过没过球验证。→ (X, times, fps, ball_ok, info)

    ball_ok[k] 为 True 表示第 k 拍"球验证通过,或者这段根本不做球验证"。
    **需要按标注出处区别对待的调用方用这个**(retrain_with_labels:
    人逐拍看过的标注不过球验证,见任务 19)。其余调用方用 extract_strokes。
    """
    cols = read_angle_csv(angles_csv)
    fps = infer_fps(cols)
    speed = cols["wrist_speed_px_s"]
    contacts = find_contacts(speed, fps)
    info = ball_info(ball_csv, len(contacts))
    hits = info.pop("hits")
    # 做不做球验证:有球文件、且球文件可信才做
    check = bool(info["有球文件"] and info["可信"] and hits is not None and len(hits))
    info["做了球验证"] = check

    hw = int(half_win_s * fps)

    X, times, ok = [], [], []
    for c in contacts:
        feats = features_at(cols, c, hw, fps)
        if feats is None:
            continue
        X.append(feats)
        times.append(c / fps)
        ok.append((not check) or
                  bool(np.min(np.abs(hits - c / fps)) <= ball_match_tol))
    info["挥拍数"] = len(times)
    info["球验证留下"] = int(sum(ok))
    return (np.array(X, dtype=float), np.array(times), fps,
            np.array(ok, dtype=bool), info)


def extract_strokes(angles_csv, ball_csv=None, half_win_s=0.5,
                    ball_match_tol=0.3):
    """返回 (X[n_strokes, n_features], contact_times, fps)。

    有**可信的**球文件时只保留有球击打印证的挥拍(剔除捡球/走动);
    球文件不可信(击球数 ÷ 挥拍数 < BALL_TRUST_MIN_RATIO)时不做球验证 ——
    不拿一个没检出球的文件去否决真挥拍(2026-09-24 改,见上面的门槛说明)。
    """
    X, times, fps, ok, _info = extract_strokes_ex(
        angles_csv, ball_csv, half_win_s, ball_match_tol)
    if len(X) == 0:
        return X, times, fps
    return X[ok], times[ok], fps


def impute(X, medians=None):
    """NaN→列中位数。返回 (X填补后, medians)。训练时留 medians 给推理用。"""
    X = np.array(X, dtype=float)
    if medians is None:
        medians = np.nanmedian(X, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(medians, idx[1])
    return X, medians
