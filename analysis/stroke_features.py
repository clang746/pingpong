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


def extract_strokes(angles_csv, ball_csv=None, half_win_s=0.5,
                    ball_match_tol=0.3):
    """返回 (X[n_strokes, n_features], contact_times, fps)。

    ball_csv 存在时只保留有球击打印证的挥拍(剔除捡球/走动)。
    """
    cols = read_angle_csv(angles_csv)
    fps = infer_fps(cols)
    speed = cols["wrist_speed_px_s"]
    contacts = find_contacts(speed, fps)

    if ball_csv and os.path.exists(ball_csv):
        hits = load_ball_hits(ball_csv)
        if hits is not None and len(hits):
            contacts = [c for c in contacts
                        if np.min(np.abs(hits - c / fps)) <= ball_match_tol]

    hw = int(half_win_s * fps)
    el, sh = cols["elbow_interior_deg"], cols["shoulder_deg"]
    tr, kn = cols["trunk_lean_deg"], cols["knee_interior_deg"]
    n = len(el)

    X, times = [], []
    for c in contacts:
        a, b = max(0, c - hw), min(n, c + hw + 1)
        if b - a < 6:
            continue
        e_min = _win_stat(el, a, b, np.min)
        e_max = _win_stat(el, a, b, np.max)
        sp_pk = _win_stat(speed, a, b, np.max, 0.0)
        seg_sp = np.nan_to_num(speed[a:b])
        feats = [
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
        X.append(feats)
        times.append(c / fps)
    return np.array(X, dtype=float), np.array(times), fps


def impute(X, medians=None):
    """NaN→列中位数。返回 (X填补后, medians)。训练时留 medians 给推理用。"""
    X = np.array(X, dtype=float)
    if medians is None:
        medians = np.nanmedian(X, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(medians, idx[1])
    return X, medians
