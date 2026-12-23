#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
后端分析管线:一个视频进 → 结构化结果出(小程序"动作匹配模块"的心脏)。

流程(全部复用已验证模块):
    1. 姿态分析(batch_reference.analyze_one)→ 角度CSV+曲线图+挥拍关键帧
    2. 球轨迹(ball_tracker)→ 球CSV(尽力而为,失败不阻塞)
    3. 逐拍识别+评判(technique_clf + 各技术基准)
    4. 问题拍关键帧(compare_to_reference.export_keyframes,-0.12s 触球标定)
    5. result.json(小程序可直接渲染的结构)
"""

import csv
import json
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_reference as br  # noqa: E402
from stroke_features import extract_strokes, impute  # noqa: E402
from classify_strokes import load_baseline, effective_tol  # noqa: E402
from compare_to_reference import export_keyframes  # noqa: E402
from video_io import open_video

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "technique_clf.joblib")

_pose_model = None
_clf_bundle = None


def _lazy_models():
    global _pose_model, _clf_bundle
    if _pose_model is None:
        from rtmlib import BodyWithFeet
        _pose_model = BodyWithFeet(mode="balanced", backend="onnxruntime",
                                   device="cpu")
    if _clf_bundle is None:
        import joblib
        _clf_bundle = joblib.load(MODEL_PATH)
    return _pose_model, _clf_bundle


def process_video(video_path, out_dir, hand="right", view=None,
                  conf_thresh=None, tol_deg=15.0, stride=2,
                  progress=lambda s: None):
    """完整管线。返回 result dict(同时写 out_dir/result.json)。

    conf_thresh=None 时取模型包里的推荐门槛 —— 每个模型的安全工作点不同,
    写死 0.65 会让新模型带着"整类被自信认成别的技术"的毛病上线
    (实测 0.65 时 36 拍反手快攻里 17 拍被自信判成反手推挡,0.75 时降到 1 拍)。
    """
    os.makedirs(out_dir, exist_ok=True)
    name = "job"
    pose_model, bundle = _lazy_models()
    clf, classes = bundle["model"], bundle["classes"]
    if conf_thresh is None:
        conf_thresh = float(bundle.get("recommended_conf", 0.75))

    # 1. 姿态
    progress("pose")
    args = types.SimpleNamespace(hand=hand, stride=stride, top_peaks=5)
    summary = br.analyze_one(pose_model, video_path, out_dir, name, args)
    angles_csv = os.path.join(out_dir, f"{name}_angles.csv")

    # 2. 球轨迹(尽力而为)
    progress("ball")
    ball_csv = os.path.join(out_dir, f"{name}_ball.csv")
    try:
        import cv2
        from ball_tracker import track_ball
        cap = open_video(video_path)
        fps_v = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        cap.release()
        track = track_ball(frames)
        with open(ball_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["frame", "time_s", "x_px", "y_px"])
            for i, (x, y) in enumerate(track):
                w.writerow([i, round(i / fps_v, 4),
                            "" if np.isnan(x) else round(float(x), 1),
                            "" if np.isnan(y) else round(float(y), 1)])
    except Exception:
        ball_csv = None

    # 3. 逐拍识别 + 评判
    progress("classify")
    X, times, fps = extract_strokes(angles_csv,
                                    ball_csv if ball_csv and
                                    os.path.exists(ball_csv) else None)
    strokes_out = []
    from collections import Counter
    counts = Counter()
    if len(X):
        elbow_contact = X[:, 0].copy()
        Xi, _ = impute(X, bundle["medians"])
        proba = clf.predict_proba(Xi)
        baselines = {c: load_baseline(c, view) for c in classes}
        # 整段形状判定要用原始角度曲线
        from compare_to_reference import read_angle_csv, infer_fps
        from swing_shape import judge_shape
        _cols = read_angle_csv(angles_csv)
        _fps = infer_fps(_cols)
        for k in range(len(X)):
            p = proba[k]
            j = int(np.argmax(p))
            tech, conf = classes[j], float(p[j])
            # 认证闸门(technique_cert):没认证过的类不给确定答案,
            # 接口调用方拿到的是 uncertain=True 和一句原因,不是一个编的技术
            _d = _TC.decide(tech, conf)
            uncertain = not _d["答了"]
            uncertain_why = _d["原因"]
            el = float(elbow_contact[k]) if not np.isnan(elbow_contact[k]) else None
            verdict = {"status": "none", "text": "", "deviation_deg": None}
            if not uncertain:
                b = baselines.get(tech)
                if b and el is not None:
                    mean, std, n_b, vdesc = b
                    dev = el - mean
                    # 偏差大到离谱 → 更可能是技术误识别,而不是真有人把动作
                    # 做歪了 115°。降级为"疑似误识别",不输出误导性评判。
                    # σ 封顶 20°:劣质基准(σ=41°)曾把门槛撑到 163° 使守卫失效
                    if abs(dev) > max(40.0, 3.0 * min(std, 20.0)):
                        uncertain = True
                        tech = f"疑似误识别(最像{tech})"
                    else:
                        # —— 两道关: ①触球角度(瞬间) ②整段挥拍形状(连续) ——
                        # 容差跟着基准离散度走: 固定 15° 会把 σ=18° 基准下的
                        # 正常波动判成缺陷(见 classify_strokes.effective_tol)
                        _tol = effective_tol(std, tol_deg)
                        contact_ok = abs(dev) <= _tol
                        shape = judge_shape(_cols,
                                            int(round(times[k] * _fps)), _fps, tech)
                        d = "偏伸直" if dev > 0 else "偏屈"
                        angle_txt = (f"触球肘角{el:.0f}°接近基准({mean:.0f}°)"
                                     if contact_ok else
                                     f"触球肘角{el:.0f}°比基准{d}{abs(dev):.0f}°")
                        if shape is None:  # 无模板/曲线不可用 → 只用角度关
                            verdict = {"status": "ok" if contact_ok else "warn",
                                       "text": angle_txt + "(整段形状未检)",
                                       "deviation_deg": round(dev, 1),
                                       "shape_ok": None}
                        elif contact_ok and shape["shape_ok"]:
                            verdict = {"status": "ok",
                                       "text": f"{angle_txt};整段挥拍形状也接近标准",
                                       "deviation_deg": round(dev, 1),
                                       "shape_ok": True, "shape_dist": shape["dist"]}
                        else:
                            probs = []
                            if not contact_ok:
                                probs.append(angle_txt)
                            if not shape["shape_ok"]:
                                probs.append(f"整段挥拍形状偏离标准"
                                             f"(最不像:{shape['worst_joint']}部)")
                            verdict = {"status": "warn",
                                       "text": ";".join(probs),
                                       "deviation_deg": round(dev, 1),
                                       "shape_ok": shape["shape_ok"],
                                       "shape_dist": shape["dist"],
                                       "worst_joint": shape["worst_joint"]}
            if uncertain:
                counts["uncertain"] += 1
            else:
                counts[tech] += 1
            strokes_out.append({
                "t": round(float(times[k]), 2),
                "technique": tech, "confidence": round(conf, 3),
                "uncertain_reason": uncertain_why,
                "uncertain": uncertain,
                "contact_elbow_deg": round(el, 1) if el is not None else None,
                "verdict": verdict,
            })

    # 4.5 选手水平雷达(以参考库 forehand_drive 为对照组)
    progress("radar")
    radar = None
    try:
        from player_radar import (compute_metrics, to_scores, render_radar,
                                   DIMS, _radar_cohort)
        cohort = _radar_cohort()
        raw = compute_metrics(angles_csv,
                              ball_csv if ball_csv and os.path.exists(ball_csv) else None)
        scores = to_scores(raw, cohort)
        render_radar(scores, "选手水平雷达",
                     os.path.join(out_dir, "radar.png"))
        radar = {"scores": {k: scores.get(k) for _, k, *_ in DIMS},
                 "dims": [{"name": n, "key": k, "note": tag}
                          for n, k, _, tag in DIMS],
                 "cohort_size": len(cohort), "png": "radar.png"}
    except Exception as e:
        radar = {"error": str(e)}

    # 5. 问题拍关键帧(最严重≤3拍)
    progress("keyframes")
    flagged = [s for s in strokes_out
               if s["verdict"]["status"] == "warn"]
    flagged.sort(key=lambda s: -abs(s["verdict"]["deviation_deg"] or 0))
    kf_dir = os.path.join(out_dir, "flagged_keyframes")
    kf_urls = []
    if flagged:
        pseudo = [{"t": s["t"], "elbow": s["contact_elbow_deg"] or 0,
                   "dev": s["verdict"]["deviation_deg"] or 0}
                  for s in flagged[:3]]
        try:
            export_keyframes(video_path, pseudo, kf_dir)
            kf_urls = sorted(os.listdir(kf_dir)) if os.path.isdir(kf_dir) else []
        except Exception:
            pass

    result = {
        "summary": {
            "n_strokes": len(strokes_out),
            "counts": dict(counts),
            "n_flagged": len(flagged),
            "person_detect_rate": summary.get("检出人体帧率", ""),
        },
        "strokes": strokes_out,
        "radar": radar,
        "keyframes": [f"flagged_keyframes/{f}" for f in kf_urls],
        "curves_png": f"{name}_curves.png",
        "model": {"classes": list(classes),
                  "cv_accuracy": round(float(bundle.get("cv_accuracy", 0)), 3)},
        "disclaimer": "单机位2D画面内角度;识别只认已知类;基准为参考库测量-待校准级,"
                      "教练确认前仅供参考;选手视角需与基准视角一致。",
    }
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    progress("done")
    return result
