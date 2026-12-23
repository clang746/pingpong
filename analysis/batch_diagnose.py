#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量诊断:对一个子集(如 students)的所有已分析视频跑"逐拍识别+评判",产出:
    1. <子集>/_diagnosis_summary.csv   全体汇总(每视频一行)
    2. <视频目录>/diagnosis.md         每视频诊断(教练可读)
    3. <子集>/_label_queue.csv         "不确定拍"标注队列(列名对齐训练打标签表,
                                       人工填好技术后可直接反哺训练集)

用法:
    python batch_diagnose.py students [--conf 0.65] [--tol 15]
"""

import argparse
import csv
import glob
import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from stroke_features import extract_strokes, impute  # noqa: E402
from classify_strokes import load_baseline  # noqa: E402
from video_io import open_video

ROOT = P.under("reference_analysis")
DATASET = P.under("dataset")
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "models", "technique_clf.joblib")
CONTACT_LEAD_S = 0.12  # 双路印证标定: 真触球 ≈ 腕速峰 - 0.12s


def resolve_source(subset, folder_name):
    """分析目录名 → dataset 源视频。unlabeled 类(students/lessons/matches)
    的源在 dataset/unlabeled/。"""
    stem = re.sub(r"_[0-9a-f]{6}$", "", folder_name)
    for base in (subset, "unlabeled"):
        for ext in (".mp4", ".mov", ".avi", ".MP4"):
            p = os.path.join(DATASET, base, stem + ext)
            if os.path.exists(p):
                return p
    return None


def export_stroke_keyframes(video, strokes, out_dir, pose_model):
    """给每一拍截带骨架+评判标注的图。strokes: batch_diagnose 收集的逐拍 dict。"""
    import cv2
    import analyze_reference_video as arv
    if not video or not os.path.exists(video):
        return 0
    os.makedirs(out_dir, exist_ok=True)
    cap = open_video(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = 0
    for i, s in enumerate(strokes, 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(max(0, s["t"] - CONTACT_LEAD_S) * fps)))
        ok, frame = cap.read()
        if not ok:
            continue
        kpts, kscores, _ = arv.pick_person(*pose_model(frame), None)
        if kpts is not None:
            frame = arv.draw_skeleton(frame, kpts, kscores)
        # 标注: 序号+时间+技术+评判(ASCII 避免 OpenCV 中文乱码)
        el = s.get("elbow")
        line = f"#{i} t={s['t']:.1f}s {s['tech_en']}"
        if el is not None:
            line += f" elbow={el:.0f}"
        color = {"ok": (0, 200, 0), "warn": (0, 165, 255),
                 "uncertain": (160, 160, 160)}.get(s["status"], (200, 200, 200))
        cv2.putText(frame, line, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(frame, s["status"], (16, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imwrite(os.path.join(out_dir, f"stroke_{i:03d}_t{s['t']:.1f}s.jpg"), frame)
        n += 1
    cap.release()
    return n


def fmt_time(t):
    return f"{int(t//60):02d}:{int(t%60):02d}"


def main():
    ap = argparse.ArgumentParser(description="子集批量诊断")
    ap.add_argument("subset")
    ap.add_argument("--conf", type=float, default=0.65)
    ap.add_argument("--tol", type=float, default=15.0)
    ap.add_argument("--keyframes", action="store_true",
                    help="给每一拍截带骨架+评判的关键帧图(慢,要加载姿态模型)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                    help="截图用的姿态模型设备(cuda 需在 Pose2SimGPU 环境)")
    ap.add_argument("--only", default=None, help="只处理名字含该串的视频(调试用)")
    args = ap.parse_args()

    import joblib
    import technique_cert as _TC
    bundle = joblib.load(MODEL)
    clf, classes, medians = bundle["model"], bundle["classes"], bundle["medians"]
    baselines = {c: load_baseline(c) for c in classes}

    pose_model = None
    if args.keyframes:
        from rtmlib import BodyWithFeet
        print(f"加载姿态模型(逐拍截图用, {args.device})...")
        pose_model = BodyWithFeet(mode="balanced", backend="onnxruntime",
                                  device=args.device)

    sub_dir = os.path.join(ROOT, args.subset)
    vids = [d for d in sorted(glob.glob(os.path.join(sub_dir, "*")))
            if os.path.isdir(d) and glob.glob(os.path.join(d, "*_angles.csv"))]
    print(f"{args.subset}: {len(vids)} 个已分析视频")

    if args.only:
        vids = [v for v in vids if args.only in os.path.basename(v)]
    summary_rows, label_queue = [], []
    for vd in vids:
        name = os.path.basename(vd)
        ac = glob.glob(os.path.join(vd, "*_angles.csv"))[0]
        bc = os.path.join(vd, f"{name}_ball.csv")
        try:
            X, times, fps = extract_strokes(ac, bc if os.path.exists(bc) else None)
        except Exception as e:
            print(f"  [跳过] {name}: {e}")
            continue
        if len(X) == 0:
            summary_rows.append({"视频": name, "挥拍数": 0})
            continue
        elbow = X[:, 0].copy()
        Xi, _ = impute(X, medians)
        proba = clf.predict_proba(Xi)

        counts = Counter()
        verdicts = Counter()
        lines = [f"# 诊断 — {name}", ""]
        worst = []
        stroke_recs = []  # 供关键帧截图用(逐拍)
        for k in range(len(X)):
            p = proba[k]
            j = int(np.argmax(p))
            tech, conf = classes[j], float(p[j])
            el = float(elbow[k]) if not np.isnan(elbow[k]) else None
            t = float(times[k])
            # 认证闸门:没认证过的类一律算"不确定",不管概率多高。
            # 这会让队列变长 —— 那是对的,现在模型确实只认得出一个技术。
            _d = _TC.decide(tech, conf)
            uncertain = not _d["答了"]
            note = ""
            status = "uncertain"
            if not uncertain:
                b = baselines.get(tech)
                if b and el is not None:
                    mean, std, _, vdesc = b
                    dev = el - mean
                    if abs(dev) > max(40.0, 3.0 * min(std, 20.0)):
                        uncertain, note = True, "疑似误识别"
                    elif abs(dev) <= args.tol:
                        verdicts["合格"] += 1
                        note = f"✅ 肘角{el:.0f}°合格"
                        status = "ok"
                    else:
                        verdicts["超差"] += 1
                        d = "偏伸直" if dev > 0 else "偏屈"
                        note = f"⚠️ 肘角{el:.0f}° {d}{abs(dev):.0f}°"
                        status = "warn"
                        worst.append((abs(dev), t, el, d))
            if uncertain:
                counts["不确定"] += 1
                status = "uncertain"
                label_queue.append({
                    "视频文件名": name, "时间点(分:秒)": fmt_time(t),
                    "动作类型": "", "动作是否规范": "", "缺陷类型": "",
                    "所属分序号": "", "标签来源": "操作者初判",
                    "备注": f"模型最像{tech}({conf*100:.0f}%){note}",
                })
            else:
                counts[tech] += 1
            img_ref = f"stroke_keyframes/stroke_{k+1:03d}_t{t:.1f}s.jpg"
            lines.append(f"- {fmt_time(t)}  "
                         f"{'不确定' if uncertain else tech}"
                         f"({conf*100:.0f}%)  {note}"
                         + (f"  ![]({img_ref})" if args.keyframes else ""))
            stroke_recs.append({"t": t, "elbow": el, "status": status,
                                "tech_en": tech if not uncertain else "uncertain"})

        # 逐拍关键帧截图(可选,重)。已截齐的跳过,只补缺的
        if args.keyframes:
            kf_dir = os.path.join(vd, "stroke_keyframes")
            n_exist = len(glob.glob(os.path.join(kf_dir, "*.jpg")))
            if n_exist >= len(stroke_recs) and len(stroke_recs) > 0:
                print(f"    截图已齐({n_exist}张),跳过", end="")
            else:
                src = resolve_source(args.subset, name)
                n_kf = export_stroke_keyframes(src, stroke_recs, kf_dir, pose_model)
                print(f"    截图 {n_kf}/{len(stroke_recs)} 拍", end="")

        n = len(X)
        n_ok = verdicts["合格"]
        n_bad = verdicts["超差"]
        judged = n_ok + n_bad
        ok_rate = f"{n_ok/judged*100:.0f}%" if judged else "—"
        worst.sort(reverse=True)
        head = [
            "", "## 汇总",
            f"- 挥拍 {n} 拍;技术分布: " +
            ", ".join(f"{k}×{v}" for k, v in counts.most_common()),
            f"- 已评判 {judged} 拍中合格率 {ok_rate}(容差±{args.tol:.0f}°)",
        ]
        if worst:
            head.append("- 最需注意: " + "; ".join(
                f"{fmt_time(t)} 肘角{el:.0f}°{d}{dv:.0f}°"
                for dv, t, el, d in worst[:3]))
        head.append("- ⚠️ 基准为参考库待校准级,教练确认前仅供参考;视角须与基准一致")
        lines = lines[:2] + head + [""] + lines[2:]
        with open(os.path.join(vd, "diagnosis.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        summary_rows.append({
            "视频": name, "挥拍数": n,
            "技术分布": " ".join(f"{k}×{v}" for k, v in counts.most_common()),
            "已评判": judged, "合格": n_ok, "超差": n_bad, "合格率": ok_rate,
            "不确定": counts.get("不确定", 0),
        })
        print(f"  {name}: {n}拍 {dict(counts)} 合格率{ok_rate}")

    if summary_rows:
        sp = os.path.join(sub_dir, "_diagnosis_summary.csv")
        with open(sp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()),
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\n汇总: {sp}")
    if label_queue:
        lp = os.path.join(sub_dir, "_label_queue.csv")
        # 保护用户标注: 文件已存在就绝不覆盖(用户可能正在标),写到 _regenerated
        if os.path.exists(lp):
            lp = os.path.join(sub_dir, "_label_queue_regenerated.csv")
            print(f"⚠️ 已存在 _label_queue.csv(可能含你的标注),本次不覆盖")
        try:
            with open(lp, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(label_queue[0].keys()))
                w.writeheader()
                w.writerows(label_queue)
            print(f"标注队列: {lp} ({len(label_queue)} 拍待人工标注,"
                  "列名与训练打标签表一致)")
        except PermissionError:
            print(f"[跳过] {lp} 被占用(文件正开着?),标注队列本次未写")


if __name__ == "__main__":
    main()
