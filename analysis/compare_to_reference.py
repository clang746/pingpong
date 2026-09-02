#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单机位动作诊断:把"选手视频"的挥拍与"参考基准"对比,给出面向教练的精炼诊断。

这是核心产品目标(判断动作是否标准)在**单机位 2D** 上的实现,用现有真实素材即可跑。

设计遵循方案第 3 节"输出原则":
    不刷全部挥拍、不谈统计量。只输出:
      ① 总体结论(合格率、是否有系统性偏差)
      ② 系统性偏差诊断(若整体一致偏大/偏小 → 这是最有价值的教练建议)
      ③ 最严重的 N 拍(带时间点,方便去视频里翻关键帧)

参考基准两种来源:
    --ref  参考视频角度CSV(从其挥拍算 均值±标准差)
    或 --baseline-mean / --baseline-std(直接给,来自 reference_stats 的聚合基准,更稳健)

⚠️ 诚实边界:
    - 选手与参考必须**相近视角**(2D 角度受视角影响,实测同动作不同视角差一倍)。
    - 参考样本少时基准不稳,诊断仅供参考;正式诊断需教练确认。

用法:
    python compare_to_reference.py --test 选手.csv --ref 参考.csv [--tol 12] [--worst 5]
    python compare_to_reference.py --test 选手.csv --baseline-mean 106 --baseline-std 7
"""

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dtw_compare import compare_stroke  # noqa: E402
from video_io import open_video


def read_angle_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for k in rows[0].keys():
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (ValueError, TypeError):
                vals.append(np.nan)
        cols[k] = np.array(vals)
    return cols


def clean_curve(x):
    """插补内部 NaN、去掉首尾 NaN。全 NaN 或过短返回 None。"""
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    if ok.sum() < 4:
        return None
    idx = np.arange(len(x))
    x = np.interp(idx, idx[ok], x[ok])  # 内部插补 + 首尾外延
    return x


def find_contacts(speed, fps, min_gap_s=0.6, pct=80):
    from scipy.signal import find_peaks
    sp = np.nan_to_num(speed)
    if sp.size < 5:
        return np.array([], dtype=int)
    peaks, _ = find_peaks(sp, distance=max(1, int(min_gap_s * fps)),
                          height=np.nanpercentile(sp, pct))
    return peaks


def contact_angle(series, contact, half=2):
    seg = series[max(0, contact - half): contact + half + 1]
    seg = seg[~np.isnan(seg)]
    return float(np.mean(seg)) if seg.size else np.nan


def infer_fps(cols):
    t = cols.get("time_s")
    if t is not None and len(t) > 1:
        dt = np.nanmedian(np.diff(t))
        if dt > 0:
            return 1.0 / dt
    return 30.0


def _build_findings(devs, n, tol):
    """由偏差数组生成白话诊断结论(diagnose 与球过滤后重算共用)。"""
    n_ok = int(np.sum(np.abs(devs) <= tol))
    n_high = int(np.sum(devs > tol))
    n_low = int(np.sum(devs < -tol))
    findings = []
    if n_ok / n >= 0.7:
        findings.append(("好", f"动作整体稳定,{n_ok/n*100:.0f}% 的挥拍触球肘角在标准范围内。"))
    if n_high / n >= 0.4:
        findings.append(("差", f"{n_high/n*100:.0f}% 的挥拍触球时手臂偏伸直"
                              f"(平均比标准大 {devs[devs>tol].mean():.0f}°)。"
                              "触球点可能偏远/引拍收得不够,发力靠甩而非收前臂。"))
    if n_low / n >= 0.4:
        findings.append(("差", f"{n_low/n*100:.0f}% 的挥拍触球时手臂偏屈"
                              f"(平均比标准小 {-devs[devs<-tol].mean():.0f}°)。"
                              "击球点可能离身体太近,难以发上力。"))
    if n_high / n < 0.4 and n_low / n < 0.4 and n_ok / n < 0.7:
        findings.append(("差", "动作忽伸忽屈、不够稳定,一致性待提高。"))
    return n_ok, n_high, n_low, findings


def load_ball_hits(ball_csv):
    """读球轨迹CSV → 击打事件时刻数组(秒)。失败返回 None。"""
    try:
        from fuse_contact_events import read_ball_csv
        from ball_tracker import detect_events
        btrack, bfps = read_ball_csv(ball_csv)
        return np.array([e["frame"] / bfps for e in detect_events(btrack, bfps)
                         if "vx" in e["type"]])
    except Exception:
        return None


def apply_ball_filter(res, hit_times, tol_deg, match_tol_s=0.3):
    """用球击打事件过滤诊断结果,只留真击球。返回 (新res, 剔除数)。
    没有任何挥拍能对上时原样返回(不过滤,宁可保守)。"""
    if hit_times is None or not len(hit_times):
        return res, 0
    kept = [s for s in res["strokes"]
            if np.min(np.abs(hit_times - s["t"])) <= match_tol_s]
    n_junk = res["n"] - len(kept)
    if not kept:
        return res, 0
    devs = np.array([s["dev"] for s in kept])
    n = len(kept)
    n_ok, n_high, n_low, findings = _build_findings(devs, n, tol_deg)
    new = dict(res)
    new.update({"n": n, "strokes": kept, "n_ok": n_ok, "n_high": n_high,
                "n_low": n_low, "ok_rate": round(n_ok / n * 100),
                "findings": findings,
                "worst": sorted(kept, key=lambda s: -abs(s["dev"])),
                "ball_filtered": n_junk})
    return new, n_junk


def diagnose(test_cols, ref_mean, ref_std=8.0, tol=12.0, half_window=25,
             ref_curve=None):
    """核心诊断逻辑(CLI 与网页共用)。返回结构化 dict。

    test_cols: read_angle_csv 的结果(dict of np.array)
    ref_curve: 可选参考肘角曲线(做 DTW 形状对比);None 则跳过形状。
    """
    fps_t = infer_fps(test_cols)
    tc = find_contacts(test_cols["wrist_speed_px_s"], fps_t)
    strokes = []
    for c in tc:
        el = contact_angle(test_cols["elbow_interior_deg"], c)
        if np.isnan(el):
            continue
        shape = None
        if ref_curve is not None:
            tcurve = clean_curve(test_cols["elbow_interior_deg"][
                max(0, c - half_window): c + half_window + 1])
            if tcurve is not None and len(tcurve) >= 8:
                d = compare_stroke(tcurve, ref_curve, ["肘角"])["overall_dist"]
                shape = d if np.isfinite(d) else None
        strokes.append({"t": round(c / fps_t, 2), "elbow": round(el, 1),
                        "dev": round(el - ref_mean, 1), "shape": shape})
    if not strokes:
        return {"error": "选手挥拍触球时肘部关键点均缺失,无法诊断。"}

    devs = np.array([s["dev"] for s in strokes])
    n = len(strokes)
    n_ok, n_high, n_low, findings = _build_findings(devs, n, tol)
    worst = sorted(strokes, key=lambda s: -abs(s["dev"]))
    return {
        "n": n, "n_ok": n_ok, "n_high": n_high, "n_low": n_low,
        "ok_rate": round(n_ok / n * 100), "ref_mean": ref_mean, "ref_std": ref_std,
        "tol": tol, "findings": findings, "worst": worst, "strokes": strokes,
    }


def baseline_from_ref(ref_cols, half_window=25, default_std=8.0):
    """从参考视频算 (mean, std, n, 典型拍曲线)。"""
    fps_r = infer_fps(ref_cols)
    rc = find_contacts(ref_cols["wrist_speed_px_s"], fps_r)
    re = [contact_angle(ref_cols["elbow_interior_deg"], c) for c in rc]
    re = [e for e in re if not np.isnan(e)]
    if not re:
        return None
    mean = float(np.mean(re))
    std = float(np.std(re, ddof=1)) if len(re) > 1 else default_std
    typ = rc[int(np.argmin([abs(e - mean) for e in re]))]
    curve = clean_curve(ref_cols["elbow_interior_deg"][
        max(0, typ - half_window): typ + half_window + 1])
    return mean, std, len(re), curve


def main():
    ap = argparse.ArgumentParser(description="单机位动作诊断")
    ap.add_argument("--test", required=True, help="选手视频角度CSV")
    ap.add_argument("--ref", default=None, help="参考视频角度CSV")
    ap.add_argument("--baseline-mean", type=float, default=None,
                    help="直接给参考触球肘角均值(来自 reference_stats 聚合)")
    ap.add_argument("--baseline-std", type=float, default=8.0)
    ap.add_argument("--tol", type=float, default=12.0, help="触球肘角容差(度)")
    ap.add_argument("--worst", type=int, default=5, help="最多列出几个最严重拍")
    ap.add_argument("--half-window", type=int, default=25)
    ap.add_argument("--video", default=None,
                    help="选手源视频路径(提供后为最严重拍导出带骨架的关键帧图)")
    ap.add_argument("--keyframes-out", default=None,
                    help="关键帧输出目录(默认与角度CSV同目录的 flagged_keyframes/)")
    ap.add_argument("--ball", default=None,
                    help="球轨迹CSV(ball_tracker --csv 产出)。提供后只诊断"
                         "±0.3s内有球击打事件的腕速峰——过滤掉捡球/走动等假挥拍")
    args = ap.parse_args()

    test = read_angle_csv(args.test)
    ref_curve = None
    if args.baseline_mean is not None:
        ref_mean, ref_std, ref_n = args.baseline_mean, args.baseline_std, "聚合"
    elif args.ref:
        b = baseline_from_ref(read_angle_csv(args.ref), args.half_window,
                              args.baseline_std)
        if b is None:
            sys.exit("[错误] 参考视频没检出有效挥拍。")
        ref_mean, ref_std, ref_n, ref_curve = b
    else:
        sys.exit("[错误] 需 --ref 或 --baseline-mean 之一。")

    res = diagnose(test, ref_mean, ref_std, args.tol, args.half_window, ref_curve)
    if "error" in res:
        sys.exit("[错误] " + res["error"])

    # 球事件过滤: 只保留真击球(关键帧实测曾把"捡球间隙的手部动作"诊断成挥拍)
    if args.ball:
        hit_times = load_ball_hits(args.ball)
        if hit_times is None:
            print("[球过滤] 球轨迹CSV读取失败,跳过过滤。")
        else:
            print(f"[球过滤] 球轨迹检出 {len(hit_times)} 次击打")
            res, n_junk = apply_ball_filter(res, hit_times, args.tol)
            if n_junk:
                print(f"[球过滤] 剔除 {n_junk} 个无球印证的腕速峰(捡球/走动等),"
                      f"保留 {res['n']} 个真击球")
            elif "ball_filtered" not in res:
                print("[球过滤] 警告: 没有挥拍能与球事件对上,本次不过滤。")

    print("=" * 66)
    print("单机位动作诊断报告")
    print("=" * 66)
    print(f"选手: {os.path.basename(args.test)}")
    print(f"参考基准: 触球肘角 {ref_mean:.0f}°±{ref_std:.0f}° (来源N={ref_n})  "
          f"容差±{args.tol:.0f}°")
    print("⚠️ 选手与参考须同一视角,否则结论无效。")
    print("-" * 66)
    print(f"总计 {res['n']} 拍: 合格 {res['n_ok']} ({res['ok_rate']}%), "
          f"偏伸直 {res['n_high']}, 偏屈 {res['n_low']}")
    print("\n【总体诊断】")
    for tag, msg in res["findings"]:
        print(f"  {'✅' if tag == '好' else '⚠️'} {msg}")
    print(f"\n【最需关注的 {min(args.worst, len(res['worst']))} 拍】(去视频对应时间点看)")
    for s in res["worst"][:args.worst]:
        arrow = "偏伸直" if s["dev"] > 0 else "偏屈"
        print(f"  t={s['t']:5.1f}s  触球肘角 {s['elbow']:.0f}° "
              f"({arrow} {abs(s['dev']):.0f}°)")
    print("-" * 66)
    print("说明: 单机位2D画面内角度诊断,视角须与参考一致;正式结论需教练确认。")

    # 关键帧导出: 诊断说"t=24.6s 肘角163°",就把那一帧带骨架截出来给教练看
    if args.video:
        out_dir = args.keyframes_out or os.path.join(
            os.path.dirname(os.path.abspath(args.test)), "flagged_keyframes")
        export_keyframes(args.video, res["worst"][:args.worst], out_dir)


def export_keyframes(video, strokes, out_dir):
    """为问题拍导出带骨架标注的关键帧图。

    时刻修正: 双路印证实测,真触球比腕速峰早约 0.12s(球反向在先,
    腕速峰在随挥初段)——因此取帧时回退 0.12s。
    """
    import cv2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import analyze_reference_video as arv
    from rtmlib import BodyWithFeet

    if not os.path.exists(video):
        print(f"[跳过关键帧] 源视频不存在: {video}")
        return
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n正在导出问题拍关键帧(加载姿态模型)...")
    model = BodyWithFeet(mode="balanced", backend="onnxruntime", device="cpu")
    cap = open_video(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    CONTACT_LEAD_S = 0.12  # 双路印证标定: 真触球 ≈ 腕速峰 - 0.12s

    for rank, s in enumerate(strokes, 1):
        t_contact = max(0.0, s["t"] - CONTACT_LEAD_S)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t_contact * fps)))
        ok, frame = cap.read()
        if not ok:
            continue
        kpts, kscores, _ = arv.pick_person(*model(frame), None)
        if kpts is not None:
            frame = arv.draw_skeleton(frame, kpts, kscores)
        arrow = "elbow too straight" if s["dev"] > 0 else "elbow too bent"
        label = (f"t={s['t']:.1f}s  elbow={s['elbow']:.0f}deg "
                 f"({arrow} {abs(s['dev']):.0f}deg)")
        cv2.putText(frame, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (0, 255, 255), 2)
        out = os.path.join(out_dir, f"flagged_{rank}_t{s['t']:.1f}s.jpg")
        cv2.imwrite(out, frame)
        print(f"  关键帧: {out}")
    cap.release()


if __name__ == "__main__":
    main()
