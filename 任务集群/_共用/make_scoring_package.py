#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一次性打分包:把所有还需要人工打分的视频(校队实拍),**全量逐拍**集中到
一个文件夹里供打分。

    <DATA_ROOT>/待打分\\
        打分表.csv            每拍一行(全部拍,不只系统觉得有问题的)
        <视频名>.mp4          源视频硬链接(不占额外磁盘)
        关键帧\\<视频名>\\stroke_XXX_tYY.Ys.jpg   每一拍的骨架截图

范围(用户定的):
    - matches / students 已打分 → 排除
    - 教学视频(lessons/乒乓教学)和已标注名称的标准动作视频(王老师示范、
      按技术归类的参考库) → 无需打分,排除
    - 剩下 = 校队实拍(school_team__* / ball_trajectory__*) → 全拍进表

规则:
    - 同一视频出现在多个技术子集里(套路练习被链到多个类)只进包一次。
    - 每拍都填 动作类型 + 动作是否规范(不是识别错了才填)。
    - 一个视频所有拍的"动作是否规范"都填了 = 打完,重跑本脚本会把它的
      视频和关键帧从文件夹移除(表里的标注保留,喂训练用)。
    - 重写打分表前自动留一份 打分表_上次备份.csv。

用法:
    python make_scoring_package.py                  # 生成/刷新表+视频链接
    python make_scoring_package.py --keyframes      # 再给缺图的拍补关键帧(慢,CPU)
"""

import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
from paths import DATA_ROOT

try:  # Windows GBK 控制台打不出 ✅/⚠️ 等符号,别让打印崩掉正事
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from stroke_features import extract_strokes, impute  # noqa: E402
from classify_strokes import load_baseline  # noqa: E402
from video_io import open_video

ROOT = P.under("reference_analysis")
DATASET = P.DATASET
OUT = P.SCORING
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "models", "technique_clf.joblib")
CONF = 0.65
TOL = 15.0
CONTACT_LEAD_S = 0.12

DONE_SUBSETS = {"matches", "students"}  # 已人工打分
# 需要打分的只有校队实拍;教学视频(lessons)和已标注名称的标准动作视频
# (王老师示范/参考库)免打分
INCLUDE_PREFIXES = ("school_team", "ball_trajectory")
COLS = ["视频文件名", "时间点(分:秒)", "关键帧#", "模型识别", "不确定原因", "置信度",
        "系统评判", "动作类型", "动作是否规范", "缺陷类型", "备注", "所属子集"]
USER_COLS = ["动作类型", "动作是否规范", "缺陷类型", "备注"]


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


def parse_sec(s):
    s = str(s).strip()
    if not s:
        return None
    m = re.match(r"(\d+):(\d+)", s)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    try:
        return int(round(float(s)))
    except ValueError:
        return None


def fmt_time(t):
    return f"{int(t//60):02d}:{int(t%60):02d}"


def resolve_source(subset, folder_name):
    """分析目录名 → dataset 源视频(先本子集,再 unlabeled,最后全库搜)。"""
    stem = re.sub(r"_[0-9a-f]{6}$", "", folder_name)
    exts = (".mp4", ".mov", ".avi", ".MP4", ".MOV")
    for base in (subset, "unlabeled"):
        for ext in exts:
            p = os.path.join(DATASET, base, stem + ext)
            if os.path.exists(p):
                return p
    for d in glob.glob(os.path.join(DATASET, "*")):
        if os.path.isdir(d):
            for ext in exts:
                p = os.path.join(d, stem + ext)
                if os.path.exists(p):
                    return p
    # 兜底: 文件名里带 12 位哈希的(wang_all 档案),回原始中文目录按哈希搜
    m = re.search(r"([0-9a-f]{12})", stem)
    if m:
        for p in _raw_videos():
            if m.group(1) in os.path.basename(p):
                return p
    return None


_RAW_CACHE = None


def _raw_videos():
    """原始挑战杯视频目录的全部视频文件(一次性递归,缓存)。"""
    global _RAW_CACHE
    if _RAW_CACHE is None:
        _RAW_CACHE = []
        for base, _, files in os.walk(P.under("挑战杯视频")):
            for fn in files:
                if fn.lower().endswith((".mp4", ".mov", ".avi")):
                    _RAW_CACHE.append(os.path.join(base, fn))
    return _RAW_CACHE


def collect_videos():
    """全库去重收视频: {分析目录名: (子集, 目录路径)}。已打分子集排除。"""
    seen = {}
    for sub in sorted(os.listdir(ROOT)):
        sub_dir = os.path.join(ROOT, sub)
        if not os.path.isdir(sub_dir) or sub in DONE_SUBSETS:
            continue
        for vd in sorted(glob.glob(os.path.join(sub_dir, "*"))):
            if not os.path.isdir(vd):
                continue
            name = os.path.basename(vd)
            if not name.startswith(INCLUDE_PREFIXES):
                continue
            if name in seen:
                continue
            if glob.glob(os.path.join(vd, "*_angles.csv")):
                seen[name] = (sub, vd)
    return seen


def person_angles(kpts, kscores, hand="r"):
    """按分析管线同款公式算一个人的4个角度(选人指纹用)。"""
    import analyze_reference_video as arv
    H = hand + "_"

    def g(n):
        return arv.get(kpts, kscores, n)

    sh, el, wr = g(H + "shoulder"), g(H + "elbow"), g(H + "wrist")
    hp, kn, an = g(H + "hip"), g(H + "knee"), g(H + "ankle")
    return {
        "elbow_interior_deg": arv.interior_angle(sh, el, wr),
        "shoulder_deg": arv.interior_angle(hp, sh, el),
        "knee_interior_deg": arv.interior_angle(hp, kn, an),
        "trunk_lean_deg": arv.trunk_lean(g("l_shoulder"), g("r_shoulder"),
                                         g("l_hip"), g("r_hip")),
    }


ANGLE_KEYS = ["elbow_interior_deg", "shoulder_deg",
              "knee_interior_deg", "trunk_lean_deg"]


def load_frame_angles(angles_csv):
    """角度CSV → {frame: {4角度}}(截图锚定被分析者用)。"""
    out = {}
    for r in read_any(angles_csv):
        try:
            fi = int(float(r["frame"]))
        except (KeyError, ValueError):
            continue
        vals = {}
        for k in ANGLE_KEYS:
            try:
                vals[k] = float(r.get(k) or "nan")
            except (ValueError, TypeError):
                vals[k] = float("nan")
        out[fi] = vals
    return out


def match_person(kpts_all, scores_all, target, prev_area_pick):
    """多人里找"角度和分析记录对得上"的那个人。

    分析时是首帧最大+逐帧跟踪选的人;截图是单帧独立跳进来的,没有跟踪
    上下文 → 用该帧 CSV 里的4个角度当指纹,谁最像谁就是被分析的人。
    返回 (kpts, scores, 平均角度差 或 None=退回按面积选)。
    """
    import analyze_reference_video as arv
    best, best_err = None, None
    for k, s in zip(kpts_all, scores_all):
        valid = k[s >= arv.MIN_SCORE]
        if len(valid) < 5:
            continue
        ang = person_angles(k, s)
        diffs = [abs(ang[key] - target[key]) for key in ANGLE_KEYS
                 if not (np.isnan(ang[key]) or np.isnan(target[key]))]
        if len(diffs) < 2:
            continue
        err = float(np.mean(diffs))
        if best_err is None or err < best_err:
            best, best_err = (k, s), err
    if best is None:
        return prev_area_pick[0], prev_area_pick[1], None
    return best[0], best[1], best_err


def ascii_video(src, name):
    """OpenCV(Windows)打不开中文路径 → 非ASCII源先硬链到ASCII缓存目录。"""
    try:
        src.encode("ascii")
        return src
    except UnicodeEncodeError:
        cache = os.path.join(DATASET, "_ascii_cache")
        os.makedirs(cache, exist_ok=True)
        dst = os.path.join(cache, name + os.path.splitext(src)[1].lower())
        if not os.path.exists(dst):
            os.link(src, dst)
        return dst


def export_keyframes(video, recs, out_dir, pose_model, frame_angles):
    """给待打分的拍截带骨架的图。recs: [{idx,t,elbow,tech}](idx 为全视频拍序号)。

    选人: 用该帧CSV记录的4角度当指纹匹配(保证骨架画在被分析的人身上);
    指纹差>30°会在图上标 CHECK PERSON(数据可能跟错了人,打分时留意)。
    注意: out_dir 可能含中文,cv2.imwrite 在 Windows 会静默失败 →
    必须用 imencode+tofile 写。"""
    import cv2
    import analyze_reference_video as arv
    os.makedirs(out_dir, exist_ok=True)
    cap = open_video(video)
    if not cap.isOpened():
        print(f"  [打不开] {video}")
        return 0, 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = n_suspect = 0
    for r in recs:
        out = os.path.join(out_dir, f"stroke_{r['idx']:03d}_t{r['t']:.1f}s.jpg")
        if os.path.exists(out):
            continue
        fi = int(round(max(0, r["t"] - CONTACT_LEAD_S) * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        kpts_all, scores_all = pose_model(frame)
        area_pick = arv.pick_person(kpts_all, scores_all, None)
        # CSV 里离该帧最近的记录(分析可能有跳帧)当指纹
        target = None
        for df in (0, 1, -1, 2, -2, 3, -3):
            if fi + df in frame_angles:
                target = frame_angles[fi + df]
                break
        err = None
        if target is not None:
            kpts, kscores, err = match_person(kpts_all, scores_all,
                                              target, area_pick)
        else:
            kpts, kscores = area_pick[0], area_pick[1]
        suspect = err is None or err > 30.0
        if kpts is not None:
            frame = arv.draw_skeleton(frame, kpts, kscores)
        line = f"#{r['idx']} t={r['t']:.1f}s {r['tech']}"
        if r["elbow"] is not None:
            line += f" elbow={r['elbow']:.0f}"
        color = (0, 0, 230) if suspect else (0, 165, 255)
        cv2.putText(frame, line, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    color, 2)
        if suspect:
            cv2.putText(frame, "CHECK PERSON", (16, 74),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            n_suspect += 1
        ok2, buf = cv2.imencode(".jpg", frame)
        if ok2:
            buf.tofile(out)  # 中文路径安全写
            n += 1
    cap.release()
    return n, n_suspect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keyframes", action="store_true",
                    help="给缺图的待打分拍补关键帧截图(慢,需姿态模型)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()

    import joblib
    import technique_cert as _TC
    _tally = {"答了": 0, "没把握": 0, "素材不够": 0}
    bundle = joblib.load(MODEL)
    clf, classes, medians = bundle["model"], bundle["classes"], bundle["medians"]
    baselines = {c: load_baseline(c) for c in classes}

    os.makedirs(OUT, exist_ok=True)

    # 1) 继承已填标注(重跑不丢分)
    sheet_path = os.path.join(OUT, "打分表.csv")
    prior = {}
    # 也读上次被 Excel 占用时写出的退避文件,后读的覆盖先读的
    for sp in (sheet_path, os.path.join(OUT, "打分表_新.csv")):
        for r in read_any(sp):
            v = r.get("视频文件名", "").strip()
            sec = parse_sec(r.get("时间点(分:秒)", ""))
            if v and sec is not None and any(r.get(c, "").strip()
                                             for c in USER_COLS if c != "备注"):
                prior[(v, sec)] = {c: r.get(c, "") for c in USER_COLS}
    if prior:
        print(f"从现有打分表继承 {len(prior)} 条已打分记录")

    # 2) 需打分视频全量逐拍(校队实拍;每拍都进表,不只系统觉得有问题的)
    videos = collect_videos()
    print(f"需打分视频: {len(videos)} 个(校队实拍,去重;"
          f"教学/标准库/matches/students 均免打分)")
    rows, kf_plan = [], {}
    n_total_strokes = 0
    for name, (subset, vd) in sorted(videos.items()):
        ac = glob.glob(os.path.join(vd, "*_angles.csv"))[0]
        bc = os.path.join(vd, f"{name}_ball.csv")
        try:
            X, times, fps = extract_strokes(ac,
                                            bc if os.path.exists(bc) else None)
        except Exception as e:
            print(f"  [跳过] {name}: {e}")
            continue
        if len(X) == 0:
            continue
        n_total_strokes += len(X)
        elbow = X[:, 0].copy()
        Xi, _ = impute(X, medians)
        proba = clf.predict_proba(Xi)
        recs = []
        for k in range(len(X)):
            p = proba[k]
            j = int(np.argmax(p))
            tech, conf = classes[j], float(p[j])
            el = float(elbow[k]) if not np.isnan(elbow[k]) else None
            t = float(times[k])
            # **先问这个类够不够格答**,再谈把握够不够(technique_cert)。
            # 只比一个全局门槛挡不住"根本没学会的类碰巧给了高概率"。
            _d = _TC.decide(tech, conf)
            _tally[_d["档"]] = _tally.get(_d["档"], 0) + 1
            uncertain = not _d["答了"]
            why = _d["原因"]
            verdict = "—"
            if not uncertain:
                b = baselines.get(tech)
                if b and el is not None:
                    mean, std, _, _ = b
                    dev = el - mean
                    if abs(dev) > max(40.0, 3.0 * min(std, 20.0)):
                        uncertain = True
                    elif abs(dev) <= TOL:
                        verdict = f"✅合格(肘{el:.0f}°/基准{mean:.0f}°)"
                    else:
                        d = "偏伸直" if dev > 0 else "偏屈"
                        verdict = f"⚠️{d}{abs(dev):.0f}°(肘{el:.0f}°)"
            model_txt = "不确定" if uncertain else tech
            # 为什么不确定要写进表里:组员看到"不确定"会想"那我标什么",
            # 写清是"模型没把握"还是"这个动作素材不够",他才知道该怎么用这一行
            if uncertain and not why:
                why = "模型没把握"

            row = {c: "" for c in COLS}
            row.update({
                "视频文件名": name, "时间点(分:秒)": fmt_time(t),
                "关键帧#": f"{k+1:03d}", "模型识别": model_txt,
                "不确定原因": why,
                "置信度": f"{conf*100:.0f}%", "系统评判": verdict,
                "所属子集": subset,
            })
            row["_t"] = t
            rows.append(row)
            recs.append({"idx": k + 1, "t": t, "elbow": el,
                         "tech": model_txt})
        if recs:
            kf_plan[name] = (subset, recs, ac)

    # 3) 一对一回填已打分(同视频最近拍且未占用,±1.5s)
    n_back = 0
    for (v, sec), labels in prior.items():
        cands = [r for r in rows if r["视频文件名"] == v and not r.get("_used")]
        if not cands:
            continue
        best = min(cands, key=lambda r: abs(r["_t"] - sec))
        if abs(best["_t"] - sec) <= 1.5:
            for c in USER_COLS:
                if labels.get(c, "").strip():
                    best[c] = labels[c]
            best["_used"] = True
            n_back += 1
    for r in rows:
        r.pop("_t", None)
        r.pop("_used", None)

    # 4) 哪些视频还有没打完的拍
    pending_videos = {r["视频文件名"] for r in rows
                      if not r["动作是否规范"].strip()}
    done_videos = {r["视频文件名"] for r in rows} - pending_videos
    n_pending = sum(1 for r in rows if not r["动作是否规范"].strip())

    print(f"\n共 {n_total_strokes} 拍全部进表,"
          f"其中还没打分 {n_pending} 拍(已打分回填 {n_back})")
    print(f"涉及视频 {len(kf_plan)} 个,其中待打分 {len(pending_videos)} 个")

    # 5) 写表(先备份,占用则退避)
    if os.path.exists(sheet_path):
        import shutil
        try:
            shutil.copy2(sheet_path, os.path.join(OUT, "打分表_上次备份.csv"))
        except OSError:
            pass
    out_csv = sheet_path
    try:
        f = open(out_csv, "w", newline="", encoding="utf-8-sig")
    except PermissionError:
        out_csv = os.path.join(OUT, "打分表_新.csv")
        f = open(out_csv, "w", newline="", encoding="utf-8-sig")
        print("⚠️ 打分表.csv 被占用(还开着?),改写到 打分表_新.csv")
    with f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"表已写: {out_csv}")

    # 6) 视频硬链接: 待打分的补上,打完分的移除
    n_link, n_rm = 0, 0
    for name in sorted(pending_videos):
        subset = kf_plan[name][0]
        dst_existing = glob.glob(os.path.join(OUT, name + ".*"))
        if any(d.lower().endswith((".mp4", ".mov", ".avi")) for d in dst_existing):
            continue
        src = resolve_source(subset, name)
        if not src:
            print(f"  [找不到源视频] {name}")
            continue
        dst = os.path.join(OUT, name + os.path.splitext(src)[1].lower())
        try:
            os.link(src, dst)
            n_link += 1
        except OSError as e:
            print(f"  [链接失败] {name}: {e}")
    # 打完分的、或已不在打分范围内的(如范围调整前链进来的),一并清出文件夹
    import shutil
    for p in glob.glob(os.path.join(OUT, "*.*")):
        fn = os.path.basename(p)
        stem = os.path.splitext(fn)[0]
        if (fn.lower().endswith((".mp4", ".mov", ".avi"))
                and stem not in pending_videos):
            os.remove(p)
            n_rm += 1
    for d in glob.glob(os.path.join(OUT, "关键帧", "*")):
        if os.path.isdir(d) and os.path.basename(d) not in pending_videos:
            shutil.rmtree(d, ignore_errors=True)
    print(f"视频链接: 新增 {n_link},移除已打分 {n_rm},"
          f"文件夹现有 {len(glob.glob(os.path.join(OUT, '*.mp4')) + glob.glob(os.path.join(OUT, '*.mov')) + glob.glob(os.path.join(OUT, '*.avi')))} 个视频")

    # 7) 关键帧(只给待打分视频的待打分拍,缺图才截)
    if args.keyframes:
        from rtmlib import BodyWithFeet
        print(f"\n加载姿态模型({args.device})...")
        pose_model = BodyWithFeet(mode="balanced", backend="onnxruntime",
                                  device=args.device)
        total = suspects = 0
        for name in sorted(pending_videos):
            subset, recs, ac = kf_plan[name]
            src = resolve_source(subset, name)
            if not src:
                continue
            kf_dir = os.path.join(OUT, "关键帧", name)
            n, n_sus = export_keyframes(ascii_video(src, name), recs, kf_dir,
                                        pose_model, load_frame_angles(ac))
            total += n
            suspects += n_sus
            if n:
                print(f"  {name}: 补图 {n}/{len(recs)}"
                      + (f" (选人存疑{n_sus})" if n_sus else ""))
        print(f"关键帧共补 {total} 张(选人存疑 {suspects} 张,图上标 CHECK PERSON)"
              f" → {os.path.join(OUT, '关键帧')}")

    print("\n完成。每拍都填 动作类型 和 动作是否规范(不规范再填缺陷类型);"
          "打完一个视频重跑本脚本,它的视频会自动从文件夹移除。")


if __name__ == "__main__":
    main()
