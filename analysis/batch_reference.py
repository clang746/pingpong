#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
参考库批量 2D 分析:遍历一个视频目录树,对每个视频跑姿态→角度曲线→挥拍关键帧。

为真实素材(挑战杯视频)设计,处理了几个现实问题:
    - 跳过 macOS 垃圾文件(以 ._ 开头的 AppleDouble 元数据,不是真视频)
    - 去重: 同名 `x.mp4` 与 `x-<hash>.mp4` 帧数相同 → 只处理一个
    - 中文路径: OpenCV 读中文路径 OK,但写文件可能失败 → 输出一律用英文安全名,
      放到独立的 reference_analysis 目录,并在索引 CSV 里保留中文原名对照
    - 竖屏(720x1280)自动兼容

⚠️ 诚实边界:单机位 2D 角度是"画面平面内"的角度,只有视角相近的视频之间可比,
   不能当 3D 真值。作参考库趋势分析可以,写进正式阈值前要用我们自己的多机位标定。

用法:
    python batch_reference.py "E:\\pingpong_data\\挑战杯视频\\王老师的教学视频" \
        --out "E:\\pingpong_data\\reference_analysis\\王老师" [--hand right]
        [--mode balanced] [--limit N] [--stride 1]
"""

import argparse
import csv
import hashlib
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_reference_video as arv  # 复用已验证的单视频分析
import video_identity as VI            # 分析目录的身份旁证
from video_io import open_video

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".MP4", ".MOV", ".flv")


def ascii_safe(name):
    """把中文/特殊字符文件名转成英文安全名(保留可读性 + 短哈希防冲突)。

    **这个哈希只认文件名,不认内容** —— 两段同名不同片的视频会拿到同一个名字,
    盘上真出过 16 组(见 analysis/video_identity.py)。所以新目录一律走
    `out_name()` 再缀一段内容指纹;这个函数只用来算"老目录叫什么"。
    """
    stem = os.path.splitext(name)[0]
    h = hashlib.md5(name.encode("utf-8")).hexdigest()[:6]
    kept = re.sub(r"[^A-Za-z0-9_.-]", "", stem)  # 去掉非 ASCII
    return f"{kept}_{h}" if kept else f"vid_{h}"


def out_name(out_root, path):
    """这段视频的分析目录该叫什么 -> (目录名, 是不是老目录)。

    老目录(按纯文件名哈希建的)**保持原名**:id 挂在 145 个分析目录、关键帧
    目录、4 张 CSV 的视频名列、_取样台账、excluded_videos、video_dedup 的规范 id
    和库里 45 行 work_dir 上,改名等于把这些全断开。
    新目录名带内容指纹(`_c<6位>`),从此同名不同片不会再撞到一起。
    """
    safe = ascii_safe(os.path.basename(path))
    if os.path.isdir(os.path.join(out_root, safe)):
        return safe, True
    try:
        return VI.tagged_name(safe, path), False
    except OSError:
        return safe, False      # 源文件读不了,指纹算不出来,退回老规则


def dedup_key(path):
    """去重键: 去掉文件名里 `-<hexhash>` 后缀 + 用帧数区分。"""
    base = os.path.splitext(os.path.basename(path))[0]
    base = re.sub(r"-[0-9a-f]{6,}$", "", base)  # 剥离 -hash 副本后缀
    return base


def collect_videos(root, limit=None):
    """遍历目录树收集视频,跳过垃圾、去重。返回 [(路径, 帧数, wxh, fps)]。"""
    seen = {}
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            if not f.endswith(VIDEO_EXT):
                continue
            if f.startswith("._"):          # macOS 垃圾
                continue
            p = os.path.join(dirpath, f)
            cap = open_video(p)
            if not cap.isOpened():
                cap.release()
                continue
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            if n < 10:
                continue
            # 去重: 同一 (相对目录, 去哈希名, 帧数) 只留一个
            key = (os.path.relpath(dirpath, root), dedup_key(p), n)
            if key not in seen:
                seen[key] = (p, n, f"{w}x{h}", round(fps, 1))
    vids = list(seen.values())
    vids.sort()
    return vids[:limit] if limit else vids


def main():
    ap = argparse.ArgumentParser(description="参考库批量 2D 分析")
    ap.add_argument("root", help="视频目录(会递归遍历)")
    ap.add_argument("--out", required=True, help="输出目录(英文路径)")
    ap.add_argument("--hand", choices=["right", "left"], default="right")
    ap.add_argument("--mode", choices=["lightweight", "balanced", "performance"],
                    default="balanced")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--top-peaks", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--name-filter", default=None,
                    help="只处理文件名包含该子串的视频(如 students__)")
    ap.add_argument("--dry-run", action="store_true", help="只列出将处理的视频,不跑")
    ap.add_argument("--force", action="store_true",
                    help="已有结果也重算(输出列变化时用)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    vids = collect_videos(args.root, None)
    if args.name_filter:
        vids = [v for v in vids if args.name_filter in os.path.basename(v[0])]
    if args.limit:
        vids = vids[:args.limit]
    print(f"发现 {len(vids)} 个有效视频(已去重、跳过垃圾文件)")
    if args.dry_run:
        for p, n, res, fps in vids:
            print(f"  {res:>10} {fps:>5}fps {n:>6}帧  {os.path.basename(p)}")
        return

    print(f"加载 RTMPose 模型({args.mode}, {args.device})...")
    from rtmlib import BodyWithFeet
    model = BodyWithFeet(mode=args.mode, backend="onnxruntime", device=args.device)

    index_rows = []
    for vi, (path, nframes, res, fps) in enumerate(vids, 1):
        safe, is_old = out_name(args.out, path)
        out_sub = os.path.join(args.out, safe)
        # 幂等: 已有角度CSV的直接跳过(补跑失败视频时不重做成功的)
        # --force 用于输出格式变了、必须重算的场合(如新增轨迹坐标列)
        done = os.path.exists(os.path.join(out_sub, f"{safe}_angles.csv"))
        if done and not args.force:
            print(f"[{vi}/{len(vids)}] {os.path.basename(path)}  [已存在,跳过]")
            continue
        os.makedirs(out_sub, exist_ok=True)
        print(f"\n[{vi}/{len(vids)}] {os.path.basename(path)}  ({res} {fps}fps {nframes}帧)")
        try:
            summary = analyze_one(model, path, out_sub, safe, args)
            summary.update({"原文件名": os.path.basename(path),
                            "相对路径": os.path.relpath(path, args.root),
                            "分辨率": res, "fps": fps, "安全名": safe})
            # 身份旁证:这份骨架是哪一段视频跑出来的,出生就记上。
            # 事后靠名字回查源文件,正是 2026-09-20 那 11 条串片的成因。
            try:
                fp = VI.write_sidecar(out_sub, path, summary)
                summary.update({k: fp.get(k) for k in VI.ID_COLS})
            except Exception as e:
                print(f"    [注意] 身份旁证没写成: {e}")
            index_rows.append(summary)
        except Exception as e:  # 单个失败不中断整批
            print(f"    [跳过] 出错: {e}")
            index_rows.append({"原文件名": os.path.basename(path),
                               "相对路径": os.path.relpath(path, args.root),
                               "安全名": safe, "错误": str(e)})

    # 索引 CSV(中文原名 <-> 英文安全名 <-> 检出挥拍数)
    # 按"安全名"与已有 index 合并——同一子集可能已被 reorganize_wang 等工具
    # 写入过条目(如王老师示范归位),覆盖写会弄丢它们
    idx_path = os.path.join(args.out, "_index.csv")
    keys = ["原文件名", "相对路径", "分辨率", "fps", "安全名", "检出人体帧率",
            "挥拍次数", "触球肘角均值", "错误"] + VI.ID_COLS
    merged = {}
    if os.path.exists(idx_path):
        with open(idx_path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                merged[r.get("安全名", r.get("原文件名"))] = r
    for r in index_rows:
        merged[r.get("安全名", r.get("原文件名"))] = r
    with open(idx_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(merged.values())
    n_fail = sum(1 for r in index_rows if r.get("错误"))
    print(f"\n=== 完成 {len(vids)} 个视频 (本轮失败 {n_fail} 个), 索引: {idx_path} ===")
    if n_fail:
        print("⚠️ 有失败条目,检查 _index.csv 的'错误'列——不要只看退出码!")


def analyze_one(model, video, out_dir, name, args, guide=None):
    """精简版单视频分析(复用 arv 的函数),返回摘要 dict。

    guide:可选,frame_idx -> 这一帧要跟的人的中心点(或 None = 这帧不跟任何人)。
    上传者点了"这是我"时由 backend/self_pick.py 给;**不给时行为和原来一模一样**。
    """
    cap = open_video(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    H = "r_" if args.hand == "right" else "l_"
    rows, frames_cache, prev_center = [], {}, None
    # 完整 26 关键点序列。现有 15 个特征是"4 条角度曲线的统计量",全靠人手工
    # 设计,设计不到的信息(球拍怎么走、身体各部位怎么配合)模型永远看不见。
    # 把原始关键点序列留下,才谈得上让模型自己学时序结构而不是喂它统计量。
    # 体积很小(1100 帧 ≈ 230KB),存 npz。
    kp_seq, ks_seq, kp_frames = [], [], []
    fi = -1
    while True:
        ok, frame = cap.read()
        fi += 1
        if not ok:
            break
        if fi % args.stride:
            continue
        if guide is None:
            kpts, kscores, prev_center = arv.pick_person(*model(frame), prev_center)
        else:
            # 引导模式:这一帧要跟的人不在轨迹覆盖范围内(g 为 None)就空着,
            # 不退回"跟最近的人" —— 那样又会跟到别人身上
            g = guide(fi)
            kpts, kscores, prev_center = (
                arv.pick_person(*model(frame), prev_center, guide=g)
                if g is not None else (None, None, prev_center))
        t = fi / fps
        if kpts is None:
            rows.append({"frame": fi, "time_s": t})
            continue
        kp_seq.append(np.asarray(kpts, dtype=np.float32))
        ks_seq.append(np.asarray(kscores, dtype=np.float32))
        kp_frames.append(fi)
        sh, el = arv.get(kpts, kscores, H + "shoulder"), arv.get(kpts, kscores, H + "elbow")
        wr = arv.get(kpts, kscores, H + "wrist")
        hp = arv.get(kpts, kscores, H + "hip")
        kn, an = arv.get(kpts, kscores, H + "knee"), arv.get(kpts, kscores, H + "ankle")
        elbow = arv.interior_angle(sh, el, wr)
        rows.append({
            "frame": fi, "time_s": round(t, 4),
            "elbow_interior_deg": elbow,
            "shoulder_deg": arv.interior_angle(hp, sh, el),
            "knee_interior_deg": arv.interior_angle(hp, kn, an),
            "trunk_lean_deg": arv.trunk_lean(
                arv.get(kpts, kscores, "l_shoulder"), arv.get(kpts, kscores, "r_shoulder"),
                arv.get(kpts, kscores, "l_hip"), arv.get(kpts, kscores, "r_hip")),
            # 手腕/肩/髋的画面坐标。留着它们才能算**挥拍轨迹形状**——
            # 正手攻球(向前压)与弧圈(向上摩擦)的区别在轨迹方向上,
            # 关节角度统计量看不见,这是分类器把两者混为一谈的物理原因。
            # 肩髋坐标用于按躯干长度归一化,消掉机位远近的影响。
            "wrist_x": wr[0], "wrist_y": wr[1],
            "shoulder_x": sh[0], "shoulder_y": sh[1],
            "hip_x": hp[0], "hip_y": hp[1],
        })
        # 缓存 JPEG 字节而非原始帧: 1500 帧全彩 720p ≈ 4GB,双批并行曾把
        # 整机内存打爆(学生批 8 个视频 OOM 失败);JPEG 后 ≈ 200MB 封顶
        ok_enc, jpg = cv2.imencode(".jpg", frame,
                                   [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok_enc:
            frames_cache[fi] = (jpg, kpts.copy(), kscores.copy())
        if len(frames_cache) > 1500:
            frames_cache.pop(next(iter(frames_cache)))
    cap.release()

    n_ok = sum(1 for r in rows if "elbow_interior_deg" in r)
    if n_ok < 10:
        raise RuntimeError(f"有效人体帧太少({n_ok})")

    # 腕速 + 挥拍峰值
    wx = np.array([r.get("wrist_x", np.nan) for r in rows], float)
    wy = np.array([r.get("wrist_y", np.nan) for r in rows], float)
    dt = args.stride / fps
    speed = np.full(len(rows), np.nan)
    speed[1:] = np.hypot(np.diff(wx), np.diff(wy)) / dt
    speed_s = arv.moving_average(np.nan_to_num(speed), 5)
    for r, s in zip(rows, speed_s):
        r["wrist_speed_px_s"] = round(float(s), 1)

    from scipy.signal import find_peaks
    min_dist = max(1, int(0.6 / dt))
    peaks, props = find_peaks(speed_s, distance=min_dist,
                              height=np.nanpercentile(speed_s, 80))
    # top_peaks 只决定**导出几张关键帧截图**,不影响写盘的数据 ——
    # 角度 CSV 和关键点 npz 都是逐帧全量的。
    n_peaks = len(peaks)
    top = peaks[np.argsort(props["peak_heights"])[::-1][:args.top_peaks]] \
        if len(peaks) else []

    # CSV
    with open(os.path.join(out_dir, f"{name}_angles.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        keys = ["frame", "time_s", "elbow_interior_deg", "shoulder_deg",
                "knee_interior_deg", "trunk_lean_deg", "wrist_speed_px_s",
                # 轨迹坐标(2026-08-29 新增)。此前算了却在写盘这一步被丢掉,
                # 导致挥拍轨迹特征无从谈起,只能靠关节角度统计量,
                # 而那些量区分不了正手攻球/弧圈(实测跨视频仅 58%)。
                "wrist_x", "wrist_y", "shoulder_x", "shoulder_y",
                "hip_x", "hip_y"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # 完整关键点序列(骨架序列模型用;缺失帧不补,由下游按置信度处理)
    if kp_seq:
        np.savez_compressed(
            os.path.join(out_dir, f"{name}_keypoints.npz"),
            kpts=np.stack(kp_seq), scores=np.stack(ks_seq),
            frames=np.asarray(kp_frames, dtype=np.int32),
            fps=np.float32(fps), stride=np.int32(args.stride))

    # 曲线图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tt = [r["time_s"] for r in rows]
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].plot(tt, [r.get("elbow_interior_deg", np.nan) for r in rows], label="elbow")
    ax[0].plot(tt, [r.get("shoulder_deg", np.nan) for r in rows], label="shoulder")
    ax[0].plot(tt, [r.get("knee_interior_deg", np.nan) for r in rows], label="knee")
    ax[0].legend(fontsize=8); ax[0].set_ylabel("angle(deg)"); ax[0].set_title(name)
    ax[1].plot(tt, speed_s, color="purple")
    for p in top:
        ax[1].axvline(rows[p]["time_s"], color="red", ls="--", alpha=.6)
    ax[1].set_ylabel("wrist speed"); ax[1].set_xlabel("time(s)")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"{name}_curves.png"), dpi=110)
    plt.close()

    # 关键帧
    contact_elbows = []
    for rank, p in enumerate(sorted(top), 1):
        f_i = rows[p]["frame"]
        if f_i not in frames_cache:
            continue
        jpg, kpts, kscores = frames_cache[f_i]
        frame = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
        if frame is None:
            continue
        img = arv.draw_skeleton(frame, kpts, kscores)
        el = rows[p].get("elbow_interior_deg", np.nan)
        if not np.isnan(el):
            contact_elbows.append(el)
        cv2.putText(img, f"t={rows[p]['time_s']:.2f}s elbow={el:.0f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(out_dir, f"{name}_kf{rank}_f{f_i}.jpg"), img)

    return {
        "检出人体帧率": f"{n_ok/len(rows)*100:.0f}%",
        # 报真实检出数,不是被 top_peaks 截断后的数。之前报 len(top),
        # 永远是 3,日志上看着像"每个视频都只有 3 拍",会让人以为数据被截断。
        "挥拍次数": n_peaks,
        "导出关键帧": len(top),
        "触球肘角均值": round(float(np.mean(contact_elbows)), 1) if contact_elbows else "",
    }


if __name__ == "__main__":
    main()
