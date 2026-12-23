#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任务-032 · 第 2/3 步：用平台人框 + 平台骨架跑 GVHMR，18 个片段批量。

为什么这么接（不改仓库一行代码）
--------------------------------
官方 demo.py 的 run_preprocess() 三步全都依赖 bbx_xys：
  1. bbx      -> 只有 bbx.pt 不存在时才跑 YOLO tracker
  2. vitpose  -> VitPoseExtractor.extract(video, bbx_xys)，用框裁人
  3. vit_features -> Extractor.extract_video_features(video, bbx_xys)，用框裁人
所以只要**先把平台跟踪的框写进 preprocess/bbx.pt**、再让 vitpose.pt /
vit_features.pt 不存在，后两步就会拿我们的框重算，一步都不用改仓库。
这也是「喂平台人框」真正生效的唯一入口 —— 只换数据字典里的 bbx_xys
而沿用旧 vit_features，特征还是旧框裁出来的，等于没换。

片段怎么切
----------
服务器上没有 ffmpeg，用 cv2 按帧读、按 30fps 写 mp4（片段很短，重编码损失可忽略）。
坐标仍是原图坐标系，bbx 与 kp2d 都不需要缩放。

采样怎么补
----------
persons.npz 是每 4 帧一采，片段要逐帧框，所以对每帧在相邻采样之间线性插值
（越界的帧 clamp 到端点，并单独计数，不假装有数据）。

用法
----
  # 先只跑一个片段验证链路
  python hum32_batch.py --clips 0 --limit 1 --tag try1
  # 全量
  python hum32_batch.py --tag v1
  python hum32_batch.py --self-test
"""

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

HUM32 = "/gemini/code/zoo/hum32"
REPO = HUM32 + "/repos/GVHMR"
POSE_DIR = "/gemini/data-1/pose"
VIDEO_DIR = "/gemini/data-1/videos"
WORK = HUM32 + "/out/batch"
PERSON_MAP = HUM32 + "/code/person_map.json"
PNP_JSON = HUM32 + "/code/session_pnp.json"
CLIPS_CSV = HUM32 + "/code/clips.csv"
FPS = 30.0

COCO17 = ["nose", "l_eye", "r_eye", "l_ear", "r_ear",
          "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip",
          "l_knee", "r_knee", "l_ankle", "r_ankle"]


def log(msg):
    print("[batch] %s" % msg, flush=True)


_RUN_MOD = None


def run_module():
    """加载 hum32_gvhmr_run.py（复用其中的 build_data / smplx_to_coco17 / 加锁）。

    只加载一次：模块顶层有常量计算，每片段重跑一遍纯属浪费。
    """
    global _RUN_MOD
    if _RUN_MOD is None:
        spec = importlib.util.spec_from_file_location(
            "hum32_run", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "hum32_gvhmr_run.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _RUN_MOD = m
    return _RUN_MOD


# ---------------------------------------------------------------- 片段与框
def cut_clip(src, s0, s1, dst, fps=FPS):
    """按帧号切 [s0, s1]（含两端），返回实际写出的帧数。"""
    import cv2
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError("打不开视频 %s" % src)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
    vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    for _ in range(s1 - s0 + 1):
        ok, img = cap.read()
        if not ok:
            break
        vw.write(img)
        n += 1
    vw.release()
    cap.release()
    if n == 0:
        raise RuntimeError("切出 0 帧：%s %d-%d" % (src, s0, s1))
    return n, w, h


def interp_track(track, s0, s1):
    """把一个 track 的 4 帧采样骨架插值到 [s0,s1] 每一帧。

    返回 (kp (L,26,2), sc (L,26), n_clamp)：n_clamp 是落在采样范围外、
    只能 clamp 到端点的帧数（如实记账，不当成有观测）。
    """
    fr = np.asarray(track["fr"])
    kp = np.asarray(track["kp"])
    sc = np.asarray(track["sc"])
    frames = np.arange(s0, s1 + 1)
    L, J = len(frames), kp.shape[1]
    kp_i = np.zeros((L, J, 2), dtype=np.float64)
    sc_i = np.zeros((L, J), dtype=np.float64)
    order = np.argsort(fr)
    fr, kp, sc = fr[order], kp[order], sc[order]
    # 采样点里若有 nan，先按列填掉再插值，否则整条会变 nan
    for j in range(J):
        for c in range(2):
            col = kp[:, j, c]
            bad = ~np.isfinite(col)
            if bad.all():
                col[:] = 0.0
            elif bad.any():
                idx = np.arange(len(col))
                col[bad] = np.interp(idx[bad], idx[~bad], col[~bad])
            kp_i[:, j, c] = np.interp(frames, fr, col)
        sc_i[:, j] = np.interp(frames, fr, sc[:, j])
    n_clamp = int(((frames < fr.min()) | (frames > fr.max())).sum())
    return kp_i, sc_i, n_clamp


def bbox_from_kp(kp, sc, thr=0.3, pad=0.10):
    """每帧由有效关键点取外接框，再按人物高度 pad。

    用骨架推框而不是直接用跟踪框的原始 xyxy，是因为 persons.npz 只存了骨架。
    代价：头顶/脚底会比检测框略紧，靠 pad 与官方 base_enlarge=1.2 补回来。
    """
    L = kp.shape[0]
    out = np.zeros((L, 4), dtype=np.float64)
    for i in range(L):
        m = sc[i] > thr
        if m.sum() < 3:
            out[i] = np.nan
            continue
        p = kp[i][m]
        x1, y1 = p.min(0)
        x2, y2 = p.max(0)
        w, h = x2 - x1, y2 - y1
        dx, dy = w * pad, h * pad
        out[i] = [x1 - dx, y1 - dy, x2 + dx, y2 + dy]
    # 断帧用前后有效值补（不引入外推）
    ok = np.isfinite(out[:, 0])
    if ok.sum() == 0:
        raise RuntimeError("整段都没有有效关键点，无法定框")
    if (~ok).any():
        idx = np.arange(L)
        for c in range(4):
            out[~ok, c] = np.interp(idx[~ok], idx[ok], out[ok, c])
    return out


def detect_scale_jump(h, win=5, thr=2.0):
    """人框高度在 win 帧内突变 thr 倍 -> 认为这条 track 换了人。

    实测依据：v66 的 track 4 在帧 204->208 框高从 1160 px 掉到 215 px（5.4 倍），
    之后深度从 2 m 跳到 12 m。人不可能 5 帧内缩小 5 倍，只可能是跟踪 ID 换了人。
    这种片段如果不截断，后半段跑的是别人，报出来的指标全是错的。
    返回突变起始帧（相对片段起点），没有则 None。
    """
    h = np.asarray(h, dtype=np.float64)
    if len(h) <= win + 1:
        return None
    for i in range(len(h) - win):
        w = h[i:i + win + 1]
        if w.max() / max(w.min(), 1e-6) > thr:
            return i
    return None


def write_bbx(path, xyxy):
    """写官方 preprocess/bbx.pt：bbx_xyxy 与 bbx_xys 两份都要有。

    bbx_xys 必须用官方 get_bbx_xys_from_xyxy 转（内含 aspect 对齐 + base_enlarge），
    自己手算会和 ViT 裁剪口径不一致。
    """
    import torch
    import sys as _s
    if REPO not in _s.path:
        _s.path.insert(0, REPO)
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy

    t = torch.tensor(xyxy, dtype=torch.float32)
    xys = get_bbx_xys_from_xyxy(t, base_enlarge=1.2).float()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"bbx_xyxy": t, "bbx_xys": xys}, path)
    return xys


# ---------------------------------------------------------------- 单片段
def resolve_focal(session_key, w, h, pnp, mode):
    """按片段所属 session 取球台 PnP 标定的焦距。

    为什么不能给一个固定值：8 个场次的标定焦距从 621.7 到 1872.2，
    差 3 倍；给错就会让 3D 人的尺度整体错，而且错得很"自然"，看不出来。
    三种来源要分开记：
      pnp          标定表里有、且画幅尺寸与视频一致
      pnp_rescaled 尺寸不同，按宽度等比缩放（同源通常不会发生）
      estimate     该 session 没有球台标定 -> 用官方 estimate_K(画幅) 兜底，
                   尺度不可信，必须如实标注
    """
    if mode and mode != "auto":
        return float(mode), "manual", ""
    p = pnp.get(session_key)
    if p is not None:
        f0 = float(p["focal"])
        sw, sh = p["size"]
        if (int(sw), int(sh)) != (int(w), int(h)):
            return (f0 * w / float(sw), "pnp_rescaled",
                    "标定画幅 %dx%d 与视频 %dx%d 不同，按宽度缩放" % (sw, sh, w, h))
        return f0, "pnp", ""
    import sys as _s
    if REPO not in _s.path:
        _s.path.insert(0, REPO)
    from hmr4d.utils.geo.hmr_cam import estimate_K
    f = float(estimate_K(int(w), int(h))[0, 0])
    return f, "estimate", "该 session 不在球台标定表里，焦距只能按画幅估，尺度不可信"


def run_clip(official, model, rec, vid, s0, s1, tag, focal_mode, pnp, no_lock=False):
    """切片段 -> 写平台 bbx -> 官方前处理(用我们的框) -> 推理 -> 存 npz。"""
    import torch
    from hmr4d.utils.net_utils import detach_to_cpu

    src = "%s/v%s.mp4" % (VIDEO_DIR, vid)
    out_root = "%s/%s/v%s_%d_%d" % (WORK, tag, vid, s0, s1)
    os.makedirs(out_root, exist_ok=True)
    clip_mp4 = os.path.join(out_root, "clip_input.mp4")

    t0 = time.time()
    full_n = s1 - s0 + 1

    # 先把骨架/框按全长算出来，检查有没有「track 中途换人」的尺度突变；
    # 要截断就得在切视频之前决定，否则视频帧数和框数量对不上。
    P = np.load("%s/v%s_persons.npz" % (POSE_DIR, vid), allow_pickle=True)
    tid = rec["target_track"]
    track = {"fr": P["fr_%d" % tid], "kp": P["kp_%d" % tid], "sc": P["sc_%d" % tid]}
    kp_i, sc_i, n_clamp = interp_track(track, s0, s1)
    xyxy = bbox_from_kp(kp_i, sc_i)

    truncated = None
    keep = full_n
    jump = detect_scale_jump(xyxy[:, 3] - xyxy[:, 1])
    if jump is not None and 10 < jump < full_n - 10:
        hh = xyxy[:, 3] - xyxy[:, 1]
        truncated = {"at_offset": int(jump), "at_frame": int(s0 + jump),
                     "kept": int(jump)}
        log("  !! 框高在片段第 %d 帧（源帧 %d）突变 %.1f 倍，判为 track 换人，截断为前 %d 帧"
            % (jump, s0 + jump, float(hh[max(0, jump-5):jump+6].max() /
                                    max(hh[max(0, jump-5):jump+6].min(), 1e-6)), jump))
        keep = int(jump)

    n, w, h = cut_clip(src, s0, s0 + keep - 1, clip_mp4)
    if n != keep:
        log("  （视频实际只切到 %d 帧，按实际帧数走）" % n)
    kp_i, sc_i, xyxy = kp_i[:n], sc_i[:n], xyxy[:n]
    log("v%s %d-%d：切出 %d 帧 %dx%d，目标 track=%d，clamp %d 帧"
        % (vid, s0, s0 + n - 1, n, w, h, tid, n_clamp))

    focal, fsrc, fnote = resolve_focal(rec["session_key"], w, h, pnp, focal_mode)
    log("  焦距 %.2f 来源=%s %s" % (focal, fsrc, fnote))

    # 官方 cfg（会建目录、把片段重编码到 0_input_video.mp4）
    old = sys.argv
    sys.argv = ["demo.py", "--video", clip_mp4, "-s", "--output_root", out_root]
    try:
        cfg = official.parse_args_to_cfg()
    finally:
        sys.argv = old

    pre = os.path.join(cfg.preprocess_dir)
    os.makedirs(pre, exist_ok=True)
    # 关键：先放我们的 bbx，再删掉旧的 vitpose/vit_features，逼它用我们的框重算
    xys = write_bbx(cfg.paths.bbx, xyxy[:n])
    for k in ("vitpose", "vit_features"):
        p = getattr(cfg.paths, k, None)
        if p and os.path.exists(p):
            os.remove(p)
    log("  平台框写入 bbx.pt，bbx_xys 前 3 帧中心=(%.1f,%.1f) size=%.1f（官方 xys 口径）" %
        (float(xys[0, 0]), float(xys[0, 1]), float(xys[0, 2])))

    official.run_preprocess(cfg)
    pre_s = round(time.time() - t0, 2)
    log("  前处理完成 %.1fs（含切片段）" % pre_s)

    # 数据字典：kp2d 换成平台骨架的 COCO17（Halpe26 前 17 点即 COCO17）
    kp2d = np.concatenate([kp_i[:n, :17, :], sc_i[:n, :17, None]], axis=2)
    kp2d_t = torch.tensor(kp2d, dtype=torch.float32)

    run_mod = run_module()
    data, length = run_mod.build_data(pre, focal, w, h, kp2d_override=kp2d_t)
    assert length == n, "前处理帧数 %d 与切片 %d 不一致" % (length, n)

    t1 = time.time()
    with torch.no_grad():
        pred = detach_to_cpu(model.predict(data, static_cam=True))
    pred_s = round(time.time() - t1, 2)
    joints, nvert = run_mod.smplx_to_coco17(pred)
    peak = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
    torch.cuda.reset_peak_memory_stats()
    log("  推理 %.2fs，COCO17 %s，峰值 %.1f MiB" % (pred_s, joints.shape, peak))

    npz = os.path.join(out_root, "hum32_v%s_%d_%d.npz" % (vid, s0, s1))
    np.savez_compressed(
        npz,
        frames=np.arange(s0, s0 + n), t=(np.arange(s0, s0 + n) - s0) / FPS, fps=np.float32(FPS),
        joints_cam=joints.astype(np.float32),
        kp2d=kp2d[:n].astype(np.float32),
        bbx_xyxy=xyxy[:n].astype(np.float32),
        track_id=np.int32(tid),
        method="M2_gvhmr_rtmw_kp2d_platform_box",
        settings=json.dumps({
            "video_id": vid, "start": s0, "end": s1, "session_key": rec["session_key"],
            "focal": focal, "focal_source": fsrc, "focal_note": fnote,
            "width": w, "height": h,
            "bbox_source": "platform_persons.npz 插值+pad10%",
            "kp2d_source": "platform_persons.npz Halpe26 前17=COCO17",
            "person_confidence": rec["confidence"], "votes": rec["votes"],
            "clamp_frames": n_clamp, "preprocess_s": pre_s, "predict_s": pred_s,
            "truncated": truncated,
            "peak_vram_mib": peak,
        }, ensure_ascii=False),
    )
    return {"npz": npz, "frames": n, "track": tid, "preprocess_s": pre_s,
            "predict_s": pred_s, "fps": round(n / pred_s, 2) if pred_s else None,
            "peak_mib": peak, "clamp": n_clamp, "focal": round(focal, 2),
            "focal_source": fsrc, "session_key": rec["session_key"]}


# ---------------------------------------------------------------- 自检
def self_test():
    ok = True
    # 1) 插值：4 帧采样 -> 逐帧，中间值必须落在两端之间
    tr = {"fr": np.array([0, 4, 8]),
          "kp": np.stack([np.tile([0.0, 0.0], (26, 1)),
                          np.tile([40.0, 0.0], (26, 1)),
                          np.tile([80.0, 0.0], (26, 1))]),
          "sc": np.full((3, 26), 0.9)}
    kp, sc, nc = interp_track(tr, 0, 8)
    mid = kp[2, 0, 0]
    print("  1) 插值 fr=2 x=%.1f（应为 20.0），clamp=%d" % (mid, nc))
    ok &= abs(mid - 20.0) < 1e-6 and nc == 0

    # 2) 越界帧 clamp 要计数
    kp2, _, nc2 = interp_track(tr, -2, 10)
    print("  2) 越界 -2..10 clamp 帧数 = %d（应为 4）" % nc2)
    ok &= nc2 == 4

    # 3) 框：正立人形，pad 后应比原始外接框大
    kp3 = np.zeros((1, 26, 2)); sc3 = np.full((1, 26), 0.9)
    kp3[0, :, 0] = np.linspace(100, 200, 26)
    kp3[0, :, 1] = np.linspace(100, 400, 26)
    bb = bbox_from_kp(kp3, sc3)[0]
    print("  3) 框 %.1f,%.1f,%.1f,%.1f（应向外扩 10%%）" % tuple(bb))
    ok &= (bb[0] < 100 and bb[1] < 100 and bb[2] > 200 and bb[3] > 400)

    # 4) 全断帧要抛错，不能返回全 nan 让下游静默出错
    sc0 = np.zeros((1, 26))
    try:
        bbox_from_kp(kp3, sc0)
        print("  4) 全无有效点未抛错 -> FAIL")
        ok = False
    except RuntimeError:
        print("  4) 整段无有效点正确抛错")

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-map", default=PERSON_MAP)
    ap.add_argument("--clips", default=CLIPS_CSV)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--focal", default="auto",
                    help="auto=按片段 session 取球台标定；给数值则强制统一覆盖（仅用于对比探针）")
    ap.add_argument("--pnp", default=PNP_JSON)
    ap.add_argument("--skip", type=int, default=0, help="跳过前 N 个片段")
    ap.add_argument("--limit", type=int, default=0, help="只跑 N 个（0=全部）")
    ap.add_argument("--only-video", default="", help="只跑某个 video_id")
    ap.add_argument("--allow-weak", action="store_true", help="连 weak 片段也跑")
    ap.add_argument("--lock-wait", type=int, default=600)
    ap.add_argument("--init-video", default="", help="仅用于初始化模型 cfg 的占位视频")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    # 环境变量与 import 顺序：先拿到包装脚本里的整套 ENV_VARS 再设，
    # 否则 ViTPose/YOLO 的权重缓存目录会和已跑通的试跑不一致。
    run_mod = run_module()
    os.environ.update(getattr(run_mod, "ENV_VARS", {}))
    os.environ["PYTHONPATH"] = REPO
    os.chdir(REPO)
    sys.path.insert(0, REPO)

    pm = json.load(open(args.person_map, encoding="utf-8"))
    jobs = [c for c in pm["clips"] if c["target_track"] is not None]
    if args.only_video:
        jobs = [c for c in jobs if c["video_id"] == str(args.only_video)]
    if not args.allow_weak:
        skipped = [c for c in jobs if c["confidence"] != "ok"]
        jobs = [c for c in jobs if c["confidence"] == "ok"]
        for c in skipped:
            log("跳过 v%s %d-%d（%s）：%s" % (c["video_id"], c["start_frame"],
                                          c["end_frame"], c["confidence"], c["note"]))
    jobs = jobs[args.skip:]
    if args.limit:
        jobs = jobs[:args.limit]
    if not jobs:
        log("没有要跑的片段")
        return 0
    pnp = {}
    if os.path.exists(args.pnp):
        pnp = json.load(open(args.pnp, encoding="utf-8"))
    log("待跑 %d 个片段，tag=%s focal=%s（标定表 %d 个 session）" %
        (len(jobs), args.tag, args.focal, len(pnp)))

    # 锁：等锁超时和模型失败必须是两个退出码
    fd, waited = run_mod.acquire_lock(args.lock_wait)
    if fd is None:
        log("=== LOCK_TIMEOUT 等锁 %.0fs，先做不用显卡的步骤，过一会儿再试 ===" % waited)
        return 2
    log("拿到共用锁（等 %.1fs）" % waited)

    results, fails = [], []
    try:
        import torch
        import hydra
        # 官方 demo 模块（parse_args_to_cfg 里的 Hydra store 要在它自己上下文注册）
        spec2 = importlib.util.spec_from_file_location(
            "gvhmr_official_demo", REPO + "/tools/demo/demo.py")
        official = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(official)

        old = sys.argv
        # 只借这个 cfg 拿模型配置（模型与具体视频无关）；
        # 但 parse_args_to_cfg 会 assert 视频存在并复制一份，所以必须给个真文件。
        init_video = args.init_video or ("%s/tmp/smoke_v2_clip.mp4" % HUM32)
        if not os.path.exists(init_video):
            cand = ["%s/%s/v%s_%d_%d/clip_input.mp4" %
                    (WORK, args.tag, c["video_id"], c["start_frame"], c["end_frame"])
                    for c in jobs]
            cand = [p for p in cand if os.path.exists(p)]
            if not cand:
                raise RuntimeError("找不到可用于初始化 cfg 的视频，请用 --init-video 指定")
            init_video = cand[0]
        sys.argv = ["demo.py", "--video", init_video, "-s",
                    "--output_root", "%s/_init" % WORK]
        try:
            cfg = official.parse_args_to_cfg()
        finally:
            sys.argv = old
        model = hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().cuda()
        log("模型就绪")

        for k, rec in enumerate(jobs, 1):
            vid, s0, s1 = rec["video_id"], rec["start_frame"], rec["end_frame"]
            log("[%d/%d] v%s %d-%d track=%d（%s）" %
                (k, len(jobs), vid, s0, s1, rec["target_track"], rec["confidence"]))
            try:
                r = run_clip(official, model, rec, vid, s0, s1,
                             args.tag, args.focal, pnp)
                r.update(video_id=vid, start=s0, end=s1)
                results.append(r)
            except Exception as e:
                import traceback
                traceback.print_exc()
                fails.append({"video_id": vid, "start": s0, "end": s1, "error": str(e)[:300]})
                log("  失败：%s" % str(e)[:200])
    finally:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    summary = {"tag": args.tag, "focal": args.focal, "ok": len(results),
               "failed": len(fails), "results": results, "failures": fails,
               "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    sp = "%s/%s/summary.json" % (WORK, args.tag)
    os.makedirs(os.path.dirname(sp), exist_ok=True)
    json.dump(summary, open(sp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log("完成 %d / 失败 %d，摘要 %s" % (len(results), len(fails), sp))
    return 0 if not fails else 3


if __name__ == "__main__":
    sys.exit(main())
