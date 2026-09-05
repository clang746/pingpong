#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
乒乓球检测与追踪(Tier 3 起步:单机位 2D 轨迹 + 事件检测)。

方法(经典视觉,不用训练):
    1. 三帧差分: 当前帧同时与前一帧、后一帧做差再取交集,
       只留下"此刻在动的东西",天然滤掉静止背景。
    2. 小圆斑筛选: 面积在乒乓球合理范围、圆度达标的连通域为候选。
       运动员身体是大连通域,被面积上限自动排除。
    3. 就近跟踪: 用上一帧位置+速度预测本帧位置,选最近候选;
       短暂丢失时按速度惯性滑行(最多 coast_max 帧)。
    4. 事件检测: 平滑后的速度分量符号翻转 =
       vx 翻转 → 被击打(拍触球);vy 由正转负(图像坐标) → 弹跳(落台)。

⚠️ 诚实边界:
    - 参数(面积/圆度/差分阈值)按 1080p 以下、球占 4~12 像素直径调的,
      真实视频到手后必然要调参——这是预期内工作,不是缺陷。
    - 单机位只能给像素轨迹;真实速度(m/s)和 3D 轨迹需多机位+标定(Tier 3 主体)。
    - 若拍摄中有多个球同时飞(多球训练),目前只跟离预测最近的一个。

用法:
    python ball_tracker.py 视频.mp4 [--csv 输出.csv] [--annotate 输出.mp4]
    python ball_tracker.py --selftest    # 合成已知轨迹视频做真值对比
"""

import argparse
import os
import sys
import tempfile

import cv2
import numpy as np
from video_io import open_video


# ---------------- 检测与跟踪 ----------------

def detect_candidates(prev, cur, nxt, diff_thresh=20,
                      area_range=(8, 800), min_circularity=0.40,
                      min_brightness=160):
    """三帧差分找运动小圆斑。返回 [(cx, cy, area, circ, brightness), ...]。

    注意1: 球速慢时前后帧圆斑重叠,差分残留是"月牙形"而非整圆——
    因此先 CLOSE+膨胀把月牙补成实心块,圆度阈值也放宽到 0.40。
    (此参数组合经合成视频真值验证;曾用 OPEN+0.55 导致慢速段检出率仅 46%)
    注意2: min_brightness 亮度门槛——乒乓球是白/橙亮色,而选手的腿/鞋
    也会产生小而圆的运动斑块。真实视频实测曾锁死在选手裤腿上,
    加亮度过滤后黑色衣物直接出局。(球在暗场馆可调低此值)
    """
    d1 = cv2.absdiff(cur, prev)
    d2 = cv2.absdiff(cur, nxt)
    motion = cv2.min(d1, d2)
    _, mask = cv2.threshold(motion, diff_thresh, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = cur.shape[:2]
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (area_range[0] <= area <= area_range[1]):
            continue
        perim = cv2.arcLength(c, True)
        if perim <= 0:
            continue
        circ = 4 * np.pi * area / (perim * perim)
        if circ < min_circularity:
            continue
        m = cv2.moments(c)
        if m["m00"] == 0:
            continue
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        # 亮度: 当前帧质心 3px 邻域均值
        x0, x1 = max(0, int(cx) - 3), min(w, int(cx) + 4)
        y0, y1 = max(0, int(cy) - 3), min(h, int(cy) + 4)
        bright = float(cur[y0:y1, x0:x1].mean()) if x1 > x0 and y1 > y0 else 0.0
        if bright < min_brightness:
            continue
        out.append((cx, cy, area, circ, bright))
    return out


def track_ball_greedy(frames_gray, min_tracklet_len=5, min_tracklet_speed=2.5,
                      **det_kw):
    """**旧版**(2026-09-05 起不再是默认)。轨迹片段竞争式追踪,按"路径长度"评分。

    留着是为了 A/B 对比 —— 新版 `track_ball` 用重力筛,想看差多少就跑
    `python analysis/ball_tracker.py 视频 --compare`。

    **它的失败模式已经拍照存证**:选手的浅色衣服会产生几十个又小又亮的
    运动斑块,"路径长度"评分分不开衣服和球,实测锁在袖口/帽子上。

    返回 (N,2) 轨迹数组,丢失帧为 NaN。

    架构说明(真实视频教训):
    旧版"单假设就近跟踪"先锁上谁就一直跟谁——真实视频里先后锁死在
    选手裤腿(已用亮度过滤解决)和白色卫衣(亮度过滤治不了)上。
    改为: ① 每帧检测所有亮色小圆斑候选;② 按时间就近链接成 tracklet;
    ③ 用"球的运动学签名"筛选——够快(中位速度≥min_tracklet_speed px/帧)
      且够长(≥min_tracklet_len 帧);慢悠悠的衣袖/肢体片段直接淘汰;
    ④ 按 路径总长度(=长度×速度的综合) 从高到低,贪心填入时间轴。
    """
    n = len(frames_gray)
    # ① 每帧候选(差分跨2帧: 球慢时相邻帧圆斑重叠会吃掉差分信号,合成验证)
    cand_per_frame = [[] for _ in range(n)]
    for i in range(2, n - 2):
        cand_per_frame[i] = detect_candidates(frames_gray[i - 2], frames_gray[i],
                                              frames_gray[i + 2], **det_kw)

    # ② 链接 tracklet: {'frames': [i...], 'pts': [xy...], 'vel': xy, 'miss': int}
    tracklets, active = [], []
    for i in range(n):
        cands = [np.array(c[:2]) for c in cand_per_frame[i]]
        used = [False] * len(cands)
        for tr in active:
            pred = tr["pts"][-1] + tr["vel"]
            gate = max(60.0, 4.0 * float(np.linalg.norm(tr["vel"])) + 20.0)
            best_j, best_d = -1, gate
            for j, p in enumerate(cands):
                if used[j]:
                    continue
                d = float(np.linalg.norm(p - pred))
                if d < best_d:
                    best_j, best_d = j, d
            if best_j >= 0:
                p = cands[best_j]
                used[best_j] = True
                tr["vel"] = 0.5 * tr["vel"] + 0.5 * (p - tr["pts"][-1]) \
                    / max(1, i - tr["frames"][-1])
                tr["frames"].append(i)
                tr["pts"].append(p)
                tr["miss"] = 0
            else:
                tr["miss"] += 1
        # 关闭失配过久的
        still = []
        for tr in active:
            (tracklets if tr["miss"] > 3 else still).append(tr)
        active = still
        # 未匹配候选开新 tracklet
        for j, p in enumerate(cands):
            if not used[j]:
                active.append({"frames": [i], "pts": [p],
                               "vel": np.zeros(2), "miss": 0})
    tracklets += active

    # ③ 运动学签名筛选
    # 关键教训(真实视频): 挥拍时持拍手和球一样快,"速度"筛不掉衣袖/手。
    # 但球会**横穿球台**(x 净跨度大),手只在半区内摆动(净跨度小)——
    # 因此要求 x 跨度 ≥ 画面宽度的 18%,评分 = x跨度 × 中位速度。
    frame_w = frames_gray[0].shape[1] if n else 640
    min_span_x = 0.18 * frame_w
    good = []
    for tr in tracklets:
        if len(tr["frames"]) < min_tracklet_len:
            continue
        pts = np.array(tr["pts"], dtype=float)
        steps = np.diff(tr["frames"])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1) / np.maximum(steps, 1)
        med_speed = float(np.median(seg))
        if med_speed < min_tracklet_speed:
            continue  # 太慢: 肢体/衣物
        span_x = float(np.ptp(pts[:, 0]))  # np.ptp: NumPy 2.x 移除了 ndarray.ptp 方法
        if span_x < min_span_x:
            continue  # 横向跨度小: 挥动的手/拍,不是穿台飞行的球
        score = span_x * med_speed
        good.append((score, tr))

    # ④ 贪心占位
    track = np.full((n, 2), np.nan)
    occupied = np.zeros(n, dtype=bool)
    for score, tr in sorted(good, key=lambda x: -x[0]):
        idx = np.array(tr["frames"])
        overlap = occupied[idx].mean() if len(idx) else 1.0
        if overlap > 0.3:
            continue
        for f, p in zip(tr["frames"], tr["pts"]):
            if not occupied[f]:
                track[f] = p
                occupied[f] = True
    return track


# ---------------- 新版:用重力挑轨迹 ----------------
#
# ## 为什么换掉旧版
#
# 旧版按"路径长度 = x跨度 × 中位速度"给 tracklet 打分。真实视频里这个分数
# **分不开球和衣服**:选手的浅色卫衣/羽绒服在动的时候会产生二三十个
# 又小、又圆、又亮的运动斑块,跨度和速度都不比球差。
#
# 实测存证(2026-09-05,back__004 第 900~1100 帧):球明明被检出来了
# (在球台上方,候选里有),而最终选中的点落在选手的袖口和帽子上。
# 整片重力自检 21 个视频 0 个过关,开口向上只占 52~68%。
#
# ## 换成什么
#
# **球是这个画面里唯一服从自由落体的东西。** 衣服、手、球拍都由肌肉驱动,
# 加速度方向随便变;球一旦离拍,图像里的 y(t) 必然是开口向下的抛物线
# (图像 y 向下,所以二次项系数 > 0),而且二次项系数在**同一段视频里是常数**
# —— 它只由"每米多少像素"决定,和球速、发球角度、旋转全都无关。
#
# 所以判据从"跑得远不远"换成"服不服从重力"。这条几何上就把衣服排除了。
#
# ## 两遍
#
# 第一遍二次项系数**自由拟合**,只要求它为正、残差小,拿到一堆值取中位数
# → 这段视频的重力尺度 a_hat。第二遍把系数**锁在 a_hat 附近**再筛一次。
# 第一遍定尺度、第二遍用尺度,比一上来就假设尺度稳,也不需要任何标注。
#
# ## 这会不会让重力自检变成同义反复
#
# **会,而且必须说清楚。** 用重力筛完再用"开口向上占比"验收,那个数字
# 必然接近 100%,它不再是证据。真正还站得住的验收有三条,都在别处:
#
#   1. **幅值**:a_hat 是从球的运动**自己估**出来的,9.81×躯干长是从
#      **人体尺寸**独立预测的。两个来源毫无关系,对得上才说明跟对了。
#   2. **合成真值**:`--selftest` 里球的轨迹是已知的,直接比位置误差。
#   3. **人眼看帧**:`--annotate` 出图,球在不在圈里一看就知道。
#
# 这三条一条都不能省 —— 项目里"自己标定的判据自己验"已经栽过两次。

def _fit_gravity(fr, xs, ys, a_fix=None):
    """一段点拟合"匀加速下落 + 匀速平移"。→ (a, 残差, 预测函数) 或 None

    fr 是帧号(不是秒),所以 a 的单位是 px/帧²。换算成 px/秒² 要 ×fps²。
    a_fix 给定时只拟合剩下的一次项和常数项(第二遍用)。
    """
    fr = np.asarray(fr, float)
    t = fr - fr[0]
    ys = np.asarray(ys, float)
    xs = np.asarray(xs, float)
    if len(t) < 3:
        return None
    if a_fix is None:
        cy = np.polyfit(t, ys, 2)
        a = float(cy[0])
    else:
        a = float(a_fix)
        cy = np.concatenate(([a], np.polyfit(t, ys - a * t * t, 1)))
    cx = np.polyfit(t, xs, 1)          # x 方向不受重力,一次就够
    resid = np.hypot(ys - np.polyval(cy, t), xs - np.polyval(cx, t))
    return a, float(np.sqrt(np.mean(resid ** 2))), (fr[0], cx, cy)


def _predict(model, frame):
    f0, cx, cy = model
    t = frame - f0
    return float(np.polyval(cx, t)), float(np.polyval(cy, t))


def _gravity_runs(tr, win, tol, a_fix=None, a_band=None, min_a=1e-3):
    """一条 tracklet 里哪些帧落在"服从重力"的窗口内。

    → (被支持的帧集合, [该窗口拟合出的 a ...])

    **必须逐窗口看,不能整条看。** 一条 tracklet 常常跨过落台或击球,
    整条拟合必然拟合不住;而窗口只要不跨事件就干净。
    """
    fr = np.asarray(tr["frames"], float)
    pts = np.asarray(tr["pts"], float)
    good, avals = set(), []
    for s in range(0, len(fr) - win + 1):
        sl = slice(s, s + win)
        if fr[s + win - 1] - fr[s] > win + 3:      # 窗内断得太开,不算
            continue
        r = _fit_gravity(fr[sl], pts[sl, 0], pts[sl, 1], a_fix)
        if r is None:
            continue
        a, rms, _ = r
        if a <= min_a or rms > tol:
            continue
        if a_band and not (a_band[0] <= a <= a_band[1]):
            continue
        good.update(int(f) for f in fr[sl])
        avals.append(a)
    return good, avals


def _link_tracklets(cand_per_frame, n, gate_base=45.0, max_miss=3):
    """把逐帧候选按时间就近链成 tracklet。

    和旧版的唯一区别:**一个候选可以被两条 tracklet 同时认领**。
    旧版是独占的,谁先匹配上谁拿走 —— 结果是衣服上的 tracklet 先起步,
    把球那一帧的候选抢走,球的链就断了。让它们并存,后面用重力去分。
    """
    tracklets, active = [], []
    for i in range(n):
        cands = [np.array(c[:2], float) for c in cand_per_frame[i]]
        claims = [0] * len(cands)
        for tr in active:
            pred = tr["pts"][-1] + tr["vel"] * max(1, i - tr["frames"][-1])
            gate = max(gate_base, 3.0 * float(np.linalg.norm(tr["vel"])) + 15.0)
            best_j, best_d = -1, gate
            for j, p in enumerate(cands):
                if claims[j] >= 2:          # 最多两条链共用,免得指数爆炸
                    continue
                d = float(np.linalg.norm(p - pred))
                if d < best_d:
                    best_j, best_d = j, d
            if best_j >= 0:
                p = cands[best_j]
                claims[best_j] += 1
                step = max(1, i - tr["frames"][-1])
                tr["vel"] = 0.5 * tr["vel"] + 0.5 * (p - tr["pts"][-1]) / step
                tr["frames"].append(i)
                tr["pts"].append(p)
                tr["miss"] = 0
            else:
                tr["miss"] += 1
        still = []
        for tr in active:
            (tracklets if tr["miss"] > max_miss else still).append(tr)
        active = still
        for j, p in enumerate(cands):
            if claims[j] == 0:
                active.append({"frames": [i], "pts": [p],
                               "vel": np.zeros(2), "miss": 0})
    return tracklets + active


def track_ball(frames_gray, win=7, min_run=5, tol=None, **det_kw):
    """按重力挑出球的轨迹。返回 (N,2),丢失帧为 NaN。

    参数只有一个需要解释:`win` 是判重力用的滑窗帧数。7 帧 @30fps ≈ 0.23 秒,
    比"两次事件之间"(击球到落台约 0.3~0.5 秒)短,所以窗内一般不跨事件。
    调大更严更准、检出更少;调小会开始把手的摆动认成抛物线。
    """
    track, _ = track_ball_segments(frames_gray, win, min_run, tol, **det_kw)
    return track


def track_ball_segments(frames_gray, win=7, min_run=5, tol=None, **det_kw):
    """→ (轨迹 (N,2), 飞行段列表)

    飞行段是给**落点检测**用的:每段是一次不含事件的自由飞行,
    带着拟合好的抛物线模型,落台就发生在相邻两段之间。
    每段 {'frames': [...], 'a': 二次项(px/帧²), 'rms': 残差, 'model': (f0,cx,cy)}
    """
    n = len(frames_gray)
    if n < win + 4:
        return np.full((n, 2), np.nan), []
    h, w = frames_gray[0].shape[:2]
    if tol is None:
        # 质心噪声约 2~3px,再按画面对角线给一点余量(高分辨率下球更大更抖)
        tol = 3.0 + 0.0035 * float(np.hypot(w, h))

    cand_per_frame = [[] for _ in range(n)]
    for i in range(2, n - 2):
        cand_per_frame[i] = detect_candidates(frames_gray[i - 2], frames_gray[i],
                                              frames_gray[i + 2], **det_kw)
    tracklets = [t for t in _link_tracklets(cand_per_frame, n)
                 if len(t["frames"]) >= win]

    # 第一遍:自由拟合,估这段视频的重力尺度
    all_a = []
    for tr in tracklets:
        all_a += _gravity_runs(tr, win, tol)[1]
    if len(all_a) < 5:
        return np.full((n, 2), np.nan), []
    a_hat = float(np.median(all_a))
    band = (a_hat * 0.45, a_hat * 2.2)      # 放宽两倍:球台远近本来就差一截

    # 第二遍:系数锁在尺度附近再筛一次,然后按"被重力支持的帧数"贪心占位
    scored = []
    for tr in tracklets:
        good, _ = _gravity_runs(tr, win, tol, a_band=band)
        if len(good) >= min_run:
            scored.append((len(good), tr, good))
    scored.sort(key=lambda x: -x[0])

    track = np.full((n, 2), np.nan)
    for _, tr, good in scored:
        for f, p in zip(tr["frames"], tr["pts"]):
            if f in good and np.isnan(track[f, 0]):
                track[f] = p

    # 切成飞行段。**不能只按"检出有没有断"来切。**
    #
    # 第一版就是那么做的,合成视频立刻打脸:球 98% 的帧都检得到,整段
    # 一个缺口都没有,于是 125 帧被当成**一段**飞行,残差 109 像素 ——
    # 而这 125 帧里明明有一次击打和一次落台。
    #
    # 飞行段的定义是"中间没有事件",判据只能是**抛物线还拟不拟得住**:
    # 从一帧开始往后贪心地加,加到残差超标就收口,下一段从收口处重新起步。
    # 落台就发生在两段的接缝上 —— 这正是 ball_landing 要找的东西。
    runs, cur = [], []
    for i in range(n):
        if not np.isnan(track[i, 0]):
            if cur and i - cur[-1] > 2:
                runs.append(cur)
                cur = []
            cur.append(i)
    if cur:
        runs.append(cur)

    out = []
    for run in runs:
        fr = np.array(run)
        i = 0
        while i < len(fr) - min_run + 1:
            best = None
            j = i + min_run
            while j <= len(fr):
                r = _fit_gravity(fr[i:j], track[fr[i:j], 0], track[fr[i:j], 1])
                if r is None or r[1] > tol:
                    break
                best, j = (j, r), j + 1
            if best is None:
                i += 1
                continue
            j, (a, rms, model) = best
            out.append({"frames": [int(f) for f in fr[i:j]], "a": a,
                        "rms": rms, "model": model})
            i = j          # 下一段从接缝处起步,落台点就在这个接缝上
    return track, out


def detect_events(track, fps, smooth_win=5, min_speed=None, debounce_s=0.30):
    """从轨迹找方向反转事件。

    返回 list[dict]: {frame, type}  type ∈ {"被击打(vx反转)", "弹跳(vy反转)"}
    min_speed: 反转前后该分量平均速度须超过此值(px/帧)。None=自适应:
               取全片运动速度中位数的 30%(真实视频里固定 1.5 太低,噪声爆炸)。
    debounce_s: 同类事件最小间隔秒数——质心抖动会在真反转附近产生连环假反转,
                合并为第一个。(真实视频实测 36 秒曾报 300+ 事件,去抖后回归合理量级)
    """
    # 预处理: 短缺口插值(≤5帧)。球在触拍瞬间最快(运动模糊最重)+
    # 紧贴球拍(差分斑块合并),轨迹恰在击球时刻断档 → 事件窗口带 NaN 全漏报。
    # (真实视频实测: 36秒对打应有~60次击打,插值前只检出 9 次)
    track = np.array(track, dtype=float, copy=True)
    for d in range(2):
        col = track[:, d]
        ok = ~np.isnan(col)
        if ok.sum() < 2:
            continue
        gaps_ok = ok.copy()
        # 只填 ≤5 帧的内部缺口
        i = 0
        n_t = len(col)
        while i < n_t:
            if not ok[i]:
                j = i
                while j < n_t and not ok[j]:
                    j += 1
                if 0 < i and j < n_t and (j - i) <= 5:
                    col[i:j] = np.interp(np.arange(i, j),
                                         [i - 1, j], [col[i - 1], col[j]])
                i = j
            else:
                i += 1

    v = np.full_like(track, np.nan)
    v[1:] = np.diff(track, axis=0)
    for d in range(2):
        col = v[:, d]
        ok = ~np.isnan(col)
        if ok.sum() > smooth_win:
            sm = np.convolve(np.nan_to_num(col), np.ones(smooth_win) / smooth_win,
                             mode="same")
            col[ok] = sm[ok]
    if min_speed is None:
        speeds = np.linalg.norm(np.nan_to_num(v), axis=1)
        moving = speeds[speeds > 0.5]
        min_speed = max(1.5, 0.3 * float(np.median(moving))) if moving.size else 1.5

    events = []
    last_of = {}  # type -> frame(去抖)
    w = max(3, int(round(0.10 * fps)))  # 反转前后各取 ~0.1 秒平均判符号
    debounce = int(debounce_s * fps)
    for i in range(w, len(track) - w):
        for d, name in [(0, "被击打(vx反转)"), (1, "弹跳(vy反转)")]:
            pre = v[i - w:i, d]
            post = v[i:i + w, d]
            if np.isnan(pre).any() or np.isnan(post).any():
                continue
            if (np.abs(pre.mean()) > min_speed and np.abs(post.mean()) > min_speed
                    and np.sign(pre.mean()) != np.sign(post.mean())):
                if name in last_of and i - last_of[name] < debounce:
                    continue
                last_of[name] = i
                events.append({"frame": i, "type": name})
    return events


# ---------------- 合成真值视频(自检用) ----------------

def _make_synthetic_ball_video(path, w=640, h=480, fps=60.0, seed=5):
    """已知轨迹: 球从左向右飞,f_hit 处被"击打"(vx反转),f_bounce 处"落台弹起"(vy反转)。
    返回 (真值轨迹 (N,2), hit帧, bounce帧)。"""
    rng = np.random.default_rng(seed)
    n = 150
    table_y = 400.0
    truth = np.full((n, 2), np.nan)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(path, fourcc, fps, (w, h))

    pos = np.array([90.0, 220.0])
    vel = np.array([6.5, -2.5])
    g = 0.12
    hit_frame, bounce_frame = None, None
    yy, xx = np.mgrid[0:h, 0:w]
    background = (50 + 30 * yy / h + 15 * xx / w).astype(np.float32)

    for i in range(n):
        frame = background.copy()
        # 移动的"运动员"大色块(左右晃)
        px = int(w * 0.82 + 18 * np.sin(2 * np.pi * i / 90))
        cv2.ellipse(frame, (px, int(h * 0.55)), (45, 110), 0, 0, 360, 120, -1)
        # 球台横线
        cv2.line(frame, (0, int(table_y) + 6), (w, int(table_y) + 6), 90, 4)

        # 球运动学(g/初速经过核算: 击打约 f53, 弹跳约 f115, 两事件分离且都在画面内)
        vel[1] += g
        pos = pos + vel
        if hit_frame is None and pos[0] > w * 0.68:      # 被"击打": vx 反转
            vel[0] = -6.0
            vel[1] = -1.0
            hit_frame = i
        if bounce_frame is None and hit_frame is not None and pos[1] >= table_y:
            pos[1] = table_y
            vel[1] = -abs(vel[1]) * 0.85                  # 弹跳: vy 反转
            bounce_frame = i
        if 0 <= pos[0] < w and 0 <= pos[1] < h:
            cv2.circle(frame, (int(round(pos[0])), int(round(pos[1]))), 5, 235, -1)
            truth[i] = pos

        frame += rng.normal(0, 2.5, (h, w)).astype(np.float32)
        vw.write(cv2.cvtColor(np.clip(frame, 0, 255).astype(np.uint8),
                              cv2.COLOR_GRAY2BGR))
    vw.release()
    return truth, hit_frame, bounce_frame


def selftest():
    print("=" * 62)
    print("球追踪自检(合成已知轨迹视频)")
    print("=" * 62)
    tmp = os.path.join(tempfile.gettempdir(), "ball_selftest.mp4")
    truth, hit_f, bounce_f = _make_synthetic_ball_video(tmp)
    print(f"合成视频: {tmp}  真值: 击打@f{hit_f}, 弹跳@f{bounce_f}")

    cap = open_video(tmp)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()

    track = track_ball(frames)
    fails = 0

    valid_truth = ~np.isnan(truth[:, 0])
    valid_both = valid_truth & ~np.isnan(track[:, 0])
    coverage = valid_both.sum() / valid_truth.sum()
    ok = coverage >= 0.85
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 1. 检出率 {coverage*100:.0f}% (要求≥85%)")

    err = np.linalg.norm(track[valid_both] - truth[valid_both], axis=1)
    ok = np.mean(err) <= 3.0
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 2. 平均位置误差 {np.mean(err):.2f}px "
          f"(最大 {np.max(err):.2f}, 要求均值≤3)")

    events = detect_events(track, 60.0)
    hits = [e["frame"] for e in events if "vx" in e["type"]]
    bounces = [e["frame"] for e in events if "vy" in e["type"]]
    ok = any(abs(f - hit_f) <= 4 for f in hits)
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 3. 击打事件: 真值 f{hit_f}, 检出 {hits} (要求±4)")
    ok = any(abs(f - bounce_f) <= 4 for f in bounces)
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 4. 弹跳事件: 真值 f{bounce_f}, 检出 {bounces} (要求±4)")

    print("-" * 62)
    print("全部通过" if fails == 0 else "%d 项失败" % fails)
    return fails


def main():
    # 控制台默认 GBK,输出里有中文/符号会直接抛 UnicodeEncodeError
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="乒乓球检测追踪")
    ap.add_argument("video", nargs="?")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--annotate", default=None, help="输出带标注的视频")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(1 if selftest() else 0)
    if not args.video:
        ap.error("需要视频文件或 --selftest")
    if not args.video.isascii():
        print("[警告] 路径含非英文字符,OpenCV 可能打不开。")

    cap = open_video(args.video)
    if not cap.isOpened():
        sys.exit(f"[错误] 无法打开视频: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, frames_bgr = [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_bgr.append(fr if args.annotate else None)
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    print(f"读入 {len(frames)} 帧 @ {fps:.1f}fps")

    track = track_ball(frames)
    events = detect_events(track, fps)
    n_det = (~np.isnan(track[:, 0])).sum()
    print(f"球检出 {n_det}/{len(frames)} 帧 ({n_det/len(frames)*100:.0f}%)")
    for e in events:
        print(f"  事件: f{e['frame']} ({e['frame']/fps:.2f}s) {e['type']}")

    if args.csv:
        import csv as _csv
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
            wtr = _csv.writer(f)
            wtr.writerow(["frame", "time_s", "x_px", "y_px"])
            for i, (x, y) in enumerate(track):
                wtr.writerow([i, round(i / fps, 4),
                              "" if np.isnan(x) else round(x, 1),
                              "" if np.isnan(y) else round(y, 1)])
        print(f"轨迹 CSV: {args.csv}")

    if args.annotate:
        h, w = frames[0].shape
        vw = cv2.VideoWriter(args.annotate, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        ev_frames = {e["frame"]: e["type"] for e in events}
        for i, fr in enumerate(frames_bgr):
            img = fr.copy()
            if not np.isnan(track[i, 0]):
                cv2.circle(img, (int(track[i, 0]), int(track[i, 1])), 10, (0, 0, 255), 2)
            # 画最近 20 帧轨迹尾巴
            for j in range(max(1, i - 20), i + 1):
                if not (np.isnan(track[j - 1, 0]) or np.isnan(track[j, 0])):
                    cv2.line(img, tuple(track[j - 1].astype(int)),
                             tuple(track[j].astype(int)), (0, 255, 255), 2)
            if i in ev_frames:
                cv2.putText(img, ev_frames[i], (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            vw.write(img)
        vw.release()
        print(f"标注视频: {args.annotate}")


if __name__ == "__main__":
    main()
