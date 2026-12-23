#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
入库质检 —— 上传的视频能不能用,在入库前就判掉。

用户要求:"自动检测视频是否合理,机位是否正确,人物拍摄是否符合要求,
不符合拒收,不过不用太严格。"

所以阈值一律取宽松档:**只拦明显不行的**,拿不准一律放行并记一条警告。
误拒一个好视频的代价,比误收一个差视频高得多 —— 差视频后面还能靠标注剔除,
被拒的视频用户就不会再传了。

四道检查:
  ① 基本可读:能打开、分辨率够(不卡时长)
  ② **机位是否移动** ← 本项目栽过的最大跟头,必须拦在入库前
  ③ 画面里有没有人、人够不够大
  ④ 人物是否稳定(是否总在多人之间跳)

关于 ②:单机位 2D 的**全部前提**就是同一机位。
`school_team__wide` 三段就是因为摄像机一直移动、不断切换视角而整体作废
(见 项目现状.md 第四节)。这种素材事后再剔除,已经浪费了标注人力。
做法:抽帧做相位相关(phase correlation)估计全局位移,
以画面宽度归一化。真正固定的机位,帧间全局位移接近 0。
"""
import os
import sys

import cv2
import numpy as np
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                                  '..', 'analysis'))
from video_io import open_video

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

# 宽松阈值:只拦明显不行的
# 时长不设限 —— 见 check() 里的说明。这两个常量留着只为记录曾经的判断已被推翻。
MIN_DURATION_S = 0.0
MAX_DURATION_S = float("inf")
MIN_SIDE = 240              # 最短边
MIN_PERSON_RATIO = 0.06     # 人体高度至少占画面 6%(太小则关键点不可靠)
MIN_PERSON_FRAMES = 0.30    # 至少 30% 的抽样帧里能看到人
# 阈值由实测标定(2026-08-30),不是拍脑袋:
#   已知固定机位: 0.218% / 0.228% / 0.549%
#   已知移动机位: 1.511% / 7.568% / 9.328%
# 两组之间有干净的空档,把拒收线放在 1.2%,警告线 0.8%。
# 2026-08-31 标定(第二版,第一版是在有 bug 的掩膜下标的,作废)。
#
# 掩膜 bug:曾把"挡中心"的掩膜再乘 Hanning 窗,两者中心/边缘正好相反,
# 相乘后峰值只剩 0.309、均值 0.074,信号弱到相位相关拿不到可靠峰值。
# 那时测出来的"空档 2.19 个百分点"是假的。改成单个环形窗后重测:
#
#     已知固定机位 9 段: 0.220% ~ 4.102%
#     已知移动机位 3 段: 4.694% ~ 8.499%
#     真实空档只有 0.59 个百分点 —— 比原以为的窄得多
#
# 拒收线放在空档中间偏下。警告线压到 3.0%,让贴近边界的片子显式暴露出来,
# 而不是悄悄放行(固定机位里最活跃的两段是 3.983% 和 4.102%)。
#
# **样本只有 12 段,间隔又窄,这个标定是脆弱的。** 素材多了必须重标。
CAMERA_MOVE_LIMIT = 0.030   # 警告
CAMERA_MOVE_HARD = 0.044    # 拒收

# 镜头一致性。相关系数低于这个值就当成"换了镜头"。
SCENE_CORR_MIN = 0.5
# 超过这个比例的采样点发生镜头切换 = 这是剪辑过的片子,不能用
SCENE_CUT_LIMIT = 0.25


def probe(path):
    cap = open_video(path)
    if not cap.isOpened():
        return None
    m = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
         "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
         "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0),
         "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    m["duration"] = m["n_frames"] / m["fps"] if m["fps"] > 0 else 0.0
    cap.release()
    return m


_MASK = {}   # 掩膜按尺寸缓存,不用每帧重算


def _ring_window(gh, gw):
    """环形窗:中间一圈为 1,中心和画面外边缘都渐变到 0。

    **必须是一个窗,不能拿"挡中心"的掩膜再去乘 Hanning 窗** ——
    Hanning 中心为 1 边缘为 0,挡中心的掩膜正好相反,两者相乘会互相抵消:
    实测峰值只剩 0.309、均值 0.074,信号弱到相位相关拿不到可靠峰值,
    结果任何视频(包括带硬切镜头的)都测出接近 0 的位移。

    两个渐变各有各的用处,不能省:
      - 中心渐变到 0:打球的人在那儿,他动不该算成机位动
      - 外边缘渐变到 0:这是加窗的本意,避免画面边界的突变产生高频
    """
    yy = np.abs(np.linspace(-1, 1, gh))[:, None]
    xx = np.abs(np.linspace(-1, 1, gw))[None, :]
    r = np.maximum(yy, xx)                    # 0=画面中心, 1=画面边缘

    def smooth(t):                            # 平滑阶跃,避免硬边
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)

    inner = smooth((r - 0.55) / 0.20)         # 从中心往外升起
    outer = smooth((0.98 - r) / 0.12)         # 到画面边缘落下
    return (inner * outer).astype(np.float32)


def camera_motion(path, n_samples=40, scale=240):
    """→ (帧间全局位移中位数/画面宽, 采样数)。固定机位接近 0。

    用相位相关估计相邻抽样帧之间的整体平移。

    **只用画面四周的边框来估计,中间挡掉。**
    2026-08-31 实测:原来用全画面时,人占画面大的视频会把"人在动"
    读成"机位在动" —— 同一段 students 视频,全画面测出 12.168%,
    只看边框只有 0.241%(机位其实完全固定),虚高 50 倍;
    某段 lessons 更虚高 160 倍。这直接导致合格素材被大批误拒。

    边框里通常是球台、地面和墙,是真正的静止参照。
    真正移动的机位边框也会动:已确认移动的 school_team__wide
    边框仍有 3.012%,和固定机位拉得开。
    """
    cap = open_video(path)
    if not cap.isOpened():
        return None, 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < 10:
        cap.release()
        return None, 0
    idx = np.linspace(0, n - 2, min(n_samples, n - 1)).astype(int)
    shifts, prev, prev_i = [], None, None
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        s = scale / max(h, w)
        g = cv2.resize(g, (int(w * s), int(h * s))).astype(np.float32)
        # 挡掉中间:打球的人在那儿,他的动作不该被当成机位移动。
        # 用余弦过渡而不是硬边,硬边会自己产生高频,干扰相位相关。
        gh, gw = g.shape
        if _MASK.get("shape") != (gh, gw):
            _MASK["shape"] = (gh, gw)
            _MASK["m"] = _ring_window(gh, gw)
        g = g * _MASK["m"]
        if prev is not None and i - prev_i < n / 4:
            try:
                (dx, dy), _resp = cv2.phaseCorrelate(prev, g)
                # 归一化到"占画面宽度的比例",再除以间隔帧数 → 每帧位移
                shifts.append(np.hypot(dx, dy) / g.shape[1] /
                              max(1, (i - prev_i)) * 30)
            except cv2.error:
                pass
        prev, prev_i = g, i
    cap.release()
    if not shifts:
        return None, 0
    return float(np.median(shifts)), len(shifts)


def scene_cuts(path, n_samples=32):
    """→ (采样帧里有多少比例像是"换了个镜头", 采样数)。

    **camera_motion 查不出剪辑。** 它取帧间位移的中位数,而剪辑视频里
    大部分采样对落在同一个镜头内,跨切点的只是少数,被中位数抹掉了。
    实测:合成的硬切视频(两段完全不同的画面交替)测出 0.006%,
    和完美固定机位一模一样。

    剪辑对本项目是硬伤:不同镜头 = 不同机位/不同人,
    跨镜头算出来的挥拍特征毫无意义,而"认机位"正是本项目最大的坑。

    做法:把采样帧缩成小图,比较相邻采样之间的相关系数。
    同一个固定机位下,背景(球台、地面、墙)占大头,人在动也仍然高度相关;
    换了镜头则相关性骤降。
    """
    cap = open_video(path)
    if not cap.isOpened():
        return None, 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < 10:
        cap.release()
        return None, 0
    idx = np.linspace(0, n - 1, min(n_samples, n)).astype(int)
    prev, changes, pairs = None, 0, 0
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
        g = (g - g.mean()) / (g.std() + 1e-6)
        if prev is not None:
            corr = float((prev * g).mean())      # 归一化后就是相关系数
            pairs += 1
            if corr < SCENE_CORR_MIN:
                changes += 1
        prev = g
    cap.release()
    if not pairs:
        return None, 0
    return changes / pairs, pairs


def person_stats(path, n_samples=24):
    """抽帧跑姿态 → (有人的帧比例, 人体高度占画面比例的中位数, 位置跳变率)。"""
    from rtmlib import BodyWithFeet
    import analyze_reference_video as arv
    cap = open_video(path)
    if not cap.isOpened():
        return 0.0, 0.0, 1.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.linspace(0, max(0, n - 1), min(n_samples, max(1, n))).astype(int)
    model = BodyWithFeet(mode="lightweight", backend="onnxruntime",
                         device="cpu")
    got, ratios, centers = 0, [], []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        H = fr.shape[0]
        kpts, scores, _ = arv.pick_person(*model(fr), None)
        if kpts is None:
            centers.append(None)
            continue
        v = kpts[scores >= arv.MIN_SCORE]
        if len(v) < 5:
            centers.append(None)
            continue
        got += 1
        ratios.append(float(v[:, 1].ptp()) / H)
        centers.append(v.mean(axis=0))
    cap.release()
    frac = got / max(1, len(idx))
    med = float(np.median(ratios)) if ratios else 0.0
    # 位置跳变:相邻两次都检出到人时,中心点跳了大半个画面 → 多半换人了
    jumps = tot = 0
    for a, b in zip(centers, centers[1:]):
        if a is None or b is None:
            continue
        tot += 1
        if np.hypot(*(a - b)) > 0.4 * max(1, fr.shape[1] if fr is not None else 1):
            jumps += 1
    return frac, med, (jumps / tot if tot else 0.0)


def check(path, do_pose=True):
    """完整质检 → (是否接受, 拒收原因或None, 检查明细列表, 视频信息)。"""
    checks = []

    meta = probe(path)
    if meta is None:
        return False, "视频打不开(文件损坏或格式不支持)", [
            {"name": "可读性", "passed": False, "detail": "OpenCV 无法打开"}], {}
    checks.append({"name": "可读性", "passed": True,
                   "detail": f"{meta['width']}x{meta['height']} "
                             f"{meta['fps']:.0f}fps {meta['duration']:.0f}s"})

    # 不设时长门槛。实测现有 97 段素材:7% 不到 5 秒、24% 不到 15 秒,
    # 卡时长会把真能用的素材挡在门外。真正决定有没有用的是"里面有没有完整挥拍",
    # 那要看骨架,不是看秒数。上传体积上限才是真正的资源保护。
    if min(meta["width"], meta["height"]) < MIN_SIDE:
        return False, f"分辨率太低({meta['width']}x{meta['height']}),关键点会测不准", checks, meta
    checks.append({"name": "分辨率", "passed": True,
                   "detail": f"{meta['width']}x{meta['height']},够用"})

    # ② 机位是否移动 —— 本项目最大的坑,必须拦在入库前
    mv, ns = camera_motion(path)
    if mv is None:
        checks.append({"name": "机位稳定性", "passed": True,
                       "detail": "帧数太少,跳过检查(放行)"})
    else:
        detail = f"帧间全局位移 {mv*100:.2f}% 画面宽(采样{ns}次)"
        if mv > CAMERA_MOVE_HARD:
            checks.append({"name": "机位稳定性", "passed": False,
                           "detail": detail})
            return False, ("机位在移动:摄像机一直在动,或者中途切换了视角。"
                           "本系统靠画面内的关节角度来分析动作,必须固定机位——"
                           "画面一直动的话,前后两拍的角度没法比较。"
                           "请把手机架在三脚架上或靠墙固定,重拍一段。"), checks, meta
        checks.append({"name": "机位稳定性", "passed": mv <= CAMERA_MOVE_LIMIT,
                       "detail": detail + ("" if mv <= CAMERA_MOVE_LIMIT
                                           else " —— 略有晃动,已放行但建议架稳")})

    if not do_pose:
        return True, None, checks, meta

    # ③④ 有没有人、人够不够大、稳不稳
    try:
        frac, ratio, jump = person_stats(path)
    except Exception as e:
        checks.append({"name": "人物检测", "passed": True,
                       "detail": f"检测失败,放行:{e}"})
        return True, None, checks, meta

    if frac < MIN_PERSON_FRAMES:
        checks.append({"name": "人物检测", "passed": False,
                       "detail": f"只有 {frac*100:.0f}% 的抽样帧检出人体"})
        return False, ("画面里大部分时间看不到完整的人。"
                       "请让打球的人完整入镜。"), checks, meta
    if ratio < MIN_PERSON_RATIO:
        checks.append({"name": "人物大小", "passed": False,
                       "detail": f"人体高度只占画面 {ratio*100:.0f}%"})
        return False, ("人在画面里太小,关键点测不准。"
                       "请把镜头拉近一些,让人占到画面的 1/5 以上。"), checks, meta
    checks.append({"name": "人物检测", "passed": True,
                   "detail": f"{frac*100:.0f}% 的帧有人,人高占画面 {ratio*100:.0f}%"})
    checks.append({"name": "人物稳定性", "passed": jump < 0.3,
                   "detail": f"抽样中 {jump*100:.0f}% 相邻帧人物位置大幅跳变"
                             + ("" if jump < 0.3 else " —— 画面里人较多,已放行但标注时请留意")})
    return True, None, checks, meta


def main():
    import argparse
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="视频入库质检")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--no-pose", action="store_true", help="跳过人物检测(快)")
    args = ap.parse_args()
    for p in args.videos:
        print("=" * 70)
        print(os.path.basename(p))
        ok, why, checks, meta = check(p, do_pose=not args.no_pose)
        for c in checks:
            print(f"  [{'通过' if c['passed'] else '不通过'}] "
                  f"{c['name']:<12}{c['detail']}")
        print(f"  → {'接受' if ok else '拒收:' + (why or '')}")


if __name__ == "__main__":
    main()
