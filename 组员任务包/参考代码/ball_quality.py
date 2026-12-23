#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""球检测质量的**重力自检** —— 判断一个视频的球轨迹能不能拿来算东西。

## 原理:让物理去验数据,不用人工标注

图像坐标 y 向下增长。球在重力下 y(t) = a·t² + b·t + c,
理论上 a = g/2 × (每米多少像素)。躯干(肩到髋)约 0.5 米,
所以每米约 2×torso 像素,于是:

        **a / torso 应该 ≈ 9.81**

对得上,说明串起来的是真飞行;对不上,说明是噪声(球台反光、手、影子)。
**这个检验不需要任何标注**,而且和"球飞得多高、多快"无关 ——
g 是常数,不随发球角度或球速变化,所以拿它当过滤器不会污染弧线之类的量。

## ⚠ 2026-09-05 之后,"开口向上"这一栏不再是独立证据

`ball_tracker.track_ball` 现在**就是用重力挑轨迹的**(只保留服从抛物线
的那些点)。所以再拿"开口向上占多少"来验它,是**用重力验重力**,
这个数字必然好看,它已经不构成证据了。

改完之后还站得住的检验只有三条,一条都不能省:

  1. **幅值** —— 追踪器只被告知"二次项要为正、同一段视频里要一致",
     **从没被告知 9.81**。而 9.81×躯干长 是从**人体尺寸**独立算出来的。
     两个来源毫无关系,`a/torso` 落在 9.81 附近才说明真跟对了球。
     所以看表的时候**看 a/torso 那一列,不要看开口向上那一列**。
  2. **合成真值** —— `python analysis/ball_tracker.py --selftest`
     (球的轨迹是画上去的,位置误差直接可比)
  3. **人眼看帧** —— 把检出点画在原帧上放大看,球在不在圈里一目了然。

## 实测:现在的球检测只在侧面机位站得住(2026-09-05)

21 个有球 CSV 的视频,6 帧滑窗拟合:

    机位        a/torso 中位          开口向上
    正侧面      8.30 / 9.37 / 12.32    66~69%
    前侧        6.32 / 7.40            66~71%
    后方        0.84 / 3.39 / 7.14     55~62%
    远景        0.41 / 0.44            53%

正侧面那几个紧贴理论值 9.81 —— 说明其中约三分之二是真飞行。
但"开口向上"没有一个到 85%,**没有一个视频整体过关**;后方和远景连中位数
都对不上(透视把垂直位移压扁了)。

所以现在:
  - 弧线/落点这类依赖球轨迹的量,**只有正侧面机位有希望**;
  - 任何用球轨迹算出来的结论,先跑这个自检,不过关就说"这段测不了",
    不要硬给一个数(用户已明确要求:要能识别"这个视频做不了")。

用法:
    python analysis/ball_quality.py                # 扫全部,出一张表
    python analysis/ball_quality.py <球CSV> <躯干长>  # 单个
"""

import csv
import glob
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

WIN = 6              # 滑窗帧数。跨过落台反弹的窗拟合不住,会被残差挡掉
G_OVER_TORSO = 9.81  # 理论值(躯干按 0.5 米算)
BAND = (5.0, 20.0)   # 认成"真飞行"的带宽。放这么宽是因为躯干长只是粗估
MIN_UP = 85.0        # 整段视频过关线:开口向上的窗要占这么多
MIN_WIN = 20         # 少于这么多窗不给结论


def segments(ball_csv, min_len=WIN):
    """连续检出段。→ [array(n,3)],每行 (时间, x, y)"""
    try:
        with io.open(ball_csv, encoding="utf-8-sig") as f:
            rd = csv.DictReader(f)
            rows = list(rd)
            cols = set(rd.fieldnames or [])
    except Exception:
        return []
    # 【任务包改动】原版只认 time_s 列。组员方向二的 d2_ball.csv 时间列叫 t_sec,
    # 直接喂进来会「每行都读不出时间、被静静跳过」,结果是 n_win=0 ——
    # 看着像「球太少」,其实是列名不对。所以这里两种列名都认,都没有就直接报错。
    tcol = "time_s" if "time_s" in cols else ("t_sec" if "t_sec" in cols else None)
    if tcol is None or "x_px" not in cols or "y_px" not in cols:
        raise ValueError("%s 的表头是 %s;flight_quality 需要 time_s(或 t_sec)、"
                         "x_px、y_px 三列" % (ball_csv, sorted(cols)))
    cur, out = [], []
    for r in rows:
        xs, ys, t = ((r.get(k) or "").strip() for k in ("x_px", "y_px", tcol))
        if xs in ("", "nan", "None") or ys in ("", "nan", "None"):
            if len(cur) >= min_len:
                out.append(np.array(cur, float))
            cur = []
            continue
        try:
            cur.append((float(t), float(xs), float(ys)))
        except ValueError:
            pass
    if len(cur) >= min_len:
        out.append(np.array(cur, float))
    return out


def _fit_a(tt, yy, torso, max_resid=0.20):
    """二次项系数 ÷ 躯干长。拟合不住返回 None。"""
    if tt[-1] - tt[0] < 0.06:
        return None
    A = np.polyfit(tt - tt[0], yy, 2)
    resid = yy - np.polyval(A, tt - tt[0])
    if np.std(resid) / max(float(yy.max() - yy.min()), 1.0) > max_resid:
        return None
    return float(A[0]) / torso


def flight_quality(ball_csv, torso):
    """→ {n_win, up_frac, a_med, in_band, ok, why}

    `ok` 为 False 时 `why` 是给人看的原因 —— **调用方要把它显示出来**,
    不要静静地跳过,用户会以为功能坏了。
    """
    if not torso or torso <= 0:
        return {"ok": False, "why": "拿不到躯干长,无法定标", "n_win": 0}
    acc = []
    for seg in segments(ball_csv):
        t, y = seg[:, 0], seg[:, 2]
        for s in range(0, len(t) - WIN + 1):
            a = _fit_a(t[s:s + WIN], y[s:s + WIN], torso)
            if a is not None:
                acc.append(a)
    n = len(acc)
    if n < MIN_WIN:
        return {"ok": False, "why": "球检出太少(只有 %d 个可拟合窗)" % n,
                "n_win": n}
    acc = np.array(acc)
    up = 100.0 * float((acc > 0).mean())
    med = float(np.median(acc))
    in_band = 100.0 * float(((acc > BAND[0]) & (acc < BAND[1])).mean())
    ok = up >= MIN_UP and BAND[0] * 0.8 <= med <= BAND[1] * 1.25
    why = ""
    if not ok:
        if up < MIN_UP:
            why = ("轨迹不服从重力(开口向上只占 %.0f%%,真飞行应接近 100%%)"
                   % up)
        else:
            why = ("重力标定对不上(a/torso 中位 %.2f,理论 %.2f)"
                   % (med, G_OVER_TORSO))
    return {"ok": ok, "why": why, "n_win": n, "up_frac": round(up, 1),
            "a_med": round(med, 2), "in_band": round(in_band, 1)}


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    import paths as P
    import growth_metrics as G
    import stroke_features as SF

    if len(sys.argv) >= 3:
        print(flight_quality(sys.argv[1], float(sys.argv[2])))
        return 0

    print("%-40s %6s %8s %10s %s" % ("视频", "窗数", "开口向上", "a/torso中位", "结论"))
    n_ok = n_all = 0
    for b in sorted(glob.glob(os.path.join(P.DATA_ROOT, "**", "*_ball.csv"),
                              recursive=True)):
        if P.is_derived(b):
            continue      # 同一段视频的衍生骨架子目录,不是新素材(见 paths.is_derived)
        d = os.path.dirname(b)
        ac = glob.glob(os.path.join(d, "*_angles.csv"))
        if not ac:
            continue
        try:
            torso = G._torso_len(SF.read_angle_csv(ac[0]))
        except Exception:
            torso = None
        if not torso:
            continue
        q = flight_quality(b, torso)
        if q["n_win"] < MIN_WIN:
            continue
        n_all += 1
        n_ok += 1 if q["ok"] else 0
        print("%-40s %6d %7.0f%% %10.2f %s"
              % (os.path.basename(d)[:40], q["n_win"], q["up_frac"],
                 q["a_med"], "√ 可用" if q["ok"] else q["why"]))
    print()
    print("过关 %d / %d 个视频" % (n_ok, n_all))
    if n_all and not n_ok:
        print("**一个都没过。** 依赖球轨迹的指标(弧线/落点/出球速度)现在都做不了,"
              "先提升球检测,再回来跑这个自检。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
