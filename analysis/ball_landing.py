#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""落点:每一板球落在球台的哪个位置。

这是用户提的五个指标(速度/力量/落点/旋转/弧线)里最后一个,
任务书在 `待办队列.md` 的"给「后台算法训练」那个 fork:落点检测"。

## 怎么算出来的

    球轨迹      ball_tracker.track_ball_segments()  —— 用重力挑出真飞行段
    球台        table_detect.detect_table()         —— 四个角 + 单应变换
    落台时刻    **两段飞行之间**(见下)
    落点坐标    单应变换把像素换成台面米,再切九宫格

## 落台时刻怎么找:不在一段里面,在两段之间

图像 y 向下。球在飞的时候 y(t) 是一条开口向上的抛物线(重力),
**这条抛物线自己没有"落台"** —— 它的顶点是飞行最高点,不是落点。

落台是**轨迹被打断的地方**:前一段还在往下掉(vy>0),后一段已经在往上走
(vy<0),中间那个 y 最大的时刻就是球触台的时刻。所以要找的是
**相邻两段飞行的交点**,不是某一段内部的极值。

这样做还有个好处:不用单独训一个"落台事件"分类器,
两段抛物线一交就出来了,而且交点的**位置**也一并解出来了。

## 怎么把"落台"和"被拍打到"分开

两者都会让轨迹拐弯,但:

    落台     位置**在台面矩形内**,而且横向速度方向不变
    被击打   位置多半在台外(球拍在台边),横向速度**反向**

第一条判据正好就是单应变换的输出 —— 所以球台检测和落点判断
是互相印证的,不是两件独立的事。

## 做不了的时候要说做不了

三种情况会返回"做不了",每种都带原因:

    找不到球台        机位没拍到整张台/台子被挡太多
    球轨迹不过重力自检 球检不出来(机位远、分辨率不够)
    一次落台都没配上   轨迹太碎,拼不出相邻两段

用户明确要求过要能识别"这个视频做不了",**不要硬给一个错的落点**。

## 用法

    python analysis/ball_landing.py 视频.mp4
    python analysis/ball_landing.py 视频.mp4 --draw 落点图.jpg
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "backend"))

import table_detect as TD              # noqa: E402
from video_io import open_video        # noqa: E402

MAX_GAP = 5          # 相邻两段飞行之间最多隔几帧还算同一次落台
LOOK_BACK = 8        # 求两段抛物线交点时,往接缝前后各多找几帧(见 bounces_from_segments)
MIN_SEG = 4          # 一段飞行至少几帧才拿来配对
# **前后两段在交点处的横向落差上限**(占画面宽的比例)。
#
# 球是连续运动的:真落台时,前一段和后一段在交汇那一刻必然指向同一个位置。
# 对不上就说明这两段不是同一个球,只是碰巧一个在下降、一个在上升。
#
# 第一个视频(side__002)上人工逐个看了 11 个落点(放大到球那一块,
# 看前后各 4 帧,球在不在圈里一目了然):
#     判对的 7 个   落差 3.4 ~ 14.6 px   (占画面宽 0.3% ~ 1.1%)
#     判错的 4 个   落差 153 ~ 854 px    (占画面宽 12% ~ 67%)
# 差了一个数量级,看着是条极干净的缺口。
#
# **然后换第二个视频(back__004),缺口立刻塌了:**
#     判对的 2 个   落差 3.7 / 18.1 px
#     判错的 1 个   落差 **29.3 px**    ← 从 10 倍余量掉到 1.6 倍
#
# 这正是 CLAUDE.md 里写的那条:"判据的干净缺口多半是样本不足的假象",
# 这个项目已经被它骗过两次(17 个样本干净,24 个完全重叠),这是第三次。
#
# 所以**没有**顺势把门槛压到 18 和 29 之间去凑 100% ——
# 10 个样本、2 个视频撑不起 1.6 倍余量的门槛,那是过拟合。
# 门槛留在 3%:它稳稳挡掉了那 4 个离谱的(153 以上),
# 剩下的 29.3 那种擦边货**放过去,但把落差数值一并报出来**让人自己看。
# 现在的实测水平:**判对 9 个 / 误报 1 个**(2 个视频,逐帧人工核对)。
X_JUMP_MAX = 0.03
CHUNK = 900          # 一次读多少帧(整片读进来 3000 帧 720p 就 3GB,会 OOM)


# ---------------- 球台角点的存档 ----------------

def _store_path():
    try:
        import paths
        return os.path.join(paths.DATA_ROOT, "table_corners.json")
    except Exception:
        return os.path.join(HERE, "_table_corners.json")


def load_corners(video):
    """人工标过的球台角点(比自动检测优先)。→ dict 或 None

    自动检测做不到 100%,而标一次只要点四下、一个机位管一整批视频。
    与其在算法上死磕到把错的角点也当成对的,不如让人一次性钉死。
    """
    try:
        with open(_store_path(), encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return None
    return d.get(os.path.basename(str(video)))


def save_corners(video, corners, flip):
    p = _store_path()
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        d = {}
    d[os.path.basename(str(video))] = {
        "corners": [[float(x), float(y)] for x, y in corners], "flip": bool(flip)}
    tmp = p + ".tmp"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)          # 原子写,别人不会读到半个文件
    return p


def table_for(video, bg=None):
    """先看有没有人工标过,没有再自动检测。→ (res, 来源) 或 (None, 原因)"""
    man = load_corners(video)
    if man:
        c = np.array(man["corners"], float)
        flip = bool(man["flip"])
        if bg is None:
            bg = TD.background(video)
        if bg is None:
            return None, "读不出视频"
        H = cv2.getPerspectiveTransform(
            c.astype(np.float32),
            (np.array([[0, 0], [0, TD.TABLE_W], [TD.TABLE_L, TD.TABLE_W],
                       [TD.TABLE_L, 0]], np.float32) if flip else
             np.array([[0, 0], [TD.TABLE_L, 0], [TD.TABLE_L, TD.TABLE_W],
                       [0, TD.TABLE_W]], np.float32)))
        return {"corners": c, "flip": flip, "H": H, "H_inv": np.linalg.inv(H),
                "bg": bg, "white": float("nan"), "center": float("nan"),
                "edge": float("nan"), "aspect": None, "area": float("nan")}, "人工标定"
    res = TD.detect_table(bg if bg is not None else video)
    if res is None:
        return None, "自动找不到球台:" + TD.last_reason()
    return res, "自动检测"


# ---------------- 落台 ----------------

def _vy(model, frame):
    """抛物线在某一帧的竖直速度(像素/帧)。y 向下,所以正数=在下落。"""
    f0, _cx, cy = model
    t = frame - f0
    return 2.0 * cy[0] * t + cy[1]


def _vx(model, frame):
    f0, cx, _cy = model
    return cx[0]


def bounces_from_segments(segs, max_gap=MAX_GAP, min_seg=MIN_SEG):
    """相邻两段飞行 → 落台点。→ [{'frame','x','y','vx_keep'}]

    落台时刻取两段抛物线**在时间上的交点**:前段还在下落、后段已在上升,
    两条曲线相交的地方就是球被台面挡住的那一刻。
    取不到交点(数值上不相交)就退回两段的中点,并把它标出来。
    """
    out = []
    for A, B in zip(segs, segs[1:]):
        if len(A["frames"]) < min_seg or len(B["frames"]) < min_seg:
            continue
        fa, fb = A["frames"][-1], B["frames"][0]
        if not (0 < fb - fa <= max_gap):
            continue
        if _vy(A["model"], fa) <= 0:          # 前段不是在下落
            continue
        if _vy(B["model"], fb) >= 0:          # 后段不是在上升
            continue
        # 解 yA(t) = yB(t)
        f0a, _cxa, cya = A["model"]
        f0b, _cxb, cyb = B["model"]
        # 统一到绝对帧号:把两条曲线都展开成 f 的多项式
        def to_abs(c, f0):
            a, b, c0 = c
            return np.array([a, b - 2 * a * f0, a * f0 * f0 - b * f0 + c0])
        Aabs, Babs = to_abs(cya, f0a), to_abs(cyb, f0b)
        d = Aabs - Babs
        # **搜索窗要开得比接缝宽。** 贪心拟合会容忍几帧越过落台才收口
        # (残差还没超标),所以真正的交点常常落在两段的**重叠区之外**。
        # 合成视频实测:真值 f110,而两段的接缝在 f113/f114,
        # 只在接缝 ±1 帧里找根就找不到,退回中点差了 3.5 帧。
        lo, hi = min(fa, fb) - LOOK_BACK, max(fa, fb) + LOOK_BACK
        fr = None
        if abs(d[0]) > 1e-9:
            disc = d[1] * d[1] - 4 * d[0] * d[2]
            if disc >= 0:
                r = [(-d[1] + s * np.sqrt(disc)) / (2 * d[0]) for s in (1, -1)]
                cand = [t for t in r if lo <= t <= hi]
                if cand:
                    fr = float(min(cand, key=lambda t: abs(t - (fa + fb) / 2.0)))
        elif abs(d[1]) > 1e-9:
            t = -d[2] / d[1]
            if lo <= t <= hi:
                fr = float(t)
        exact = fr is not None
        if fr is None:
            fr = (fa + fb) / 2.0
        # 位置取两段模型在该时刻的平均,减少单边外推误差
        xa, ya = _eval(A["model"], fr)
        xb, yb = _eval(B["model"], fr)
        out.append({"frame": fr, "x": (xa + xb) / 2.0, "y": (ya + yb) / 2.0,
                    "exact": exact,
                    # **两段在交点处的横向落差。** 球是连续运动的,真落台时
                    # 前后两段必然指向同一个位置;差得远就说明这两段根本不是
                    # 同一个球,只是碰巧一个在下降、一个在上升。见 X_JUMP_MAX。
                    "dx": abs(xa - xb),
                    # 横向速度不反向 → 是落台;反向 → 多半是被拍打了
                    "vx_keep": _vx(A["model"], fa) * _vx(B["model"], fb) > 0})
    return out


def _eval(model, frame):
    f0, cx, cy = model
    t = frame - f0
    return float(np.polyval(cx, t)), float(np.polyval(cy, t))


# ---------------- 主流程 ----------------

def analyze(video, t0=0.0, t1=None, max_frames=CHUNK * 4, verbose=False):
    """→ dict:{'ok','why','landings','table','n_seg','fps'}

    `ok` 为 False 时 `why` 是给人看的原因,**调用方必须显示出来**。
    """
    import ball_tracker as BT
    bg = TD.background(video)
    if bg is None:
        return {"ok": False, "why": "读不出视频", "landings": []}
    table, src = table_for(video, bg)
    if table is None:
        return {"ok": False, "why": src, "landings": []}

    cap = open_video(video)
    if not cap.isOpened():
        return {"ok": False, "why": "读不出视频", "landings": []}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    a = int(t0 * fps)
    b = min(total, int(t1 * fps) if t1 else total, a + max_frames)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)

    # **分块读。** 整片 3445 帧 720p 一次读进来约 3GB,这台机器直接 OOM
    # (项目里已经因此废过 2 个视频、崩过 3 次回归)。
    landings, n_seg, base = [], 0, a
    buf = []
    i = a
    while i < b:
        ok, fr = cap.read()
        if not ok:
            break
        buf.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        i += 1
        if len(buf) >= CHUNK or i >= b:
            _, segs = BT.track_ball_segments(buf)
            n_seg += len(segs)
            for s in segs:                       # 帧号搬到整片坐标系
                s["frames"] = [f + base for f in s["frames"]]
                f0, cx, cy = s["model"]
                s["model"] = (f0 + base, cx, cy)
            # **去重。** 相邻两块之间故意重叠了 12 帧(免得跨块的落台漏掉),
            # 于是落在重叠区里的落台会被**两块各报一次**。
            # 同一次落台重复计一次,分区统计就会偏,所以按帧号去重。
            for L in bounces_from_segments(segs):
                if any(abs(L["frame"] - P["frame"]) < 3 for P in landings):
                    continue
                landings.append(L)
            keep = buf[-12:]                     # 重叠一点,别把跨块的落台漏掉
            base = base + len(buf) - len(keep)
            buf = keep
            if i >= b:
                break
    cap.release()

    out = []
    for L in landings:
        X, Y = TD.to_table(table["H"], L["x"], L["y"])
        half, zone, on = TD.zone_of(X, Y)
        L.update({"X": X, "Y": Y, "half": half, "zone": zone, "on_table": on,
                  "t": L["frame"] / fps})
        out.append(L)
    # **只留"落在台面上、横向速度没反向、而且前后两段对得上"的。**
    # 台外的拐点是球拍打的,不是落台;这一条正好用上了单应变换,
    # 所以球台和落点互相印证。
    jump = X_JUMP_MAX * float(bg.shape[1])
    good = [L for L in out
            if L["on_table"] and L["vx_keep"] and L["dx"] <= jump]
    res = {"ok": bool(good), "why": "", "landings": good, "all": out,
           "table": table, "table_src": src, "n_seg": n_seg, "fps": fps}
    if not good:
        res["why"] = ("找到 %d 段飞行、%d 个拐点,但没有一个既落在台面内、"
                      "横向速度又不反向 —— 轨迹太碎或球台对不上"
                      % (n_seg, len(out)))
    return res


def draw(res, out_path):
    """把落点画在球台俯视图上 —— 这是给人看的最终结果。"""
    table = res["table"]
    ppm = 200
    img = TD.warp_to_table(table["bg"], table["corners"], table["flip"], ppm)
    H, W = img.shape[:2]
    img = cv2.addWeighted(img, 0.55, np.full_like(img, 255), 0.45, 0)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (0, 0, 0), 2)
    cv2.line(img, (W // 2, 0), (W // 2, H), (0, 0, 200), 3)          # 球网
    for f in (1 / 3.0, 2 / 3.0):
        cv2.line(img, (0, int(H * f)), (W, int(H * f)), (150, 150, 150), 1)
    for f in (0.15, 0.35, 0.65, 0.85):
        cv2.line(img, (int(W * f), 0), (int(W * f), H), (150, 150, 150), 1)
    for L in res["landings"]:
        x, y = int(L["X"] / TD.TABLE_L * W), int(L["Y"] / TD.TABLE_W * H)
        cv2.circle(img, (x, y), 9, (0, 90, 220), -1)
        cv2.circle(img, (x, y), 9, (0, 0, 0), 1)
        cv2.putText(img, "%.0fs" % L["t"], (x + 11, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.putText(img, "landings: %d" % len(res["landings"]), (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.imwrite(out_path, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out_path


def mark(video):
    """人工点四个角。**自动检测靠不住的时候走这条路。**

    一个机位标一次就够(存进 table_corners.json,按文件名索引),
    之后这个视频的落点就一直用这四个角,不再自动检测。

    点的顺序:**从球台任意一个角开始,沿着台边顺着转一圈**(顺时针逆时针都行)。
    程序自己会认出哪条边是长边(靠中线),不用你操心朝向。
    """
    bg = TD.background(video)
    if bg is None:
        print("读不出视频")
        return 1
    pts = []
    win = "click 4 corners of the table  (u=undo  Enter=ok  Esc=cancel)"

    def redraw():
        img = bg.copy()
        for i, p in enumerate(pts):
            cv2.circle(img, p, 7, (0, 0, 255), -1)
            cv2.putText(img, str(i + 1), (p[0] + 10, p[1] + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts)], len(pts) == 4, (0, 255, 0), 2)
        cv2.putText(img, "%d/4" % len(pts), (14, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imshow(win, img)

    def on_mouse(ev, x, y, _flags, _p):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))
            redraw()

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            cv2.destroyAllWindows()
            print("取消了,没保存")
            return 1
        if k in (ord("u"), 8) and pts:
            pts.pop()
            redraw()
        if k in (13, 10) and len(pts) == 4:
            break
    cv2.destroyAllWindows()
    quad = TD._order_quad(np.array(pts, float))
    # 朝向仍然交给中线判据,不让人去想"哪边是 2.74 米"
    s0 = TD.center_line_score(bg, quad, False)
    s1 = TD.center_line_score(bg, quad, True)
    flip = s1 > s0
    p = save_corners(video, quad, flip)
    print("已保存到 %s" % p)
    print("长边方向由中线判据定出:%s(得分 %.2f / %.2f)"
          % ("短边在上" if flip else "长边在上", s0, s1))
    if max(s0, s1) < TD.CENTER_MIN:
        print("**注意**:两个方向的中线得分都很低,四个角可能点偏了 —— "
              "先跑一次 --draw 看看网格对不对得上再用。")
    return 0


def selftest():
    """拿合成视频对真值。**这是唯一有真值的检验,改了落台逻辑必须重跑。**

    合成视频里球的轨迹是按已知运动学画出来的:f53 被"击打"(vx 反转)、
    f110 落在 y=400 的"台面"上弹起。所以既能验时刻,也能验位置,
    还能验"落台"和"被拍打"分不分得开 —— 真实视频里这三样都没有真值。
    """
    import tempfile
    import ball_tracker as BT
    print("=" * 62)
    print("落点自检(合成已知轨迹视频)")
    print("=" * 62)
    tmp = os.path.join(tempfile.gettempdir(), "landing_selftest.mp4")
    truth, hit_f, bounce_f = BT._make_synthetic_ball_video(tmp)
    cap = cv2.VideoCapture(tmp)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    _, segs = BT.track_ball_segments(frames)
    ev = bounces_from_segments(segs)
    hits = [e for e in ev if not e["vx_keep"]]
    bounces = [e for e in ev if e["vx_keep"]]
    fails = 0

    ok = any(abs(e["frame"] - bounce_f) <= 3 for e in bounces)
    fails += not ok
    print("[%s] 1. 落台时刻: 真值 f%d,检出 %s(要求±3)"
          % ("通过" if ok else "失败", bounce_f,
             [round(e["frame"], 1) for e in bounces]))

    tx, ty = truth[bounce_f]
    near = min(bounces, key=lambda e: abs(e["frame"] - bounce_f)) if bounces else None
    err = np.hypot(near["x"] - tx, near["y"] - ty) if near else 1e9
    ok = err <= 8.0
    fails += not ok
    print("[%s] 2. 落台位置: 真值 (%.0f,%.0f),检出 %s,误差 %.1fpx(要求≤8)"
          % ("通过" if ok else "失败", tx, ty,
             ("(%.0f,%.0f)" % (near["x"], near["y"])) if near else "无", err))

    ok = any(abs(e["frame"] - hit_f) <= 4 for e in hits)
    fails += not ok
    print("[%s] 3. 被拍打和落台分得开: 击打真值 f%d,判为击打的 %s(要求±4)"
          % ("通过" if ok else "失败", hit_f,
             [round(e["frame"], 1) for e in hits]))

    ok = all(e["exact"] for e in ev) if ev else False
    fails += not ok
    print("[%s] 4. 拐点都是解出来的,不是退回中点凑的" % ("通过" if ok else "失败"))

    print("-" * 62)
    print("全部通过" if fails == 0 else "%d 项失败" % fails)
    return fails


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="落点检测")
    ap.add_argument("video", nargs="?")
    ap.add_argument("--selftest", action="store_true",
                    help="拿合成已知轨迹对真值(改了落台逻辑必须跑)")
    ap.add_argument("--mark", action="store_true",
                    help="人工点四个角(自动检测不准时用,一个机位标一次)")
    ap.add_argument("--draw", default=None, help="把落点画成俯视图存到这里")
    ap.add_argument("--from", dest="t0", type=float, default=0.0)
    ap.add_argument("--to", dest="t1", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=CHUNK * 4)
    a = ap.parse_args()
    if a.selftest:
        return 1 if selftest() else 0
    if not a.video:
        ap.error("要么给视频,要么加 --selftest")
    if a.mark:
        return mark(a.video)

    r = analyze(a.video, a.t0, a.t1, a.max_frames)
    if not r["ok"]:
        print("**这段做不了落点**:%s" % r["why"])
        return 1
    print("球台来源:%s" % r["table_src"])
    if r["table_src"] == "自动检测":
        # **不能让人默认它是对的。** 实测 100 个视频里抽 6 个核对,6 个全错,
        # 其中两个置信分数还是满分。分数不能判对错,只有眼睛能。
        print("  **自动检测靠不住,用之前先看图。** 100 个视频抽查 6 个全是错的,")
        print("  而且有两个置信分数是满分。加 --draw 出图,或用 --mark 人工点四个角。")
    print("飞行段 %d 段,拐点 %d 个,其中判定为落台的 %d 个"
          % (r["n_seg"], len(r["all"]), len(r["landings"])))
    print()
    print("%6s %8s %8s %7s  %s" % ("时刻", "台长X", "台宽Y", "前后差", "分区"))
    for L in r["landings"]:
        print("%5.1fs %7.2fm %7.2fm %6.1fpx  %s %s"
              % (L["t"], L["X"], L["Y"], L["dx"], L["half"], L["zone"]))
    print("(前后差 = 落台前后两段轨迹在交点处指向的位置相差多少;"
          "越小越可信,实测判对的都在 20px 以内)")
    from collections import Counter
    cnt = Counter(L["half"] + L["zone"] for L in r["landings"])
    print()
    print("分布:" + "  ".join("%s×%d" % (k, v) for k, v in cnt.most_common()))
    if a.draw:
        print("俯视图:%s" % draw(r, a.draw))
    return 0


if __name__ == "__main__":
    sys.exit(main())
