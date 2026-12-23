#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从视频里找出球台的四个角,并给出"像素 → 台面米"的单应变换。

## 这是落点的地基

落点要回答"球落在台面的哪个位置"。球的像素坐标好办(ball_tracker),
难的是把像素换成台面坐标 —— 那就是这个文件。
球台是**平面**,所以一次单应变换就够,不需要多机位标定。

## 为什么不按"蓝色"找

第一版想按颜色抠台面。实测在三个场馆的背景帧上量了色相:

    台面 H = 115~124      地板 H = 103~113

**只差 8~10 度**,而且饱和度几乎完全重叠(台面 119~188,地板 113~164)。
这个项目已经因为"用代理特征代替行为"误杀过两次素材
(见 CLAUDE.md:"有几个人"、"有没有字幕"),颜色阈值是同一类错误 ——
换个场馆、换个灯光就废,而且**不报错**,只是给出一个错的球台。

所以改成**不认颜色**:

    1. 把背景帧按颜色聚成几类(k-means,不预设是什么颜色)
    2. 每类的大连通域取凸包,逼近成四边形
    3. 用**投影几何**验:一个真实的矩形被针孔相机拍下来,可以从四个角
       反算出它的长宽比(Zhang & He 2003)。球台是 2.74×1.525,
       长宽比 1.797。算出来对不上的四边形直接扔掉。

第 3 步是关键 —— 它是**几何约束不是外观约束**,换场馆、换台面颜色都成立。
地板、墙面这些大色块过不了这一关(它们不是矩形,或者比例差太远)。

## ⚠ 先看这里:这个自动检测**靠不住**,输出必须人眼过一遍

实测扫了 100 个 dataset 视频:报"找到"69 个,如实报"做不了"31 个。
从"找到"里抽 6 个放大逐个核对,**6 个全是错的** —— 而且其中两个的
置信分数是**满分 100%/100%**,照样只框住了半张台。

**所以置信度分数不能用来判断对错。** 正确的用法只有两种:

    1. 跑 --draw 出图,**自己看一眼**网格对不对得上,再决定用不用
    2. 干脆用 ball_landing.py --mark 人工点四个角(一个机位标一次,管一批)

失败的主要形态是**正后方低机位**:近端半区被透视压得几乎看不见,
检测器就框住球网到远端那**半张台**。本来防这个的"边外反差"判据在这里
反而帮了倒忙 —— 那条边正好压在球网上,而网是深色粗网格、和蓝台面反差很大,
判据以为那是一条真边界。(标定它的时候用的是侧面机位,网那边还是台面,
反差只有 2.3。**同一条判据在不同机位下量的根本不是同一个东西**。)

已经加过四条判据,每条都只修好眼前那两三个视频、换一批就塌。
**没有继续加** —— 再加就是在样本上过拟合了。

## 拿不准就说拿不准

`detect_table()` 找不到就返回 None 并给出原因,**绝不硬给一个四边形**。
用户已经明确要求要能识别"这个视频做不了"(女子多球那段全片检不到球)。
只是"找到了"也**不代表对**,见上面。

## 用法

    python analysis/table_detect.py 视频.mp4                 # 出结论
    python analysis/table_detect.py 视频.mp4 --draw out.jpg  # 画出来给人看
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_io import open_video          # noqa: E402

TABLE_L = 2.74          # 球台长(米),国际标准
TABLE_W = 1.525         # 球台宽(米)
ASPECT = TABLE_L / TABLE_W                     # 1.797
ASPECT_TOL = 0.30       # 反算长宽比允许偏离多少(相对)。放这么松是因为
                        # 角点定位有几个像素误差,长宽比对它相当敏感
WHITE_MIN = 0.45        # 四边至少这么大比例压在白线上才认。见 detect_table 里的说明
MAX_PARTS = 12          # 拼台面时最多拿几块碎片进来枚举(块数一多子集数就爆炸)
CENTER_MIN = 0.25       # 拉平后长轴中线至少这么大比例可见。**主判据**,见 detect_table
EDGE_MIN = 12.0         # 边外与台面的颜色差(Lab)下限。专治"只框住半张台"

_REASON = ""


def last_reason():
    """上一次 detect_table 失败的原因。**调用方要显示出来**,
    不要静静跳过 —— 用户会以为功能坏了。"""
    return _REASON


# ---------------- 背景 ----------------

def background(path, n=25):
    """取中位数背景帧 —— 人在动,台子不动,中位数就把人抹掉了。

    实测 25 帧足够:back__004 里一直站在右下角的选手被压成半透明的"鬼影",
    被他挡住的近端右角**露了出来**。这一步比什么检测算法都管用。
    """
    cap = open_video(path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 2:
        cap.release()
        return None
    frames = []
    for i in np.linspace(0, total - 1, min(n, total)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
    cap.release()
    if len(frames) < 5:
        return None
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


# ---------------- 四边形候选 ----------------

def _order_quad(pts):
    """按 左上/右上/右下/左下 排好。→ (4,2)"""
    pts = np.asarray(pts, float).reshape(-1, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                     # 图像 y 向下,这是顺时针
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))  # 最靠左上的当起点
    return np.roll(pts, -start, axis=0)


def bright_lines(img, ksize=15, thresh=18):
    """比周围明显亮的细结构 = 台面白线(以及地面反光)。

    用顶帽算子(原图减开运算),它只留下"比周围亮、而且比结构元小"的东西,
    对整体明暗不敏感 —— 换灯光不用重调。
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    top = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, kern)
    return (top > thresh).astype(np.uint8) * 255


def _quad_candidates(img, k=8, min_area_frac=0.02):
    """→ [((4,2) 角点, 面积占比), ...]

    ## 为什么要先把白线抠掉

    第一版直接对颜色聚类做连通域,结果 back__004 的**台面和地板连成了
    一整块** —— 两者都是蓝的,聚类分不开,连通域就把它们缝在一起,
    逼近出来的四边形一直伸到画面右边缘。(存证:tbl_back004 第一版)

    但台面和地板之间**永远隔着一条白线**(ITTF 规定台边有 2cm 白线,
    这是规则不是场馆习惯)。把亮线像素从掩码里挖掉,这条缝就断开了。

    ## 挖掉白线之后要再拼回来

    第二版又栽了一次:白线不只在台子外围,**中线和球网也是白的**,
    挖掉之后整张台子被切成两半甚至四块,完整的台子根本没进候选池
    (实测 back__004 最接近的候选只是半张台)。

    所以不能只看"切完剩下的块",要**把相邻的块拼回去,每一种拼法都当候选**:
    半张台是候选、整张台是候选、台子加地板也是候选。
    哪一种才对,交给后面的长宽比和白边去判 —— 这比在这里猜要稳。

    ## 拼的时候不能只在同一个颜色簇里拼

    第三版还是不行:side__002 的台面**左右两半灯光不一样**,被 k-means
    分进了两个簇,在簇内怎么拼都拼不出整张台。
    所以候选块要**跨簇汇总**再按"挨不挨着"拼(最多拼 4 块)。
    """
    # **k-means 必须定种子。** 它默认带随机初始化,同一张背景帧跑两次
    # 会给出不同的分块,进而给出不同的球台角点。实测遇到过:同一个视频
    # 一次找到、一次报"没找到"。落点是要落库的数据,不能这次一个样。
    cv2.setRNGSeed(20260905)
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 2, h // 2)) if w > 900 else img
    lines = cv2.dilate(bright_lines(small), np.ones((3, 3), np.uint8))
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB)
    z = lab.reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, lab_id, _ = cv2.kmeans(z, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lab_id = lab_id.reshape(small.shape[:2])
    sx, sy = w / float(small.shape[1]), h / float(small.shape[0])

    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    npix = float(small.shape[0] * small.shape[1])
    pool = []
    for ci in range(k):
        m = (lab_id == ci).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kern, iterations=2)
        m[lines > 0] = 0                 # 沿白线切开,台面和地板就分家了
        nlab, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        for li in range(1, nlab):
            a = stats[li, cv2.CC_STAT_AREA]
            if a >= min_area_frac * npix:
                pool.append((a, (lbl == li).astype(np.uint8)))
    pool.sort(key=lambda t: -t[0])
    masks = [mk for _, mk in pool[:MAX_PARTS]]
    # **两条生成路子都要走。** 颜色分块擅长台面完整、颜色干净的情况;
    # 亮线凑四边形擅长台面被切碎、被挡、和背景同色的情况。
    # 谁生成的不重要,后面的判据统一筛。
    return _subset_quads(masks, npix, sx, sy) + _line_quads(img)


def _line_quads(img, max_lines=14, cap=400):
    """从"最长的那些亮线"里凑四边形。**候选生成的第二条路。**

    ## 为什么必须有这条路

    按颜色分块再拼,在 side__002 上怎么调都拼不出整张台:台面被中线和网
    切成小块、左右两半灯光不同进了不同的簇、旁边的橙色墙又老想并进来。
    前面加的那些判据(中线、边外反差)其实**分得开真假** ——
    问题出在**真的那个四边形根本没进候选池**,判据再好也没用。

    球台的四条边就是画面里最长的四条亮线(ITTF 规定的 2cm 白线)。
    直接从线出发凑四边形,不经过颜色分块,自然绕开上面所有麻烦;
    而且一条边被人挡住半截也不影响 —— 剩下半截照样定得出这条直线。
    """
    h, w = img.shape[:2]
    lines = bright_lines(img, ksize=max(9, int(0.012 * w) | 1), thresh=14)
    segs = cv2.HoughLinesP(lines, 1, np.pi / 360, threshold=int(0.05 * w),
                           minLineLength=int(0.10 * w), maxLineGap=int(0.02 * w))
    if segs is None or len(segs) < 4:
        return []
    segs = np.asarray(segs).reshape(-1, 4)   # 不同 OpenCV 版本返回 (N,1,4) 或 (N,4)
    # 把共线的短段并成一条无限长直线:按 (角度, 原点到直线的距离) 聚类
    buckets = {}
    for x1, y1, x2, y2 in segs:
        ang = np.arctan2(y2 - y1, x2 - x1) % np.pi
        nx, ny = -np.sin(ang), np.cos(ang)
        rho = nx * x1 + ny * y1
        key = (int(round(np.degrees(ang) / 4.0)), int(round(rho / 12.0)))
        L = float(np.hypot(x2 - x1, y2 - y1))
        b = buckets.setdefault(key, [0.0, 0.0, 0.0, 0.0])
        b[0] += L * ang
        b[1] += L * rho
        b[2] += L
        b[3] = max(b[3], L)
    cand = sorted(buckets.values(), key=lambda b: -b[2])[:max_lines]
    infs = []
    for b in cand:
        ang, rho = b[0] / b[2], b[1] / b[2]
        infs.append((float(np.cos(ang)), float(np.sin(ang)),
                     -float(np.sin(ang)), float(np.cos(ang)), rho, b[2]))

    def inter(l1, l2):
        # 直线: nx*x + ny*y = rho
        a1, b1, r1 = l1[2], l1[3], l1[4]
        a2, b2, r2 = l2[2], l2[3], l2[4]
        d = a1 * b2 - a2 * b1
        if abs(d) < 1e-6:
            return None
        return ((r1 * b2 - r2 * b1) / d, (a1 * r2 - a2 * r1) / d)

    out, n = [], len(infs)
    for i in range(n):
        for j in range(i + 1, n):
            for p in range(n):
                if p in (i, j):
                    continue
                for q in range(p + 1, n):
                    if q in (i, j):
                        continue
                    pts = [inter(infs[i], infs[p]), inter(infs[p], infs[j]),
                           inter(infs[j], infs[q]), inter(infs[q], infs[i])]
                    if any(t is None for t in pts):
                        continue
                    a = np.array(pts, float)
                    if (a[:, 0].min() < -8 or a[:, 1].min() < -8
                            or a[:, 0].max() > w + 8 or a[:, 1].max() > h + 8):
                        continue
                    ar = abs(cv2.contourArea(a.astype(np.float32)))
                    if not (0.03 * w * h < ar < 0.55 * w * h):
                        continue
                    quad = _order_quad(a)
                    if not cv2.isContourConvex(quad.astype(np.float32)):
                        continue
                    e = [float(np.linalg.norm(quad[t] - quad[(t + 1) % 4]))
                         for t in range(4)]
                    if min(e) < 0.06 * w:
                        continue
                    out.append((quad, ar / float(w * h)))
                    if len(out) >= cap:
                        return out
    return out


def _quad_of(mask, npix, sx, sy):
    """一块掩码 → (四边形角点, 面积占比),不像四边形就 None。"""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    hull = cv2.convexHull(np.vstack(cnts))
    hull_area = cv2.contourArea(hull)
    if hull_area < 0.015 * npix:
        return None
    quad, peri = None, cv2.arcLength(hull, True)
    for eps in np.arange(0.01, 0.12, 0.005):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(float)
            break
        if len(ap) < 4:
            break
    if quad is None:
        return None
    if cv2.contourArea(quad.astype(np.float32)) < 0.75 * hull_area:
        return None                     # 逼近得太离谱,本来就不是四边形
    quad = quad.copy()
    quad[:, 0] *= sx
    quad[:, 1] *= sy
    return _order_quad(quad), float(mask.sum()) / npix


def _subset_quads(masks, npix, sx, sy, max_size=4, cap=700):
    """所有"互相挨着的 1~4 块"的并集,各出一个候选四边形。

    为什么要枚举而不是贪心合并:贪心每步只并"重叠最大的一对",地板和墙
    这种大块会先并到一起,把台子那两小半挤到后面,再也拼不出来。
    枚举连通子集贵一点(~700 次轮廓提取,约 1 秒),但不会漏。
    """
    n = len(masks)
    if n == 0:
        return []
    kern = np.ones((9, 9), np.uint8)
    grown = [cv2.dilate(mk, kern) for mk in masks]
    adj = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            t = bool(np.any(grown[i] & grown[j]))
            adj[i][j] = adj[j][i] = t

    out, seen = [], set()
    frontier = [(i,) for i in range(n)]
    while frontier:
        nxt = []
        for sub in frontier:
            if sub in seen or len(out) >= cap:
                continue
            seen.add(sub)
            u = masks[sub[0]].copy()
            for t in sub[1:]:
                u |= masks[t]
            q = _quad_of((u > 0).astype(np.uint8), npix, sx, sy)
            if q:
                out.append(q)
            if len(sub) < max_size:
                for j in range(n):
                    if j in sub:
                        continue
                    if any(adj[j][t] for t in sub):
                        nxt.append(tuple(sorted(sub + (j,))))
        frontier = nxt
    return out


# ---------------- 用投影几何验:这个四边形是矩形吗,长宽比多少 ----------------

def rect_aspect(corners, img_w, img_h):
    """从四个角反算"这个矩形在真实世界里的长宽比"。→ (比值, 焦距) 或 (None, None)

    Zhang & He (2003) 的做法。前提只有两条:被拍的东西是**平面矩形**、
    相机是**方像素、主点在画面中心**。手机和相机基本都满足。

    为什么值得写这一段:它把"这块蓝色是不是球台"从**外观问题**变成
    **几何问题**。地板也是大片蓝色,但地板不是长宽比 1.797 的矩形。
    换场馆、换台面颜色,这条都还成立。

    返回的比值是 (左上→右上 那条边) ÷ (左上→左下 那条边) 的真实长度比。
    """
    c = np.asarray(corners, float)
    m1 = np.array([c[0][0], c[0][1], 1.0])       # 左上
    m2 = np.array([c[1][0], c[1][1], 1.0])       # 右上
    m4 = np.array([c[2][0], c[2][1], 1.0])       # 右下
    m3 = np.array([c[3][0], c[3][1], 1.0])       # 左下
    d2 = np.dot(np.cross(m2, m4), m3)
    d3 = np.dot(np.cross(m3, m4), m2)
    if abs(d2) < 1e-9 or abs(d3) < 1e-9:
        return None, None
    k2 = np.dot(np.cross(m1, m4), m3) / d2
    k3 = np.dot(np.cross(m1, m4), m2) / d3
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1
    u0, v0 = img_w / 2.0, img_h / 2.0
    if abs(n2[2]) < 1e-6 or abs(n3[2]) < 1e-6:
        # k2≈k3≈1:两组对边都平行,退化成仿射 —— 这时长宽比**测不出来**,
        # 不能瞎给一个。返回 None 让调用方走别的路。
        return None, None
    f2 = -((n2[0] - u0 * n2[2]) * (n3[0] - u0 * n3[2]) +
           (n2[1] - v0 * n2[2]) * (n3[1] - v0 * n3[2])) / (n2[2] * n3[2])
    if f2 <= 0:
        return None, None
    f = float(np.sqrt(f2))

    def q(n):
        return np.array([(n[0] - u0 * n[2]) / f, (n[1] - v0 * n[2]) / f, n[2]])

    a = float(np.linalg.norm(q(n2)) / max(float(np.linalg.norm(q(n3))), 1e-9))
    return a, f


def _white_border_score(img, corners):
    """四条边有多少比例贴着一条比台面亮的线(球台四周是 2cm 白线)。

    **搜索要带一条法向窄带。** 候选四边形是从"挖掉白线之后"的掩码来的,
    边界正好落在白线**内侧**几个像素处;只在边上取一个点必然取不到白线,
    实测三个视频的白边得分因此全是 0.00~0.12,把正确的台子也毙了。
    带宽按画面对角线取(720p 约 9px),不写死像素。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    c = np.asarray(corners, float)
    inside = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(inside, c.astype(np.int32), 1)
    if inside.sum() < 100:
        return 0.0
    base = float(np.median(gray[inside > 0]))
    band = max(3, int(0.006 * float(np.hypot(*gray.shape))))
    hit = tot = 0
    for i in range(4):
        p, r = c[i], c[(i + 1) % 4]
        n = max(8, int(np.linalg.norm(r - p) / 3))
        for t in np.linspace(0.06, 0.94, n):     # 掐掉两端,角点误差大
            x, y = p + (r - p) * t
            xi, yi = int(round(x)), int(round(y))
            if not (band <= xi < gray.shape[1] - band
                    and band <= yi < gray.shape[0] - band):
                continue
            tot += 1
            if gray[yi - band:yi + band + 1,
                    xi - band:xi + band + 1].max() > base + 28:
                hit += 1
    return hit / float(tot) if tot else 0.0


def edge_contrast(img, corners, out_px=None):
    """四条边"边外一窄条"和台面内部的颜色差,取最小的那条。→ (最小值, 四条)

    ## 这一条专治"只框住半张台"

    中线判据有个漏洞:中线是**沿长轴贯通整张台**的,所以半张台的正中间
    照样有一条白线,得分甚至比整张台还高(实测 1.00 对 0.47)。
    球网也帮不上忙 —— 它立在台面之上,拉平到台面之后几乎没有痕迹(0.03)。

    真正的区别是**边界的含义**:整张台的端线之外是地板/背景,颜色差很大;
    而半张台那条"边"其实是球网位置,**网那边还是台面**,颜色几乎一样。

    实测:整张台最小反差 63.1 / 29.8,半张台 **2.3**。分得非常开。
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0),
                       cv2.COLOR_BGR2LAB).astype(float)
    c = np.asarray(corners, float)
    ctr = c.mean(axis=0)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, (ctr + (c - ctr) * 0.80).astype(np.int32), 1)
    if m.sum() < 100:
        return 0.0, [0.0] * 4
    inside = np.median(lab[m > 0], axis=0)
    if out_px is None:
        out_px = max(6, int(0.012 * float(np.hypot(*img.shape[:2]))))
    ds = []
    for i in range(4):
        p, q = c[i], c[(i + 1) % 4]
        n = np.array([q[1] - p[1], -(q[0] - p[0])], float)
        n /= max(float(np.linalg.norm(n)), 1e-6)
        if np.dot(n, ctr - (p + q) / 2) > 0:
            n = -n                                   # 让法向朝外
        vals = []
        for t in np.linspace(0.15, 0.85, 40):
            base = p + (q - p) * t
            for kk in (1.0, 1.6, 2.2):               # 离边远近取三档,躲开白线本身
                x, y = base + n * out_px * kk
                xi, yi = int(round(x)), int(round(y))
                if 0 <= xi < img.shape[1] and 0 <= yi < img.shape[0]:
                    vals.append(lab[yi, xi])
        ds.append(float(np.linalg.norm(np.median(vals, axis=0) - inside))
                  if vals else 0.0)
    return min(ds), ds


def warp_to_table(img, corners, flip, px_per_m=120):
    """把四边形拉平成正视的台面图。落点、中线检查都在这张图上做。

    **拉平后长轴永远是水平的**,不管 flip 是哪种 —— flip 只决定
    图像的哪个角对应台面的哪个角。第一版让 flip 去换输出图的宽高,
    结果两种朝向拉出来的图**一模一样**(只是转了 90 度),
    中线得分自然也一模一样,朝向判断彻底失效。
    """
    W = int(TABLE_L * px_per_m)          # 长边 2.74m,永远是输出图的宽
    H = int(TABLE_W * px_per_m)          # 短边 1.525m
    if flip:      # 左上→右上 是短边
        dst = np.array([[0, 0], [0, H], [W, H], [W, 0]], np.float32)
    else:         # 左上→右上 是长边
        dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    M = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
    return cv2.warpPerspective(img, M, (W, H))


def center_line_score(img, corners, flip, px_per_m=120):
    """拉平之后,长轴中线上有多少比例是"比周围亮"的。

    ## 为什么加这一条

    球台**一定有一条白色中线**(ITTF 规定,双打要用),这是规则不是装修风格。
    它比长宽比更能一锤定音,而且**在长宽比失效的时候照样能用** ——
    实测 side__002 那种近乎正对的机位,四边形两组对边都快平行了,
    Zhang 的方法直接退化(解不出焦距,返回 None),而中线照样看得见。

    顺带还解决了**朝向**问题:中线只沿长轴走,所以哪条边是 2.74 米
    不用猜,试两种拉平方式,中线更明显的那种就是对的。
    """
    w = warp_to_table(img, corners, flip, px_per_m)
    g = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY).astype(float)
    H, W = g.shape[:2]
    if H < 30 or W < 30:
        return 0.0
    mid = H // 2
    band = max(2, H // 40)
    hit = tot = 0
    for x in range(int(0.08 * W), int(0.92 * W)):
        col = g[:, x]
        near = col[max(0, mid - band):mid + band + 1]
        far = np.concatenate([col[int(0.12 * H):mid - 3 * band],
                              col[mid + 3 * band:int(0.88 * H)]])
        if far.size < 8:
            continue
        tot += 1
        if near.max() > np.median(far) + 16:
            hit += 1
    return hit / float(tot) if tot else 0.0


# ---------------- 主入口 ----------------

def detect_table(path_or_img, n_bg=25):
    """→ dict 或 None(原因见 last_reason())

    成功时 H 把**像素齐次坐标**变到台面坐标(米):
    X 沿长边 0~2.74,Y 沿短边 0~1.525,球网在 X=1.37。
    """
    global _REASON
    if isinstance(path_or_img, np.ndarray):
        bg = path_or_img
    else:
        bg = background(path_or_img, n_bg)
    if bg is None:
        _REASON = "读不出视频(或帧数太少)"
        return None
    h, w = bg.shape[:2]
    best, seen = None, 0
    for quad, area in _quad_candidates(bg):
        seen += 1
        # **整张台子必须都在画面里。** 有角点压在画面边缘,说明台子被裁掉了;
        # 裁掉的台子算不出正确的单应(那个角点根本不是真角点),
        # 这种情况要如实报"做不了",不能硬给一个。
        edge = sum(1 for p in quad
                   if p[0] <= 3 or p[1] <= 3 or p[0] >= w - 4 or p[1] >= h - 4)
        if edge > 1 or area > 0.55:
            continue
        white = _white_border_score(bg, quad)
        if white < WHITE_MIN:
            # **白边是硬门槛。** 只看长宽比会把地板认成球台 —— 实测
            # back__004 早期版本就选中了一块伸到画面右边缘的地板,
            # 长宽比 1.96 看着还挺准。ITTF 规定台边必有 2cm 白线,
            # 这条对所有正规球台都成立;真遇到白线磨光的台子,宁可报"做不了"。
            continue

        # **中线是主判据。** 每张正规球台都有一条白色中线(双打用),
        # 而且只沿长轴走 —— 一条判据同时解决"是不是球台"和"哪边是长边"。
        # 实测:人工标准确的两个台子得 0.47 / 0.89,而那个把橙色墙面
        # 一起圈进去的错四边形只有 0.08,分得很开。
        s0 = center_line_score(bg, quad, False)
        s1 = center_line_score(bg, quad, True)
        flip = s1 > s0
        cl = max(s0, s1)
        if cl < CENTER_MIN:
            continue

        # **四条边都得真的是台子的边。** 光有中线会把半张台认成整张台
        # (中线贯通全台,半台正中间照样有,实测得分 1.00 比整张台的 0.47 还高)。
        # 端线之外是地板,网那边还是台面 —— 用"边外和台面的颜色差"就分开了。
        emin, _ = edge_contrast(bg, quad)
        if emin < EDGE_MIN:
            continue

        # **长宽比只当加分,不当门槛。** 它在最好的机位上恰恰失效:
        # side__002 那种近乎正对的视角两组对边都快平行了,Zhang 的方法退化,
        # 对**人工标准确的四个角**都返回 None。当成门槛就会把好机位全毙掉。
        a, f = rect_aspect(quad, w, h)
        bonus = 0.0
        if a is not None and f is not None:
            # 解出的焦距是免费的健全性检查:真镜头大约是画面宽的 0.3~4 倍。
            # 实测有个横跨整幅画面的假四边形长宽比 0.57 看着很准,
            # 但焦距 11188px = 8.7 倍画面宽 —— 那是数值炸掉,不是真台子。
            if not (0.3 * w <= f <= 4.0 * w):
                a = f = None
            else:
                target = 1.0 / ASPECT if flip else ASPECT
                err = abs(a - target) / target
                bonus = (1 - min(err, ASPECT_TOL) / ASPECT_TOL) * 2.0
        # 中线权重最高,其次白边,面积只做微弱的偏好(主台通常更大)
        score = (cl * 4.0 + white * 1.5 + bonus + min(area, 0.25) * 2
                 + min(emin, 40.0) / 40.0)
        if best is None or score > best["score"]:
            best = {"corners": quad, "aspect": a, "focal": f, "white": white,
                    "area": area, "score": score, "flip": flip, "center": cl,
                    "edge": emin}
    if best is None:
        _REASON = ("%d 个候选四边形都没过关(要求:整张台在画面内、"
                   "四边压白线>=%.0f%%、拉平后长轴中线可见>=%.0f%%、"
                   "边外反差>=%.0f)。多半是台面被挡掉太多、机位太斜,"
                   "或者没拍到整张台子"
                   % (seen, 100 * WHITE_MIN, 100 * CENTER_MIN, EDGE_MIN))
        return None

    c = best["corners"]
    if best["flip"]:      # 左上→右上 是短边
        dst = np.array([[0, 0], [0, TABLE_W], [TABLE_L, TABLE_W], [TABLE_L, 0]],
                       np.float32)
    else:                 # 左上→右上 是长边
        dst = np.array([[0, 0], [TABLE_L, 0], [TABLE_L, TABLE_W], [0, TABLE_W]],
                       np.float32)
    H = cv2.getPerspectiveTransform(c.astype(np.float32), dst)
    best["H"] = H
    best["H_inv"] = np.linalg.inv(H)
    best["bg"] = bg
    _REASON = ""
    return best


def to_table(H, x, y):
    """像素 → 台面坐标(米)。→ (X 沿长边, Y 沿短边)"""
    p = H @ np.array([x, y, 1.0])
    if abs(p[2]) < 1e-12:
        return float("nan"), float("nan")
    return float(p[0] / p[2]), float(p[1] / p[2])


def to_pixel(H_inv, X, Y):
    """台面坐标(米) → 像素。"""
    p = H_inv @ np.array([X, Y, 1.0])
    if abs(p[2]) < 1e-12:
        return float("nan"), float("nan")
    return float(p[0] / p[2]), float(p[1] / p[2])


def zone_of(X, Y, margin=0.06):
    """台面坐标 → 人话分区。→ (半区, 九宫格名, 在不在台上)

    半区按球网(X=1.37)分。每个半区再切九宫格:
    深浅三档(近网/中路/底线)× 左右三档。`margin` 是允许超出台边多少米
    仍算"擦边上台"(球有 4cm 直径,角点也有误差)。
    """
    on = (-margin <= X <= TABLE_L + margin) and (-margin <= Y <= TABLE_W + margin)
    half = "近端半区" if X < TABLE_L / 2 else "远端半区"
    d = X if X < TABLE_L / 2 else TABLE_L - X          # 离本方端线的距离
    if d > TABLE_L / 2 * 0.62:
        depth = "近网"
    elif d < TABLE_L / 2 * 0.30:
        depth = "底线"
    else:
        depth = "中路"
    side = "左" if Y < TABLE_W / 3 else ("右" if Y > 2 * TABLE_W / 3 else "中")
    return half, depth + side, on


def draw(res, out_path, ball_pts=None):
    """把检测结果画出来给人看 —— 这一步不能省,几何对不对只有眼睛能确认。"""
    img = res["bg"].copy()
    c = res["corners"].astype(int)
    cv2.polylines(img, [c], True, (0, 255, 0), 3)
    for i, p in enumerate(c):
        cv2.circle(img, (int(p[0]), int(p[1])), 8, (0, 0, 255), -1)
        cv2.putText(img, "P%d" % i, (int(p[0]) + 12, int(p[1]) + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    # 把台面网格投回画面:对不上就是单应错了,一眼看得出来
    for X in np.arange(0, TABLE_L + 1e-6, TABLE_L / 6):
        a = to_pixel(res["H_inv"], X, 0)
        b = to_pixel(res["H_inv"], X, TABLE_W)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                 (255, 200, 0), 1)
    for Y in np.arange(0, TABLE_W + 1e-6, TABLE_W / 3):
        a = to_pixel(res["H_inv"], 0, Y)
        b = to_pixel(res["H_inv"], TABLE_L, Y)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                 (255, 200, 0), 1)
    a = to_pixel(res["H_inv"], TABLE_L / 2, 0)
    b = to_pixel(res["H_inv"], TABLE_L / 2, TABLE_W)
    cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 0, 255), 2)
    cv2.putText(img, "center %.0f%%  white %.0f%%  aspect %s"
                % (100 * res["center"], 100 * res["white"],
                   ("%.2f" % res["aspect"]) if res["aspect"] else "n/a"),
                (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    if ball_pts is not None:
        for (x, y) in ball_pts:
            cv2.circle(img, (int(x), int(y)), 7, (0, 165, 255), 2)
    cv2.imwrite(out_path, img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out_path


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="球台四角检测 + 单应变换")
    ap.add_argument("video")
    ap.add_argument("--draw", default=None, help="画出来存到这个路径")
    ap.add_argument("--bg", type=int, default=25)
    a = ap.parse_args()
    res = detect_table(a.video, a.bg)
    if not res:
        print("**没找到球台**:%s" % last_reason())
        return 1
    print("找到球台")
    print("  四角: %s" % ", ".join("(%.0f,%.0f)" % (p[0], p[1])
                                   for p in res["corners"]))
    if res["aspect"]:
        print("  反算长宽比 %.2f(球台 %.2f),等效焦距 %.0f px"
              % (res["aspect"], 1 / ASPECT if res["flip"] else ASPECT,
                 res["focal"]))
    else:
        print("  长宽比测不出来(机位近乎正对,投影退化)—— 只靠中线和白边定的")
    print("  中线可见 %.0f%%,四边压白线 %.0f%%,边外反差 %.0f,台面占画面 %.1f%%"
          % (100 * res["center"], 100 * res["white"], res["edge"],
             100 * res["area"]))
    if a.draw:
        print("  画到:%s" % draw(res, a.draw))
    return 0


if __name__ == "__main__":
    sys.exit(main())
