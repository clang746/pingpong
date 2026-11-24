# -*- coding: utf-8 -*-
"""任务-050：白线贴合度的**直接**测量（不解方程、不优化、不依赖焦距）。

为什么需要它
------------
044 的精配准（`refine_from_quad`）是「先估焦距 f，再解位姿，再看残差」。它有两个毛病：
① 焦距在退化视角会估错（044 自己记过），f 错了残差直接掉进 999 哨兵；
② 它把「白线弱」和「四角错」混成一个 999，分不出来。
而用户关心的问题只有一句：**画在视频上的那个四边形，四条边是不是压在球台白线上**。

所以这里换一把最朴素的尺子：沿着每条边取若干采样点，在每个点沿法线方向取一条
±R 像素的灰度剖面，找 |梯度| 峰的位置，看它离这条边有多远。

输出（全部是像素，可直接看懂）：
  med_off  : 各采样点「梯度峰离边」的绝对值中位（越小越贴）
  p90_off  : 上述的 90 分位（怕个别点被球网/人干扰）
  strength : 梯度峰强度中位（灰度级/px；白线越清楚越大，判「这条边有没有证据」）
  hit      : 强度过阈值的采样点占比（这条边到底有没有白线可贴）
"""
import cv2
import numpy as np

R = 7          # 法线方向采样半径（px）
M = 64         # 每条边采样点数
STRONG = 6.0   # 梯度峰强度阈值（灰度级/px），低于它算「这里没有白线证据」


def _bilinear(img, xs, ys):
    h, w = img.shape[:2]
    xs = np.clip(xs, 0, w - 1.001)
    ys = np.clip(ys, 0, h - 1.001)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    fx, fy = xs - x0, ys - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def edge_profile_meter(gray, quad, r=R, m=M):
    """单帧：→ (offsets, strengths) 每条边 m 个采样点的「峰偏移」和「峰强度」。"""
    q = np.asarray(quad, float)
    offs, strs = [], []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        L = float(np.linalg.norm(b - a))
        if L < 8:
            continue
        n_use = max(8, int(m * min(1.0, L / 120.0)))       # 边短就少采点
        t = np.linspace(0.08, 0.92, n_use)
        px = a[0] + (b[0] - a[0]) * t
        py = a[1] + (b[1] - a[1]) * t
        nx, ny = (b[1] - a[1]) / L, -(b[0] - a[0]) / L     # 单位法向
        d = np.arange(-r, r + 1, dtype=np.float32)
        xs = px[:, None] + nx * d[None, :]
        ys = py[:, None] + ny * d[None, :]
        prof = _bilinear(gray.astype(np.float32), xs.ravel(), ys.ravel()).reshape(len(t), len(d))
        g = np.diff(prof, axis=1)                          # 梯度
        k = np.argmax(np.abs(g), axis=1)
        offs.append(d[k] + 0.5)                            # 峰位置（相对这条边）
        strs.append(np.abs(g[np.arange(len(k)), k]))
    if not offs:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(offs), np.concatenate(strs)


def meter(frames, quad, r=R, m=M):
    """多帧（同一固定位姿）：→ 汇总指标 dict。"""
    offs, strs = [], []
    for g in frames:
        o, s = edge_profile_meter(g, quad, r, m)
        if len(o):
            offs.append(o)
            strs.append(s)
    if not offs:
        return dict(n=0)
    o = np.concatenate(offs)
    s = np.concatenate(strs)
    hit = s >= STRONG
    return dict(n=int(len(o)),
                med_off=float(np.median(np.abs(o))),
                p90_off=float(np.percentile(np.abs(o), 90)),
                bias=float(np.median(o)),
                strength=float(np.median(s)),
                hit=float(hit.mean()),
                med_off_hit=(float(np.median(np.abs(o[hit]))) if hit.any() else None),
                strength_hit=(float(np.median(s[hit])) if hit.any() else None))


def verdict(mm, off_max=1.5, hit_min=0.55):
    """一档结论（口径写在结果文件里，不自创宽松标准）。"""
    if not mm.get("n"):
        return "无证据"
    if mm["hit"] < hit_min:
        return "白线证据不足"
    if mm["med_off"] <= off_max:
        return "贴住白线"
    if mm["med_off"] <= 3.0:
        return "接近(1.5-3px)"
    return "偏离>3px"
