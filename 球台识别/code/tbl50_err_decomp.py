# -*- coding: utf-8 -*-
"""把 99 帧的四角误差拆成「平移 / 旋转 / 缩放 / 形状」四份。

如果相似变换（平移+旋转+缩放）能吃掉大部分误差，说明框的大小和位置是系统性的，
可以用整段标定/偏差修正救回来；剩下的才是真正的形状错。

用法：python tbl50_err_decomp.py
"""
import json
import math
import os
import statistics as st
from paths import DATA_ROOT

D = DATA_ROOT + "/_wb_050/stab"


def load(p):
    return json.load(open(os.path.join(D, p), encoding="utf-8"))


def cent(q):
    return (sum(p[0] for p in q) / 4.0, sum(p[1] for p in q) / 4.0)


def longest(q):
    m = 0.0
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        m = max(m, math.hypot(a[0] - b[0], a[1] - b[1]))
    return m


def fit_sim(p, g):
    """求 p→g 的最优相似变换 (s, th, t)，返回变换后点。复数最小二乘。"""
    cp, cg = cent(p), cent(g)
    # z = Σ (g-cg) * conj(p-cp)
    re = im = np2 = 0.0
    for (px, py), (gx, gy) in zip(p, g):
        ax, ay = px - cp[0], py - cp[1]
        bx, by = gx - cg[0], gy - cg[1]
        re += bx * ax + by * ay
        im += by * ax - bx * ay
        np2 += ax * ax + ay * ay
    th = math.atan2(im, re)
    s = math.hypot(re, im) / np2 if np2 > 0 else 1.0
    ca, sa = math.cos(th), math.sin(th)
    out = []
    for (px, py) in p:
        ax, ay = px - cp[0], py - cp[1]
        out.append((cg[0] + s * (ca * ax - sa * ay), cg[1] + s * (sa * ax + ca * ay)))
    return out, s, math.degrees(th), (cg[0] - cp[0], cg[1] - cp[1])


def err(p, g, L):
    return sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(p, g)) / 4.0 / L * 100.0


def main():
    P = load("pred_track_all.json")["frames"]
    G = load("gt_quad.json")
    rows = []
    for fid, g in G.items():
        p = P.get(fid)
        if not p:
            continue
        L = longest(g)
        e0 = err(p, g, L)
        # 平移
        cp, cg = cent(p), cent(g)
        pt = [(x + cg[0] - cp[0], y + cg[1] - cp[1]) for x, y in p]
        e1 = err(pt, g, L)
        # 相似
        ps, s, th, t = fit_sim(p, g)
        e2 = err(ps, g, L)
        rows.append(dict(fid=fid, L=L, e0=e0, eT=e1, eS=e2, s=s, th=th,
                         tx=t[0] / L * 100, ty=t[1] / L * 100))
    n = len(rows)
    def q(a, k):
        a = sorted(a)
        return a[int(k * (len(a) - 1))]
    print("帧数 %d" % n)
    for key, name in (("e0", "原样"), ("eT", "只平移"), ("eS", "相似(平移旋转缩放)")):
        v = [r[key] for r in rows]
        print("%-22s 中位 %6.2f%%  p90 %6.2f%%  均值 %6.2f%%  ≤5%% %d/%d"
              % (name, st.median(v), q(v, .9), sum(v) / n, sum(1 for x in v if x <= 5), n))
    s = [r["s"] for r in rows]
    th = [r["th"] for r in rows]
    tx = [abs(r["tx"]) for r in rows]
    ty = [abs(r["ty"]) for r in rows]
    print("\n最优缩放 s：中位 %.3f  p10 %.3f  p90 %.3f" % (st.median(s), q(s, .1), q(s, .9)))
    print("最优旋转 θ：中位 %.1f°  |θ| p90 %.1f°" % (st.median(th), q([abs(x) for x in th], .9)))
    print("需要平移（占 L）：x 中位 %.1f%%  y 中位 %.1f%%" % (st.median(tx), st.median(ty)))
    # 形状残差（相似变换吃掉之后）
    print("\n类似变换后仍 >5%% 的帧 %d/%d —— 这部分是真形状错"
          % (sum(1 for r in rows if r["eS"] > 5), n))
    rows.sort(key=lambda r: -r["e0"])
    print("\n最差 8 帧：")
    for r in rows[:8]:
        print("  %s  原 %6.1f%%  平移后 %6.1f%%  相似后 %6.1f%%  s=%.2f θ=%+.0f°"
              % (r["fid"], r["e0"], r["eT"], r["eS"], r["s"], r["th"]))


if __name__ == "__main__":
    main()
