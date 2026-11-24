# -*- coding: utf-8 -*-
"""050 终版框的稳定性诊断（纯 python，不依赖 numpy）。

回答两个问题：
  1) 框在多少帧里"跑不出去"（四角都在 960x540 画面内）——出画=用户看到的"没框/框乱"
  2) 相邻帧之间框抖多少——抖动=用户看到的"框在飘"

用法：python tbl50_stab_diag.py [tracks.json]
"""
import json
import os
import statistics as st
import sys
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
D = DATA_ROOT + "/_wb_050/stab"
TR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "tracks_stab.json")
W0, H0 = 960.0, 540.0


def area(q):
    s = 0.0
    for i in range(4):
        x1, y1 = q[i]
        x2, y2 = q[(i + 1) % 4]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def main():
    d = json.load(open(TR, encoding="utf-8"))
    T = d.get("videos", d)
    rows = []
    for vid, v in T.items():
        if not v.get("ok"):
            continue
        fr = v.get("frames") or {}
        show = v.get("show") or {}
        ks = sorted(fr, key=int)
        n = v.get("n") or len(ks)
        out = 0          # 四角有任意点出画
        tiny = 0         # 面积 <2%
        huge = 0         # 面积 >70%
        jump = []        # 相邻帧四角最大位移（960 单位）
        last = None
        for k in ks:
            q = fr[k]
            if any(p[0] < -0.02 * W0 or p[0] > W0 * 1.02 or p[1] < -0.02 * H0 or p[1] > H0 * 1.02 for p in q):
                out += 1
            a = area(q) / (W0 * H0)
            if a < 0.02:
                tiny += 1
            if a > 0.70:
                huge += 1
            c = (sum(p[0] for p in q) / 4.0, sum(p[1] for p in q) / 4.0)
            if last is not None:
                jump.append(((c[0] - last[0]) ** 2 + (c[1] - last[1]) ** 2) ** 0.5)
            last = c
        nshow = sum(1 for x in show.values() if x)
        rows.append(dict(vid=int(vid), n=n, nfr=len(ks), show=nshow,
                         out=out / max(len(ks), 1), tiny=tiny / max(len(ks), 1),
                         huge=huge / max(len(ks), 1),
                         jmed=st.median(jump) if jump else 0,
                         j90=sorted(jump)[int(0.9 * (len(jump) - 1))] if jump else 0))
    rows.sort(key=lambda r: -(r["out"] + r["tiny"] + r["huge"]))
    print("vid    n  show%  out%  tiny%  huge%  jumpMed jump90  判断")
    bad = []
    for r in rows:
        badfrac = r["out"] + r["tiny"] + r["huge"]
        tag = "崩" if badfrac > 0.15 else ("抖" if r["jmed"] > 8 else "ok")
        if tag != "ok":
            bad.append(r["vid"])
        print("%3d %5d %5.1f %5.1f %5.1f %5.1f  %6.2f %6.2f  %s"
              % (r["vid"], r["n"], 100 * r["show"] / max(r["nfr"], 1),
                 100 * r["out"], 100 * r["tiny"], 100 * r["huge"], r["jmed"], r["j90"], tag))
    print("\n有逐帧结果的视频 %d 段；判崩/抖 %d 段：%s" % (len(rows), len(bad), bad))
    js = [r["jmed"] for r in rows]
    print("跳变中位：全体中位 %.2f、p90 %.2f" % (st.median(js), sorted(js)[int(0.9 * (len(js) - 1))]))


if __name__ == "__main__":
    main()
