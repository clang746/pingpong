# -*- coding: utf-8 -*-
"""负责人核查（11-17）：拿组员在 /edge 页上画的球台边线，当"人眼真值"去量各条自动链路的球台四角准不准。

为什么：050 前八轮的训练标签和验收参照都来自 044 的精配准位姿，而 050 第七轮量出 14/20 场白线对比度只有 3–5 灰度级——
044 在这些场次靠白线定位，本身可能就是偏的。组员画线靠的是人眼看台面轮廓（颜色、形状），不依赖白线。

量法（不需要知道组员画的是哪条边）：
  组员每条线的两个端点 → 到预测四边形四条边所在直线的最近距离 → 除以预测四边形的长边长度（%）。
  每帧取所有端点的中位；固定机位场次一个场次一个位姿，可以跟同场次任何一段视频的帧比。
只读：_wb_048/edge_labels.db（只读打开）、_wb_048/frames_manifest.json、_wb_050 下的四角结果。

11-17 第一次跑出来的两条结论（用之前先知道）：
  1. 组员画的线是准的：白线清楚、自动结果确定准的两场（联调测试 0.5%、ball_trajectory__side 0.3% 台长），
     组员的线和自动结果几乎重合（2–3 px）。可以当我们场馆的真值。
  2. 「同一个 session_key = 同一个机位」不成立：ball_trajectory__back 同场次不同视频差 3–28% 台长，
     front_side 第 9 段同一段视频前后两张图差 30% / 1.5%。所以下面"固定机位跨视频比"的数，
     对机位挪过的场次是**偏大的**——要严格比，只比和自动结果同一段视频、同一时刻附近的帧。
"""
import argparse
import glob
import json
import os
import sqlite3

import numpy as np
from paths import DATA_ROOT

D = os.environ.get("PINGPONG_DATA", DATA_ROOT)
EDGE_DB = os.path.join(D, "_wb_048", "edge_labels.db")
MANI = os.path.join(D, "_wb_048", "frames_manifest.json")


def human_lines():
    c = sqlite3.connect("file:%s?mode=ro" % EDGE_DB.replace("\\", "/"), uri=True)
    out = {}
    for fid, ls in c.execute("SELECT frame_id, lines FROM edge_line WHERE deleted_at IS NULL ORDER BY id"):
        out.setdefault(fid, []).extend(json.loads(ls))
    waste = {r[0] for r in c.execute("SELECT frame_id FROM edge_waste WHERE deleted_at IS NULL")}
    return {k: v for k, v in out.items() if k not in waste}


def base_key(sk):
    """manifest 的 session_key 可能带 _xxxxxx 哈希后缀，050 的 sk 有的带有的不带：两边都去掉 6 位十六进制后缀再对。"""
    parts = sk.rsplit("_", 1)
    if len(parts) == 2 and len(parts[1]) == 6 and all(ch in "0123456789abcdef" for ch in parts[1]):
        return parts[0]
    return sk


def seg_dist(q, lines):
    """→ (每个端点到最近一条边的距离 px 列表, 长边 px)"""
    q = np.asarray(q, float)
    edges = [(q[i], q[(i + 1) % 4]) for i in range(4)]
    longest = max(np.linalg.norm(b - a) for a, b in edges)
    ds = []
    for s in lines:
        for p in s:
            p = np.asarray(p, float)
            best = 1e9
            for a, b in edges:
                d = b - a
                n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
                best = min(best, abs((p - a) @ n))
            ds.append(best)
    return ds, longest


def load_quads(path):
    """→ {base_key: (kind, 960×540 下的代表四角)}。认 050 timeline/final.json 的格式；其它 quads_*.json 尽量认。"""
    j = json.load(open(path, encoding="utf-8"))
    out = {}
    if isinstance(j, list):
        for e in j:
            sk = e.get("sk") or e.get("session_key")
            tl = e.get("timeline") or []
            qs = [np.asarray(t["quad"], float) for t in tl if t.get("quad") is not None]
            if sk and qs:
                # 050 timeline/final.json 的四角是**原视频坐标**（video_w，如 1280），不是 W=960；
                # 不换算的话"最准的联调测试"会显示偏 6%（换算后 0.5%）—— 11-17 负责人踩过
                sc = 960.0 / float(e.get("video_w") or e.get("W", 960))
                out[base_key(sk)] = (e.get("kind", "?"), np.median(np.stack(qs), 0) * sc)
    elif isinstance(j, dict):
        for sk, e in j.items():
            q = e.get("quad") if isinstance(e, dict) else e
            if isinstance(e, dict) and q is None:
                q = e.get("corners")
            if q is None:
                continue
            q = np.asarray(q, float)
            if q.ndim == 3:
                q = np.median(q, 0)
            if q.shape != (4, 2):
                continue
            sc = 960.0 / float(e.get("W", 960)) if isinstance(e, dict) else 1.0
            out[base_key(sk)] = (e.get("kind", "?") if isinstance(e, dict) else "?", q * sc)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("quads", nargs="+", help="一个或几个四角结果文件（050 timeline/final.json 等）")
    a = ap.parse_args()
    H = human_lines()
    M = {f["frame_id"]: f for f in json.load(open(MANI, encoding="utf-8"))["frames"]}
    ok4 = {k: v for k, v in H.items() if len(v) >= 4 and k in M}
    print("组员画线：%d 帧有 ≥4 条线（已去掉废帧），覆盖 %d 个场次" % (
        len(ok4), len({base_key(M[k]["session_key"]) for k in ok4})))
    for qp in a.quads:
        Q = load_quads(qp)
        rows = []
        for fid, ls in ok4.items():
            sk = base_key(M[fid]["session_key"])
            if sk not in Q:
                continue
            kind, q = Q[sk]
            if kind not in ("fixed", "?"):
                continue                       # 手持机位逐帧不同，不能跨视频比
            ds, L = seg_dist(q, ls)
            rows.append((sk, fid, float(np.median(ds)), 100 * float(np.median(ds)) / L, L))
        print("\n== %s：能比的固定机位帧 %d 张，场次 %d 个" % (qp, len(rows), len({r[0] for r in rows})))
        if not rows:
            continue
        by = {}
        for sk, fid, d, pct, L in rows:
            by.setdefault(sk, []).append(pct)
        for sk in sorted(by, key=lambda s: np.median(by[s])):
            print("   %-28s %2d 帧  组员的线离预测边 %5.1f%% 台长" % (sk, len(by[sk]), np.median(by[sk])))
        pcts = [r[3] for r in rows]
        print("   全部：中位 %.1f%% 台长；≤2%% 的帧 %d/%d，≤5%% 的帧 %d/%d" % (
            np.median(pcts), sum(p <= 2 for p in pcts), len(pcts), sum(p <= 5 for p in pcts), len(pcts)))


if __name__ == "__main__":
    main()
