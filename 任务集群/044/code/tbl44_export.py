#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044：把识别出的球台导出成标准 3D 模型（obj + 每场相机位姿 json）。

台面本身是标准件，所以导出的 mesh 只有一份（台面系，单位米，原点在台面中心，
x 沿长边、y 沿短边、z 向上）。每场次的差别只是**相机相对这个标准件的位姿**，
所以位姿单独写 `poses.json`：相机在台面系的坐标 + 朝向 + 焦距。

这样下游（Blender / 040 的 3D 人页面）只要"标准球台 + 一个位姿"，不用每场重建 mesh。

    python analysis/tbl44_export.py
产物：
    <DATA_ROOT>/_wb_044\\3d\\table.obj       标准球台（台面/白边/网/腿）
    <DATA_ROOT>/_wb_044\\3d\\poses.json      每场相机位姿
"""
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G       # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
D3 = os.path.join(OUT, "3d")

L, W, T = 2.74, 1.525, 0.030      # 台面长/宽/厚
H_TAB = 0.76                      # 台面离地
NET_H, NET_OVER = 0.1525, 0.1525   # 网高、网伸出边线的长度
WHITE = 0.020


class Obj:
    def __init__(self):
        self.v = []
        self.f = []
        self.groups = {}

    def add(self, name, verts, faces):
        base = len(self.v)
        self.v.extend(verts)
        self.groups.setdefault(name, [])
        for fc in faces:
            self.f.append([i + base for i in fc])
            self.groups[name].append(len(self.f) - 1)

    def quad(self, name, p0, p1, p2, p3):
        self.add(name, [p0, p1, p2, p3], [[0, 1, 2, 3]])

    def box(self, name, cx, cy, z0, z1, sx, sy):
        x0, x1 = cx - sx / 2, cx + sx / 2
        y0, y1 = cy - sy / 2, cy + sy / 2
        vs = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
              [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]
        fs = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5],
              [2, 3, 7, 6], [3, 0, 4, 7]]
        self.add(name, vs, fs)

    def dump(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("# table-tennis table, metres, origin at table centre, z up\n")
            for v in self.v:
                f.write("v %.5f %.5f %.5f\n" % tuple(v))
            for i, fc in enumerate(self.f, 1):
                f.write("f %s\n" % " ".join(str(x) for x in fc))
        return len(self.v), len(self.f)


def build_table(path):
    o = Obj()
    li, wi = L - 2 * WHITE, W - 2 * WHITE
    z = 0.0005
    # 台面（顶面）
    o.quad("table_top", [-L / 2, -W / 2, 0], [L / 2, -W / 2, 0],
           [L / 2, W / 2, 0], [-L / 2, W / 2, 0])
    # 白边四条（外沿 2.74x1.525 与内沿 2.70x1.485 之间）
    o.quad("white_near", [-L / 2, W / 2, z], [L / 2, W / 2, z],
           [L / 2, wi / 2, z], [-L / 2, wi / 2, z])
    o.quad("white_far", [-L / 2, -wi / 2, z], [L / 2, -wi / 2, z],
           [L / 2, -W / 2, z], [-L / 2, -W / 2, z])
    o.quad("white_left", [-L / 2, -wi / 2, z], [-li / 2, -wi / 2, z],
           [-li / 2, wi / 2, z], [-L / 2, wi / 2, z])
    o.quad("white_right", [li / 2, -wi / 2, z], [L / 2, -wi / 2, z],
           [L / 2, wi / 2, z], [li / 2, wi / 2, z])
    # 中线 3 mm
    o.quad("center_line", [-li / 2, -0.0015, 0.0006], [li / 2, -0.0015, 0.0006],
           [li / 2, 0.0015, 0.0006], [-li / 2, 0.0015, 0.0006])
    # 台面厚度
    o.box("table_body", 0, 0, -T, 0, L, W)
    # 球网（x=0，横跨 y，高出边线 152.5 mm）
    o.quad("net", [0, -W / 2 - NET_OVER, 0], [0, W / 2 + NET_OVER, 0],
           [0, W / 2 + NET_OVER, NET_H], [0, -W / 2 - NET_OVER, NET_H])
    o.quad("net_band", [-0.008, -W / 2 - NET_OVER, NET_H - 0.015],
           [0.008, -W / 2 - NET_OVER, NET_H - 0.015],
           [0.008, W / 2 + NET_OVER, NET_H - 0.015],
           [-0.008, W / 2 + NET_OVER, NET_H - 0.015])
    # 桌腿（落到地面 z=-0.76）
    for sx in (-1, 1):
        for sy in (-1, 1):
            o.box("leg_%d%d" % (sx, sy),
                  sx * (L / 2 - 0.18), sy * (W / 2 - 0.14),
                  -H_TAB, -T, 0.045, 0.045)
    # 地面参考（z = -0.76，6x6 m）
    o.quad("floor", [-3, -3, -H_TAB], [3, -3, -H_TAB], [3, 3, -H_TAB], [-3, 3, -H_TAB])
    nv, nf = o.dump(path)
    return nv, nf, sorted(o.groups.keys())


def main():
    os.makedirs(D3, exist_ok=True)
    p = os.path.join(D3, "table.obj")
    nv, nf, names = build_table(p)
    print("标准球台 -> %s  (%d 顶点 / %d 面 / %d 组)" % (p, nv, nf, len(names)))
    print("  组：", ", ".join(names))

    # 优先用"全场次"的结果；单场那份只是调试产物
    cands = [("pipeline_nonets.json", "pipeline_nonets.json"),
             ("pipeline.json", "pipeline.json")]
    rows_p, src = None, None
    for fn, nm in cands:
        pth = os.path.join(OUT, "diag", fn)
        if os.path.exists(pth):
            try:
                if len(json.load(open(pth, encoding="utf-8"))) >= 5:
                    rows_p, src = pth, nm
                    break
            except Exception:
                pass
    poses = {}
    if rows_p is None:
        print("没有可用的 pipeline 结果，只导出标准球台")
        return
    if os.path.exists(rows_p):
        rows = json.load(open(rows_p, encoding="utf-8"))
        for r in rows:
            C = r["d3"]["cam_in_table"]
            poses[r["sk"]] = dict(
                cam_in_table=[round(float(x), 4) for x in C],
                cam_height_above_table=round(float(C[2]), 4),
                cam_height_above_floor=round(float(C[2] + H_TAB), 4),
                center_dist=round(float(r["d3"]["center_dist"]), 4),
                normal_cam=[round(float(x), 5) for x in r["d3"]["normal_cam"]],
                corners_cam=[[round(float(x), 4) for x in c] for c in r["d3"]["corners_cam"]],
                focal_px=round(float(r["f"]), 1),
                focal_norm=round(float(r["f_norm"]), 4),
                img_wh=[r["W"], r["H"]],
                n_frames=r["n_frames"],
                err_px=round(float(r["err_mean"]), 2),
                err_pct_table=round(float(r["err_pct"]), 3),
                edge_res=round(float(r["edge_res"]), 2) if r.get("edge_res") else None,
                conf=r.get("conf"),
                phys_ok=bool(1.0 <= (C[2] + H_TAB) <= 3.0),
            )
        q = os.path.join(D3, "poses.json")
        json.dump(poses, open(q, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("每场相机位姿 -> %s（%d 场，来源 %s）" % (q, len(poses), src))
        hh = [v["cam_height_above_floor"] for v in poses.values()]
        print("  相机离地高度：%.2f – %.2f m（中位 %.2f）" % (min(hh), max(hh), float(np.median(hh))))
        bad = [k for k, v in poses.items() if not v["phys_ok"]]
        print("  物理上不合理的（离地 <1 m 或 >3 m，多半是焦距不可辨识）：%s"
              % ("无" if not bad else "、".join(bad)))


if __name__ == "__main__":
    main()
