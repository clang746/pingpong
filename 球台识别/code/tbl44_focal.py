#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044：把「每场次的焦距到底可不可信」查清楚 —— 这是 3D 精度的第一瓶颈。

## 为什么单独做这一件事

台面尺寸是已知的（2.74×1.525 m），所以"四角 2D + 焦距 f"就唯一决定台面的 3D 位姿。
问题是 f：**f 差 2 倍，台面在相机系里的距离就差 2 倍**（实测 f=0.5→4.0 m，
f=2.0→14.3 m）。而 f 有两种来源，各有短板：

  · 矩形自标定（`table_detect.rect_aspect`）：台面长边在图像上接近平行时退化；
  · 人体模型（GVHMR/FlowHMR 输出的 focal）：只有部分视频跑过。

本脚本给每个场次算三个数：
  1. `f_rect`：多帧矩形自标定中位数；
  2. `rms`：用 f_rect 做 PnP 的四角重投影残差 —— **rms 大就说明这个 f 撑不住矩形约束**；
  3. `f_human`：如果该场次有现成的人体 focal，一并列出做交叉验证。

f 可信的判据（写死）：rms ≤ 3 px 且 f 落在 0.4–1.6 × max(W,H)。
不满足的场次在结果里明确标「焦距不可辨识」，3D 只能给相对形状，不能给绝对距离。

    python analysis/tbl44_focal.py
"""
import glob
import json
import os
import sqlite3
import sys

import numpy as np
import cv2
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G       # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
DB = DATA_ROOT + "/platform/pingpong.db"

RMS_OK = 3.0
F_LO, F_HI = 0.4, 1.6


def human_focals():
    """从 _wb_040 的 npz 里读现成的人体模型 focal（video 名 → f）。"""
    import glob as g
    res = {}
    for p in g.glob(DATA_ROOT + "/_wb_040/**/*.npz", recursive=True):
        try:
            d = np.load(p, allow_pickle=True)
        except Exception:
            continue
        if "settings" not in d:
            continue
        try:
            s = json.loads(str(d["settings"].item()))
        except Exception:
            continue
        if "focal" in s and s.get("video") and s.get("hw"):
            res.setdefault(s["video"], (float(s["focal"]), tuple(s["hw"])))
    return res


def main():
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    hf = human_focals()
    con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
    vid2name = {r[0]: os.path.basename(r[1] or "") for r in
                con.execute("SELECT id, stored_path FROM videos")}
    con.close()

    rows = []
    for sk, v in sorted(idx.items()):
        if not v.get("corners"):
            continue
        W, H = v["W"], v["H"]
        q = np.asarray(v["corners"], float)
        d = os.path.join(OUT, "data", G.dir_of(sk))
        files = sorted(glob.glob(os.path.join(d, "f*.jpg")))
        fs, rmss = [], []
        for p in files[:10]:
            img = G.imread_safe(p)
            if img is None:
                continue
            h, w = img.shape[:2]
            qq = q * np.array([w / W, h / H])
            f = G.focal_from_quad(qq, w, h)
            if f is None:
                continue
            c = G.pose_candidates(qq, f, w, h, G.L_TABLE, G.W_TABLE, top_n=1)
            if not c:
                continue
            fs.append(f / max(w, h))          # 归一化到 f/max
            rmss.append(c[0]["rms"])
        if not fs:
            rows.append(dict(sk=sk, group=v["group"], f_norm=None, rms=None,
                             ok=False, why="矩形反推无解（视角退化）", f_human=None))
            continue
        f_norm = float(np.median(fs))
        rms = float(np.median(rmss))
        name = vid2name.get(v["ref_video_id"], "")
        fh = hf.get(name)
        ok = (rms <= RMS_OK) and (F_LO <= f_norm <= F_HI)
        rows.append(dict(sk=sk, group=v["group"], kind=v["kind"], f_norm=f_norm,
                         f_px=f_norm * max(W, H), rms=rms, ok=ok,
                         f_human=None if not fh else fh[0] / max(W, H),
                         why="" if ok else ("四角重投影残差 %.1f px > %.1f" % (rms, RMS_OK)
                                            if rms > RMS_OK else "f 超出合理区间")))

    print("%-28s %-6s %-6s %8s %6s %8s %8s  %s"
          % ("场次", "组", "类别", "f/max", "rms", "f_human", "差%", "判定"))
    for r in rows:
        if r.get("f_norm") is None:
            print("%-28s %-6s %-6s %8s %6s %8s %8s  ✗ %s"
                  % (r["sk"], r["group"], r.get("kind", ""), "-", "-", "-", "-", r["why"]))
            continue
        diff = "-"
        if r.get("f_human"):
            diff = "%+.1f" % ((r["f_norm"] / r["f_human"] - 1) * 100)
        print("%-28s %-6s %-6s %8.3f %6.2f %8s %8s  %s"
              % (r["sk"], r["group"], r.get("kind", ""), r["f_norm"], r["rms"],
                 "-" if not r.get("f_human") else "%.3f" % r["f_human"], diff,
                 "✓" if r["ok"] else "✗ " + r["why"]))
    n_ok = sum(1 for r in rows if r["ok"])
    print("\n可信 %d / %d 场" % (n_ok, len(rows)))
    json.dump(rows, open(os.path.join(OUT, "diag", "focal_check.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
