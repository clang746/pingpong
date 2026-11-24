# -*- coding: utf-8 -*-
"""任务-044：按清晰度筛掉糊帧（用户 2026-11-11 22:06 要求）。

背景：之前页面用了 `upload_bg`（平台背景帧）和多帧中值背景，动镜头场次会糊成重影，
用户看到「总是在模糊的图片上显示框」。视频抽出来的单帧反而清晰。

做法（不删文件，只出清单，避免破坏其他脚本的 glob）：
  · 每张图统一缩到 480x270 后算 Laplacian 方差（可比）；
  · 绝对阈值 SHARP_MIN 判「糊」；
  · 相对阈值：每场再剔掉清晰度低于「本场最高值 × REL_KEEP」的帧；
  · 输出 diag/sharp_filter.json：每场保留/剔除清单 + 最清晰帧。

用法：
  python analysis/tbl44_sharp.py            # 出清单 + 汇总
  python analysis/tbl44_sharp.py --report   # 顺带出一张「糊 vs 清」拼图
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G      # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
SHARP_MIN = 350.0     # 低于此判糊（实测糊帧 200~260，清晰帧 800~3000）
REL_KEEP = 0.45       # 再要求 ≥ 本场最高清晰度 × 0.45


def sharpness(path):
    im = G.imread_safe(path)
    if im is None:
        return None
    g = cv2.cvtColor(cv2.resize(im, (480, 270)), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def build():
    rows = []
    for d in sorted(glob.glob(os.path.join(OUT, "data", "*"))):
        if not os.path.isdir(d):
            continue
        sk = os.path.basename(d)
        fs = sorted(glob.glob(os.path.join(d, "f*.jpg")))
        if not fs:
            continue
        vals = [(p, sharpness(p)) for p in fs]
        vals = [(p, v) for p, v in vals if v is not None]
        if not vals:
            continue
        top = max(v for _, v in vals)
        thr = max(SHARP_MIN, top * REL_KEEP)
        keep = [dict(path=p, sharp=round(v, 1)) for p, v in vals if v >= thr]
        drop = [dict(path=p, sharp=round(v, 1)) for p, v in vals if v < thr]
        med = os.path.join(d, "_medbg.jpg")
        med_sharp = sharpness(med) if os.path.exists(med) else None
        best = max(vals, key=lambda x: x[1])
        rows.append(dict(sk=sk, dir=d, n_total=len(vals), n_keep=len(keep),
                         n_drop=len(drop), threshold=round(thr, 1),
                         top=round(top, 1),
                         med_sharp=(None if med_sharp is None else round(med_sharp, 1)),
                         best=dict(path=best[0], sharp=round(best[1], 1)),
                         keep=keep, drop=drop))
    return rows


def report(rows):
    print("%-28s %5s %5s %5s %8s %8s %8s %s"
          % ("场次", "总帧", "保留", "剔除", "阈值", "最高", "中值背景", "最清晰帧"))
    for r in rows:
        print("%-28s %5d %5d %5d %8.0f %8.0f %8s %s"
              % (r["sk"][:28], r["n_total"], r["n_keep"], r["n_drop"],
                 r["threshold"], r["top"],
                 "—" if r["med_sharp"] is None else "%.0f" % r["med_sharp"],
                 os.path.basename(r["best"]["path"])))
    n_all = sum(r["n_total"] for r in rows)
    n_keep = sum(r["n_keep"] for r in rows)
    print("\n合计 %d 帧 → 保留 %d 帧，剔除 %d 帧（%.0f%%）"
          % (n_all, n_keep, n_all - n_keep, (n_all - n_keep) / max(n_all, 1) * 100))
    med_bad = [r["sk"] for r in rows
               if r["med_sharp"] is not None and r["med_sharp"] < SHARP_MIN]
    print("中值背景也糊的场次（展示时不要再当主图）：%d 个%s"
          % (len(med_bad), "：" + "、".join(med_bad[:6]) if med_bad else ""))


def diag_image(rows):
    """挑「有糊帧的场次」+「中值背景糊的场次」，各出一张糊/清对比。"""
    cand = [r for r in rows if r["drop"] or
            (r["med_sharp"] is not None and r["med_sharp"] < SHARP_MIN)]
    tiles = []
    for r in cand[:6]:
        # 糊的一张：优先真糊帧，否则用糊的中值背景
        blur_p = r["drop"][0]["path"] if r["drop"] else os.path.join(r["dir"], "_medbg.jpg")
        for tag, p in (("糊(已剔除)", blur_p), ("清(保留)", r["best"]["path"])):
            im = G.imread_safe(p)
            if im is None:
                continue
            z = cv2.resize(im, (480, 270))
            cv2.rectangle(z, (0, 0), (z.shape[1], 18), (0, 0, 0), -1)
            cv2.putText(z, "%s %s" % (r["sk"][:16], tag), (3, 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            tiles.append(z)
    if not tiles:
        return
    while len(tiles) % 4:
        tiles.append(np.zeros((270, 480, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    G.imwrite_safe(os.path.join(OUT, "diag", "sharp_filter.jpg"), sheet, 90)
    print("对比图 → diag/sharp_filter.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    rows = build()
    json.dump(rows, open(os.path.join(OUT, "diag", "sharp_filter.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)
    report(rows)
    if a.report:
        diag_image(rows)
    print("\n清单 → diag/sharp_filter.json")


if __name__ == "__main__":
    main()
