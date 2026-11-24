# -*- coding: utf-8 -*-
"""任务-050 · 拼图与场次相机档案。

拼图（给用户看的，AI 自己不看）：20 个场次每格一张，绿线=自动四角，格子上写
IoU（验证式）和边缘残差；不过关的格子写清原因分类。
用法：
  python analysis/tbl50_page.py --tag model        # 用 eval_model.json + quads_model.json
  python analysis/tbl50_page.py --tag model --archive   # 顺带把固定机位场次位姿存档案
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
MAIN = r"E:/乒乓球动作识别"
for p in (MAIN + "/analysis", MAIN + "/backend", os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import tbl44_geom as G  # noqa: E402
from tbl44_posegrid import load_grays  # noqa: E402

OUT50 = DATA_ROOT + "/_wb_050"

# 「照实分类」：不过关的原因（按 044 的口径 + 本次的证据）
def classify(row, summary_failed):
    if row.get("gate_pass"):
        return "过关"
    if not row.get("ok"):
        return row.get("reason", "链路失败")
    iou, res, cov = row.get("iou"), row.get("res_med"), row.get("cov")
    if res is None or res > 2.0:
        return "白线看不清/残差大"
    if iou is None or iou < 0.85:
        if cov is not None and cov >= 0.90:
            return "验证掩膜不全(遮挡/台面小),几何可能对"
        return "四角与台面语义不符(找错位置)"
    return "未过"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="model")
    ap.add_argument("--archive", action="store_true")
    a = ap.parse_args()
    ev = json.load(open(os.path.join(OUT50, "eval", "eval_%s.json" % a.tag), encoding="utf-8"))
    rows = {r["sk"]: r for r in ev["rows"]}
    idx = json.load(open(DATA_ROOT + "/_wb_044/tbl44_index.json", encoding="utf-8"))
    # 概率掩膜图（模型掩膜叠底图用）若存在则用之
    sks = sorted(rows.keys())
    cols = 4
    rowsn = (len(sks) + cols - 1) // cols
    cell_w, cell_h = 480, 300
    board = np.full((rowsn * (cell_h + 26), cols * cell_w, 3), 245, np.uint8)
    archive = {}
    for i, sk in enumerate(sks):
        r = rows[sk]
        gs = load_grays(sk, 1)
        if not gs:
            continue
        im = cv2.cvtColor(gs[0], cv2.COLOR_GRAY2BGR)
        H, W = im.shape[:2]
        s = min(cell_w / W, cell_h / H)
        im = cv2.resize(im, (int(W * s), int(H * s)))
        canvas = np.zeros((cell_h, cell_w, 3), np.uint8)
        canvas[:im.shape[0], :im.shape[1]] = im
        q = r.get("quad")
        if q:
            q = (np.asarray(q, float) * s).astype(np.int32)
            cv2.polylines(canvas, [q], True, (0, 220, 0), 2, cv2.LINE_AA)
        passed = r.get("gate_pass")
        color = (0, 160, 0) if passed else (0, 0, 220)
        txt = "%s  IoU %s  res %s" % (
            "PASS" if passed else classify(r, ev["summary"].get("failed", [])),
            "-" if r.get("iou") is None else "%.2f" % r["iou"],
            "-" if r.get("res_med") is None else "%.1fpx" % r["res_med"])
        cv2.rectangle(board, (i % cols * cell_w, i // cols * (cell_h + 26)),
                      (i % cols * cell_w + cell_w, i // cols * (cell_h + 26) + 24),
                      (255, 255, 255), -1)
        cv2.putText(board, sk[:34], (i % cols * cell_w + 6, i // cols * (cell_h + 26) + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
        ox, oy = i % cols * cell_w, i // cols * (cell_h + 26) + 26
        board[oy:oy + cell_h, ox:ox + cell_w] = canvas
        cv2.putText(board, txt, (ox + 6, oy + cell_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        # 场次相机档案：固定机位 + 精配准成功的都存（质量指标随档走，下游自己筛）
        if a.archive and r.get("ok") and r.get("pose") \
                and idx.get(sk, {}).get("kind") == "fixed":
            archive[sk] = dict(pose=r["pose"], f=r.get("f"), W=r.get("W"), H=r.get("H"),
                               quad=r.get("quad"), res_med=r.get("res_med"),
                               iou=r.get("iou"), gate_pass=bool(r.get("gate_pass")),
                               conf=r.get("conf"),
                               date="2026-11-16", source="tbl50 " + a.tag)
    out = os.path.join(OUT50, "拼图_%s.jpg" % a.tag)
    G.imwrite_safe(out, board, 92)
    print("PAGE_OK %s（20 格，绿线=自动四角）" % out)
    if a.archive:
        ap2 = os.path.join(OUT50, "camera_archive_%s.json" % a.tag)
        json.dump(archive, open(ap2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("ARCHIVE_OK %d 场 → %s" % (len(archive), ap2))


if __name__ == "__main__":
    main()
