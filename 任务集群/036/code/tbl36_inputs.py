#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-036 第 0 步：清点输入，出三份东西 + 冻结分组。

**这个文件是"真值侧"**：只有它和 `tbl36_eval.py` 可以读 `table_calib`。
出提议那一侧（`tbl36_propose/quad/geom/sam/depth/run`）只许读 `sessions.json`。

产物（`<DATA_ROOT>/_wb_036\\`）：
    sessions.json      只有 场次名 / ref_video_id / W / H / 有没有背景帧   ← 出提议侧只读这份
    truth_summary.json 类别 / 分组 / 人标四角 / 真值来源 / PnP 误差 / 长边   ← 只给 eval 和 page
    inputs_check.md    29 行逐场次清单（含服务器上有没有视频，第 1 步回填）
"""
import json
import os
import random
import sqlite3

import cv2
import numpy as np

import tbl36_geom as G
from paths import DATA_ROOT

DB = DATA_ROOT + "/platform/pingpong.db"
BG = DATA_ROOT + "/platform\table_bg"
OUT = DATA_ROOT + "/_wb_036"

FIXED12 = ["ball_trajectory__side", "联调测试", "ball_trajectory__back",
           "ball_trajectory__front_side", "matches__009_8dc3d0", "matches__010_d3938c",
           "matches__007_c93429", "matches__006_944c3d", "matches__002_7fa8c6",
           "matches__008_6f0887", "matches__001_e6d12a", "lessons__023_35fdd2"]
MOVING8 = ["school_team__closeup", "students__001_d2287b", "students__005_c18390",
           "students__009_aa5f3f", "students__010_95227e", "students__011_d51e49",
           "students__013_318c14", "matches__004_17961f"]


def truth_source(note, at):
    n = note or ""
    if "Claude" in n and "待用户复核" in n:
        return "Claude 放大背景帧标的，待用户复核"
    if "2026-10-17" in n or "导入" in n:
        return "10-17 导入、11-02 复核"
    if (at or "").startswith("2026-11-02"):
        return "11-02 平台标定页点的，备注空"
    return "未知"


def main():
    os.makedirs(OUT, exist_ok=True)
    con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
    calib = {r[0]: dict(corners=r[1], ref=r[2], note=r[3], at=r[4])
             for r in con.execute(
                 "SELECT session_key, corners, ref_video_id, note, at FROM table_calib")}
    unus = [r[0] for r in con.execute("SELECT session_key FROM table_unusable ORDER BY session_key")]
    vids = {r[0]: dict(w=r[1], h=r[2], sk=r[3], status=r[4]) for r in con.execute(
        "SELECT id, width, height, session_key, status FROM videos")}
    con.close()

    sessions, truth, rows = {}, {}, []

    def bg_info(ref):
        p = os.path.join(BG, "%d.jpg" % ref)
        if not os.path.exists(p):
            return False, None, None, None
        im = cv2.imread(p)
        if im is None:
            return False, None, None, None
        h, w = im.shape[:2]
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        return True, w, h, float(cv2.Laplacian(g, cv2.CV_64F).var())

    # 1) 20 个有人标的场次
    for sk, d in calib.items():
        ref = int(d["ref"])
        v = vids.get(ref, {})
        has, bw, bh, lap = bg_info(ref)
        W = bw or v.get("w") or 0
        H = bh or v.get("h") or 0
        cat = "固定机位" if sk in FIXED12 else ("动镜头" if sk in MOVING8 else "其他")
        corners = json.loads(d["corners"])
        pp = G.pnp_pair(corners, W, H) if W and H else {"valid": False}
        sessions[sk] = {"session_key": sk, "video_id": ref, "W": W, "H": H,
                        "has_bg": bool(has)}
        truth[sk] = {"category": cat, "corners": corners,
                     "source": truth_source(d["note"], d["at"]),
                     "note": d["note"] or "", "at": d["at"],
                     "pnp": pp, "bg_laplacian": lap,
                     "db_wh": [v.get("w"), v.get("h")]}
        rows.append(dict(sk=sk, ref=ref, W=W, H=H, kind=cat,
                         src=truth[sk]["source"], has_bg=has, lap=lap,
                         pnp=pp, note=d["note"] or ""))

    # 2) 9 个标不了的场次：参考视频取 processed 里 id 最小的
    con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
    for sk in unus:
        r = con.execute("SELECT MIN(id) FROM videos WHERE session_key=? AND status='processed'",
                        (sk,)).fetchone()
        ref = int(r[0]) if r and r[0] else None
        v = vids.get(ref, {})
        has, bw, bh, lap = bg_info(ref) if ref else (False, None, None, None)
        W = bw or v.get("w") or 0
        H = bh or v.get("h") or 0
        sessions[sk] = {"session_key": sk, "video_id": ref, "W": W, "H": H,
                        "has_bg": bool(has)}
        truth[sk] = {"category": "标不了", "corners": None, "source": "table_unusable",
                     "note": "没有球台（没记具体原因）", "at": None, "pnp": None,
                     "bg_laplacian": lap, "db_wh": [v.get("w"), v.get("h")]}
        rows.append(dict(sk=sk, ref=ref, W=W, H=H, kind="标不了",
                         src="table_unusable", has_bg=has, lap=lap, pnp=None,
                         note="没有球台（没记具体原因）"))
    con.close()

    # 3) 分组（写死，只算一次）
    rng = random.Random(36)
    tune = rng.sample(sorted(FIXED12), 3)
    test = [s for s in FIXED12 if s not in tune]

    cfg = {
        "version": "tbl36-cfg-1",
        "frozen_at": None,
        "groups": {"tune": tune, "test": test,
                   "unusable": [s for s in unus],
                   "moving": MOVING8},
        "rules": {"pass_px1920": 15, "severe_px1920": 30,
                  "median_px1920": 8, "pass_min_count": 7,
                  "max_unusable_lowconf": 0},
        "note": "分组和合格线在任何误差数字出来之前写死；测试组只跑一次。",
    }

    with open(os.path.join(OUT, "sessions.json"), "w", encoding="utf-8") as f:
        json.dump(sessions, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "truth_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"groups": cfg["groups"], "truth": truth}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "tbl36_cfg.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)

    # 4) inputs_check.md
    L = ["# 任务-036 输入清点（第 0 步）", "",
         "共 %d 个场次：固定机位 %d、动镜头 %d、标不了 %d。"
         % (len(rows), len(FIXED12), len(MOVING8), len(unus)), "",
         "| 场次 | ref_video_id | 宽×高 | 类别 | 真值来源 | 本机背景帧 | 清晰度(方差) "
         "| 服务器有视频 | PnP 重投影 | 长边 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: (x["kind"], x["sk"])):
        pp = r["pnp"] or {}
        pnp_s = ("%.2f px / %.2f px" % (pp.get("err_01", 0), pp.get("err_03", 0))
                 if pp.get("valid") else "—（焦距反算不出）")
        long_s = pp.get("long_edge", "—") if pp.get("valid") else "—"
        L.append("| %s | %s | %s×%s | %s | %s | %s | %s | 待回填 | %s | %s |" % (
            r["sk"], r["ref"], r["W"], r["H"], r["kind"], r["src"],
            "有" if r["has_bg"] else "**没有**",
            ("%.0f" % r["lap"]) if r["lap"] is not None else "—", pnp_s, long_s))
    L += ["", "清晰度 = 背景帧灰度拉普拉斯方差（只出数字，不判好坏）。",
          "人标四角的 PnP 重投影：两种长边假设各一个数，取小的那个定长边（口径同 pnp_long_edge）。"]
    with open(os.path.join(OUT, "inputs_check.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    # 5) 打印
    print("场次 %d：固定 %d / 动镜头 %d / 标不了 %d"
          % (len(rows), len(FIXED12), len(MOVING8), len(unus)))
    print("有背景帧 %d / 没有 %d：%s"
          % (sum(1 for r in rows if r["has_bg"]), sum(1 for r in rows if not r["has_bg"]),
             [r["sk"] for r in rows if not r["has_bg"]]))
    bad = [(r["sk"], r["W"], r["H"], r["db_wh"]) for r in rows
           if r["has_bg"] and r["ref"] and [r["W"], r["H"]] != r["pnp"] and False]
    print("分组：调参组 =", tune)
    print("      测试组 =", test)
    print("库宽高 vs 背景帧宽高不一致：",
          [(k, truth[k]["db_wh"], [sessions[k]["W"], sessions[k]["H"]])
           for k in sessions if sessions[k]["has_bg"]
           and truth[k]["db_wh"] and truth[k]["db_wh"][0]
           and list(truth[k]["db_wh"]) != [sessions[k]["W"], sessions[k]["H"]]])
    ok = sum(1 for k in sessions if sessions[k]["has_bg"] and truth[k]["pnp"]
             and truth[k]["pnp"].get("valid"))
    print("背景帧宽高不缺的 %d 个，其中焦距反算成功 %d 个"
          % (sum(1 for k in sessions if sessions[k]["has_bg"]), ok))


if __name__ == "__main__":
    main()
