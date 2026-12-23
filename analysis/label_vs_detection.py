#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""拿组员标注当真值，量挥拍检出漏了多少、球验证误删了多少（**只读报告**）。

为什么要有这份报告
------------------
组员在标注台上点下来的每一拍，是他逐帧看过的**真挥拍**（用户 2026-10-29：
"这一拍是确实的一次挥拍"）。训练侧以前拿"检出的拍"去配标注，配不上就把标注
丢掉、或者配到隔壁那一拍 —— 这两种都会把真拍弄坏。任务-008 改成"按标注时刻
切拍"以后，标注不会再丢，但**系统到底漏了多少**得量出来，才能决定要不要动
检出判据（`find_contacts` 的 pct=80 / min_gap_s=0.6）和球验证。

**这份脚本只量，不改判据、不写库、不写训练集。**

三个口径
--------
1. `漏检`：标注时刻 0.6 秒内**没有任何原始挥拍**（球验证之前）。这一拍系统
   根本不知道 —— 判据漏了，或者骨架那一段没跟上人。
2. `球验证误删`：0.6 秒内有原始拍，但那一拍被球验证判成"没击球"。人说是拍，
   球说不是 —— 前提（球检测可信）不成立时，删的是真挥拍。
3. `旧口径会配错`：最近的一拍（球验证之后）离标注超过 0.6 秒、但在旧容差
   1.5 秒内。任务-008 之前这些会拿隔壁那一拍的特征配这条技术。

用法
----
    python analysis/label_vs_detection.py            # 打汇总 + 逐段
    python analysis/label_vs_detection.py --tol 0.6  # 换判定窗口
    python analysis/label_vs_detection.py --csv x.csv

真库只读打开（`mode=ro`），不会给库装任何规则。
"""

import argparse
import collections
import csv
import glob
import os
import sqlite3
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "backend"))

import paths as P  # noqa: E402
from stroke_features import extract_strokes_ex, ball_info  # noqa: E402
import stroke_features as SF  # noqa: E402

DB_PATH = os.environ.get("PINGPONG_DB",
                        os.path.join(P.DATA_ROOT, "platform", "pingpong.db"))
OLD_TOL = 1.5          # 任务-008 之前 harvest_db 的容差


def _db_ro():
    uri = "file:" + DB_PATH.replace("\\", "/") + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


def _angles(wd):
    fs = glob.glob(os.path.join(glob.escape(wd), "*_angles.csv"))
    return fs[0] if fs else None


def _ball(wd):
    fs = glob.glob(os.path.join(glob.escape(wd), "*_ball.csv"))
    return fs[0] if fs else None


def measure(tol=0.6, con=None):
    """→ (逐段列表, 汇总 dict)。只读。"""
    con = con or _db_ro()
    rows = con.execute(
        "SELECT l.id, l.video_id, l.t_sec, l.technique, v.orig_name, v.work_dir,"
        "       v.session_key, v.fps, " +
        "       (SELECT COUNT(*) FROM labels l2 WHERE l2.video_id=l.video_id"
        "        AND l2.deleted_at IS NULL AND l2.technique IS NOT NULL"
        "        AND l2.technique<>'') n_lab " +
        "  FROM labels l JOIN videos v ON v.id=l.video_id"
        " WHERE l.deleted_at IS NULL AND l.technique IS NOT NULL"
        "   AND l.technique <> ''"
        " ORDER BY l.video_id, l.t_sec").fetchall()
    try:
        n_person = con.execute(
            "SELECT COUNT(*) c FROM labels WHERE deleted_at IS NULL"
            " AND technique IS NOT NULL AND technique<>''"
            " AND track_id IS NOT NULL").fetchone()["c"]
    except sqlite3.OperationalError:      # 老库没有 track_id 这一列
        n_person = 0

    byvid = collections.OrderedDict()
    for r in rows:
        byvid.setdefault(r["video_id"], []).append(r)

    out = []
    tot = collections.Counter()
    for vid, lst in byvid.items():
        wd = (lst[0]["work_dir"] or "").strip()
        rec = {"video_id": vid, "name": lst[0]["orig_name"] or "",
               "n_label": len(lst), "n_raw": 0, "n_ball": 0,
               "miss": 0, "ball_del": 0, "old_wrong": 0,
               "has_ball": False, "ball_trust": None, "ball_ratio": None,
               "note": ""}
        ac = _angles(wd) if wd and os.path.isdir(wd) else None
        if not ac:
            rec["note"] = "没有角度表"
            out.append(rec)
            tot["没有角度表(整段量不了)"] += len(lst)
            continue
        bc = _ball(wd)
        try:
            X, times, fps, ok, info = extract_strokes_ex(ac, bc)
        except Exception as e:
            rec["note"] = "切拍失败: %s" % e
            out.append(rec)
            tot["切拍失败(整段量不了)"] += len(lst)
            continue
        rec["n_raw"] = int(len(times))
        rec["n_ball"] = int(ok.sum())
        rec["has_ball"] = bool(info.get("有球文件"))
        rec["ball_trust"] = info.get("可信")
        rec["ball_ratio"] = info.get("比值")
        t_ok = times[ok]
        for r in lst:
            t = float(r["t_sec"])
            if len(times):
                d = np.abs(times - t)
                k = int(np.argmin(d))
                gap = float(d[k])
            else:
                gap, k = 1e9, -1
            if gap > OLD_TOL:
                gap_old = gap
            elif len(t_ok):
                gap_old = float(np.min(np.abs(t_ok - t)))
            else:
                gap_old = 1e9
            if gap > tol:
                rec["miss"] += 1
                if gap_old <= OLD_TOL:
                    rec["old_wrong"] += 1
            elif not bool(ok[k]):
                rec["ball_del"] += 1
            if gap_old > tol and gap_old <= OLD_TOL:
                tot["旧口径会配到邻拍"] += 1
        tot["标注"] += len(lst)
        tot["漏检"] += rec["miss"]
        tot["球验证误删"] += rec["ball_del"]
        tot["旧口径会配错"] += rec["old_wrong"]
        out.append(rec)
    con.close()
    tot["有标注的视频"] = len(byvid)
    tot["标注在个人骨架上的(本报告不含)"] = n_person
    return out, dict(tot)


def main():
    ap = argparse.ArgumentParser(description="标注 vs 挥拍检出（只读）")
    ap.add_argument("--tol", type=float, default=0.6,
                    help="判定窗口(秒),默认 0.6,和 stroke_technique.HUMAN_TOL_S 一致")
    ap.add_argument("--csv", default=None, help="把逐段明细写到这个 CSV")
    ap.add_argument("--top", type=int, default=15, help="逐段表最多打几行")
    args = ap.parse_args()

    rows, tot = measure(args.tol)
    n_lab = max(1, tot.get("标注", 1))
    print("拿组员标注当真值,量挥拍检出(窗口 %.2f 秒):" % args.tol)
    print("  有标注的视频 %d 段,标注 %d 条(另有 %d 条记在个人骨架上,本报告不含)"
          % (tot.get("有标注的视频", 0), tot.get("标注", 0),
             tot.get("标注在个人骨架上的(本报告不含)", 0)))
    print()
    print("  漏检(%.1f 秒内没有任何原始挥拍)   %4d 条  %5.1f%%"
          % (args.tol, tot.get("漏检", 0), 100.0 * tot.get("漏检", 0) / n_lab))
    print("  球验证误删(有拍、被球判成没击球)   %4d 条  %5.1f%%"
          % (tot.get("球验证误删", 0), 100.0 * tot.get("球验证误删", 0) / n_lab))
    print("  旧口径会配到邻拍的               %4d 条  %5.1f%%"
          % (tot.get("旧口径会配错", 0), 100.0 * tot.get("旧口径会配错", 0) / n_lab))
    for k in ("没有角度表(整段量不了)", "切拍失败(整段量不了)"):
        if tot.get(k):
            print("  %s: %d 条(算不进上面的比例)" % (k, tot[k]))
    print()
    print("按段看(只列有问题的,按漏检+误删从多到少):")
    print("  %-5s %-34s %5s %5s %5s %5s   %s"
          % ("id", "视频", "标注", "原始拍", "漏检", "误删", "球文件"))
    bad = [r for r in rows if r["miss"] or r["ball_del"] or r["note"]]
    bad.sort(key=lambda r: (-(r["miss"] + r["ball_del"]), r["video_id"]))
    for r in bad[:args.top]:
        if r["note"] and not r["n_raw"]:
            print("  %-5s %-34s %5d %5s %5s %5s   %s"
                  % (r["video_id"], r["name"][:34], r["n_label"], "-", "-", "-", r["note"]))
            continue
        bt = ("无" if not r["has_ball"] else
              ("可信 比值%s" % r["ball_ratio"] if r["ball_trust"] else
               "**不可信 比值%s**" % r["ball_ratio"]))
        print("  %-5s %-34s %5d %5d %5d %5d   %s"
              % (r["video_id"], r["name"][:34], r["n_label"], r["n_raw"],
                 r["miss"], r["ball_del"], bt))
    if len(bad) > args.top:
        print("  …… 还有 %d 段有同类情况(用 --csv 看全表)" % (len(bad) - args.top))
    print()
    print("说明:『漏检』是判据漏了或那一段骨架没跟上人;『误删』是球检测不可信时")
    print("      球验证删掉了真挥拍。改判据要走 项目现状.md 的判据变更全表 + 回归,")
    print("      这份报告只提供数字,不改任何东西。")

    if args.csv:
        with open(args.csv, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["视频id", "视频", "标注数", "原始拍", "球验证后", "漏检",
                        "球验证误删", "旧口径会配错", "有球文件", "球文件可信",
                        "击球/挥拍", "备注"])
            for r in rows:
                w.writerow([r["video_id"], r["name"], r["n_label"], r["n_raw"],
                            r["n_ball"], r["miss"], r["ball_del"], r["old_wrong"],
                            "是" if r["has_ball"] else "否",
                            "" if r["ball_trust"] is None else ("可信" if r["ball_trust"] else "不可信"),
                            "" if r["ball_ratio"] is None else r["ball_ratio"],
                            r["note"]])
        print("\n逐段明细写到 %s" % args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
