# -*- coding: utf-8 -*-
"""任务-055 第 2 步：盘点快照里 175 个视频各有什么数据（只读快照，不碰库）。

对每个 video_id 统计：
  标注：逐拍条数（kind∈{逐拍,平台逐拍}）/ 整段条数 / 技术种类 / session_key / track_id
  数据：平台 2D 多人骨架（processed/<vid>/<k>_keypoints.npz）、M2（_wb_032/npz）、F/H（_wb_040/npz）、
        hand43（_claude_手部诊断/out）、racket45（_claude_手部诊断/racket）、球台标定（session_pnp / 050 自动）
输出：交接/任务-055-盘点.csv + 控制台汇总（缺口排序）。
"""
import csv
import glob
import json
import os
import re
from collections import defaultdict
from paths import DATA_ROOT

DATA = DATA_ROOT
SNAP = os.path.join(DATA, "_labels_snapshot", "labels_20261118.csv")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "交接", "任务-055-盘点.csv")
KEEP = ("逐拍", "平台逐拍")
SEG = re.compile(r"v(\d+)_(\d+)_(\d+)")


def names_from_glob(pat):
    out = defaultdict(list)
    for p in glob.glob(pat):
        m = SEG.search(os.path.basename(p))
        if m:
            out[int(m.group(1))].append(os.path.basename(p))
    return out


def calib_sessions():
    keys = set()
    p = os.path.join(DATA, "_wb_011", "session_pnp.json")
    if os.path.exists(p):
        keys |= set(json.load(open(p, encoding="utf-8")).keys())
    # 任务-050 自动标定：poses_model / poses_mv / camera_archive_model 的键就是 session_key
    for nm in ("poses_model.json", "poses_mv.json", "camera_archive_model.json", "poses_r2v2.json"):
        q = os.path.join(DATA, "_wb_050", "3d", nm)
        try:
            d = json.load(open(q, encoding="utf-8"))
            if isinstance(d, dict):
                keys |= {k for k in d if isinstance(k, str)}
        except Exception:
            pass
    return keys


def main():
    rows = list(csv.DictReader(open(SNAP, encoding="utf-8-sig")))
    per = defaultdict(lambda: dict(n_per=0, n_whole=0, techs=set(), sess=set(), tracks=set(), tsec=[]))
    for r in rows:
        v = int(r["video_id"])
        d = per[v]
        if r["kind"] in KEEP:
            d["n_per"] += 1
            d["techs"].add(r["technique"])
            try:
                d["tsec"].append(float(r["t_sec"]))
            except Exception:
                pass
            if r.get("track_id"):
                d["tracks"].add(r["track_id"])
        else:
            d["n_whole"] += 1
        if r.get("session_key"):
            d["sess"].add(r["session_key"])
    kp = defaultdict(int)
    for d in glob.glob(os.path.join(DATA, "platform", "processed", "*")):
        if os.path.isdir(d):
            kp[int(os.path.basename(d))] = len(glob.glob(os.path.join(d, "*_keypoints.npz")))
    m2 = names_from_glob(os.path.join(DATA, "_wb_032", "npz", "*hum32*.npz"))
    fh = names_from_glob(os.path.join(DATA, "_wb_040", "npz", "*.npz"))
    h43 = names_from_glob(os.path.join(DATA, "_claude_手部诊断", "out", "hand43_*.npz"))
    r45 = names_from_glob(os.path.join(DATA, "_claude_手部诊断", "racket", "racket45_*.npz"))
    cal = calib_sessions()
    vids = sorted(per)
    out = []
    for v in vids:
        d = per[v]
        s = sorted(d["sess"])
        has_cal = any(x in cal for x in s) if s else False
        out.append(dict(video_id=v, n_per=d["n_per"], n_whole=d["n_whole"],
                        techs="、".join(sorted(d["techs"])), n_tech=len(d["techs"]),
                        tracks="、".join(sorted(d["tracks"])), session="、".join(s),
                        has_cal=int(has_cal), has_2d=int(kp.get(v, 0) > 0), n_2d=kp.get(v, 0),
                        has_m2=int(v in m2), n_m2=len(m2.get(v, [])),
                        has_fh=int(v in fh), n_fh=len(fh.get(v, [])),
                        has_h43=int(v in h43), has_r45=int(v in r45),
                        whole_sec=int(round(min(d["tsec"]))) if d["tsec"] else ""))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    n = len(out)
    per_only = [r for r in out if r["n_per"] > 0]
    print("视频 %d 个；有逐拍标注 %d 个；逐拍标注共 %d 条" % (n, len(per_only), sum(r["n_per"] for r in out)))
    for k, lbl in (("has_2d", "有平台 2D 骨架"), ("has_cal", "有球台标定"), ("has_m2", "有 M2"),
                   ("has_fh", "有 F/H"), ("has_h43", "有 hand43"), ("has_r45", "有 racket45")):
        c = sum(r[k] for r in per_only)
        print("  有逐拍标注的视频里：%-12s %3d / %d" % (lbl, c, len(per_only)))
    print("\n缺口（有逐拍标注的视频里）：")
    for lbl, key in (("缺球台标定", "has_cal"), ("缺 M2", "has_m2"), ("缺 hand43", "has_h43")):
        miss = [r["video_id"] for r in per_only if not r[key]]
        print("  %-8s %3d 个：%s%s" % (lbl, len(miss), miss[:18], " …" if len(miss) > 18 else ""))
    print("\n写", os.path.normpath(OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
