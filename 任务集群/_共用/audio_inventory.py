#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-015 第 1 步：音轨盘点。

为什么：后面每个数字都要说清「在多少个视频上算的」。先弄清 270 条 processed
视频里到底多少条有音轨、音轨是什么规格、音视频起点差多少、每条上有几条有效标注。

怎么做：真库只读（sqlite3 mode=ro，不 import backend/db.py），对每条 stored_path
跑 ffprobe 看流信息，分类写一列 状态。

产物：E:\\pingpong_data\\_wb_015\\inventory.csv
      E:\\pingpong_data\\_wb_015\\inventory_summary.json
      E:\\pingpong_data\\_wb_015\\raw_原片音轨.csv（uploads\\raw 原片的音轨情况）

只读，不写库，不改任何平台的代码。
"""

import argparse
import csv
import json
import os
import shutil
import sqlite3
import subprocess
import sys

DB = r"E:/pingpong_data/platform/pingpong.db"
OUT_DIR = r"E:/pingpong_data/_wb_015"
RAW_DIR = r"E:/pingpong_data/platform/uploads/raw"

FIELDS = ["id", "orig_name", "session_key", "fps", "duration", "work_dir",
          "stored_path", "状态", "音频编码", "采样率", "声道",
          "视频start", "音频start", "起点的差_s", "音频时长_s", "视频时长_s",
          "有效标注数", "文件大小_MB", "备注"]


def tool(name):
    p = shutil.which(name)
    if p:
        return p
    cand = os.path.join(r"C:\ProgramData\chocolatey\bin", name + ".exe")
    return cand if os.path.exists(cand) else name


FFPROBE = tool("ffprobe")


def probe(path):
    """→ dict(streams=[...])；失败 → None"""
    try:
        r = subprocess.run([FFPROBE, "-v", "error", "-show_entries",
                            "stream=codec_type,codec_name,sample_rate,channels,start_time,duration",
                            "-of", "json", path],
                           capture_output=True, timeout=120)
        if r.returncode != 0:
            return None
        return json.loads(r.stdout.decode("utf-8", "replace"))
    except Exception:
        return None


def classify(path):
    """→ (状态, streams or None)。只按路径本身判断，绝不按文件名全局去搜。"""
    if not path:
        return "文件不在", None
    if os.path.isdir(path):
        return "路径是目录", None
    if not os.path.exists(path):
        return "文件不在", None
    j = probe(path)
    if j is None:
        return "文件不在", None
    st = j.get("streams") or []
    has_a = any(s.get("codec_type") == "audio" for s in st)
    return ("有声音" if has_a else "无音轨"), st


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--raw", action="store_true", help="顺带扫 uploads\\raw 原片")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    con = sqlite3.connect("file:%s?mode=ro" % DB, uri=True)
    con.row_factory = sqlite3.Row
    vids = con.execute(
        "SELECT id, orig_name, stored_path, session_key, fps, duration, work_dir "
        "FROM videos WHERE status='processed' ORDER BY id").fetchall()
    lab = dict(con.execute(
        "SELECT video_id, COUNT(*) FROM labels WHERE deleted_at IS NULL "
        "GROUP BY video_id").fetchall())
    con.close()

    rows = []
    for v in vids:
        path = v["stored_path"] or ""
        state, streams = classify(path)
        codec = sample = chans = None
        vstart = astart = adur = vdur = None
        note = ""
        if streams:
            a = [s for s in streams if s.get("codec_type") == "audio"]
            vv = [s for s in streams if s.get("codec_type") == "video"]
            if a:
                codec = a[0].get("codec_name")
                sample = a[0].get("sample_rate")
                chans = a[0].get("channels")
                astart = fnum(a[0].get("start_time"))
                adur = fnum(a[0].get("duration"))
            if vv:
                vstart = fnum(vv[0].get("start_time"))
                vdur = fnum(vv[0].get("duration"))
            if state == "无音轨" and "/uploads/" in path.replace("\\", "/"):
                note = "uploads/ 下，剪辑时 -an 丢的声音"
        diff = None
        if astart is not None and vstart is not None:
            diff = round(astart - vstart, 4)
        size_mb = None
        if path and os.path.isfile(path):
            size_mb = round(os.path.getsize(path) / 1048576.0, 1)
        if state == "路径是目录":
            note = "源文件找不到（stored_path 指向分析目录，没按文件名去搜）"
        rows.append({
            "id": v["id"], "orig_name": v["orig_name"], "session_key": v["session_key"],
            "fps": v["fps"], "duration": v["duration"], "work_dir": v["work_dir"],
            "stored_path": path, "状态": state, "音频编码": codec or "",
            "采样率": sample or "", "声道": chans or "",
            "视频start": "" if vstart is None else vstart,
            "音频start": "" if astart is None else astart,
            "起点的差_s": "" if diff is None else diff,
            "音频时长_s": "" if adur is None else round(adur, 3),
            "视频时长_s": "" if vdur is None else round(vdur, 3),
            "有效标注数": lab.get(v["id"], 0),
            "文件大小_MB": "" if size_mb is None else size_mb,
            "备注": note,
        })

    outp = os.path.join(args.out, "inventory.csv")
    with open(outp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    # ---- 汇总 ----
    cnt = {}
    for r in rows:
        cnt[r["状态"]] = cnt.get(r["状态"], 0) + 1
    sound = [r for r in rows if r["状态"] == "有声音"]
    by_codec = {}
    for r in sound:
        k = "%s %s Hz %sch" % (r["音频编码"], r["采样率"], r["声道"])
        by_codec[k] = by_codec.get(k, 0) + 1
    diffs = [r["起点的差_s"] for r in sound if r["起点的差_s"] != ""]
    noaudio_paths = [r["stored_path"] for r in rows if r["状态"] == "无音轨"]
    n_uploads = sum(1 for p in noaudio_paths
                    if "/uploads/" in p.replace("\\", "/"))
    summ = {
        "总数": len(rows),
        "分类": cnt,
        "有声音的编码分布": by_codec,
        "有声音视频上的有效标注数": sum(r["有效标注数"] for r in sound),
        "全部有效标注数": sum(r["有效标注数"] for r in rows),
        "有标注的有声音视频数": sum(1 for r in sound if r["有效标注数"] > 0),
        "起点差_个数": len(diffs),
        "起点差_绝对值_max": max([abs(d) for d in diffs]) if diffs else None,
        "起点差_非零个数": sum(1 for d in diffs if abs(d) > 0.0005),
        "无音轨在uploads下的条数": n_uploads,
        "无音轨总条数": len(noaudio_paths),
    }
    with open(os.path.join(args.out, "inventory_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)

    print(json.dumps(summ, ensure_ascii=False, indent=1))
    print("→", outp)

    # ---- uploads\raw 原片 ----
    if args.raw:
        rr = []
        if os.path.isdir(RAW_DIR):
            for name in sorted(os.listdir(RAW_DIR)):
                p = os.path.join(RAW_DIR, name)
                if not os.path.isfile(p):
                    continue
                state, streams = classify(p)
                codec = sample = chans = ""
                if streams:
                    a = [s for s in streams if s.get("codec_type") == "audio"]
                    if a:
                        codec = a[0].get("codec_name") or ""
                        sample = a[0].get("sample_rate") or ""
                        chans = a[0].get("channels") or ""
                rr.append({"文件": name, "状态": state, "音频编码": codec,
                           "采样率": sample, "声道": chans,
                           "大小_MB": round(os.path.getsize(p) / 1048576.0, 1)})
        rp = os.path.join(args.out, "raw_原片音轨.csv")
        with open(rp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["文件", "状态", "音频编码",
                                              "采样率", "声道", "大小_MB"])
            w.writeheader()
            w.writerows(rr)
        n_has = sum(1 for x in rr if x["状态"] == "有声音")
        print("uploads\\raw 原片 %d 个，其中有音轨 %d 个 → %s"
              % (len(rr), n_has, rp))


if __name__ == "__main__":
    sys.exit(main())
