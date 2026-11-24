#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-016 第 2 步 / 第 7 步：落点召回，老方法与新方法各跑一次。

## 两个模式

    --old   第 2 步。直接调 `ball_landing.analyze(视频, max_frames=1300)`，
            量的是**现在这版**老方法（三帧差分 + 按重力挑点）。
            先确认尺子本身是好的，再拿它去量新方法。

    --new   第 7 步。读 `_wb_016\\new\\<视频号>_ball.csv`（新模型的轨迹），
            自己按老方法同样的口径切飞行段、求落台，比召回。

## 为什么第 7 步要自己切飞行段，不直接调 analyze

`ball_landing.analyze` 的视频管线里写死了"自己跑 ball_tracker"。
新方法的点是我给的 CSV，所以要把 `track_ball_segments` 末尾
「切成飞行段」那段**拷过来**（任务单明确要求：拷，不许 import 后去改原文件）。
拟合用的 `_fit_gravity` 是只读函数，可以直接 import。

## 真值只有 7 个

`landings` 表里 video_id=21（side__002）有 7 个记了帧号的人工核对落点：
495、530、567、742、776、911、1152。back__004 的那 3 个没记帧号，
任务单要求不要编，所以视频 8 只报数量、不算召回。

## 用法

    python analysis/ballnet_landing.py --old
    python analysis/ballnet_landing.py --new --vid 21
    python analysis/ballnet_landing.py --new --vid 8
"""

import argparse
import csv
import json
import os
import sqlite3
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ball_landing as BL            # noqa: E402  只读使用 load/table_for/analyze
import ball_tracker as BT            # noqa: E402
import table_detect as TD            # noqa: E402

DB = "file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro"
OUT = DATA_ROOT + "/_wb_016"
GT_SIDE002 = [495, 530, 567, 742, 776, 911, 1152]     # 库表 landings 里记了帧号的 7 个
TOL_FRAME = 3


def video_row(vid):
    con = sqlite3.connect(DB, uri=True)
    con.row_factory = sqlite3.Row
    r = con.execute("select id, orig_name, stored_path, width, height, fps "
                    "from videos where id=?", (vid,)).fetchone()
    con.close()
    return dict(r) if r else None


def build_h_from_calib(session_key):
    """按 `table_for` 的写法，用库表 table_calib 的四角算单应矩阵（只读）。"""
    con = sqlite3.connect(DB, uri=True)
    con.row_factory = sqlite3.Row
    r = con.execute("select corners, flip from table_calib where session_key=?",
                    (session_key,)).fetchone()
    con.close()
    if not r:
        return None, None, "table_calib 里没有 {}".format(session_key)
    c = np.array(json.loads(r["corners"]), np.float32)
    flip = bool(r["flip"])
    dst = (np.array([[0, 0], [0, TD.TABLE_W], [TD.TABLE_L, TD.TABLE_W],
                     [TD.TABLE_L, 0]], np.float32) if flip else
           np.array([[0, 0], [TD.TABLE_L, 0], [TD.TABLE_L, TD.TABLE_W],
                     [0, TD.TABLE_W]], np.float32))
    return cv2.getPerspectiveTransform(c, dst), flip, "table_calib:" + session_key


def read_track_csv(path):
    """→ (track (N,2) NaN 表示没点, frames 列表, fps 无关)"""
    frames, xs, ys = [], [], []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            frames.append(int(r["frame"]))
            x = (r.get("x_px") or "").strip()
            y = (r.get("y_px") or "").strip()
            if x in ("", "nan", "None") or y in ("", "nan", "None"):
                xs.append(np.nan)
                ys.append(np.nan)
            else:
                xs.append(float(x))
                ys.append(float(y))
    n = (max(frames) + 1) if frames else 0
    track = np.full((n, 2), np.nan)
    for i, x, y in zip(frames, xs, ys):
        track[i] = (x, y)
    return track


def segments_from_track(track, win=7, min_run=5, tol=None):
    """**拷自**`ball_tracker.track_ball_segments` 末尾「切成飞行段」那一段。

    一个字都没改逻辑，只把 `track` 换成从 CSV 读进来的那一条。
    不许 import 之后去改原文件 —— 那份是别的任务/别的结论在用的。
    """
    n = len(track)
    if tol is None:
        h, w = 720, 1280
        tol = 3.0 + 0.0035 * float(np.hypot(w, h))
    runs, cur = [], []
    for i in range(n):
        if not np.isnan(track[i, 0]):
            if cur and i - cur[-1] > 2:
                runs.append(cur)
                cur = []
            cur.append(i)
    if cur:
        runs.append(cur)

    out = []
    for run in runs:
        fr = np.array(run)
        i = 0
        while i < len(fr) - min_run + 1:
            best = None
            j = i + min_run
            while j <= len(fr):
                r = BT._fit_gravity(fr[i:j], track[fr[i:j], 0], track[fr[i:j], 1])
                if r is None or r[1] > tol:
                    break
                best, j = (j, r), j + 1
            if best is None:
                i += 1
                continue
            j, (a, rms, model) = best
            out.append({"frames": [int(f) for f in fr[i:j]], "a": a,
                        "rms": rms, "model": model})
            i = j
    return out


def landings_from_segments(segs, H, width_px):
    out = []
    for L in BL.bounces_from_segments(segs):
        X, Y = TD.to_table(H, L["x"], L["y"])
        half, zone, on = TD.zone_of(X, Y)
        L.update({"X": X, "Y": Y, "half": half, "zone": zone, "on_table": on})
        out.append(L)
    jump = BL.X_JUMP_MAX * float(width_px)
    good = [L for L in out if L["on_table"] and L["vx_keep"] and L["dx"] <= jump]
    return good, out


def match_gt(landings, gt, tol=TOL_FRAME):
    got = [L["frame"] for L in landings]
    used, hits = set(), []
    for g in gt:
        best, bestd = None, 1e9
        for i, f in enumerate(got):
            if i in used:
                continue
            d = abs(f - g)
            if d <= tol and d < bestd:
                best, bestd = i, d
        if best is not None:
            used.add(best)
            hits.append((g, round(got[best], 1), round(bestd, 1)))
    extras = [L for i, L in enumerate(landings) if i not in used]
    return hits, extras


def crop_check(video, items, out_dir, tag, size=64):
    """给每个落点裁一张小图，留给用户用眼看。中文路径必须用 imencode + tofile。"""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    files = []
    for k, L in enumerate(items):
        f = int(round(L["frame"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f))
        ok, img = cap.read()
        if not ok:
            continue
        x, y = int(round(L["x"])), int(round(L["y"]))
        h, w = img.shape[:2]
        x0 = max(0, min(w - size, x - size // 2))
        y0 = max(0, min(h - size, y - size // 2))
        crop = img[y0:y0 + size, x0:x0 + size].copy()
        crop = cv2.resize(crop, (size * 4, size * 4), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(crop, (size * 2, size * 2), (0, 0, 255),
                       cv2.MARKER_CROSS, 40, 2)
        p = os.path.join(out_dir, "%s_%03d_f%d.jpg" % (tag, k, f))
        ok2, buf = cv2.imencode(".jpg", crop)
        if ok2:
            buf.tofile(p)
            files.append(p)
    cap.release()
    return files


def do_old(args):
    r = video_row(21)
    path = r["stored_path"]
    res = BL.analyze(path, max_frames=1300)
    src = res.get("table_src", "")
    hits, extras = match_gt(res.get("landings", []), GT_SIDE002)
    out = {"video": 21, "name": os.path.basename(path),
           "table_src": src, "n_seg": res.get("n_seg"),
           "ok": res.get("ok"), "why": res.get("why", ""),
           "n_landings": len(res.get("landings", [])),
           "frames": [round(L["frame"], 1) for L in res.get("landings", [])],
           "zones": [L.get("zone") for L in res.get("landings", [])],
           "hits": hits, "n_hit": len(hits), "n_extra": len(extras),
           "extra_frames": [round(L["frame"], 1) for L in extras],
           "gt": GT_SIDE002}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "landing_old.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "zones"},
                     ensure_ascii=False, indent=1))
    if src != "人工标定":
        print("\n**球台角点没读到（table_src=%r），这一步按任务单要停下。**" % src)
    return out


def do_new(args):
    vid = args.vid
    r = video_row(vid)
    csv_path = os.path.join(OUT, "new", "%d_ball.csv" % vid)
    if not os.path.exists(csv_path):
        print("没有 %s —— 等新方法跑完这个视频再来。" % csv_path)
        return None
    track = read_track_csv(csv_path)
    segs = segments_from_track(track)

    if vid == 21:
        table, src = BL.table_for(r["stored_path"])
        if table is None:
            print("球台读不出来：%s" % src)
            return None
        H, src = table["H"], src
    else:
        key = {8: "ball_trajectory__back", 12: "ball_trajectory__back",
               14: "ball_trajectory__front_side"}.get(vid)
        H, flip, src = build_h_from_calib(key) if key else (None, None, "没有球台角点")
        if H is None:
            print("%s：%s" % (vid, src))
            return None

    good, allb = landings_from_segments(segs, H, r["width"])
    seas = [len(s["frames"]) for s in segs]
    res = {"video": vid, "name": os.path.basename(r["stored_path"]),
           "table_src": src, "n_seg": len(segs),
           "seg_len_median": float(np.median(seas)) if seas else 0,
           "seg_len_max": max(seas) if seas else 0,
           "n_bounce_raw": len(allb), "n_landings": len(good),
           "frames": [round(L["frame"], 1) for L in good],
           "zones": [L["zone"] for L in good],
           "dx": [round(L["dx"], 1) for L in good],
           "on_table_raw": sum(1 for L in allb if L["on_table"]),
           "vx_keep_raw": sum(1 for L in allb if L["vx_keep"])}

    if vid == 21:
        hits, extras = match_gt(good, GT_SIDE002)
        res.update({"gt": GT_SIDE002, "hits": hits, "n_hit": len(hits),
                    "n_extra": len(extras)})
        check = crop_check(r["stored_path"], extras,
                           os.path.join(OUT, "核对"), "new%d_extra" % vid)
        res["extra_crops"] = [os.path.basename(p) for p in check]
        old_p = os.path.join(OUT, "landing_old.json")
        if os.path.exists(old_p):
            with open(old_p, encoding="utf-8") as f:
                o = json.load(f)
            res["old_n_hit"] = o.get("n_hit")
            res["old_n_extra"] = o.get("n_extra")
    else:
        res["note"] = "这个视频的真值没记帧号，只报数量，不算召回"

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "landing_new_%d.json" % vid), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", action="store_true")
    ap.add_argument("--new", action="store_true")
    ap.add_argument("--vid", type=int, default=21)
    args = ap.parse_args()
    if args.old:
        do_old(args)
    elif args.new:
        do_new(args)
    else:
        ap.error("要么 --old 要么 --new")
    return 0


if __name__ == "__main__":
    sys.exit(main())
