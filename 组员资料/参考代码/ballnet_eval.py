#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-016 第 6 步：9 个视频上，旧方法 / 新方法 / 零样本 三列并排比。

## 比什么

| 指标 | 怎么算 | 为什么看它 |
|---|---|---|
| 检出率 | 有点的帧 ÷ 总帧 | 最基本的"跟不跟得住" |
| 静止误检 | 同一位置(±2 px)连着 ≥10 帧都有点的**帧数** | 真球不会停在半空；这种基本是灯、标志、球台角 |
| 两边一致率 | 两边都有点的帧里，距离 ≤6 px 的比例 | 两条独立的路走到同一个地方，才可信 |
| `flight_quality` | `n_win` / `up_frac` / `a_med` / `ok` | 重力自检，见 `ball_quality.py` 开头 |

**「两边」指哪两边**：本表主口径是**新 ↔ 旧**（这是要替换的关系）。
零样本那一路是新方法的起点，所以也一并算出 旧↔零、新↔零，列在 JSON 里备查；
表格里只放主口径，免得一屏看不下。

## 为什么老方法的 `up_frac` 不算证据、新方法的算

老方法 `track_ball_segments` **本身就是用重力挑点的**，再拿"开口向上"去验它，
是用重力验重力。新模型没有按重力挑过任何点，它的 `up_frac` 才是独立证据。
`a/torso` 两边都算证据 —— 两边都没被告知过 9.81 这个数。

## 输入

- 旧：`_wb_016\\old\\<号>_ball.csv`（第 1 步，`frame,time_s,x_px,y_px`）
- 新：`_wb_016\\new\\<号>_ball.csv`（第 5 步微调后的 ONNX）
- 零样本：`_wb_016\\zeroshot\\<号>_ball.csv`（`Frame,Visibility,X,Y`，predict.py 口径）

三者帧号都是 0 起的同一套（都从视频第 0 帧开始）。

`flight_quality` 只认 `frame,time_s,x_px,y_px` 表头，所以这里把外部格式的 CSV
**规范化一份**到 `_wb_016\\eval\\norm\\<来源>\\<号>_ball.csv`，不动原文件。

## 输出

- `_wb_016\\eval\\_eval.json` 全部读数
- `_wb_016\\eval\\_eval_table.md` 给人看的表
- `_wb_016\\核对\\<号>.jpg` 30 个「只有新方法有、旧方法没有」的 64×64 小图拼图
  （中文路径用 `cv2.imencode(...)[1].tofile()` 写，`cv2.imwrite` 会静默失败）

小图只放本机，给用户用眼看。**不上传。**
"""

import argparse
import csv
import io
import json
import os
import random
import sqlite3
import sys

import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ball_quality as BQ                      # noqa: E402  只调函数，不改文件

ROOT = DATA_ROOT + "/_wb_016"
DIRS = {
    "old": os.path.join(ROOT, "old"),
    "new": os.path.join(ROOT, "new"),
    "zero": os.path.join(ROOT, "zeroshot"),
}
EVAL = os.path.join(ROOT, "eval")
CROP = os.path.join(ROOT, "核对")
DB = "file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro"

VIDS = [21, 22, 14, 17, 8, 12, 71, 73, 95]
TAG = {21: "side__002", 22: "side__005", 14: "front_side__001",
       17: "front_side__006", 8: "back__004", 12: "back__009",
       71: "matches__007", 73: "matches__009", 95: "students__016"}
POS = {21: "正侧面", 22: "正侧面", 14: "前侧", 17: "前侧",
       8: "后方", 12: "后方", 71: "对打", 73: "对打", 95: "远景"}

STATIC_TOL = 2.0          # 静止误检：相邻帧位移不超过这么多像素
STATIC_RUN = 10           # 连着这么多帧，算"停住了"
AGREE_TOL = 6.0           # 一致率口径
N_CROP = 30
CROP_SZ = 64


# ---------------------------------------------------------------- 读 CSV

def load_std(path):
    """`frame,time_s,x_px,y_px` → {frame: (x, y)}"""
    d = {}
    if not path or not os.path.isfile(path):
        return d
    try:
        with io.open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                xs = (r.get("x_px") or "").strip()
                ys = (r.get("y_px") or "").strip()
                if xs in ("", "nan", "None") or ys in ("", "nan", "None"):
                    continue
                try:
                    d[int(float(r["frame"]))] = (float(xs), float(ys))
                except (ValueError, KeyError):
                    continue
    except OSError:
        pass
    return d


def load_auto(path):
    """两条路的 CSV 表头不一样，按表头认：

    - 本机 `ballnet_infer.py` 写的是 `frame,time_s,x_px,y_px`（和项目里所有球 CSV 一致）
    - 服务器 `ballnet_public_infer.py` 照 `predict.py` 口径写 `Frame,Visibility,X,Y`

    所以这里**不能假设**，先读第一行认表头。
    """
    if not path or not os.path.isfile(path):
        return {}
    try:
        with io.open(path, encoding="utf-8-sig") as f:
            head = (f.readline() or "").strip().lower().replace(" ", "")
    except OSError:
        return {}
    if head.startswith("frame,visibility"):
        d = {}
        try:
            with io.open(path, encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    try:
                        if int(float(r.get("Visibility") or 0)) == 0:
                            continue
                        x, y = float(r["X"]), float(r["Y"])
                        fr = int(float(r["Frame"]))
                    except (ValueError, KeyError):
                        continue
                    if x <= 0 and y <= 0:
                        continue
                    d[fr] = (x, y)
        except OSError:
            pass
        return d
    return load_std(path)


def norm_path(src, vid):
    return os.path.join(EVAL, "norm", src, "%d_ball.csv" % vid)


def write_std(path, pts, fps):
    """把 {frame:(x,y)} 写成 flight_quality 认的表头"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = (max(pts) + 1) if pts else 0
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "x_px", "y_px"])
        for i in range(n):
            p = pts.get(i)
            if p is None:
                w.writerow([i, round(i / fps, 4), "", ""])
            else:
                w.writerow([i, round(i / fps, 4), round(p[0], 2), round(p[1], 2)])
    return path


# ---------------------------------------------------------------- 指标

def det_rate(pts, n_frames):
    if not n_frames:
        return None
    return round(100.0 * len(pts) / n_frames, 1)


def static_frames(pts, tol=STATIC_TOL, run=STATIC_RUN):
    """同一位置(±tol)连着 ≥run 帧 —— 返回落在这种段里的**帧数**和段数。

    真的球不会停在半空，所以这种点基本是灯/标志/球台角。
    """
    if not pts:
        return 0, 0
    fs = sorted(pts)
    total = runs = 0
    cur = 1
    for i in range(1, len(fs)):
        a, b = pts[fs[i - 1]], pts[fs[i]]
        same = (fs[i] == fs[i - 1] + 1
                and abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol)
        if same:
            cur += 1
        else:
            if cur >= run:
                total += cur
                runs += 1
            cur = 1
    if cur >= run:
        total += cur
        runs += 1
    return total, runs


def agree(a, b, tol=AGREE_TOL):
    """两边都有点的帧里，距离 ≤tol 的比例"""
    both = [f for f in a if f in b]
    if not both:
        return None, 0
    hit = sum(1 for f in both
              if float(np.hypot(a[f][0] - b[f][0], a[f][1] - b[f][1])) <= tol)
    return round(100.0 * hit / len(both), 1), len(both)


# ---------------------------------------------------------------- 躯干长

def torsos_from_baseline():
    """第 1 步已经算过 torso，直接复用；没有就回落到库表"""
    p = os.path.join(ROOT, "old", "_baseline_summary.json")
    out = {}
    if os.path.isfile(p):
        try:
            for k, v in json.load(open(p, encoding="utf-8")).items():
                if isinstance(v, dict) and v.get("torso"):
                    out[int(k)] = (float(v["torso"]), v.get("fps") or 30.0,
                                   v.get("name"), v.get("n_read"))
        except Exception as e:
            print("读 _baseline_summary.json 失败：%s" % e)
    return out


def video_path_from_db(vid):
    try:
        con = sqlite3.connect(DB, uri=True)
        r = con.execute("select stored_path from videos where id=?", (vid,)).fetchone()
        con.close()
        return r[0] if r else None
    except Exception as e:
        print("查库失败 video %s：%s" % (vid, e))
        return None


# ---------------------------------------------------------------- 核对图

def make_crop_sheet(video, pts, ref, out_path, n=N_CROP, sz=CROP_SZ, seed=16016):
    """抽 n 个「只有本方法有、对照方法没有」的点，裁 sz×sz 拼一张"""
    import cv2

    only = sorted(set(pts) - set(ref))
    if not only:
        return {"n_only": 0, "n_crop": 0, "note": "没有独有的点"}
    rng = random.Random(seed)
    pick = sorted(rng.sample(only, min(n, len(only))))

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return {"n_only": len(only), "n_crop": 0, "note": "视频打不开：" + str(video)}
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cols = 6
    rows = (len(pick) + cols - 1) // cols
    pad = 2
    label_h = 14
    tile = sz + 2 * pad + label_h
    sheet = np.full((rows * tile, cols * tile, 3), 32, np.uint8)

    got = 0
    for i, f in enumerate(pick):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, frame = cap.read()
        if not ok:
            continue
        x, y = pts[f]
        cx, cy = int(round(x)), int(round(y))
        h = sz // 2
        x0, y0 = cx - h, cy - h
        crop = np.full((sz, sz, 3), 90, np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(W, x0 + sz), min(H, y0 + sz)
        if sx1 > sx0 and sy1 > sy0:
            crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
        # 十字准星：点应该正好压在球上
        cv2.line(crop, (h - 8, h), (h + 8, h), (0, 0, 255), 1)
        cv2.line(crop, (h, h - 8), (h, h + 8), (0, 0, 255), 1)

        r, c = divmod(i, cols)
        ty, tx = r * tile + pad, c * tile + pad
        sheet[ty:ty + sz, tx:tx + sz] = crop
        txt = "#%d f=%d" % (i + 1, f)
        cv2.putText(sheet, txt, (tx, ty + sz + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (220, 220, 220), 1, cv2.LINE_AA)
        got += 1
    cap.release()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.putText(sheet, "only new / old-miss  %s  n=%d/%d" % (os.path.basename(out_path), got, len(only)),
                (4, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (120, 220, 255), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if ok:
        buf.tofile(out_path)        # 中文路径必须走这条
    return {"n_only": len(only), "n_crop": got, "note": ""}


# ---------------------------------------------------------------- 主流程

def eval_one(vid, torso, fps, n_frames, video):
    srcs = {}
    srcs["old"] = load_auto(os.path.join(DIRS["old"], "%d_ball.csv" % vid))
    srcs["new"] = load_auto(os.path.join(DIRS["new"], "%d_ball.csv" % vid))
    z = os.path.join(DIRS["zero"], "%d_ball.csv" % vid)
    srcs["zero"] = load_auto(z)

    row = {"vid": vid, "tag": TAG.get(vid, ""), "pos": POS.get(vid, ""),
           "torso": round(torso, 2) if torso else None,
           "fps": fps, "n_frames": n_frames, "src": {}}

    for k, pts in srcs.items():
        st, runs = static_frames(pts)
        rec = {"n_det": len(pts), "det_rate": det_rate(pts, n_frames),
               "static_frames": st, "static_runs": runs}
        if pts:
            # 三种来源的 CSV 表头可能是两种口径，统一规范化一份给 flight_quality 用
            p = write_std(norm_path(k, vid), pts, fps)
            try:
                q = BQ.flight_quality(p, torso) if torso else {"ok": False, "why": "无躯干长"}
            except Exception as e:
                q = {"ok": False, "why": "flight_quality 报错：%s" % e}
            rec["n_win"] = q.get("n_win")
            rec["up_frac"] = q.get("up_frac")
            rec["a_med"] = round(q["a_med"], 2) if q.get("a_med") is not None else None
            rec["in_band"] = q.get("in_band")
            rec["ok"] = q.get("ok")
            rec["why"] = q.get("why", "")
        row["src"][k] = rec

    row["agree_new_old"], n1 = agree(srcs["new"], srcs["old"]) if srcs["new"] else (None, 0)
    row["agree_new_old_n"] = n1
    row["agree_zero_old"], n2 = agree(srcs["zero"], srcs["old"]) if srcs["zero"] else (None, 0)
    row["agree_zero_old_n"] = n2
    row["agree_new_zero"], n3 = agree(srcs["new"], srcs["zero"]) if srcs["new"] else (None, 0)
    row["agree_new_zero_n"] = n3

    if video and srcs["new"]:
        row["crop"] = make_crop_sheet(video, srcs["new"], srcs["old"],
                                      os.path.join(CROP, "%d.jpg" % vid))
    return row


def fmt(v, nd=1):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "✓" if v else "✗"
    if isinstance(v, float):
        return ("%%.%df" % nd) % v
    return str(v)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--vids", type=int, nargs="*", default=VIDS)
    ap.add_argument("--no_crop", action="store_true")
    args = ap.parse_args()

    os.makedirs(EVAL, exist_ok=True)
    base = torsos_from_baseline()

    rows = []
    for vid in args.vids:
        torso, fps, name, n_read = base.get(vid, (None, 30.0, None, None))
        video = video_path_from_db(vid) or (
            os.path.join(DATA_ROOT, "%s.mp4" % name) if name else None)
        if video and not os.path.isfile(video):
            print("!! video %s 不存在，跳过核对图" % video)
            video = None
        r = eval_one(vid, torso, fps, n_read, None if args.no_crop else video)
        if name:
            r["name"] = name
        rows.append(r)
        print("[%s] %s %s  old=%s new=%s zero=%s" % (
            vid, r["tag"], r["pos"],
            fmt(r["src"]["old"].get("det_rate")), fmt(r["src"]["new"].get("det_rate")),
            fmt(r["src"]["zero"].get("det_rate"))))

    out = os.path.join(EVAL, "_eval.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("→ %s" % out)

    # 表：主口径是 新 vs 旧
    L = []
    L.append("| 视频 | 机位 | 检出率 旧/新/零 (%) | 静止误检帧 旧/新/零 | 一致率 新↔旧 (%) | n_win 旧/新/零 | up_frac 旧/新/零 | a_med 旧/新/零 | ok 旧/新/零 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        s = r["src"]
        cell = lambda k, f: "/".join(fmt(s[x].get(k)) for x in ("old", "new", "zero"))
        L.append("| %d %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["vid"], r["tag"], r["pos"],
            cell("det_rate", fmt), cell("static_frames", fmt),
            fmt(r["agree_new_old"]),
            cell("n_win", fmt), cell("up_frac", fmt), cell("a_med", fmt), cell("ok", fmt)))
    md = "\n".join(L) + "\n"
    open(os.path.join(EVAL, "_eval_table.md"), "w", encoding="utf-8").write(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
