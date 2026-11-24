#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-013 第 8 步：错例渲染。

取两批拍：
  ① 第 4 步「全部 2D 特征」模型分错的：正手判成反手的 6 张、反手判成正手的 6 张；
  ② 第 6 步 2D 和 3D 判得不一样的拍（b + c）全部，去重。
每张：跳到击球帧、画全身骨架、把持拍腕击球前 0.3 s 的轨迹画出来，
左上角写标注 / 预测 / wl2 / sw2 / rot2。存 `_wb_013\\错例\\`，再拼一张 `_总览.jpg`。

中文路径下 `cv2.imwrite` 会静默失败，一律用 `cv2.imencode(...)[1].tofile(...)`。
视频打不开时（路径带中文）先复制到 ASCII 临时目录再读，读完删掉副本。
"""

import csv
import os
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from paths import DATA_ROOT

OUT = DATA_ROOT + "/_wb_013"
DST = os.path.join(OUT, "错例")
TMP = os.path.join(OUT, "_tmp_vid")
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
            (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 18), (18, 19)]
CONF = 0.3


def load_kp(work_dir):
    for f in os.listdir(work_dir):
        if f.endswith("_keypoints.npz"):
            d = np.load(os.path.join(work_dir, f), allow_pickle=True)
            return (d["kpts"].astype(np.float32), d["scores"].astype(np.float32),
                    np.asarray(d["frames"]).astype(np.int64),
                    float(np.asarray(d["fps"]).ravel()[0]))
    return None


def ascii_copy(path):
    os.makedirs(TMP, exist_ok=True)
    dst = os.path.join(TMP, "v" + str(abs(hash(path)) % 10 ** 8) + os.path.splitext(path)[1])
    shutil.copy2(path, dst)
    return dst


def grab(path, frame):
    """取第 frame 帧。返回 (img, 用过的临时文件)。"""
    cap = cv2.VideoCapture(path)
    ok = cap.isOpened()
    img = None
    if ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
        ok2, img = cap.read()
        if not ok2:
            img = None
    cap.release()
    if img is not None:
        return img, None
    try:
        tmp = ascii_copy(path)
    except Exception:
        return None, None
    cap = cv2.VideoCapture(tmp)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
    ok2, img = cap.read()
    cap.release()
    return (img if ok2 else None), tmp


def draw(row, kp, out_path):
    k, s, frames, fps = kp
    f = int(row["frame"])
    i = int(np.argmin(np.abs(frames - f)))
    img, tmp = grab(row["stored_path"], frames[i])
    if img is None:
        return False, None
    if tmp:
        try:
            os.remove(tmp)
        except Exception:
            pass
    wname = 1 if row["hand"] != "left" else -1
    wr = 10 if wname > 0 else 9
    # 击球前 0.3 s 持拍腕轨迹
    ids = [j for j in range(max(0, i - 9), i + 1)]
    pts = [(int(k[j, wr, 0]), int(k[j, wr, 1])) for j in ids if s[j, wr] >= CONF]
    for a, b in zip(pts, pts[1:]):
        cv2.line(img, a, b, (0, 165, 255), 2)
    if pts:
        cv2.circle(img, pts[-1], 5, (0, 0, 255), -1)
    # 骨架
    for j1, j2 in SKELETON:
        if s[i, j1] >= CONF and s[i, j2] >= CONF:
            cv2.line(img, tuple(k[i, j1].astype(int)), tuple(k[i, j2].astype(int)),
                     (0, 255, 0), 2)
    for j in range(26):
        if s[i, j] >= CONF:
            cv2.circle(img, tuple(k[i, j].astype(int)), 3, (255, 0, 255), -1)
    # 左上角文字（中文字体）
    lab = "正手" if row["y"] == "1" else "反手"
    prd = "正手" if row["pred"] == "1" else "反手"
    lines = ["标注 %s   预测 %s" % (lab, prd),
             "wl2 %s   sw2 %s   rot2 %s" % (row["wl2"], row["sw2"], row["rot2"]),
             "视频#%s  %s" % (row["video_id"], row["group"])]
    img = put_cn(img, lines)
    cv2.imencode(".jpg", img)[1].tofile(out_path)
    return True, img


FONT_CAND = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
             r"C:\Windows\Fonts\simsun.ttc"]


def put_cn(img, lines, org=(16, 16), size=26):
    """cv2.putText 画不了中文，用 PIL 写；没有中文字体就退回编号。"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    font = None
    for f in FONT_CAND:
        if os.path.exists(f):
            try:
                font = ImageFont.truetype(f, size)
                break
            except Exception:
                continue
    for n, t in enumerate(lines):
        y = org[1] + n * (size + 8)
        if font is not None:
            d.text((org[0] + 1, y + 1), t, font=font, fill=(0, 0, 0))
            d.text((org[0], y), t, font=font, fill=(255, 255, 255))
        else:
            cv2.putText(img, t.encode("ascii", "replace").decode(), (org[0], y + size),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def montage(items, path):
    th_w, th_h = 420, 236
    rows_i = []
    for i in range(0, len(items), 4):
        chunk = items[i:i + 4]
        cells = []
        for im, cap in chunk:
            sm = cv2.resize(im, (th_w, th_h))
            cv2.rectangle(sm, (0, 0), (th_w, 26), (32, 32, 32), -1)
            cv2.putText(sm, cap, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1)
            cells.append(sm)
        while len(cells) < 4:
            cells.append(np.zeros((th_h, th_w, 3), np.uint8))
        rows_i.append(np.hstack(cells))
    if rows_i:
        cv2.imencode(".jpg", np.vstack(rows_i))[1].tofile(path)


def main():
    os.makedirs(DST, exist_ok=True)
    pred = list(csv.DictReader(open(os.path.join(OUT, "pred2d.csv"), encoding="utf-8-sig")))
    pair = []
    p3 = os.path.join(OUT, "pair3d.csv")
    if os.path.exists(p3):
        pair = [r for r in csv.DictReader(open(p3, encoding="utf-8-sig"))
                if r["ok2d"] != r["ok3d"]]

    picks, seen = [], set()

    def add(r, why, k=6):
        got = [x for x in picks if x["why"] == why]
        if k and len(got) >= k:
            return False
        if r["label_id"] in seen:
            return False
        seen.add(r["label_id"])
        picks.append(dict(r, why=why))
        return True

    # ① 正手判成反手  ② 反手判成正手（各取 6 张，取不满就有几张算几张）
    for r in pred:
        if r["y"] == "1" and r["pred"] == "0":
            add(r, "① 正手判成反手")
    for r in pred:
        if r["y"] == "0" and r["pred"] == "1":
            add(r, "② 反手判成正手")
    # ③ 2D/3D 不一致
    byid = {r["label_id"]: r for r in pred}
    for r in pair:
        if r["label_id"] in seen:
            continue
        base = byid.get(r["label_id"])
        if not base:
            continue
        seen.add(r["label_id"])
        picks.append(dict(base, why="③ 2D/3D 不一致", pred3d=r["pred3d"],
                          ok2d=r["ok2d"], ok3d=r["ok3d"]))

    kpc, made, items, fails = {}, 0, [], []
    done = {}

    def try_one(r):
        nonlocal made
        wd = r["work_dir"]
        if wd not in kpc:
            kpc[wd] = load_kp(wd) if os.path.isdir(wd) else None
        kp = kpc[wd]
        if kp is None:
            fails.append((r["label_id"], "没有骨架"))
            return False
        lab = "正" if r["y"] == "1" else "反"
        prd = "正" if r["pred"] == "1" else "反"
        tag = r["why"].replace("②", "").replace("①", "").replace("③", "").strip()
        for ch in '\\/:*?"<>| ':
            tag = tag.replace(ch, "")
        name = "%s_%s_%s_%s判%s.jpg" % (tag, r["video_id"], r["label_id"], lab, prd)
        ok, img = draw(r, kp, os.path.join(DST, name))
        if not ok:
            fails.append((r["label_id"], "取不到帧：%s" % r["stored_path"]))
            return False
        made += 1
        done[r["why"]] = done.get(r["why"], 0) + 1
        cap = "%s #%s 标%s判%s" % (r["video_id"], r["label_id"], lab, prd)
        if "pred3d" in r:
            cap += " (3D判%s)" % ("正" if r["pred3d"] == "1" else "反")
        items.append((img, cap))
        return True

    for r in picks:
        try_one(r)

    # 某类没凑够 6 张（有的视频没骨架 / 取不到帧）就往后补
    for why, pool in (("① 正手判成反手", [r for r in pred if r["y"] == "1" and r["pred"] == "0"]),
                      ("② 反手判成正手", [r for r in pred if r["y"] == "0" and r["pred"] == "1"])):
        for r in pool:
            if done.get(why, 0) >= 6:
                break
            if r["label_id"] in seen:
                continue
            seen.add(r["label_id"])
            try_one(dict(r, why=why))

    montage(items, os.path.join(DST, "_总览.jpg"))
    print("生成 %d 张，总览 %s" % (made, os.path.join(DST, "_总览.jpg")))
    if fails:
        print("失败 %d 条：%s" % (len(fails), fails))
    print("按原因：%s" % {k: sum(1 for r in picks if r["why"] == k)
                          for k in {r["why"] for r in picks}})


if __name__ == "__main__":
    main()
