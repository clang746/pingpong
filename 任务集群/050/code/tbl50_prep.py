# -*- coding: utf-8 -*-
"""任务-050 第 1 步（服务器）：把 OpenTTGames 的 52,987 张台面掩膜变成训练集。

产出（/gemini/data-1/tbl50_data/）：
  <game>/f<帧号>.jpg      960×540 q88 的视频帧（公开数据，随便放）
  <game>/masks.npz        ids(N,) + masks(N,128,320) uint8，cv2 读法下第 2 通道是台面
  <game>/meta.json        corners1080（标定四角，顺序 近左/近右/远右/远左）、focal、R、t
  manifest.json           每场帧数汇总

标定来自 049 的 opentt_calib.json（重投影中位 0.95 px、bounce 落台 97%——这 12 场的
四角/位姿可以当真值用）。掩膜与帧号一一对齐（文件名即帧号）。

用法（服务器，tmux）：
  /gemini/code/envs/tbl36/bin/python tbl50_prep.py \
      --zips /gemini/data-1/openttgames --calib /gemini/code/zoo/rv49/out/opentt_calib.json \
      --out /gemini/data-1/tbl50_data
"""
import argparse
import glob
import json
import os
import zipfile

import cv2
import numpy as np


def extract_game(zp, mp4, calib, out_dir):
    game = os.path.basename(zp)[:-4]
    zf = zipfile.ZipFile(zp)
    names = [n for n in zf.namelist() if n.endswith(".png")]
    ids = sorted(int(os.path.basename(n)[:-4]) for n in names)
    if not ids:
        print("%-8s zip 里没有掩膜" % game, flush=True)
        return 0
    idset = set(ids)
    name_by_id = {int(os.path.basename(n)[:-4]): n for n in names}
    masks = []
    got = []
    cap = cv2.VideoCapture(mp4)
    if not cap.isOpened():
        print("%-8s 视频打不开 %s" % (game, mp4), flush=True)
        return 0
    i = 0
    max_id = max(ids)
    os.makedirs(out_dir, exist_ok=True)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in idset:
            m = cv2.imdecode(np.frombuffer(zf.read(name_by_id[i]), np.uint8),
                             cv2.IMREAD_UNCHANGED)
            if m is not None and m.ndim == 3 and (m[:, :, 2] > 0).sum() > 100:
                small = cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(out_dir, "f%07d.jpg" % i), small,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                masks.append(m[:, :, 2].astype(np.uint8))
                got.append(i)
        i += 1
        if i > max_id + 4:
            break
    cap.release()
    if not got:
        print("%-8s 一帧都没对上" % game, flush=True)
        return 0
    np.savez_compressed(os.path.join(out_dir, "masks.npz"),
                        ids=np.array(got, np.int32),
                        masks=np.stack(masks, 0))
    meta = dict(corners1080=calib["corners"], focal=calib["focal"], R=calib["R"], t=calib["t"],
                err_px=calib["err_px"], n=len(got),
                frame_ids=[int(min(got)), int(max(got))])
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), ensure_ascii=False, indent=1)
    print("%-8s %d 帧（掩膜 %d，对齐率 %.0f%%）" % (game, len(got), len(ids),
                                                 100.0 * len(got) / len(ids)), flush=True)
    return len(got)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", default="/gemini/data-1/openttgames")
    ap.add_argument("--calib", default="/gemini/code/zoo/rv49/out/opentt_calib.json")
    ap.add_argument("--out", default="/gemini/data-1/tbl50_data")
    a = ap.parse_args()
    calib = json.load(open(a.calib))
    manifest = {}
    for zp in sorted(glob.glob(os.path.join(a.zips, "*.zip"))):
        game = os.path.basename(zp)[:-4]
        if game not in calib:
            print("%-8s 没有标定，跳过" % game, flush=True)
            continue
        mp4 = os.path.join(a.zips, game + ".mp4")
        out_dir = os.path.join(a.out, game)
        if os.path.exists(os.path.join(out_dir, "masks.npz")):
            m = np.load(os.path.join(out_dir, "masks.npz"))
            manifest[game] = int(len(m["ids"]))
            print("%-8s 已存在 %d 帧" % (game, manifest[game]), flush=True)
            continue
        n = extract_game(zp, mp4, calib[game], out_dir)
        manifest[game] = n
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), ensure_ascii=False, indent=1)
    total = sum(manifest.values())
    print("PREP_OK 总帧数 %d（%d 场）→ %s" % (total, len(manifest), a.out), flush=True)


if __name__ == "__main__":
    main()
