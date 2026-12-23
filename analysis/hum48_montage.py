# -*- coding: utf-8 -*-
"""任务-048 看图抽查的小工具：把 480×480 的裁图拼成一张大图，图上写清楚是哪一场哪一帧、
脚本判的红/黑/看不清。只为「人眼看图」服务，不参与任何判定。

用法：python analysis/hum48_montage.py --viz <viz 目录> --csv <pub_detections.csv> --out <输出目录> [--per 6]
"""
import argparse
import glob
import os

import cv2
import numpy as np

TILE = 480


def load_verdicts(path):
    """(match, frame) -> (color, red_frac, dark_frac)。path 可以是 pub_*.json 目录。"""
    import glob as _g
    import json as _j
    out = {}
    for f in _g.glob(os.path.join(path, 'pub_*.json')):
        d = _j.load(open(f))
        m = d['match']
        for rec in d['records']:
            if rec['racks']:
                c = rec['racks'][0]['color']
                out[(m, int(rec['frame']))] = (c['verdict'], c['red_frac'], c['dark_frac'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--viz', required=True)
    ap.add_argument('--csv', required=True, help='pub_*.json 所在目录')
    ap.add_argument('--out', required=True)
    ap.add_argument('--per', type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    verd = load_verdicts(a.csv)

    files = sorted(glob.glob(os.path.join(a.viz, '*_crop.jpg')))
    print('裁图 %d 张' % len(files))
    COLS = 2
    for s in range(0, len(files), a.per):
        chunk = files[s:s + a.per]
        rows = (len(chunk) + COLS - 1) // COLS
        sheet = np.zeros((rows * TILE, COLS * TILE, 3), np.uint8)
        for i, f in enumerate(chunk):
            img = cv2.imdecode(np.fromfile(f, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            if img.shape[0] != TILE:
                img = cv2.resize(img, (TILE, TILE))
            name = os.path.basename(f)[:-9]
            match, frame = name.rsplit('_', 1)
            v = verd.get((match, int(frame)))
            tag = '%s f=%s' % (match, frame)
            if v:
                tag += '  %s %.2f/%.2f' % (v[0], v[1], v[2])
            cv2.rectangle(img, (0, 0), (TILE, 26), (0, 0, 0), -1)
            cv2.putText(img, tag, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            r, c = divmod(i, COLS)
            sheet[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = img
        out = os.path.join(a.out, 'sheet_%02d.jpg' % (s // a.per))
        cv2.imencode('.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(out)
        print('  -> %s (%d 张)' % (out, len(chunk)))


if __name__ == '__main__':
    main()
