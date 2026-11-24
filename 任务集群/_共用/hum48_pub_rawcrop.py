# -*- coding: utf-8 -*-
"""任务-048 第 2 步的看图核对：把抽查帧按「脚本判定的那把拍子」裁成 480×480 **原图**
（不画任何线，避免黄色四边形挡住胶皮颜色），另存一张带框的作对照。

在服务器上跑（公开数据，允许看）。

用法：python hum48_pub_rawcrop.py --out <out 目录> [--matches ...]
读 <out>/pub_<match>.json 里的记录，帧号和拍子中心都从那里取。
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

RAW = '/gemini/data-1/openttgames'
SIZE = 480


def grab(cap, frame, cache):
    if cache['last'] is None or frame < cache['last']:
        start = max(0, frame - 10)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        cache['last'] = start
    while cache['last'] < frame:
        ok, _ = cap.read()
        if not ok:
            return None
        cache['last'] += 1
    ok, img = cap.read()
    if not ok:
        return None
    cache['last'] += 1
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--matches', nargs='+', default=None)
    ap.add_argument('--per', type=int, default=30)
    a = ap.parse_args()
    dst = os.path.join(a.out, 'rawcrop')
    os.makedirs(dst, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.out, 'pub_*.json')))
    if a.matches:
        files = [f for f in files if any(('pub_%s.json' % m) in f for m in a.matches)]
    for f in files:
        d = json.load(open(f))
        match = d['match']
        cand = [r for r in d['records'] if r['racks']]
        if not cand:
            continue
        idx = np.linspace(0, len(cand) - 1, min(a.per, len(cand))).astype(int)
        cap = cv2.VideoCapture(os.path.join(RAW, match + '.mp4'))
        cache = {'last': None}
        n = 0
        for k in idx:
            rec = cand[int(k)]
            img = grab(cap, rec['frame'], cache)
            if img is None:
                continue
            r0 = rec['racks'][0]
            cx, cy = int(r0['center'][0]), int(r0['center'][1])
            h, w = img.shape[:2]
            x0 = int(max(0, min(w - SIZE, cx - SIZE // 2)))
            y0 = int(max(0, min(h - SIZE, cy - SIZE // 2)))
            crop = img[y0:y0 + SIZE, x0:x0 + SIZE]
            c = r0['color']
            name = '%s_%06d' % (match, rec['frame'])
            cv2.imwrite(os.path.join(dst, name + '_raw.jpg'), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            meta = {'match': match, 'frame': int(rec['frame']),
                    'verdict': c['verdict'], 'red': c['red_frac'], 'dark': c['dark_frac'],
                    'area': c['area_px'], 'reason': c.get('reason', ''),
                    'score': r0['score'], 'kscores': r0['kscores'],
                    'bbox': r0['bbox'], 'center': [cx, cy], 'crop_origin': [x0, y0]}
            with open(os.path.join(dst, name + '.json'), 'w') as fh:
                json.dump(meta, fh, ensure_ascii=False)
            n += 1
        cap.release()
        print('%s 存了 %d 张原图裁图' % (match, n), flush=True)


if __name__ == '__main__':
    main()
