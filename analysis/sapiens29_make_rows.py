# -*- coding: utf-8 -*-
"""任务-029 第 9 步：生成核对清单（给服务器出图 + 本机拼网页）。

顺序：大分歧（全要）→ 任务-025 的难画面（全要）→ 5 段测试片段各抽 10 帧。
同一帧只留一条（大分歧 > 025 > 抽样）。

用法：
  python analysis/sapiens29_make_rows.py --big 大分歧.csv --c025 挑中的画面.csv \
      --out-root <本机拉回的 outputs> --out 核对清单.json --csv rows_server.csv
"""
import argparse
import csv
import glob
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--big', required=True)
    ap.add_argument('--c025', required=True)
    ap.add_argument('--out-root', required=True, help='本机 outputs 目录（只读 pose308.npz 取帧号）')
    ap.add_argument('--out', default='核对清单.json')
    ap.add_argument('--csv', default='rows_server.csv')
    ap.add_argument('--per-clip', type=int, default=10)
    a = ap.parse_args()

    seen, rows = set(), []

    if os.path.isfile(a.big):
        big = list(csv.DictReader(open(a.big, encoding='utf-8-sig')))
        big.sort(key=lambda r: -float(r['dist_torso']))
        for r in big:
            key = (int(str(r['video']).lstrip('v')), int(r['frame']))
            if key in seen:
                continue
            seen.add(key)
            rows.append({'video_id': key[0], 'frame': key[1], 't': float(r['t_sec']),
                         'kind': '大分歧', 'note': f"{r['joint']}差 {r['dist_torso']} 个躯干长"})

    if os.path.isfile(a.c025):
        for r in csv.DictReader(open(a.c025, encoding='utf-8-sig')):
            key = (int(r['video_id']), int(r['frame']))
            if key in seen:
                continue
            seen.add(key)
            rows.append({'video_id': key[0], 'frame': key[1], 't': float(r['t'] or 0),
                         'kind': '025', 'note': f"{r['category']}：{r.get('why', '')}"})

    for d in sorted(glob.glob(os.path.join(a.out_root, 'v*'))):
        npz = os.path.join(d, 'pose308.npz')
        if not os.path.isfile(npz):
            continue
        vid = int(os.path.basename(d)[1:])
        z = np.load(npz, allow_pickle=True)
        fi = z['frame_idx']; ts = z['t_sec']
        if len(fi) == 0:
            continue
        idx = np.linspace(0, len(fi) - 1, a.per_clip).round().astype(int)
        for i in idx:
            key = (vid, int(fi[i]))
            if key in seen:
                continue
            seen.add(key)
            rows.append({'video_id': vid, 'frame': key[1], 't': round(float(ts[i]), 2),
                         'kind': '抽样', 'note': ''})

    json.dump(rows, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(a.csv, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['video_id', 'frame'])
        for r in rows:
            w.writerow([r['video_id'], r['frame']])
    kinds = {}
    for r in rows:
        kinds[r['kind']] = kinds.get(r['kind'], 0) + 1
    print(f'{a.out}: {len(rows)} 行 {kinds}；服务器出图清单 {a.csv}')


if __name__ == '__main__':
    main()
