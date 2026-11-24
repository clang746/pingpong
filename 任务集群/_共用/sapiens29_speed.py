# -*- coding: utf-8 -*-
"""任务-029 第 6 步：把 5 段的速度和显存汇成一张表。

读每个输出目录的 meta.json（起止时间、峰值显存、开跑空闲显存、帧数），
再从 logs/dense_jobs.log（如果跑了 dense）里抓每个任务的帧数与耗时。

用法：python analysis/sapiens29_speed.py --out-root /gemini/code/zoo/sapiens29/outputs \
        --csv /gemini/code/zoo/sapiens29/速度显存.csv
"""
import argparse
import csv
import glob
import json
import os
import re

DENSE_RE = re.compile(r'\[dense\] (\w+) (v\d+) 完成 (\d+) 帧，用时 ([\d.]+) 分')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', default='/gemini/code/zoo/sapiens29/outputs')
    ap.add_argument('--csv', default='/gemini/code/zoo/sapiens29/速度显存.csv')
    ap.add_argument('--dense-log', default='/gemini/code/zoo/sapiens29/logs/dense_jobs.log')
    a = ap.parse_args()

    dense = {}
    if os.path.isfile(a.dense_log):
        for line in open(a.dense_log, encoding='utf-8', errors='ignore'):
            m = DENSE_RE.search(line)
            if m:
                task, vid, n, mins = m.group(1), m.group(2), int(m.group(3)), float(m.group(4))
                dense.setdefault(vid, {})[task] = (n, mins, n / (mins * 60) if mins else 0)

    rows = []
    for d in sorted(glob.glob(os.path.join(a.out_root, 'v*'))):
        mp = os.path.join(d, 'meta.json')
        if not os.path.isfile(mp):
            continue
        m = json.load(open(mp, encoding='utf-8'))
        vid = os.path.basename(d)
        n = m.get('n_frames_done') or 0
        try:
            import datetime as dt
            t0 = dt.datetime.fromisoformat(m['started'])
            t1 = dt.datetime.fromisoformat(m['finished'])
            sec = (t1 - t0).total_seconds()
        except Exception:
            sec = None
        rows.append((vid, 'pose', n, round(sec, 1) if sec else '',
                     round(n / sec, 3) if sec else '', m.get('peak_alloc_gb'),
                     m.get('free_gpu_gb_at_start'), m.get('batch')))
        for task, (dn, dmins, drate) in sorted(dense.get(vid, {}).items()):
            rows.append((vid, task, dn, round(dmins * 60, 1), round(drate, 3), '', '', m.get('batch')))

    with open(a.csv, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['视频', '任务', '帧数', '总秒', '帧/秒', '峰值显存GB', '开跑空闲显存GB', 'batch'])
        w.writerows(rows)
    for r in rows:
        print(r)
    print('写出', a.csv, len(rows), '行')


if __name__ == '__main__':
    main()
