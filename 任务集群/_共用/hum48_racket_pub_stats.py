# -*- coding: utf-8 -*-
"""任务-048 第 2 步的统计：读 pub_*.json，出检出率 / 点分数 / 红黑分布三张表。

用法：python analysis/hum48_racket_pub_stats.py --dir <pub 输出目录>
"""
import argparse
import glob
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    a = ap.parse_args()
    rows = []
    print('%-8s %7s %7s %8s %8s %8s' % ('场次', '帧数', '检出帧', '检出率', '拍子数', '每检出帧'))
    tot_f = tot_d = tot_r = 0
    for f in sorted(glob.glob(os.path.join(a.dir, 'pub_*.json'))):
        d = json.load(open(f))
        n, nd, nr = d['frames_processed'], d['frames_with_racket'], d['rackets_total']
        tot_f += n
        tot_d += nd
        tot_r += nr
        print('%-8s %7d %7d %7.1f%% %8d %8.2f'
              % (d['match'], n, nd, 100.0 * nd / max(1, n), nr, nr / max(1, nd)))
        for rec in d['records']:
            for r in rec['racks']:
                rows.append(dict(match=d['match'], frame=rec['frame'], score=r['score'],
                                 kscores=r['kscores'],
                                 color=r['color']['verdict'],
                                 red=r['color']['red_frac'], dark=r['color']['dark_frac'],
                                 area=r['color']['area_px'],
                                 axis=r['axis_deg']))
    print('合计 %d 帧，检出 %d 帧（%.1f%%），%d 把'
          % (tot_f, tot_d, 100.0 * tot_d / max(1, tot_f), tot_r))

    if not rows:
        return
    sc = np.array([r['score'] for r in rows])
    print('\n框分数：中位 %.2f  p10 %.2f  p90 %.2f  ≥0.5 占 %.1f%%'
          % (np.median(sc), np.percentile(sc, 10), np.percentile(sc, 90),
             100.0 * np.mean(sc >= 0.5)))
    ks = np.array([r['kscores'] for r in rows])
    names = ['top', 'bottom', 'handle', 'left', 'right']
    print('5 个点的分数（中位 / p10）：')
    for i, nm in enumerate(names):
        print('  %-7s %.2f / %.2f' % (nm, np.median(ks[:, i]), np.percentile(ks[:, i], 10)))
    # 「三点很准」的那三个点达标率（>=0.5 当可用）
    for idx, nm in [(0, 'top'), (1, 'bottom'), (2, 'handle'), (3, 'left'), (4, 'right')]:
        print('  %-7s ≥0.5 占 %.1f%%' % (nm, 100.0 * np.mean(ks[:, idx] >= 0.5)))

    import collections
    c = collections.Counter(r['color'] for r in rows)
    print('\n红黑判别分布：%s' % dict(c))
    for v in ('red', 'black', 'unclear'):
        sub = [r for r in rows if r['color'] == v]
        if sub:
            print('  %-7s %4d 把  red_frac 中位 %.2f  dark_frac 中位 %.2f  面积中位 %.0f px'
                  % (v, len(sub), np.median([r['red'] for r in sub]),
                     np.median([r['dark'] for r in sub]), np.median([r['area'] for r in sub])))
    clear = [r for r in rows if r['color'] in ('red', 'black')]
    print('判得清 %d/%d = %.1f%%' % (len(clear), len(rows), 100.0 * len(clear) / len(rows)))

    out = os.path.join(a.dir, 'pub_detections.csv')
    with open(out, 'w') as f:
        f.write('match,frame,score,k_top,k_bottom,k_handle,k_left,k_right,color,red_frac,dark_frac,area_px,axis_deg\n')
        for r in rows:
            f.write('%s,%d,%.3f,%s,%s,%.3f,%.3f,%.1f,%.3f,%.0f,%.1f\n' % (
                r['match'], r['frame'], r['score'],
                ','.join('%.3f' % x for x in r['kscores']), r['color'],
                r['red'], r['dark'], r['area'], r['axis']))
    print('\n明细 -> %s' % out)


if __name__ == '__main__':
    main()
