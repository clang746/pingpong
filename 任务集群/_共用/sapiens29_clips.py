# -*- coding: utf-8 -*-
"""任务-029 第 1 步：选测试视频的 20 秒窗口（只读库）。

用 5 段固定机位视频：14、17、73、74、21（备用 6）。
每段找标注（labels 表活跃行）最密的 20 秒窗口，输出 _wb_029/测试片段.csv。
"""
import csv
import os
import sqlite3
from paths import DATA_ROOT

DB = 'file:<DATA_ROOT>/platform/pingpong.db?mode=ro'
OUT = r'<DATA_ROOT>/_wb_029'
VIDS = [14, 17, 73, 74, 21]
SPARE = 6
WIN = 20.0

os.makedirs(OUT, exist_ok=True)
db = sqlite3.connect(DB, uri=True)
cur = db.cursor()

rows = []
for vid in VIDS + [SPARE]:
    dur = cur.execute('SELECT duration FROM videos WHERE id=?', (vid,)).fetchone()
    ts = [r[0] for r in cur.execute(
        """SELECT t_sec FROM labels
           WHERE video_id=? AND deleted_at IS NULL AND superseded_by IS NULL
           ORDER BY t_sec""", (vid,))]
    dur = dur[0] if dur else None
    best = None  # (count, start, end)
    if ts:
        # 候选窗口起点：每条标注时刻（向前对齐 0 秒也行）
        cands = sorted(set([0.0] + ts))
        for st in cands:
            en = st + WIN
            if dur and st + 1.0 > dur:
                continue
            if dur:
                en = min(en, dur)
            cnt = sum(1 for t in ts if st <= t < en)
            if best is None or cnt > best[0]:
                best = (cnt, st, en)
    cnt, st, en = best if best else (0, 0.0, WIN)
    rows.append([vid, round(st, 2), round(en, 2), cnt, len(ts), dur])
    print(f'v{vid}: 活跃标注 {len(ts)} 条 | 最密窗口 [{st:.1f}, {en:.1f}] 内 {cnt} 条 | 时长 {dur}')

with open(os.path.join(OUT, '测试片段.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['video_id', 't0', 't1', 'n_labels', 'n_labels_total', 'duration'])
    w.writerows(rows[:-1])  # 备用 v6 不写进正式 5 行
print('\n已写', os.path.join(OUT, '测试片段.csv'))
print('备用 v6:', rows[-1])
db.close()
