# -*- coding: utf-8 -*-
"""任务-023 第 5 步：数据集 data-1 本地准备（只读真库，产物在 <DATA_ROOT>/_wb_023\\dataset）"""
import csv
import json
import os
import shutil
import sqlite3
from paths import DATA_ROOT

DB = 'file:<DATA_ROOT>/platform/pingpong.db?mode=ro'
OUT = r'<DATA_ROOT>/_wb_023\dataset'
CLIPS = r'<DATA_ROOT>/_wb_011\clips'
PNP = r'<DATA_ROOT>/_wb_011\session_pnp.json'
T3_KP = r'<DATA_ROOT>/public_datasets\T3Set\keypoints'
T3_CSV = r'<DATA_ROOT>/_wb_017\pub_segments_T3Set.csv'
HANDS = r'<DATA_ROOT>/_wb_013\hands.csv'

os.makedirs(OUT, exist_ok=True)
for sub in ('pose', 'angles', 't3set'):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)

db = sqlite3.connect(DB, uri=True)
cur = db.cursor()

# ---------- 1) 清单.csv + pose/ + angles/ + 上传对照表 ----------
rows = cur.execute("""SELECT id, session_key, duration, fps, width, height,
                             work_dir, stored_path, orig_name
                      FROM videos WHERE status='processed' ORDER BY id""").fetchall()
print('processed 视频:', len(rows))

manifest, upload, problems = [], [], []
n_kp = n_persons = n_ang = n_video_ok = 0
for vid, sk, dur, fps, w, h, wd, sp, on in rows:
    kp_f = ang_f = per_f = None
    if wd and os.path.isdir(wd):
        kps = sorted(f for f in os.listdir(wd) if f.endswith('_keypoints.npz'))
        pes = sorted(f for f in os.listdir(wd) if f.endswith('_persons.npz'))
        ang = sorted(f for f in os.listdir(wd) if f.endswith('_angles.csv'))
        if len(kps) > 1 or len(pes) > 1 or len(ang) > 1:
            problems.append(f'v{vid} 多个候选: kp={kps} persons={pes} angles={ang}')
        kp_f = os.path.join(wd, kps[0]) if kps else None
        per_f = os.path.join(wd, pes[0]) if pes else None
        ang_f = os.path.join(wd, ang[0]) if ang else None
    else:
        problems.append(f'v{vid} work_dir 不存在: {wd}')
    if kp_f:
        shutil.copy2(kp_f, os.path.join(OUT, 'pose', f'v{vid}_keypoints.npz')); n_kp += 1
    if per_f:
        shutil.copy2(per_f, os.path.join(OUT, 'pose', f'v{vid}_persons.npz')); n_persons += 1
    if ang_f:
        shutil.copy2(ang_f, os.path.join(OUT, 'angles', f'v{vid}_angles.csv')); n_ang += 1
    else:
        problems.append(f'v{vid} 无角度表')
    manifest.append([vid, sk, round(dur, 3) if dur is not None else '', round(fps, 3) if fps else '',
                     w, h, '有' if kp_f else '没有'])
    if sp and os.path.isfile(sp):
        upload.append([vid, f'videos/v{vid}.mp4', sp, os.path.getsize(sp)]); n_video_ok += 1

with open(os.path.join(OUT, '清单.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    wtr = csv.writer(f)
    wtr.writerow(['video_id', 'session_key', '时长', 'fps', '宽', '高', '有没有骨架'])
    wtr.writerows(manifest)
with open(os.path.join(OUT, '上传对照表.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    wtr = csv.writer(f)
    wtr.writerow(['video_id', '数据集路径', '本机路径', '字节'])
    wtr.writerows(upload)
missing = [u for u in upload if not os.path.isfile(u[2])]
print(f'清单 {len(manifest)} 行 | 骨架 {n_kp} | persons {n_persons} | 角度 {n_ang} | 上传表 {len(upload)} 行 缺文件 {len(missing)}')

# ---------- 2) labels.csv（只导生效，含 kind） ----------
kind_map = {'整段': '整段', '平台批量': '整段', '逐拍': '逐拍', '平台逐拍': '逐拍'}
lab = cur.execute("""SELECT l.id, l.video_id, l.t_sec, l.technique, l.created_at, p.kind
                     FROM labels l JOIN label_provenance p ON p.label_id = l.id
                     WHERE l.deleted_at IS NULL AND l.superseded_by IS NULL
                     ORDER BY l.id""").fetchall()
kind_stat = {}
with open(os.path.join(OUT, 'labels.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    wtr = csv.writer(f)
    wtr.writerow(['label_id', 'video_id', 't_sec', 'technique', 'kind', 'created_at'])
    for lid, vid, t, tech, at, k in lab:
        kk = kind_map.get(k)
        if kk is None:
            problems.append(f'label {lid} 来源不明 kind={k!r}，未导出')
            continue
        kind_stat[kk] = kind_stat.get(kk, 0) + 1
        wtr.writerow([lid, vid, t, tech, kk, at])
print('labels:', kind_stat)

# ---------- 3) table_corners.csv ----------
calib = cur.execute("""SELECT session_key, ref_video_id, corners, flip, center_score,
                              ref_view, ref_t FROM table_calib ORDER BY session_key""").fetchall()
unus = cur.execute("SELECT session_key, reason FROM table_unusable ORDER BY session_key").fetchall()
with open(os.path.join(OUT, 'table_corners.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    wtr = csv.writer(f)
    wtr.writerow(['session_key', 'ref_video_id', 'corners', 'flip', 'center_score',
                  'ref_view', 'ref_t', 'unusable_reason'])
    for sk, ref, cor, flip, cs, rv, rt in calib:
        wtr.writerow([sk, ref, cor, flip, cs, rv or '', rt if rt is not None else '', ''])
    for sk, reason in unus:
        wtr.writerow([sk, '', '', '', '', '', '', reason])
print(f'table_corners: {len(calib)} 四角 + {len(unus)} 标不了')

# ---------- 4) racket_hand.csv ----------
subs = cur.execute("SELECT video_id, track_id, chosen, racket_hand FROM subjects ORDER BY video_id, track_id").fetchall()
with open(os.path.join(OUT, 'racket_hand.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    wtr = csv.writer(f)
    wtr.writerow(['video_id', 'track_id', 'chosen', 'racket_hand'])
    wtr.writerows(subs)
print('racket_hand:', len(subs))

# ---------- 5) racket_hand_inferred.csv（任务-013，去掉原文件名列） ----------
inf_rows = []
with open(HANDS, encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        inf_rows.append([r['video_id'], r['inferred'], r['hand_used'], r['db_hand'],
                         r['wl_med_px_s'], r['wr_med_px_s'], r['source']])
with open(os.path.join(OUT, 'racket_hand_inferred.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    wtr = csv.writer(f)
    wtr.writerow(['video_id', 'racket_hand_inferred', 'hand_used', 'db_hand',
                  'wl_med_px_s', 'wr_med_px_s', 'source'])
    wtr.writerows(inf_rows)
print('racket_hand_inferred:', len(inf_rows))

# ---------- 6) t3set/ ----------
n_t3 = 0
for fn in os.listdir(T3_KP):
    if fn.endswith('.npz'):
        shutil.copy2(os.path.join(T3_KP, fn), os.path.join(OUT, 't3set', fn)); n_t3 += 1
shutil.copy2(T3_CSV, os.path.join(OUT, 't3set', 'pub_segments_T3Set.csv'))
print('t3set npz:', n_t3)

# ---------- 7) d4_samples/ ----------
d4root = os.path.join(OUT, 'd4_samples')
os.makedirs(d4root, exist_ok=True)
shutil.copy2(PNP, os.path.join(d4root, 'session_pnp.json'))
pnp = json.load(open(PNP, encoding='utf-8'))
pnp_vids = {v['video'] for v in pnp.values()}
sk_by_id = {r[0]: r[1] for r in cur.execute("SELECT id, session_key FROM videos").fetchall()}
for vid in sorted(pnp_vids):
    sk = sk_by_id[vid]
    d = os.path.join(d4root, sk)
    os.makedirs(d, exist_ok=True)
    for src, dst in ((f'{vid}.mp4', f'v{vid}.mp4'), (f'{vid}_kp.npz', f'v{vid}_kp.npz'),
                     (f'{vid}_3d.npz', f'v{vid}_3d.npz')):
        p = os.path.join(CLIPS, src)
        if os.path.isfile(p):
            shutil.copy2(p, os.path.join(d, dst))
        else:
            problems.append(f'd4_samples 缺 {src}')
print('d4_samples:', sorted(os.listdir(d4root)))

db.close()
print('\n--- 问题清单 ---')
for p in problems:
    print(' !', p)
print('问题条数:', len(problems))
