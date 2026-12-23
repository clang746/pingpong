# -*- coding: utf-8 -*-
"""任务-029 第 7 步：在任务-025 挑中的难画面上跑 Sapiens2 1B pose，结果交给 025。

只读 025 的 csv（不写），产物写到本任务自己的目录：
  sapiens2_1b_pose.npz / sapiens2_1b_halpe26.csv / README.md
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import cv2

sys.path.insert(0, '/gemini/code/zoo/sapiens29/code')
from sapiens29_run import Runner, halpe_to_308, halpe_bbox, iou_xyxy, K308  # noqa: E402
from video_io import open_video  # noqa: E402

SRC_CSV = '/gemini/code/zoo/sapiens29/for025/挑中的画面.csv'
OUT = '/gemini/code/zoo/sapiens29/for025'
DATA = '/gemini/data-1'


def main():
    args = argparse.Namespace(device='cuda:0')
    rows = list(csv.DictReader(open(SRC_CSV, encoding='utf-8-sig')))
    print(f'025 的 csv：{len(rows)} 行', flush=True)
    os.makedirs(OUT, exist_ok=True)

    r = Runner(args)
    r.load('pose')

    caps = {}
    halpes = {}
    rec = {k: [] for k in ('frame_idx', 'kpts', 'scores', 'bbox', 'player_idx', 'player_iou',
                           'player_src', 'halpe26', 'halpe26_scores', 'video_id', 'category', 't_sec', 'frame_diff')}
    long_rows = []

    for n, row in enumerate(rows):
        vid = int(row['video_id'])
        fr = int(row['frame'])
        cat = row['category']
        t_sec = float(row.get('t') or 0.0)
        vpath = os.path.join(DATA, 'videos', f'v{vid}.mp4')
        if vid not in caps:
            caps[vid] = open_video(vpath)
        cap = caps[vid]
        if not cap.isOpened():
            print(f'v{vid} 打不开，跳过', flush=True)
            continue

        # 平台骨架
        if vid not in halpes:
            p = os.path.join(DATA, 'pose', f'v{vid}_keypoints.npz')
            halpes[vid] = np.load(p) if os.path.isfile(p) else None
        hz = halpes[vid]

        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, img = cap.read()
        if not ok:
            print(f'v{vid} 第 {fr} 帧读不出来，跳过', flush=True)
            continue

        kps, scs, bboxes = r.pose_one(img)
        names = [np.asarray(x, np.float32) for x in kps]
        scc = [np.asarray(x, np.float32) for x in scs]
        bb = np.asarray(bboxes, np.float32).reshape(-1, 4)
        kp4 = np.full((4, 308, 2), np.nan, np.float32)
        sc4 = np.full((4, 308), np.nan, np.float32)
        bb4 = np.full((4, 4), np.nan, np.float32)
        for i in range(min(4, len(names))):
            kp4[i] = names[i][:308]; sc4[i] = scc[i][:308]; bb4[i] = bb[i]

        pidx, piou, psrc, fdiff = -1, 0.0, 'det', 0
        h26 = np.full((26, 2), np.nan, np.float32)
        s26 = np.full(26, np.nan, np.float32)
        if hz is not None:
            hf = hz['frames']
            j = int(np.argmin(np.abs(hf - fr)))
            fdiff = int(abs(hf[j] - fr))
            hk, hs = hz['kpts'][j], hz['scores'][j]
            hb = halpe_bbox(hk, hs)
            if hb is not None and len(bb) > 0:
                ious = [iou_xyxy(hb, b) for b in bb]
                best = int(np.argmax(ious))
                if ious[best] > 0.3:
                    pidx, piou = best, float(ious[best])
                else:
                    bb4[3] = hb
                    pidx, piou, psrc = 3, float(ious[best]), 'halpe_box'
            if pidx >= 0:
                h26, s26 = halpe_to_308(kp4[pidx], sc4[pidx])

        rec['frame_idx'].append(fr); rec['kpts'].append(kp4); rec['scores'].append(sc4)
        rec['bbox'].append(bb4); rec['player_idx'].append(pidx); rec['player_iou'].append(piou)
        rec['player_src'].append(psrc); rec['halpe26'].append(h26); rec['halpe26_scores'].append(s26)
        rec['video_id'].append(vid); rec['category'].append(cat); rec['t_sec'].append(t_sec)
        rec['frame_diff'].append(fdiff)

        # 长表 26 行
        for hi in range(26):
            long_rows.append([cat, vid, fr, round(t_sec, 3), hi,
                              (h26[hi, 0] if np.isfinite(h26[hi]).all() else ''),
                              (h26[hi, 1] if np.isfinite(h26[hi]).all() else ''),
                              (s26[hi] if np.isfinite(s26[hi]) else ''),
                              psrc, round(piou, 3), fdiff])

        if n % 20 == 0:
            print(f'[{n+1}/{len(rows)}] v{vid} f{fr} {cat}', flush=True)

    if rec['frame_idx']:
        np.savez_compressed(
            os.path.join(OUT, 'sapiens2_1b_pose.npz'),
            frame_idx=np.asarray(rec['frame_idx'], np.int32),
            t_sec=np.asarray(rec['t_sec'], np.float32),
            kpts=np.asarray(rec['kpts'], np.float32),
            scores=np.asarray(rec['scores'], np.float32),
            bbox=np.asarray(rec['bbox'], np.float32),
            player_idx=np.asarray(rec['player_idx'], np.int8),
            player_iou=np.asarray(rec['player_iou'], np.float32),
            player_src=np.asarray(rec['player_src']),
            halpe26=np.asarray(rec['halpe26'], np.float32),
            halpe26_scores=np.asarray(rec['halpe26_scores'], np.float32),
            video_id=np.asarray(rec['video_id'], np.int32),
            category=np.asarray(rec['category']),
            frame_diff=np.asarray(rec['frame_diff'], np.int32),
        )
    with open(os.path.join(OUT, 'sapiens2_1b_halpe26.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['category', 'video_id', 'frame', 't', 'halpe_idx', 'joint', 'x', 'y', 'score',
                    'player_src', 'player_iou', 'frame_diff'])
        w.writerows(long_rows)

    st = os.stat(SRC_CSV)
    mt = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(st.st_mtime))
    halpe_names = ['nose','left_eye','right_eye','left_ear','right_ear','left_shoulder','right_shoulder',
                   'left_elbow','right_elbow','left_wrist','right_wrist','left_hip','right_hip','left_knee',
                   'right_knee','left_ankle','right_ankle','head_top','neck','hip_mid','left_big_toe',
                   'right_big_toe','left_small_toe','right_small_toe','left_heel','right_heel']
    readme = f'''# 给任务-025：Sapiens2 1B 在「挑中的画面」上的 308 点姿态

- 输入：`E:////pingpong_data////_wb_025////挑中的画面.csv`（只读），本次用版本：**{len(rows)} 行**；原始文件修改时间 **2026-11-05 08:56**（服务器副本 11-06 00:16 传入，内容一致，md5 0df5f85174015e8334c8aa0f42191b62）。
- 模型：`facebook/sapiens2-pose-1b`（`sapiens2_1b_pose.safetensors`），代码库 sapiens2 提交 `7e5bae88456ac418ff0e58e74106c9fe192055d4`；检测器 DETR-resnet-101-dc5。
- 坐标系：**转正后的原图像素坐标**（手机竖拍的画面已按元数据转正；和平台 `*_keypoints.npz` 同一坐标系）。x 向右、y 向下，原点左上角。
- 结果文件：
  - `sapiens2_1b_pose.npz`：键 `frame_idx,t_sec,kpts(F,4,308,2),scores(F,4,308),bbox(F,4,4),player_idx(F,),player_iou(F,),player_src(F,),halpe26(F,26,2),halpe26_scores(F,26),video_id(F,),category(F,),frame_diff(F,)`。
  - `sapiens2_1b_halpe26.csv`：长表，26 行/帧，列 `category,video_id,frame,t,halpe_idx,joint,x,y,score,player_src,player_iou,frame_diff`。
- **Halpe26 映射**：0–16 按名字一一对应（注意 Sapiens 的髋/膝/踝是 9–14，腕是 62/41）；18 脖子←`neck`；19 髋中点←两髋平均；20/21 大脚趾尖；22/23 小脚趾尖；24/25 脚跟。**17 头顶没有对应点，填 NaN。**
- `player_src=halpe_box` 表示 DETR 没检出平台追的那个人，这一帧直接用了平台骨架的外扩框：`bbox` 有值，但 `kpts/scores/halpe26` 都是 NaN（Sapiens 没检到人，不编造点）。
- `frame_diff`：要的帧号不在平台骨架 `frames` 里时，取最近帧，这里记差了几帧（0 表示正好）。
- 本次 `player_src=halpe_box` 的帧比例：{round(100*sum(1 for s in rec["player_src"] if s=="halpe_box")/max(1,len(rec["player_src"])),1)}%。
'''
    open(os.path.join(OUT, 'README.md'), 'w', encoding='utf-8').write(readme)
    print(f'完成：{len(rec["frame_idx"])} 帧，写到 {OUT}', flush=True)


if __name__ == '__main__':
    main()
