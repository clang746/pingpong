# -*- coding: utf-8 -*-
"""任务-029 第 6 步：把 5 段测试窗口全跑一遍（pose 逐帧 + dense 每 10 帧），记速度和显存。

读 _wb_029/测试片段.csv（第 1 步产物），逐段调用 sapiens29_run.py。
每段跑完从 meta.json 读峰值显存，汇总到 _wb_029/速度显存.csv。
"""
import csv
import json
import os
import subprocess
import sys
import time

CSV = r'/gemini/code/zoo/sapiens29/clips.csv'
PY = '/gemini/code/envs/sapiens29/bin/python'
RUN = '/gemini/code/zoo/sapiens29/code/sapiens29_run.py'
OUTROOT = '/gemini/code/zoo/sapiens29/outputs'
DATA = '/gemini/data-1'
SUMMARY = '/gemini/code/zoo/sapiens29/speed_mem.csv'


def main():
    rows = list(csv.DictReader(open(CSV, encoding='utf-8-sig')))
    summ = []
    for r in rows:
        vid = int(r['video_id'])
        t0, t1 = float(r['t0']), float(r['t1'])
        out = os.path.join(OUTROOT, f'v{vid}')
        video = os.path.join(DATA, 'videos', f'v{vid}.mp4')
        halpe = os.path.join(DATA, 'pose', f'v{vid}_keypoints.npz')
        cmd = [PY, RUN, '--video', video, '--out', out,
               '--t0', str(t0), '--t1', str(t1), '--every', '1',
               '--tasks', 'pose,seg,normal,pointmap,depth',
               '--dense-every', '10', '--video-id', str(vid),
               '--halpe-npz', halpe]
        print('=' * 60)
        print('跑 v%d [%.1f, %.1f] -> %s' % (vid, t0, t1, out), flush=True)
        t0w = time.time()
        p = subprocess.run(cmd)
        dt = time.time() - t0w
        if p.returncode != 0:
            print(f'v{vid} 失败，退出码 {p.returncode}', flush=True)
            summ.append([vid, 'FAIL', dt])
            continue
        meta = json.load(open(os.path.join(out, 'meta.json'), encoding='utf-8'))
        n = meta['n_frames_done']
        summ.append([vid, 'OK', round(dt, 1), n, round(dt / max(1, n), 2),
                     meta.get('peak_alloc_gb'), meta.get('free_gpu_gb_at_start')])
        print(f'v{vid} 完成：{n} 帧，用时 {dt/60:.1f} 分，峰值显存 {meta.get("peak_alloc_gb")} GB', flush=True)

    with open(SUMMARY, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['video_id', 'status', '总秒', '帧数', '每帧秒', '峰值显存GB', '开跑空闲显存GB'])
        for s in summ:
            w.writerow(s)
    print('汇总写进', SUMMARY)


if __name__ == '__main__':
    main()
