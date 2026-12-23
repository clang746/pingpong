# -*- coding: utf-8 -*-
"""任务-048 第 3 步：RacketVision 在我们的 13 段上只出数字（不看画面）。

我们的画面 AI 一律不看、不上传：这个脚本只在本机跑，只写数字/CSV，**不存任何图片**。

比三件事：
 1) 检出率：每段「至少检出一把乒乓球拍」的帧 / 总帧数。
 2) 拍子长轴方向：RacketVision 的「拍柄(2) → 拍头(0)」二维方向，
    和 racket45 npz 里拍柄两端的二维投影方向，算夹角（按「同一条直线」比，取 0–90°）。
 3) 哪一面朝镜头：只在颜色判得清的帧上，比
      RacketVision：红面(red) / 黑面(black)
      我们：正手面法向 normal 与「拍子中心 → 相机」方向的点积 > 0 记正手面朝镜头
    报一致率（红=正手面、黑=反手面）。直板段 v66/v70/v71 单独报。

投影口径（任务单指定）：u = cx + f·x/z，v = cy + f·y/z，cx/cy = 画面中心，f 用 H 档 focal。

数据（全部只读）：
  E:\\pingpong_data\\_wb_040\\npz\\H_hum40_<段>.npz        frames / settings(video_id,focal,width,height)
  E:\\pingpong_data\\_claude_手部诊断\\racket\\racket45_<段>.npz  handle / center / normal / grip
  平台库 videos 表（只读 sqlite uri，不 import backend/db.py）
  labels 表（只读，击球时刻；不写）

用法：
  python analysis/hum48_racket_ours.py --arch <RacketPose 目录> --out <输出目录> [--workers 3]
"""
import argparse
import glob
import json
import os
import sqlite3
import sys

import cv2
import numpy as np

DB = r"E:/pingpong_data/platform/pingpong.db"
NPZ = r"E:/pingpong_data/_wb_040/npz"
RACK = r"E:/pingpong_data/_claude_手部诊断/racket"
PEN_SEGS = ("v66", "v70", "v71")


def video_paths():
    c = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    try:
        return {str(r[0]): r[1] for r in c.execute("select id, stored_path from videos")}
    finally:
        c.close()


def hit_times():
    """{video_id: [t_sec,...]} 只读，deleted_at is null。"""
    c = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    try:
        out = {}
        for vid, t in c.execute(
                "select video_id, t_sec from labels where deleted_at is null"):
            out.setdefault(str(vid), []).append(float(t))
        return out
    finally:
        c.close()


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


# ---------------------------------------------------------------- worker
def work(job):
    (video, frames, arch, ckpt) = job
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    cv2.setNumThreads(1)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import hum48_racket_lib as L

    det, pose = L.load_models(arch, device='cpu',
                              det_ckpt=os.path.join(ckpt, 'epoch_300.pth') if ckpt else None,
                              pose_ckpt=os.path.join(ckpt, 'best_PCK_epoch_90.pth') if ckpt else None)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return []
    cache = {'last': None}
    out = []
    for f in frames:
        img = grab(cap, int(f), cache)
        if img is None:
            out.append({'frame': int(f), 'racks': None})
            continue
        racks = L.predict(det, pose, img, cat_id=1)
        out.append({'frame': int(f),
                    'racks': [{'bbox': r['bbox'], 'score': r['score'],
                               'kpts': r['kpts'], 'kscores': r['kscores'],
                               'axis_deg': r['axis_deg'], 'center': r['center'],
                               'color': r['color']} for r in racks]})
    cap.release()
    return out


def project(P, f, W, H):
    P = np.asarray(P, float)
    z = np.clip(P[:, 2], 1e-6, None)
    return np.stack([W / 2.0 + f * P[:, 0] / z, H / 2.0 + f * P[:, 1] / z], 1)


def ang_between_axes(a_deg, b_deg):
    d = abs((a_deg - b_deg) % 180.0)
    return float(min(d, 180.0 - d))


def _dump(out, summary, rows):
    with open(os.path.join(out, 'ours_summary.json'), 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, 'ours_frames.csv'), 'w') as f:
        f.write('seg,grip,frame,hit,score,ang,a_rv,a_our,color,red_frac,dark_frac,face_our,face_agree\n')
        for r in rows:
            f.write('%s,%s,%d,%d,%.3f,%.1f,%.1f,%.1f,%s,%.3f,%.3f,%s,%s\n' % (
                r['seg'], r['grip'], r['frame'], r['hit'], r['score'], r['ang'],
                r['a_rv'], r['a_our'], r['color'], r['red_frac'], r['dark_frac'],
                r['face_our'], r['face_agree']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--ckpt-dir', default=None)
    ap.add_argument('--only', nargs='+', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    paths = video_paths()
    hits = hit_times()
    segs = sorted(os.path.basename(p)[len('H_hum40_'):-4]
                  for p in glob.glob(os.path.join(NPZ, 'H_hum40_*.npz')))
    if a.only:
        segs = [s for s in segs if s in a.only]
    print('共 %d 段：%s' % (len(segs), ', '.join(segs)))

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    rows = []
    summary = {}
    for seg in segs:
        h = np.load(os.path.join(NPZ, 'H_hum40_%s.npz' % seg), allow_pickle=True)
        st = json.loads(str(h['settings']))
        vid = str(st['video_id'])
        focal, W, Hh = float(st['focal']), int(st['width']), int(st['height'])
        frames = np.asarray(h['frames'], np.int64)
        tvec = np.asarray(h['t'], np.float64)
        src = paths.get(vid)
        rk = np.load(os.path.join(RACK, 'racket45_H_hum40_%s.npz' % seg), allow_pickle=True)
        handle = np.asarray(rk['handle'], np.float64)          # (T,2,3) 相机系米
        center = np.asarray(rk['center'], np.float64)
        normal = np.asarray(rk['normal'], np.float64)
        grip = str(rk['grip'])
        # 拍柄哪一端靠拍面：靠 center 的那端是「拍头方向」
        d0 = np.linalg.norm(handle[:, 0] - center, axis=1).mean()
        d1 = np.linalg.norm(handle[:, 1] - center, axis=1).mean()
        head_end = 0 if d0 < d1 else 1
        other = 1 - head_end

        if not (src and os.path.exists(src)):
            print('  跳过 %s：源视频不在（%s）' % (seg, src))
            continue

        # 击球帧
        ht = hits.get(vid, [])
        hit_frames = set()
        for t in ht:
            i = int(np.argmin(np.abs(tvec - t)))
            if abs(tvec[i] - t) < 0.5:
                hit_frames.add(int(frames[i]))

        nW = max(1, a.workers)
        # 连续切块（不是隔帧取）：同一段视频顺序解码最快，避免每个进程都从头 seek
        chunks = [c for c in np.array_split(frames, nW) if len(c)]
        jobs = [(src, c.tolist(), a.arch, a.ckpt_dir) for c in chunks if len(c)]
        got = []
        if nW == 1:
            for j in jobs:
                got.extend(work(j))
        else:
            try:
                with ProcessPoolExecutor(max_workers=len(jobs),
                                         mp_context=mp.get_context('spawn')) as ex:
                    for r in ex.map(work, jobs):
                        got.extend(r)
            except Exception as e:      # 进程池被打断（内存不够等）→ 退回单进程做完这一段
                print('  进程池中断（%s），改单进程重跑这一段' % type(e).__name__, flush=True)
                got = []
                for j in jobs:
                    got.extend(work(j))
        got.sort(key=lambda x: x['frame'])
        by_frame = {g['frame']: g for g in got}

        nframe = 0
        nwith = 0
        angs, angs_hit = [], []
        face_n = 0
        face_agree = 0
        our_red = 0
        our_n = 0
        ks_list = []
        detail = {'red': 0, 'black': 0, 'unclear': 0}
        for i, fr in enumerate(frames):
            g = by_frame.get(int(fr))
            nframe += 1
            if not g or not g['racks']:
                continue
            nwith += 1
            # 我们的拍子投到画面上，取最近的那把（避免拿到对手的拍子）
            ours2 = project(np.stack([handle[i, 0], handle[i, 1], center[i]]), focal, W, Hh)
            cu = ours2[2]
            best, bestd = None, 1e18
            for r in g['racks']:
                c = np.array(r['center'], float)
                d = float(np.linalg.norm(c - cu))
                bw = max(1.0, r['bbox'][2] - r['bbox'][0])
                if d < max(bw, 60.0) and d < bestd:
                    best, bestd = r, d
            if best is None:
                continue
            kp = np.array(best['kpts'], float)
            v_rv = kp[0, :2] - kp[2, :2]           # handle -> top
            v_our = ours2[head_end] - ours2[other]
            a_rv = float(np.degrees(np.arctan2(v_rv[1], v_rv[0])) % 180.0)
            a_our = float(np.degrees(np.arctan2(v_our[1], v_our[0])) % 180.0)
            ang = ang_between_axes(a_rv, a_our)
            angs.append(ang)
            ks_list.append(best['kscores'])
            is_hit = int(fr) in hit_frames
            if is_hit:
                angs_hit.append(ang)
            # 哪一面朝镜头
            col = best['color']
            detail[col['verdict']] = detail.get(col['verdict'], 0) + 1
            face_our = None
            if np.linalg.norm(center[i]) > 0.2:
                d_cam = -center[i] / np.linalg.norm(center[i])
                face_our = 'red' if float(normal[i] @ d_cam) > 0 else 'black'
            agree = None
            if col['verdict'] in ('red', 'black') and face_our:
                face_n += 1
                agree = int(col['verdict'] == face_our)
                face_agree += agree
            if face_our:
                our_n += 1
                our_red += int(face_our == 'red')
            rows.append(dict(seg=seg, grip=grip, frame=int(fr), hit=int(is_hit),
                             score=float(best['score']),
                             ang=ang, a_rv=a_rv, a_our=a_our,
                             color=col['verdict'], red_frac=col['red_frac'],
                             dark_frac=col['dark_frac'], face_our=face_our or '',
                             face_agree='' if agree is None else agree))
        summary[seg] = dict(grip=grip, frames=nframe, with_racket=nwith,
                            rate=nwith / max(1, nframe),
                            angle_med=float(np.median(angs)) if angs else None,
                            angle_p90=float(np.percentile(angs, 90)) if angs else None,
                            n_angle=len(angs),
                            hit_frames=len(hit_frames),
                            angle_med_hit=float(np.median(angs_hit)) if angs_hit else None,
                            n_angle_hit=len(angs_hit),
                            face_n=face_n, face_agree=face_agree,
                            face_rate=(face_agree / face_n) if face_n else None,
                            our_red=our_red, our_n=our_n,
                            ks_med=[float(x) for x in np.median(np.array(ks_list), axis=0)] if ks_list else None,
                            our_red_rate=(our_red / our_n) if our_n else None,
                            color_detail=detail)
        print('%-22s %-5s 检出 %3d/%3d (%5.1f%%)  夹角中位 %s p90 %s (n=%d)  击球 %d 帧 中位 %s  '
              '红黑 %s 一致 %d/%d'
              % (seg, grip, nwith, nframe, 100.0 * nwith / max(1, nframe),
                 '%.1f' % summary[seg]['angle_med'] if angs else '--',
                 '%.1f' % summary[seg]['angle_p90'] if angs else '--', len(angs),
                 len(hit_frames),
                 '%.1f' % summary[seg]['angle_med_hit'] if angs_hit else '--',
                 detail, face_agree, face_n), flush=True)

        _dump(a.out, summary, rows)

    _dump(a.out, summary, rows)

    # 汇总
    allrate = [s['rate'] for s in summary.values()]
    print('\n=== 汇总 ===')
    print('段数 %d；检出率 中位 %.1f%%（最低 %.1f%%）；合计 %d/%d 帧'
          % (len(summary), 100 * float(np.median(allrate)) if allrate else 0,
             100 * min(allrate) if allrate else 0,
             sum(s['with_racket'] for s in summary.values()),
             sum(s['frames'] for s in summary.values())))
    for key in ('pen', 'shake'):
        sub = [s for s in summary.values() if s['grip'] == key]
        if sub:
            fr = sum(s['face_agree'] for s in sub) / max(1, sum(s['face_n'] for s in sub))
            print('  %-5s %d 段：红黑一致 %d/%d = %.1f%%；我们判「正手面朝镜头」占 %d/%d'
                  % (key, len(sub), sum(s['face_agree'] for s in sub),
                     sum(s['face_n'] for s in sub), 100 * fr,
                     sum(s['our_red'] for s in sub), sum(s['our_n'] for s in sub)))
    for s, v in summary.items():
        if v['n_angle']:
            print('  %-22s 夹角中位 %5.1f  p90 %5.1f  n=%3d  击球中位 %s'
                  % (s, v['angle_med'], v['angle_p90'], v['n_angle'],
                     '%.1f' % v['angle_med_hit'] if v['angle_med_hit'] is not None else '--'))


if __name__ == '__main__':
    main()
