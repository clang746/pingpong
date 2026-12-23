# -*- coding: utf-8 -*-
"""任务-029 第 9 步（服务器端）：给指定帧出 4 张核对图。

每帧出 4 张 JPEG：骨架对比（Sapiens 实线 / 平台 Halpe26 虚线）、部位分割、
表面朝向、深度伪彩。**只在服务器上生成，图片给用户看，AI 不打开。**

用法：
  python analysis/sapiens29_viz.py --rows rows.csv --dest /gemini/code/zoo/sapiens29/viz_out
rows.csv 列：video_id,frame
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, '/gemini/code/zoo/sapiens29/code')
from video_io import open_video  # noqa: E402

W = 480
BONES_H26 = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
             (11, 13), (13, 15), (12, 14), (14, 16)]


def save(path, img):
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok:
        open(path, 'wb').write(buf.tobytes())


def resize_w(img, w=W):
    h = int(img.shape[0] * w / img.shape[1])
    return cv2.resize(img, (w, h))


def normal_to_rgb(n):
    rgb = ((n + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', required=True)
    ap.add_argument('--dest', required=True)
    ap.add_argument('--out-root', default='/gemini/code/zoo/sapiens29/outputs')
    ap.add_argument('--pose-root', default='/gemini/data-1/pose')
    ap.add_argument('--for025-npz', default='/gemini/code/zoo/sapiens29/for025/sapiens2_1b_pose.npz',
                    help='025 那批帧的 Sapiens 结果（outputs 里没有的视频从这里取）')
    ap.add_argument('--data', default='/gemini/data-1')
    ap.add_argument('--only-missing', action='store_true', help='已有的 jpg 不重画')
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)

    rows = list(csv.DictReader(open(a.rows, encoding='utf-8-sig')))
    by_vid = {}
    for r in rows:
        by_vid.setdefault(int(r['video_id']), []).append(int(r['frame']))

    # 025 那批帧：outputs 里没有 pose308.npz，Sapiens 结果在 for025 的 npz 里
    f025 = {}
    if os.path.isfile(a.for025_npz):
        z25 = np.load(a.for025_npz, allow_pickle=True)
        for i in range(len(z25['video_id'])):
            f025[(int(z25['video_id'][i]), int(z25['frame_idx'][i]))] = (
                z25['halpe26'][i], z25['halpe26_scores'][i])

    for vid, frames in sorted(by_vid.items()):
        out_dir = os.path.join(a.out_root, f'v{vid}')
        npz_p = os.path.join(out_dir, 'pose308.npz')
        z = np.load(npz_p, allow_pickle=True) if os.path.isfile(npz_p) else None
        fidx = z['frame_idx'] if z is not None else np.array([])
        plat_p = os.path.join(a.pose_root, f'v{vid}_keypoints.npz')
        plat = np.load(plat_p) if os.path.isfile(plat_p) else None
        cap = open_video(os.path.join(a.data, 'videos', f'v{vid}.mp4'))
        cur = -1
        for fi in sorted(set(frames)):
            if fi <= cur:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi); cur = fi - 1
            while cur < fi - 1:
                if not cap.grab():
                    break
                cur += 1
            ok, img = cap.read(); cur = fi
            if not ok:
                continue
            prefix = f'v{vid}_f{fi:06d}'
            if a.only_missing and os.path.isfile(os.path.join(a.dest, prefix + '_depth.jpg')):
                continue

            # 1) 骨架对比
            sk = img.copy()
            if plat is not None:
                j = int(np.argmin(np.abs(plat['frames'] - fi)))
                pk = plat['kpts'][j]
                for x, y in BONES_H26:
                    if np.isfinite(pk[[x, y]]).all():
                        cv2.line(sk, tuple(pk[x].astype(int)), tuple(pk[y].astype(int)), (0, 255, 255), 1)
                for k in range(26):
                    if np.isfinite(pk[k]).all():
                        cv2.circle(sk, tuple(pk[k].astype(int)), 2, (0, 255, 255), -1)
            h26 = None
            if z is not None and len(fidx):
                i = int(np.argmin(np.abs(fidx - fi)))
                if abs(int(fidx[i]) - fi) <= 1:
                    h26 = z['halpe26'][i]
            if h26 is None:
                hit = f025.get((vid, fi))
                if hit is not None:
                    h26 = hit[0]
            if h26 is not None:
                for x, y in BONES_H26:
                    if np.isfinite(h26[[x, y]]).all():
                        cv2.line(sk, tuple(h26[x].astype(int)), tuple(h26[y].astype(int)), (80, 255, 80), 2)
                for k in range(26):
                    if k != 17 and np.isfinite(h26[k]).all():
                        cv2.circle(sk, tuple(h26[k].astype(int)), 3, (80, 255, 80), -1)
            save(os.path.join(a.dest, prefix + '_skel.jpg'), resize_w(sk))

            # 2) 分割
            sp = os.path.join(out_dir, 'dense', f'{fi:06d}_seg.png')
            if os.path.isfile(sp):
                seg = cv2.imread(sp, cv2.IMREAD_UNCHANGED)
                rng = np.random.default_rng(0)
                pal = rng.integers(40, 255, (64, 3), dtype=np.uint8)
                pal[0] = (20, 20, 20)
                col = pal[np.clip(seg, 0, 63)]
                vis = cv2.addWeighted(img, 0.45, col, 0.55, 0)
                save(os.path.join(a.dest, prefix + '_seg.jpg'), resize_w(vis))

            # 3) 表面朝向
            npth = os.path.join(out_dir, 'dense', f'{fi:06d}_normal.npz')
            if os.path.isfile(npth):
                arr = np.load(npth)['arr'].astype(np.float32)
                arr = np.nan_to_num(arr, nan=0.0)
                rgb = normal_to_rgb(arr)
                rgb = cv2.resize(rgb, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                save(os.path.join(a.dest, prefix + '_normal.jpg'), resize_w(rgb))

            # 4) 深度
            dp = os.path.join(out_dir, 'dense', f'{fi:06d}_depth.npz')
            if os.path.isfile(dp):
                arr = np.load(dp)['arr'].astype(np.float32)
                v = arr[np.isfinite(arr)]
                if v.size:
                    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
                    nrm = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
                    nrm = np.nan_to_num(nrm, nan=0.0)
                    col = cv2.applyColorMap((nrm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                    col[~np.isfinite(arr)] = (0, 0, 0)
                    col = cv2.resize(col, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                    save(os.path.join(a.dest, prefix + '_depth.jpg'), resize_w(col))
        cap.release()
        print(f'v{vid}: 出图 {len(set(frames))} 帧', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
