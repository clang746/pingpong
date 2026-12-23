# -*- coding: utf-8 -*-
"""任务-029 第 8 步：体检数字。

对第 6 步（5 段测试片段）和第 7 步（025 的难画面）的产物算 7 项指标，
写 体检.csv + 大分歧.csv。**只看数字，不看图。**

用法：
  python analysis/sapiens29_check.py --out-root /gemini/code/zoo/sapiens29/outputs \
      --pose-root /gemini/data-1/pose --csv 体检.csv --big 大分歧.csv
"""
import argparse
import csv
import glob
import os

import cv2
import numpy as np

# Halpe26 里属于"主要关节"的编号（排除 17 头顶无对应、18 脖子、19 髋中点、20-25 脚）
MAIN = {'肩': (5, 6), '肘': (7, 8), '腕': (9, 10), '髋': (11, 12), '膝': (13, 14), '踝': (15, 16)}
FEET = {'脚': (20, 21, 22, 23, 24, 25)}
LR_SWAP = [(5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
           (20, 21), (22, 23), (24, 25)]
# 分割里属于"手臂或手"的类别号（DOME_CLASSES_29）
ARM_HAND = {6, 7, 11, 15, 16, 20}
ARM_HAND_CLOTH = ARM_HAND | {23}  # 球员穿衣服：手腕常落在上衣类上（23=Upper_Clothing）


def torso_len(h26):
    """躯干长：两肩中点 → 两髋中点（用平台骨架算，缺一个就 NaN）。"""
    if not np.isfinite(h26[[5, 6, 11, 12]]).all():
        return np.nan
    sh = (h26[5] + h26[6]) / 2
    hp = (h26[11] + h26[12]) / 2
    return float(np.linalg.norm(sh - hp))


def load_platform(pose_root, vid):
    p = os.path.join(pose_root, f'v{vid}_keypoints.npz')
    if not os.path.isfile(p):
        return None
    z = np.load(p)
    return {'kpts': z['kpts'], 'scores': z['scores'], 'frames': z['frames'],
            'fps': float(z['fps']), 'stride': int(z['stride'])}


def check_video(out_dir, plat):
    z = np.load(os.path.join(out_dir, 'pose308.npz'), allow_pickle=False)
    fidx = z['frame_idx']; pidx = z['player_idx']; piou = z['player_iou']
    h26_all = z['halpe26']; h26s_all = z['halpe26_scores']
    kp_all = z['kpts']

    res = {'n_frames': len(fidx)}
    det = pidx >= 0
    res['det_rate'] = float(det.mean()) if len(pidx) else np.nan
    res['iou_med'] = float(np.nanmedian(piou[det])) if det.any() else np.nan
    scores = np.where(det[:, None], h26s_all, np.nan)
    res['score_med'] = float(np.nanmedian(scores)) if np.isfinite(scores).any() else np.nan
    res['halpe_src_ratio'] = float((z['player_src'] == 'halpe_box').mean()) if len(pidx) else np.nan

    # ---- 1) 与平台骨架的距离（按关节分组，除以躯干长）----
    dists = {g: [] for g in list(MAIN) + list(FEET)}
    dists['全部主要关节'] = []
    big = []
    swap_better = 0
    swap_total = 0
    per_frame_mean = []
    pf = plat['frames'] if plat is not None else None
    for i, fi in enumerate(fidx):
        if not det[i] or plat is None:
            continue
        j = int(np.argmin(np.abs(pf - fi)))
        if abs(int(pf[j]) - int(fi)) > 2:
            continue
        pk = plat['kpts'][j]
        sk = h26_all[i]
        tl = torso_len(pk)
        if not np.isfinite(tl) or tl < 5:
            continue
        d = np.linalg.norm(sk - pk, axis=1) / tl
        for g, idxs in MAIN.items():
            dists[g].extend([d[k] for k in idxs if np.isfinite(d[k])])
        for g, idxs in FEET.items():
            dists[g].extend([d[k] for k in idxs if np.isfinite(d[k])])
        m = [d[k] for idxs in MAIN.values() for k in idxs if np.isfinite(d[k])]
        if m:
            dists['全部主要关节'].extend(m)
            per_frame_mean.append(float(np.mean(m)))
        # 大分歧
        for g, idxs in MAIN.items():
            hit = [(k, d[k]) for k in idxs if np.isfinite(d[k]) and d[k] > 0.3]
            if hit:
                big.append([os.path.basename(out_dir), int(fi), round(float(fi) / 30.0, 2),
                            g, round(float(max(x[1] for x in hit)), 3)])
                break
        # 2) 左右对调
        sk2 = sk.copy()
        for a, b in LR_SWAP:
            sk2[a], sk2[b] = sk[b], sk[a]
        d2 = np.linalg.norm(sk2 - pk, axis=1) / tl
        m2 = [d2[k] for idxs in MAIN.values() for k in idxs if np.isfinite(d2[k])]
        if m and m2:
            swap_total += 1
            if np.mean(m2) < 0.5 * np.mean(m):
                swap_better += 1

    for g, v in dists.items():
        arr = np.asarray([x for x in v if np.isfinite(x)], np.float32)
        res[f'dist_med_{g}'] = float(np.median(arr)) if arr.size else np.nan
        res[f'dist_p90_{g}'] = float(np.percentile(arr, 90)) if arr.size else np.nan
    res['swap_better'] = swap_better
    res['swap_total'] = swap_total

    # ---- 4) 抖动：相邻帧腕、肘位移 / 躯干长 ----
    if plat is not None:
        pfps = plat['fps']
    else:
        pfps = 30.0

    def jitter(arr, frames):
        vals = []
        for a, b in zip(range(len(frames) - 1), range(1, len(frames))):
            if frames[b] - frames[a] != 1:
                continue
            t = torso_len(arr[a])
            if not np.isfinite(t) or t < 5:
                continue
            for k in (7, 8, 9, 10):
                if np.isfinite(arr[a][k]).all() and np.isfinite(arr[b][k]).all():
                    vals.append(np.linalg.norm(arr[b][k] - arr[a][k]) / t)
        return float(np.median(vals)) if vals else np.nan

    res['jitter_sapiens'] = jitter(h26_all, fidx)
    if plat is not None:
        idx = [int(np.argmin(np.abs(pf - fi))) for fi in fidx]
        res['jitter_platform'] = jitter(plat['kpts'][idx], plat['frames'][idx])
    else:
        res['jitter_platform'] = np.nan

    # ---- 5) 分割自洽 ----
    segs = sorted(glob.glob(os.path.join(out_dir, 'dense', '*_seg.png')))
    hit = tot = wrist_hit = wrist_tot = wrist_hit2 = 0
    for sp in segs:
        fi = int(os.path.basename(sp)[:6])
        seg = cv2.imread(sp, cv2.IMREAD_UNCHANGED)
        i = int(np.argmin(np.abs(fidx - fi)))
        if abs(int(fidx[i]) - fi) > 0:
            continue
        if plat is not None:
            j = int(np.argmin(np.abs(pf - fi)))
            pk, ps = plat['kpts'][j], plat['scores'][j]
        else:
            pk, ps = h26_all[i], h26s_all[i]
        for k in range(26):
            if k in (17,) or ps[k] < 0.5 or not np.isfinite(pk[k]).all():
                continue
            x, y = int(round(pk[k][0])), int(round(pk[k][1]))
            if not (0 <= y < seg.shape[0] and 0 <= x < seg.shape[1]):
                continue
            c = int(seg[y, x])
            tot += 1
            hit += int(c != 0)
            if k in (9, 10):
                wrist_tot += 1
                wrist_hit += int(c in ARM_HAND)
                wrist_hit2 += int(c in ARM_HAND_CLOTH)
    res['seg_on_person'] = hit / tot if tot else np.nan
    res['seg_wrist_arm'] = wrist_hit / wrist_tot if wrist_tot else np.nan
    res['seg_wrist_arm_cloth'] = wrist_hit2 / wrist_tot if wrist_tot else np.nan

    # ---- 6) 法向量长度 ----
    ns = sorted(glob.glob(os.path.join(out_dir, 'dense', '*_normal.npz')))[:20]
    ok = tot = 0
    for p in ns:
        arr = np.load(p)['arr'].astype(np.float32)
        ln = np.linalg.norm(arr, axis=2)
        m = np.isfinite(ln) & (ln > 0)
        if not m.any():
            continue
        ok += int((np.abs(ln[m] - 1) <= 0.02).sum())
        tot += int(m.sum())
    res['normal_unit_ratio'] = ok / tot if tot else np.nan

    # ---- 7) 深度 ----
    ds = sorted(glob.glob(os.path.join(out_dir, 'dense', '*_depth.npz')))
    med = {}
    for p in ds:
        fi = int(os.path.basename(p)[:6])
        a = np.load(p)['arr'].astype(np.float32)
        v = a[np.isfinite(a)]
        if v.size:
            med[fi] = float(np.median(v))
    ks = sorted(med)
    rel = []
    for fi in ks:
        j = fi + 10
        if j in med and med[fi] != 0:
            rel.append(abs(med[j] - med[fi]) / abs(med[fi]))
    res['depth_rel_change_10f'] = float(np.median(rel)) if rel else np.nan
    res['depth_frames'] = len(ks)
    return res, big


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', default='/gemini/code/zoo/sapiens29/outputs')
    ap.add_argument('--pose-root', default='/gemini/data-1/pose')
    ap.add_argument('--csv', default='/gemini/code/zoo/sapiens29/体检.csv')
    ap.add_argument('--big', default='/gemini/code/zoo/sapiens29/大分歧.csv')
    a = ap.parse_args()

    rows, big_all = [], []
    for d in sorted(glob.glob(os.path.join(a.out_root, 'v*'))):
        npz = os.path.join(d, 'pose308.npz')
        if not os.path.isfile(npz):
            continue
        vid = int(os.path.basename(d)[1:])
        plat = load_platform(a.pose_root, vid)
        r, big = check_video(d, plat)
        r['video_id'] = vid
        rows.append(r)
        big_all.extend(big)
        print(f'v{vid}: 检测率 {r["det_rate"]:.3f} 腕差中位数 {r.get("dist_med_腕", float("nan")):.3f} '
              f'分割自洽 {r["seg_on_person"]:.3f} 抖动 {r["jitter_sapiens"]:.3f}', flush=True)

    keys = ['video_id', 'n_frames', 'det_rate', 'iou_med', 'score_med', 'halpe_src_ratio',
            'dist_med_全部主要关节', 'dist_p90_全部主要关节',
            'dist_med_肩', 'dist_med_肘', 'dist_med_腕', 'dist_med_髋', 'dist_med_膝',
            'dist_med_踝', 'dist_med_脚', 'swap_better', 'swap_total',
            'jitter_sapiens', 'jitter_platform', 'seg_on_person', 'seg_wrist_arm', 'seg_wrist_arm_cloth',
            'normal_unit_ratio', 'depth_rel_change_10f', 'depth_frames']
    with open(a.csv, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in keys})
    with open(a.big, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['video', 'frame', 't_sec', 'joint', 'dist_torso'])
        w.writerows(big_all)
    print(f'写出 {a.csv}（{len(rows)} 段）和 {a.big}（{len(big_all)} 条大分歧）', flush=True)


if __name__ == '__main__':
    main()
