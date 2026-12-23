# -*- coding: utf-8 -*-
"""任务-029 统一入口：Sapiens2 1B（308 点姿态 / 部位分割 / 表面朝向 / 点云图）+ 第一代 1B 深度。

一条命令：
    python analysis/sapiens29_run.py --video <视频> --out <输出目录> \
        [--frames 120,135 | --frames-csv <csv> | --t0 秒 --t1 秒 --every N] \
        [--tasks pose,seg,normal,pointmap,depth] [--size 1b] [--batch 4] \
        [--halpe-npz <平台骨架 npz>]

输出格式写在 <out>/README.md。读视频走 analysis/video_io.py 的 open_video()（手机竖拍会转正）。
"""
import argparse
import csv
import datetime as _dt
import hashlib
import json
import os
import sys
import time

import numpy as np
import cv2
import torch
import torch.nn.functional as F

# A40 的 fp32 矩阵乘默认不走 TF32，开了约快一倍；308 点精度影响可忽略
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

SAPIENS2_ROOT = os.environ.get('SAPIENS2_ROOT', '/gemini/code/zoo/sapiens29/code/sapiens2')
def _load_sha_map():
    """从 weights/清单.csv 读 文件名 → sha256，避免每次跑都重算 6 GB 的指纹。"""
    p = '/gemini/code/zoo/sapiens29/weights/清单.csv'
    out = {}
    if os.path.isfile(p):
        with open(p, encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                if row.get('文件名') and row.get('sha256'):
                    out[row['文件名']] = row['sha256']
    return out


SHA_MAP = _load_sha_map()
MAX_PERSONS = 4
MIN_BOX_RATIO = 0.01  # 人物框至少占画面 1%，滤掉观众
CKPT_ROOT = os.environ.get('SAPIENS_CHECKPOINT_ROOT', '/gemini/code/zoo/sapiens29/weights_root')
SAPIENS2_COMMIT = os.environ.get('SAPIENS2_COMMIT', '7e5bae88456ac418ff0e58e74106c9fe192055d4')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SAPIENS2_ROOT)
sys.path.insert(0, os.path.join(SAPIENS2_ROOT, 'sapiens', 'pose', 'tools', 'vis'))
sys.path.insert(0, HERE)

from video_io import open_video, rotation_of  # noqa: E402

# 308 点名字表（从 keypoints308.py 的 dataset_info.original_keypoint_info 解析，脚本启动时核对任务单给的编号）
def _load_308_names():
    import re
    p = os.path.join(SAPIENS2_ROOT, 'sapiens', 'pose', 'configs', '_base_', 'keypoints308.py')
    s = open(p, encoding='utf-8').read()
    i = s.find('original_keypoint_info')
    j = s.find('}', i)
    pairs = re.findall(r'(\d+):\s*"([a-z_0-9]+)"', s[i:j])
    names = {int(k): v for k, v in pairs}
    assert len(names) >= 308, f'308 点表解析失败，只有 {len(names)} 个'
    return [names[i] for i in range(308)]


K308 = _load_308_names()
KIDX = {n: i for i, n in enumerate(K308)}

# 任务单钉死的编号：对不上就报错退出
for _n, _i in (('left_hip', 9), ('right_wrist', 41), ('left_wrist', 62), ('neck', 69),
               ('right_hip', 10), ('left_knee', 11), ('right_knee', 12),
               ('left_ankle', 13), ('right_ankle', 14)):
    if KIDX.get(_n) != _i:
        raise SystemExit(f'308 点编号对不上：{_n} 应为 {_i}，实际 {KIDX.get(_n)}')

# Halpe26 -> 308 点名字（任务单给的表；17 头顶没有对应点，19 髋中点用两髋平均）
HALPE26_MAP = {
    0: 'nose', 1: 'left_eye', 2: 'right_eye', 3: 'left_ear', 4: 'right_ear',
    5: 'left_shoulder', 6: 'right_shoulder', 7: 'left_elbow', 8: 'right_elbow',
    9: 'left_wrist', 10: 'right_wrist', 11: 'left_hip', 12: 'right_hip',
    13: 'left_knee', 14: 'right_knee', 15: 'left_ankle', 16: 'right_ankle',
    17: None, 18: 'neck', 19: None,
    20: 'left_big_toe_tip', 21: 'right_big_toe_tip',
    22: 'left_small_toe_tip', 23: 'right_small_toe_tip',
    24: 'left_heel', 25: 'right_heel',
}

MODEL_FILES = {
    'pose': ('pose', 'sapiens2_1b_pose.safetensors'),
    'seg': ('seg', 'sapiens2_1b_seg.safetensors'),
    'normal': ('normal', 'sapiens2_1b_normal.safetensors'),
    'pointmap': ('pointmap', 'sapiens2_1b_pointmap.safetensors'),
    'depth': ('depth', 'sapiens_1b_render_people_epoch_88_torchscript.pt2'),
}
CONFIG = {
    'pose': 'sapiens/pose/configs/keypoints308/shutterstock_goliath_3po/sapiens2_1b_keypoints308_shutterstock_goliath_3po-1024x768.py',
    'seg': 'sapiens/dense/configs/seg/shutterstock_goliath/sapiens2_1b_seg_shutterstock_goliath-1024x768.py',
    'normal': 'sapiens/dense/configs/normal/metasim_render_people/sapiens2_1b_normal_metasim_render_people-1024x768.py',
    'pointmap': 'sapiens/dense/configs/pointmap/render_people/sapiens2_1b_pointmap_render_people-1024x768.py',
}


def sha256_of(path, limit=None):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_frames(args):
    if args.frames:
        return [int(x) for x in args.frames.split(',') if x.strip()]
    if args.frames_csv:
        import csv
        rows = list(csv.DictReader(open(args.frames_csv, encoding='utf-8-sig')))
        return [int(r['frame']) for r in rows]
    raise SystemExit('需要 --frames 或 --frames-csv')


def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def halpe_to_308(k308, s308):
    """把 308 点按名字映射成 Halpe26；17 头顶没有对应点填 NaN，19 髋中点取两髋平均。"""
    out = np.full((26, 2), np.nan, dtype=np.float32)
    sc = np.full(26, np.nan, dtype=np.float32)
    for hi, name in HALPE26_MAP.items():
        if name is None:
            continue
        si = KIDX[name]
        out[hi] = k308[si]
        sc[hi] = s308[si]
    # 19 髋中点
    li, ri = KIDX['left_hip'], KIDX['right_hip']
    out[19] = (k308[li] + k308[ri]) / 2.0
    sc[19] = min(s308[li], s308[ri])
    return out, sc


def halpe_bbox(hk, hs, thr=0.3, pad=0.15):
    ok = hs > thr
    if ok.sum() < 3:
        return None
    pts = hk[ok]
    x1, y1 = pts.min(0); x2, y2 = pts.max(0)
    w = x2 - x1; h = y2 - y1
    return np.array([x1 - pad*w, y1 - pad*h, x2 + pad*w, y2 + pad*h], dtype=np.float32)


class Runner:
    def __init__(self, args):
        self.args = args
        self.device = 'cuda:0'
        self.free_gb = round(torch.cuda.mem_get_info()[0] / 1e9, 2)
        self.models = {}
        self.started = _dt.datetime.now().isoformat(timespec='seconds')

    def load(self, task):
        if task in self.models:
            return self.models[task]
        sub, fn = MODEL_FILES[task]
        ckpt = os.path.join(CKPT_ROOT, sub, fn)
        if task == 'pose':
            from sapiens.pose.models import init_model
            from sapiens.pose.datasets import parse_pose_metainfo, UDPHeatmap
            import vis_pose
            m = init_model(os.path.join(SAPIENS2_ROOT, CONFIG['pose']), ckpt, device=self.device)
            m.pose_metainfo = parse_pose_metainfo(
                dict(from_file=os.path.join(SAPIENS2_ROOT, 'sapiens/pose/configs/_base_/keypoints308.py')))
            ct = m.cfg.codec.pop('type')
            assert ct == 'UDPHeatmap'
            m.codec = UDPHeatmap(**m.cfg.codec)
            vis_pose._get_detector(self.device, os.path.join(CKPT_ROOT, 'detector/detr-resnet-101-dc5'))
            self.models['vis_pose'] = vis_pose
        elif task == 'depth':
            m = torch.jit.load(ckpt, map_location=self.device).eval()
        else:
            from sapiens.dense.models import init_model
            m = init_model(os.path.join(SAPIENS2_ROOT, CONFIG[task]), ckpt, device=self.device)
        self.models[task] = m
        self.models.setdefault('ckpt', {})[task] = ckpt
        return m

    # ---------------- pose ----------------
    def pose_one(self, image):
        """逐人推理：DETR 检出的人先按面积留前 MAX_PERSONS 个，再一个一个送进 pose 模型。

        官方 vis_pose.process_one_image 会把所有人拼成一个 batch 一次前向，
        球馆画面里观众一多显存就爆（实测 16.4 GB + 2.25 GB 需求 > 22 GB 卡）。
        逐人推理后显存稳定在 9 GB 上下，代价只是每帧多几次小前向。
        """
        import argparse as ap
        _detect_persons = self.models['vis_pose']._detect_persons
        if 'pose_args' not in self.models:
            self.models['pose_args'] = ap.Namespace(
                device=self.device, bbox_thr=0.3, nms_thr=0.3,
                det_checkpoint=os.path.join(CKPT_ROOT, 'detector/detr-resnet-101-dc5'))
        args = self.models['pose_args']
        model = self.models['pose']

        bboxes = _detect_persons(image, args)
        # 只留画面里够大的人：球馆观众又小又远，308 点对他们没意义，还白吃显存
        areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
        h, w = image.shape[:2]
        keep_mask = areas >= MIN_BOX_RATIO * w * h
        if keep_mask.any():
            bboxes = bboxes[keep_mask]
            areas = areas[keep_mask]
        if len(bboxes) > MAX_PERSONS:
            bboxes = bboxes[np.argsort(areas)[::-1][:MAX_PERSONS]]

        flip = bool(model.cfg.val_cfg is not None and model.cfg.val_cfg.get('flip_test', False))
        kps, scs, keep = [], [], []
        for bbox in bboxes:
            data_info = dict(img=image)
            data_info['bbox'] = bbox[None]
            data_info['bbox_score'] = np.ones(1, dtype=np.float32)
            data = model.data_preprocessor(model.pipeline(data_info))
            inputs = data['inputs']
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(inputs)
                if flip:
                    pf = model(inputs.flip(-1)).flip(-1)
                    pf = pf[:, model.pose_metainfo['flip_indices']]
                    pred = (pred + pf) / 2.0
            pred = pred.float().cpu().numpy()
            ds = data['data_samples']
            kp_i, sc_i = model.codec.decode(pred[0])
            input_size = ds['meta']['input_size']
            bbox_center = ds['meta']['bbox_center']
            bbox_scale = ds['meta']['bbox_scale']
            kp_i = kp_i / input_size * bbox_scale + bbox_center - 0.5 * bbox_scale
            kps.append(kp_i[0]); scs.append(sc_i[0]); keep.append(bbox)
            del pred, inputs, data

        return kps, scs, np.asarray(keep, dtype=np.float32)

    # ---------------- dense ----------------
    def dense_one(self, task, image):
        m = self.load(task)
        data = m.pipeline(dict(img=image))
        data = m.data_preprocessor(data)
        inputs = data['inputs']
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            if task == 'seg':
                logits = m(inputs)
                logits = F.interpolate(logits.float(), size=image.shape[:2], mode='bilinear')
                return logits.argmax(1).squeeze(0).cpu().numpy().astype(np.uint8)
            if task == 'normal':
                n = m(inputs)
                n = n / torch.norm(n, dim=1, keepdim=True).clamp(min=1e-8)
                n = F.interpolate(n.float(), size=(image.shape[0], image.shape[1]), mode='bilinear', align_corners=False)
                return n.squeeze(0).cpu().numpy().transpose(1, 2, 0).astype(np.float32)
            if task == 'pointmap':
                pm = m(inputs)
                if isinstance(pm, (tuple, list)):
                    pm, scale = pm[0], pm[1]
                    pm = pm / scale
                pm = F.interpolate(pm.float(), size=(image.shape[0], image.shape[1]), mode='bilinear', align_corners=False)
                return pm.squeeze(0).cpu().numpy().transpose(1, 2, 0).astype(np.float32)
        raise ValueError(task)

    def depth_one(self, image):
        m = self.load('depth')
        h, w = image.shape[:2]
        x = cv2.resize(image, (1024, 768), interpolation=cv2.INTER_LINEAR)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        x = (x - mean) / std
        t = torch.from_numpy(x.transpose(2, 0, 1)[None]).to(self.device)
        with torch.no_grad():
            d = m(t.float())
        d = F.interpolate(d, size=(h, w), mode='bilinear', align_corners=False)
        return d.squeeze().cpu().numpy().astype(np.float32)


def _evict_dense(keep, models):
    """dense 模型一次只留一个：四个 1B 模型同时驻留要 25 GB+，22 GB 卡放不下。"""
    for t in ('seg', 'normal', 'pointmap', 'depth'):
        if t != keep and t in models:
            del models[t]
    torch.cuda.empty_cache()


def _iter_frames(cap, frames):
    """顺序解码：逐帧 set() 会从关键帧重解，慢十倍。"""
    cur = -1
    for fi in frames:
        if fi <= cur:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            cur = fi - 1
        while cur < fi - 1:
            if not cap.grab():
                break
            cur += 1
        ok, img = cap.read()
        cur = fi
        if ok:
            yield fi, img


def _save_dense(task, r, img, fi, out, vw, vh):
    if task == 'seg':
        seg = r.dense_one('seg', img)
        cv2.imwrite(os.path.join(out, 'dense', f'{fi:06d}_seg.png'), seg)
    elif task == 'normal':
        nm = r.dense_one('normal', img)
        np.savez_compressed(os.path.join(out, 'dense', f'{fi:06d}_normal.npz'),
                            **{'arr': cv2.resize(nm, (vw // 2, vh // 2),
                                                interpolation=cv2.INTER_AREA).astype(np.float16)})
    elif task == 'pointmap':
        pm = r.dense_one('pointmap', img)
        np.savez_compressed(os.path.join(out, 'dense', f'{fi:06d}_pointmap.npz'),
                            **{'arr': cv2.resize(pm, (vw // 2, vh // 2),
                                                interpolation=cv2.INTER_AREA).astype(np.float16)})
    else:  # depth
        dep = r.depth_one(img)
        seg = r.dense_one('seg', img)
        d2 = cv2.resize(dep, (vw // 2, vh // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
        m2 = cv2.resize((seg > 0).astype(np.uint8), (vw // 2, vh // 2),
                        interpolation=cv2.INTER_NEAREST) > 0
        d2[~m2] = np.nan
        np.savez_compressed(os.path.join(out, 'dense', f'{fi:06d}_depth.npz'),
                            **{'arr': d2.astype(np.float16)})


def dense_pass(r, jobs, tasks, args):
    """按任务整段跑：seg 跑完所有段 → normal → pointmap → depth。

    每个模型只加载一次（1B 权重读盘要 1–2 分钟），显存也稳。
    """
    dense_tasks = [t for t in tasks if t in ('seg', 'normal', 'pointmap', 'depth')]
    t_all = time.time()
    for task in dense_tasks:
        _evict_dense(task, r.models)
        if task == 'depth':
            r.load('seg')          # 深度只在人身上留值，需要分割掩码
            r.load('depth')
        else:
            r.load(task)
        for job in jobs:
            video, frames, out = job['video'], job['frames'], job['out']
            os.makedirs(os.path.join(out, 'dense'), exist_ok=True)
            cap = open_video(video)
            vw = vh = None
            n = 0
            t0 = time.time()
            for fi, img in _iter_frames(cap, frames):
                if vw is None:
                    vh, vw = img.shape[:2]
                _save_dense(task, r, img, fi, out, vw, vh)
                n += 1
                if n % 20 == 0:
                    print(f'[dense] {task} {os.path.basename(out)} {n}/{len(frames)} '
                          f'{n/max(time.time()-t0,1e-6):.2f} 帧/秒', flush=True)
            cap.release()
            print(f'[dense] {task} {os.path.basename(out)} 完成 {n} 帧，'
                  f'用时 {(time.time()-t0)/60:.1f} 分', flush=True)
        _evict_dense(None, r.models)
    print(f'[dense] 全部完成 {(time.time()-t_all)/60:.1f} 分', flush=True)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument('--video', required=True)
    ap_.add_argument('--out', required=True)
    ap_.add_argument('--frames')
    ap_.add_argument('--frames-csv')
    ap_.add_argument('--t0', type=float)
    ap_.add_argument('--t1', type=float)
    ap_.add_argument('--every', type=int, default=1)
    ap_.add_argument('--dense-every', type=int, default=10)
    ap_.add_argument('--tasks', default='pose,seg,normal,pointmap,depth')
    ap_.add_argument('--size', default='1b')
    ap_.add_argument('--batch', type=int, default=4)
    ap_.add_argument('--halpe-npz')
    ap_.add_argument('--video-id', type=int, default=None)
    ap_.add_argument('--no-viz', action='store_true')
    ap_.add_argument('--dense-jobs', help='JSON: [{video,frames,out},...]，一次加载把多段跑完')
    ap_.add_argument('--dense-pass', action='store_true',
                     help='dense 分任务整段跑（一个模型算完所有帧再换下一个），避免四个大模型同时驻留')
    args = ap_.parse_args()

    tasks = [t for t in args.tasks.split(',') if t]
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, 'dense'), exist_ok=True)
    if not args.no_viz:
        os.makedirs(os.path.join(out, 'viz'), exist_ok=True)

    cap = open_video(args.video)
    if not cap.isOpened():
        raise SystemExit(f'打不开视频：{args.video}')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    rot = rotation_of(args.video)

    # 帧列表
    if args.frames or args.frames_csv:
        frames = parse_frames(args)
    else:
        if args.t0 is None or args.t1 is None:
            raise SystemExit('需要 --frames / --frames-csv 或 --t0 --t1')
        f0 = int(round(args.t0 * fps)); f1 = int(round(args.t1 * fps))
        frames = list(range(f0, f1, max(1, args.every)))

    # 平台骨架
    halpe = None
    halpe_frames = None
    if args.halpe_npz and os.path.isfile(args.halpe_npz):
        z = np.load(args.halpe_npz)
        halpe = z['kpts']; halpe_frames = z['frames']; halpe_scores = z['scores']

    r = Runner(args)
    # 先加载要用的模型（顺序：pose 需要 vis_pose）
    # dense 分任务模式不预加载：四个 1B 模型同时驻留要 21 GB+，会 OOM；
    # dense_pass 里是一个任务一个任务地加载/释放。
    if not (args.dense_jobs or args.dense_pass):
        for t in tasks:
            r.load(t)
    ckpts = dict(r.models.get('ckpt', {}))
    torch.cuda.reset_peak_memory_stats()

    vh = vw = None
    pose_records = {k: [] for k in ('frame_idx', 'kpts', 'scores', 'bbox', 'det_score',
                                    'player_idx', 'player_iou', 'player_src', 'halpe26', 'halpe26_scores')}
    t_start = time.time()

    cur = -1  # 顺序解码位置：逐帧 set() 定位会从关键帧重解，慢十倍
    if args.dense_jobs:
        jobs = json.load(open(args.dense_jobs, encoding='utf-8'))
        dense_pass(r, jobs, tasks, args)
        cap.release()
        return
    if args.dense_pass:
        dense_pass(r, [{'video': args.video, 'frames': frames, 'out': out}], tasks, args)
        cap.release()
        return

    for k, fi in enumerate(frames):
        if fi <= cur:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            cur = fi - 1
        while cur < fi - 1:
            if not cap.grab():
                break
            cur += 1
        ok, img = cap.read()
        cur = fi
        if not ok:
            print(f'[run] 第 {fi} 帧读不出来，跳过', flush=True)
            continue
        if vh is None:
            vh, vw = img.shape[:2]

        # 平台骨架这一帧（取最近帧）
        hk = hs = None
        if halpe is not None:
            j = int(np.argmin(np.abs(halpe_frames - fi)))
            hk = halpe[j]; hs = halpe_scores[j]

        if 'pose' in tasks:
            kps, scs, bboxes = r.pose_one(img)
            names = [np.asarray(x, np.float32) for x in kps]
            scc = [np.asarray(x, np.float32) for x in scs]
            bb = np.asarray(bboxes, np.float32).reshape(-1, 4)
            # 补齐到 4 人
            kp4 = np.full((4, 308, 2), np.nan, np.float32)
            sc4 = np.full((4, 308), np.nan, np.float32)
            bb4 = np.full((4, 4), np.nan, np.float32)
            for i in range(min(4, len(names))):
                kp4[i] = names[i][:308]; sc4[i] = scc[i][:308]; bb4[i] = bb[i]
            # 和平台骨架匹配
            pidx, piou, psrc = -1, 0.0, 'det'
            if hk is not None:
                hb = halpe_bbox(hk, hs)
                if hb is not None and len(bb) > 0:
                    ious = [iou_xyxy(hb, b) for b in bb]
                    best = int(np.argmax(ious))
                    if ious[best] > 0.3:
                        pidx, piou = best, float(ious[best])
                    else:
                        # DETR 漏了这个人：直接用外扩框
                        bb4[3] = hb; kp4[3] = np.nan; sc4[3] = np.nan
                        pidx, piou, psrc = 3, float(ious[best]), 'halpe_box'
            pose_records['frame_idx'].append(fi)
            pose_records['kpts'].append(kp4); pose_records['scores'].append(sc4)
            pose_records['bbox'].append(bb4)
            pose_records['det_score'].append(np.array([1.0]*min(4, len(bb)) + [np.nan]*(4-min(4, len(bb))), np.float32))
            pose_records['player_idx'].append(pidx)
            pose_records['player_iou'].append(piou)
            pose_records['player_src'].append(psrc)
            if pidx >= 0 and hk is not None:
                h26, s26 = halpe_to_308(kp4[pidx], sc4[pidx])
            else:
                h26 = np.full((26, 2), np.nan, np.float32); s26 = np.full(26, np.nan, np.float32)
            pose_records['halpe26'].append(h26); pose_records['halpe26_scores'].append(s26)

        # dense 任务（默认每 10 帧一次）
        seg = normal = pm = dep = None
        do_dense = (k % max(1, args.dense_every) == 0)
        if 'seg' in tasks and do_dense:
            seg = r.dense_one('seg', img)
            cv2.imwrite(os.path.join(out, 'dense', f'{fi:06d}_seg.png'), seg)
        if 'normal' in tasks and do_dense:
            normal = r.dense_one('normal', img)
            np.savez_compressed(os.path.join(out, 'dense', f'{fi:06d}_normal.npz'),
                                **{'arr': cv2.resize(normal, (vw//2, vh//2), interpolation=cv2.INTER_AREA).astype(np.float16)})
        if 'pointmap' in tasks and do_dense:
            pm = r.dense_one('pointmap', img)
            np.savez_compressed(os.path.join(out, 'dense', f'{fi:06d}_pointmap.npz'),
                                **{'arr': cv2.resize(pm, (vw//2, vh//2), interpolation=cv2.INTER_AREA).astype(np.float16)})
        if 'depth' in tasks and do_dense:
            dep = r.depth_one(img)
            if seg is None and 'seg' in tasks:
                seg = r.dense_one('seg', img)
            m = (seg > 0) if seg is not None else np.ones((vh, vw), bool)
            d2 = cv2.resize(dep, (vw//2, vh//2), interpolation=cv2.INTER_AREA).astype(np.float32)
            m2 = cv2.resize(m.astype(np.uint8), (vw//2, vh//2), interpolation=cv2.INTER_NEAREST) > 0
            d2[~m2] = np.nan
            np.savez_compressed(os.path.join(out, 'dense', f'{fi:06d}_depth.npz'),
                                **{'arr': d2.astype(np.float16)})

        # 可视化（本机人工看，AI 不看）
        if not args.no_viz:
            vis = img.copy()
            # 分割彩色
            if seg is not None:
                rng = np.random.default_rng(0)
                pal = rng.integers(40, 255, (64, 3), dtype=np.uint8)
                col = pal[np.clip(seg, 0, 63)]
                vis = cv2.addWeighted(vis, 0.5, col, 0.5, 0)
            # 骨架：Sapiens 实线、Halpe26 虚线
            if 'pose' in tasks and pidx >= 0:
                h26 = pose_records['halpe26'][-1]
                for a, b in [(5,7),(7,9),(6,8),(8,10),(11,13),(13,15),(12,14),(14,16),(5,6),(11,12),(5,11),(6,12)]:
                    if np.isfinite(h26[a]).all() and np.isfinite(h26[b]).all():
                        cv2.line(vis, tuple(h26[a].astype(int)), tuple(h26[b].astype(int)), (0, 255, 255), 1)
            cv2.putText(vis, f'f{fi} t{fi/fps:.2f}s', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            cv2.imwrite(os.path.join(out, 'viz', f'{fi:06d}.jpg'), vis)

        if k % 20 == 0:
            torch.cuda.empty_cache()
        if k % 10 == 0:
            _el = time.time() - t_start
            _rate = (k + 1) / max(_el, 1e-6)
            _eta = (len(frames) - k - 1) / max(_rate, 1e-6)
            print(f'[run] {k+1}/{len(frames)} 帧完成（frame {fi}）{_rate:.2f} 帧/秒 已用 {_el/60:.1f} 分 预计还要 {_eta/60:.1f} 分', flush=True)

    cap.release()

    # 保存 pose308.npz
    if 'pose' in tasks and pose_records['frame_idx']:
        np.savez_compressed(
            os.path.join(out, 'pose308.npz'),
            frame_idx=np.asarray(pose_records['frame_idx'], np.int32),
            t_sec=(np.asarray(pose_records['frame_idx'], np.float32) / fps),
            kpts=np.asarray(pose_records['kpts'], np.float32),
            scores=np.asarray(pose_records['scores'], np.float32),
            bbox=np.asarray(pose_records['bbox'], np.float32),
            det_score=np.asarray(pose_records['det_score'], np.float32),
            player_idx=np.asarray(pose_records['player_idx'], np.int8),
            player_iou=np.asarray(pose_records['player_iou'], np.float32),
            player_src=np.asarray(pose_records['player_src']),
            halpe26=np.asarray(pose_records['halpe26'], np.float32),
            halpe26_scores=np.asarray(pose_records['halpe26_scores'], np.float32),
        )

    # meta.json
    peak = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    meta = {
        'video': os.path.basename(args.video),
        'video_id': args.video_id,
        'width': vw, 'height': vh,
        'fps': fps, 'n_frames_total': n_total,
        'rotation_deg': rot,
        'models': {t: {'file': os.path.basename(ckpts.get(t, '')),
                       'sha256': SHA_MAP.get(os.path.basename(ckpts.get(t, ''))),
                       'size': args.size} for t in tasks},
        'sapiens2_commit': SAPIENS2_COMMIT,
        'tasks': tasks,
        'frames': [int(x) for x in pose_records['frame_idx']] if 'pose' in tasks else [],
        'n_frames_done': len(pose_records['frame_idx']) if 'pose' in tasks else len(frames),
        'batch': args.batch,
        'free_gpu_gb_at_start': r.free_gb,
        'peak_alloc_gb': peak,
        'started': r.started,
        'finished': _dt.datetime.now().isoformat(timespec='seconds'),
        'halpe_npz': args.halpe_npz,
        'keypoint308_names': K308,
        'halpe26_map': {str(k): v for k, v in HALPE26_MAP.items()},
        'n_keypoints': 308,
        'seg_classes': 'Sapiens2 dome29 29 类（0=背景）',
    }
    with open(os.path.join(out, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    readme = f'''# 输出格式说明（sapiens29_run.py 生成）

一条命令：
  python analysis/sapiens29_run.py --video <视频> --out <输出目录> [--frames ... | --t0 --t1 --every N] \
      [--tasks pose,seg,normal,pointmap,depth] [--halpe-npz <平台骨架 npz>] [--no-viz]

## meta.json
视频路径/视频号、宽高（转正后）、fps、旋转角、模型名与文件/sha256/尺寸、代码库提交号
（{SAPIENS2_COMMIT}）、各任务类别表、308 点名字表、Halpe26 映射、batch、开跑时空闲显存、开始和结束时间。

## pose308.npz
| 键 | 形状 | 说明 |
|---|---|---|
| frame_idx | (F,) int32 | 帧号 |
| t_sec | (F,) float32 | 秒 = 帧号 / fps |
| kpts | (F,4,308,2) float32 | 像素 x,y，缺人填 NaN |
| scores | (F,4,308) float32 | 置信度 |
| bbox | (F,4,4) | x1,y1,x2,y2 |
| det_score | (F,4) | 检测分 |
| player_idx | (F,) int8 | 平台追的那个人是第几个，没有 -1 |
| player_iou | (F,) | 与该人的重叠率 |
| player_src | (F,) | det / halpe_box |
| halpe26 | (F,26,2) | 平台那个人按名字映射成 Halpe26 |
| halpe26_scores | (F,26) | 映射后的置信度 |

Halpe26 的 17（头顶）在 Sapiens 308 点里没有对应点，一律 NaN；18 脖子取 neck，19 髋中点取两髋平均。

## dense/
- `<帧号6位>_seg.png`：类别号，单通道 uint8，原尺寸（0=背景，29 类见 meta.json）
- `<帧号6位>_normal.npz`：(H/2,W/2,3) float16 单位向量，键 `arr`
- `<帧号6位>_depth.npz`：(H/2,W/2) float16，只在人身上有值、别处 NaN，键 `arr`
- `<帧号6位>_pointmap.npz`：(H/2,W/2,3) float16，键 `arr`

## 坐标系
全部是"转正以后"那张画面上的像素坐标（手机竖拍按 rotation_deg 转过）。
'''
    with open(os.path.join(out, 'README.md'), 'w', encoding='utf-8') as f:
        f.write(readme)

    print(f'[run] 完成：{len(frames)} 帧，峰值显存 {peak} GB，输出 {out}')


if __name__ == '__main__':
    main()
