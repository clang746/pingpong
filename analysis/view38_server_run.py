# -*- coding: utf-8 -*-
"""任务-038 第 2 步（服务器侧）：给每个场次选中的段补算连续帧 3D（两人）。

放在 /gemini/code/zoo/view38/run38.py 跑。视频已经在服务器数据集
/gemini/data-1/videos/v<id>.mp4，平台 2D 点在 /gemini/data-1/pose/，不用传画面。

用法（在 /gemini/code/4D-Humans 下，用 base 的 python，011/012 同款）：
  REAL_FOCAL 由本脚本按场次传入（内存里改，不落盘）
  python /gemini/code/zoo/view38/run38.py /gemini/code/zoo/view38/selection.json

显存：012 实测峰值 2.98 GB（<8 GB）不套共用锁；每段开跑前查 mem_get_info()，
空闲 < 5 GB 就等 60 秒再试（读数进日志）。
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, "/gemini/code/4D-Humans")
_o = torch.load
def _l(*a, **k):
    k["weights_only"] = False
    return _o(*a, **k)
torch.load = _l

from hmr2.datasets.vitdet_dataset import ViTDetDataset
from hmr2.models import load_hmr2
from hmr2.utils import recursive_to
from hmr2.utils.renderer import cam_crop_to_full

POSE_DIR = "/gemini/data-1/pose"
VID_DIR = "/gemini/data-1/videos"
OUT_DIR = "/gemini/code/zoo/view38/out"
TMP = "/gemini/code/zoo/view38/tmp"
BATCH = 16


def log(*a):
    print(*a, flush=True)


def mem_free_gb():
    free, _total = torch.cuda.mem_get_info()
    return free / 1e9


def wait_gpu(need_gb, tag):
    for i in range(30):
        f = mem_free_gb()
        if f >= need_gb:
            if i:
                log(f"[{tag}] 等了 {i} 轮，现在空闲 {f:.1f} GB")
            return f
        log(f"[{tag}] 空闲 {f:.1f} GB < 需 {need_gb} GB，等 60s（{i+1}/30）")
        time.sleep(60)
    raise SystemExit(f"[{tag}] 等了 30 分钟还不够显存")


def person_box(k, s, m=0.12):
    ok = s > 0.3
    p = k[ok] if ok.sum() >= 4 else k
    if not np.isfinite(p).all():
        return None
    x1, y1, x2, y2 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
    w, h = x2 - x1, y2 - y1
    return [float(x1 - w * m), float(y1 - h * m * 1.5), float(x2 + w * m), float(y2 + h * m * 0.6)]


def build_clip(video_path, s, e, clip_path):
    """把 [s,e] 帧拷成临时小视频（fps 照源），返回帧数。"""
    if os.path.isfile(clip_path):
        cap = cv2.VideoCapture(clip_path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, s)
    vw = None
    wtr = None
    n = 0
    for f in range(s, e + 1):
        ok, img = cap.read()
        if not ok:
            break
        if wtr is None:
            vw = img.shape[1]
            wtr = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, img.shape[0]))
        wtr.write(img)
        n += 1
    cap.release()
    if wtr:
        wtr.release()
    return n


def slice_kp(src_kpts, src_scores, src_frames, s, e):
    """把全视频 2D 点切成 [s,e]（缺帧填 NaN），返回 (kpts,scores,pos) 供 run_batch 用。"""
    idx = {int(f): i for i, f in enumerate(src_frames)}
    T = e - s + 1
    J, S = np.full((T,) + src_kpts.shape[1:], np.nan, np.float32), np.full((T,) + src_scores.shape[1:], np.nan, np.float32)
    for pos, f in enumerate(range(s, e + 1)):
        i = idx.get(f)
        if i is not None:
            J[pos], S[pos] = src_kpts[i], src_scores[i]
    return J, S, np.arange(s, e + 1)


def run_hmr(model, cfg, clip_path, kp, sc, frames, focal, out_path, tag):
    d = dict(kpts=kp, scores=sc, frames=frames)
    cap = cv2.VideoCapture(clip_path)
    imgs = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        imgs.append(img)
    cap.release()
    n = min(len(imgs), len(frames))
    torch.cuda.reset_peak_memory_stats()
    free0 = mem_free_gb()
    J, USED = [], []
    n_nofire = 0
    t0 = time.time()
    for s0 in range(0, n, BATCH):
        chunk = list(range(s0, min(s0 + BATCH, n)))
        samples = []
        for i in chunk:
            bx = person_box(kp[i], sc[i])
            if bx is None:
                samples.append(None)
                continue
            ds = ViTDetDataset(cfg, imgs[i][:, :, ::-1].copy(), np.array([bx], np.float32), train=False)
            samples.append(ds[0])
        good = [(i, sm) for i, sm in zip(chunk, samples) if sm is not None]
        n_nofire += len(chunk) - len(good)
        if not good:
            continue
        b = recursive_to(torch.utils.data.default_collate([sm for _, sm in good]), torch.device("cuda"))
        with torch.no_grad():
            o = model(b)
        ct = cam_crop_to_full(o["pred_cam"], b["box_center"], b["box_size"], b["img_size"],
                              focal if focal else cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * b["img_size"].max())
        for k, (i, _) in enumerate(good):
            J.append((o["pred_keypoints_3d"][k] + ct[k]).cpu().numpy().astype(np.float32))
            USED.append(int(frames[i]))
    el = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    log(f"[{tag}] {len(J)}/{n} 帧 {el:.0f}s {len(J)/max(el,1e-6):.1f} 帧/秒 峰值 {peak:.2f} GB 锁不到 {n_nofire} 空闲起步 {free0:.1f} GB")
    return (np.stack(J).astype(np.float32) if J else None), np.array(USED, int),         dict(n_frames=n, n_nofire=n_nofire, sec=el, fps_run=len(J) / max(el, 1e-6),
             peak_gb=peak, free_gpu_at_start=free0)


def main(sel_path):
    sel = json.load(open(sel_path, encoding="utf-8"))
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)

    model, cfg = load_hmr2()
    model = model.to("cuda").eval()
    log("HMR2 加载完成")

    # 认出每个场次：P0=平台跟踪（keypoints.npz），P1=persons.npz 里重叠最小、段内帧最多的轨迹
    for sk, item in sel.items():
        vid = item["video"]
        jobs = []
        if item["plan"]["mode"] == "segment":
            jobs.append(("main", tuple(item["plan"]["seg"])))
            for ex in item["plan"].get("extras", []):
                jobs.append(("extra_%d" % ex["marks"][0], tuple(ex["seg"])))
        kpz = np.load(os.path.join(POSE_DIR, "v%d_keypoints.npz" % vid))
        p0 = np.load(os.path.join(POSE_DIR, "v%d_persons.npz" % vid), allow_pickle=True)
        kA, sA, fA = kpz["kpts"], kpz["scores"], kpz["frames"].astype(int)

        # 找 P0 对应的轨迹：公共帧平均距离最小
        best_t, best_d = None, 1e18
        for tid in [k[len("kp_"):] for k in p0.files if k.startswith("kp_")]:
            ft = p0["fr_%s" % tid].astype(int)
            common = np.intersect1d(fA, ft)
            if len(common) < 30:
                continue
            ia = {int(f): i for i, f in enumerate(fA)}
            it = {int(f): i for i, f in enumerate(ft)}
            dd = np.linalg.norm(kA[[ia[int(f)] for f in common]] - p0["kp_%s" % tid][[it[int(f)] for f in common]], axis=2)
            v = float(np.nanmean(dd))
            if v < best_d:
                best_d, best_t = v, tid
        log(f"== {sk} v{vid}: P0 轨迹 {best_t}（平均距 {best_d:.1f}px）")

        focal = float(item.get("focal") or 0)
        acc = {0: [[], [], {"n_nofire": 0, "sec": 0.0, "peaks": [], "free": []}],
               1: [[], [], {"n_nofire": 0, "sec": 0.0, "peaks": [], "free": []}]}
        # 先挑 P1（与 P0 距离最大的其它轨迹，段内帧数>=60%）
        uframes = sorted({f for tag, (s, e) in jobs for f in range(s, e + 1)})
        cands = []
        for tid in [k[len("kp_"):] for k in p0.files if k.startswith("kp_")]:
            if tid == best_t:
                continue
            ft = p0["fr_%s" % tid].astype(int)
            inseg = ft[(ft >= uframes[0]) & (ft <= uframes[-1])]
            if len(inseg) < 0.6 * (uframes[-1] - uframes[0] + 1):
                continue
            it = {int(f): i for i, f in enumerate(ft)}
            common = [f for f in uframes if f in it]
            if len(common) < 30:
                continue
            ia = {int(f): i for i, f in enumerate(fA)}
            dd = np.linalg.norm(kA[[ia[f] for f in common]] - p0["kp_%s" % tid][[it[f] for f in common]], axis=2)
            cands.append((float(np.nanmean(dd)), tid, len(inseg)))
        p1_tid = None
        if cands:
            cands.sort(reverse=True)
            _, p1_tid, _n = cands[0]

        # 存两个人的 2D 点（段并集、缺帧 NaN），本机算可见性和 2D 肘角用
        kpA_u, scA_u, frA_u = slice_kp(kA, sA, fA, uframes[0], uframes[-1])
        keep = np.isin(frA_u, uframes)
        np.savez(os.path.join(OUT_DIR, f"v{vid}_p0_kp.npz"),
                 kpts=kpA_u[keep], scores=scA_u[keep], frames=frA_u[keep])
        if p1_tid is not None:
            kpB_u, scB_u, frB_u = slice_kp(p0["kp_%s" % p1_tid], p0["sc_%s" % p1_tid],
                                           p0["fr_%s" % p1_tid].astype(int), uframes[0], uframes[-1])
            keepB = np.isin(frB_u, uframes)
            np.savez(os.path.join(OUT_DIR, f"v{vid}_p1_kp.npz"),
                     kpts=kpB_u[keepB], scores=scB_u[keepB], frames=frB_u[keepB],
                     track_id=p1_tid)
        for tag, (s, e) in jobs:
            free = mem_free_gb()
            if free < 5.0:
                free = wait_gpu(5.0, tag)
            clip = os.path.join(TMP, f"v{vid}_{s}-{e}.mp4")
            n = build_clip(os.path.join(VID_DIR, f"v{vid}.mp4"), s, e, clip)
            # P0
            kpA, scA, fr = slice_kp(kA, sA, fA, s, e)
            Jp, used, mt = run_hmr(model, cfg, clip, kpA, scA, fr, focal, None, f"{sk} {tag} p0")
            if Jp is not None:
                acc[0][0].extend(Jp); acc[0][1].extend(used.tolist())
                acc[0][2]["n_nofire"] += mt["n_nofire"]; acc[0][2]["sec"] += mt["sec"]
                acc[0][2]["peaks"].append(mt["peak_gb"]); acc[0][2]["free"].append(mt["free_gpu_at_start"])
            if p1_tid is not None:
                kpB, scB, fB = p0["kp_%s" % p1_tid], p0["sc_%s" % p1_tid], p0["fr_%s" % p1_tid].astype(int)
                kpB2, scB2, frB2 = slice_kp(kpB, scB, fB, s, e)
                Jp, used, mt = run_hmr(model, cfg, clip, kpB2, scB2, frB2, focal, None, f"{sk} {tag} p1(轨迹{p1_tid})")
                if Jp is not None:
                    acc[1][0].extend(Jp); acc[1][1].extend(used.tolist())
                    acc[1][2]["n_nofire"] += mt["n_nofire"]; acc[1][2]["sec"] += mt["sec"]
                    acc[1][2]["peaks"].append(mt["peak_gb"]); acc[1][2]["free"].append(mt["free_gpu_at_start"])
            else:
                log(f"[{sk} {tag}] 没有第二个人的轨迹，P=1")
            os.remove(clip)

        # 按场次合并落盘（本机拼统一格式用）
        for pid in (0, 1):
            if acc[pid][0]:
                outp = os.path.join(OUT_DIR, f"v{vid}_all_p{pid}.npz")
                np.savez(outp, joints3d=np.stack(acc[pid][0]).astype(np.float32),
                         frames=np.array(acc[pid][1], int),
                         n_nofire=acc[pid][2]["n_nofire"], sec=acc[pid][2]["sec"],
                         peak_gb=max(acc[pid][2]["peaks"]),
                         free_gpu_at_start=min(acc[pid][2]["free"]))
                log(f"[{sk}] 合并 p{pid}: {len(acc[pid][0])} 帧 → {outp}")
    log("ALL38_DONE")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/gemini/code/zoo/view38/selection.json")
