# -*- coding: utf-8 -*-
"""任务-038 第 2 步补：只算第二个人（P1）。

主跑（view38_server_run.py）已经把 P0 全算完。P1 的判定不能用「离 P0 最远」
——那会挑到观众。用几何判据：**对手站在球台中心线的另一侧**。
把球台中心点（PnP 物体坐标）逐帧投到画面上，比较每个人 2D 中位 x 在中心线哪一边。

候选条件：不是 P0 的轨迹；段并集内帧数 >= max(20, 并集的 15%)；上半身平均置信度 >= 0.4。
同侧没有候选时，退回「段内帧数最多的非 P0 轨迹」并在日志里写明（结果文件照实记）。

用法（在 /gemini/code/4D-Humans 下）：
  PYTHONPATH=/gemini/code/4D-Humans/_stubs python /gemini/code/zoo/view38/view38_server_p1.py \
      /gemini/code/zoo/view38/selection.json
"""
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/gemini/code/4D-Humans")
sys.path.insert(0, "/gemini/code/zoo/view38")
_o = torch.load
def _l(*a, **k):
    k["weights_only"] = False
    return _o(*a, **k)
torch.load = _l

import view38_server_run as V38  # noqa: E402  （复用 build_clip / slice_kp / run_hmr / wait_gpu）
from hmr2.models import load_hmr2  # noqa: E402

POSE = "/gemini/data-1/pose"
VID = "/gemini/data-1/videos"
OUT_DIR = "/gemini/code/zoo/view38/out"
TL, TW = 2.74, 1.525


def log(*a):
    print(*a, flush=True)


def main(sel_path):
    sel = json.load(open(sel_path, encoding="utf-8"))
    model, cfg = load_hmr2()
    model = model.to("cuda").eval()
    log("HMR2 加载完成")

    for sk, item in sel.items():
        vid = item["video"]
        jobs = []
        if item["plan"]["mode"] == "segment":
            jobs.append(tuple(item["plan"]["seg"]))
            for ex in item["plan"].get("extras", []):
                jobs.append(tuple(ex["seg"]))
        uframes = sorted({f for s, e in jobs for f in range(s, e + 1)})
        u0, u1 = uframes[0], uframes[-1]
        n_u = len(uframes)

        W, H = item.get("size") or [1280, 720]
        focal = float(item.get("focal") or 0)
        # 物体坐标里球台中心（手性按 selection 的 pnp —— 这里从 session_pnp 读）
        p0z = json.load(open("/gemini/code/zoo/view38/session_pnp_p.json", encoding="utf-8"))[sk]
        e1, e2 = (TL, TW) if p0z["long01"] else (TW, TL)
        sgn = p0z["handed"]
        center_obj = np.array([[e1 / 2.0, sgn * e2 / 2.0, 0.0]], dtype=np.float64)
        R, t = np.array(p0z["R"], dtype=np.float64), np.array(p0z["t"], dtype=np.float64)
        K = np.array([[focal, 0, W / 2.0], [0, focal, H / 2.0], [0, 0, 1.0]], dtype=np.float64)
        import cv2 as _cv
        uv, _ = _cv.projectPoints(center_obj, _cv.Rodrigues(R)[0].astype(np.float64),
                                  t.reshape(3, 1).astype(np.float64), K, None)
        cx = float(uv[0, 0, 0])

        kpz = np.load(f"{POSE}/v{vid}_keypoints.npz")
        p0 = np.load(f"{POSE}/v{vid}_persons.npz", allow_pickle=True)
        kA, sA, fA = kpz["kpts"], kpz["scores"], kpz["frames"].astype(int)
        ia = {int(f): i for i, f in enumerate(fA)}

        # P0 是哪条轨迹（公共帧距离最小）
        best_t, best_d = None, 1e18
        for tid in [k[3:] for k in p0.files if k.startswith("kp_")]:
            ft = p0["fr_%s" % tid].astype(int)
            it = {int(f): i for i, f in enumerate(ft)}
            common = [f for f in uframes if f in it and f in ia]
            if len(common) < 30:
                continue
            dd = np.linalg.norm(
                np.stack([kA[ia[f]] for f in common]) -
                np.stack([p0["kp_%s" % tid][it[f]] for f in common]), axis=2)
            d = float(np.nanmean(dd))
            if d < best_d:
                best_d, best_t = d, tid
        log(f"== {sk} v{vid}: P0 轨迹 {best_t}（{best_d:.1f}px）；中心线 x={cx:.0f}")

        p0_x = float(np.median([kA[ia[f]][0] for f in uframes if f in ia]))
        side0 = p0_x - cx

        cands = []
        for tid in [k[3:] for k in p0.files if k.startswith("kp_")]:
            if tid == best_t:
                continue
            ft = p0["fr_%s" % tid].astype(int)
            inseg = ft[(ft >= u0) & (ft <= u1)]
            if len(inseg) < max(20, 0.15 * n_u):
                continue
            it = {int(f): i for i, f in enumerate(ft)}
            common = [f for f in inseg if f in ia]
            if len(common) < 20:
                continue
            kpc = p0["kp_%s" % tid]
            scc = p0["sc_%s" % tid]
            up = scc[:, [0, 5, 6, 7, 8]]  # 鼻+两肩两肘
            upconf = float(np.nanmean(up >= 0.4))
            xs = [kpc[it[f]][0] for f in common]
            side = float(np.median(xs)) - cx
            opp = (side * side0) < 0
            cands.append(dict(tid=tid, n=len(inseg), opp=opp, upconf=upconf,
                              x=float(np.median(xs)), d=float(np.linalg.norm(
                                  np.stack([kA[ia[f]] for f in common[:50]]) -
                                  np.stack([kpc[it[f]] for f in common[:50]]), axis=2).mean())))
        good = [c for c in cands if c["opp"] and c["upconf"] >= 0.4]
        note = "中心线另一侧"
        if not good:
            good = sorted(cands, key=lambda c: -c["n"])[:1]
            note = "同侧/判不出（退回：段内帧数最多）"
        good.sort(key=lambda c: -c["n"])
        if not good:
            log(f"[{sk}] 没有任何第二轨迹，P=1")
            continue
        c = good[0]
        p1_tid = c["tid"]
        log(f"[{sk}] P1=轨迹{p1_tid}（{note}；段内 {c['n']} 帧，与P0距 {c['d']:.0f}px）")

        acc = [[], [], {"n_nofire": 0, "sec": 0.0, "peaks": [], "free": []}]
        for ji, (s, e) in enumerate(jobs):
            tag = f"seg{ji}"
            V38.wait_gpu(5.0, f"{sk} {tag} p1")
            clip = os.path.join(V38.TMP, f"v{vid}_{s}-{e}.mp4")
            n = V38.build_clip(os.path.join(VID, f"v{vid}.mp4"), s, e, clip)
            kpB, scB, fB = p0["kp_%s" % p1_tid], p0["sc_%s" % p1_tid], p0["fr_%s" % p1_tid].astype(int)
            kpB2, scB2, frB2 = V38.slice_kp(kpB, scB, fB, s, e)
            Jp, used, mt = V38.run_hmr(model, cfg, clip, kpB2, scB2, frB2, focal, None,
                                       f"{sk} {tag} p1")
            if Jp is not None:
                acc[0].extend(Jp); acc[1].extend(used.tolist())
                acc[2]["n_nofire"] += mt["n_nofire"]; acc[2]["sec"] += mt["sec"]
                acc[2]["peaks"].append(mt["peak_gb"]); acc[2]["free"].append(mt["free_gpu_at_start"])
            os.remove(clip)
        if acc[0]:
            outp = os.path.join(OUT_DIR, f"v{vid}_all_p1.npz")
            np.savez(outp, joints3d=np.stack(acc[0]).astype(np.float32),
                     frames=np.array(acc[1], int),
                     track_id=p1_tid,
                     n_nofire=acc[2]["n_nofire"], sec=acc[2]["sec"],
                     peak_gb=max(acc[2]["peaks"]),
                     free_gpu_at_start=min(acc[2]["free"]))
            log(f"[{sk}] 合并 p1: {len(acc[0])} 帧 → {outp}")
    log("ALL38_P1_DONE")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/gemini/code/zoo/view38/selection.json")
