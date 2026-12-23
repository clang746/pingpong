# -*- coding: utf-8 -*-
"""hum40_exam_dexycb_prep · 任务-043 第 4 步：DexYCB 有真值考试的数据准备（labels 版）。

在 ks2 服务器跑（hamer env 的 numpy+cv2，不 import torch 不触发 bootstrap）：
  /gemini/code/envs/hamer/bin/python hum40_exam_dexycb_prep.py --run \
      --work /gemini/code/zoo/exam44/dexycb/20200709-subject-01 \
      --cal /gemini/code/zoo/exam44/calibration --out /gemini/code/zoo/exam44/prep

口径（用户 11-12 拍板，Claude 已核 456 样本）：
  - 真值用每个相机目录下的 labels_%06d.npz：joint_3d (1,21,3) 该相机系米制 21 点
    （顺序与我们一致）、joint_2d (1,21,2) 像素、pose_m (1,51) 该相机系 MANO 参数；
  - **序列级 pose.npz（统一世界系）不用**；
  - 手长 2D 中位 99 px（63–138），**原生就是我们的手大小，不做四档缩放**；
  - 变体只做两种：fast（隔 FAST_STEP 帧重排，真值转角 ×FAST_STEP）+ blur（15×15 高斯）；
  - 真值朝向 = joint_3d 过 hand43_mano.Mano.ik 取掌部朝向（R0_gt）；
  - 推理输入：按 joint_2d 真值框外扩裁剪（rescale 1.5），框=裁剪图整图（喂 HaMeR/SAM）。

产物（--out 下）：crops/<seq>__<hand>/<stem>_{orig,blur,fast}.jpg、manifest.json、gt.npz。
无手帧（joint_3d 全 -1 / joint_2d 全 -1）跳过。
"""

import argparse
import glob
import io
import json
import os
import re
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
try:
    import hand43_mano as HM  # noqa: E402
except ImportError:
    HM = None
try:
    import cv2  # noqa: E402
except ImportError:
    cv2 = None

FAST_STEP = 4
J_WRIST, J_MID_MCP = 0, 9
CAM0 = "836212060125"          # color-0（手可见）
RESCALE = 1.5                  # 真值框外扩倍数


def ik_R0(mano, J):
    """21 点（米，相机系）→ 掌部朝向 R0（模板→相机）。失败 NaN。"""
    try:
        Rs, _ = mano.ik(np.asarray(J, float))
        return Rs[0]
    except Exception:
        return np.full((3, 3), np.nan)


def run_prep(a, mano):
    import cv2
    os.makedirs(a.out, exist_ok=True)
    vdir = os.path.join(a.out, "crops")
    os.makedirs(vdir, exist_ok=True)
    seqs = sorted(d for d in os.listdir(a.work)
                  if os.path.isdir(os.path.join(a.work, d)) and d[0] == "2")[: a.max_seq]
    rows = []
    for s in seqs:
        cam_dir = os.path.join(a.work, s, CAM0)
        n_lab = len(glob.glob(os.path.join(cam_dir, "labels_*.npz")))
        print("  %s: labels %d 个" % (s, n_lab))
        seg = "%s__right" % s
        sdir = os.path.join(vdir, seg)
        os.makedirs(sdir, exist_ok=True)
        kept = 0
        # 第一遍：收有效帧（labels + color 都在、有手）
        frames = []
        for i in range(n_lab):
            lp = os.path.join(cam_dir, "labels_%06d.npz" % i)
            ip = os.path.join(cam_dir, "color_%06d.jpg" % i)
            if not (os.path.exists(lp) and os.path.exists(ip)):
                continue
            d = np.load(lp)
            J3 = d["joint_3d"][0]                                # (21,3)
            J2 = d["joint_2d"][0]                                # (21,2)
            if J3.min() < -1e8 or J2.min() < -1e8 or np.allclose(J3, 0):
                continue                                          # 无手帧
            frames.append((i, J3, J2, ip))
        for i, J3, J2, ip in frames:
            img = cv2.imread(ip)
            H, W = img.shape[:2]
            x0, y0 = J2.min(0); x1, y1 = J2.max(0)
            bw, bh = x1 - x0, y1 - y0
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            half = max(bw, bh) * RESCALE / 2
            bx0, by0 = int(max(0, cx - half)), int(max(0, cy - half))
            bx1, by1 = int(min(W, cx + half)), int(min(H, cy + half))
            if bx1 - bx0 < 40 or by1 - by0 < 40:
                continue
            crop = img[by0:by1, bx0:bx1].copy()
            R0 = ik_R0(mano, J3)
            if not np.isfinite(R0).all():
                continue
            hand_px = float(np.linalg.norm(J2[9] - J2[0]))
            kept += 1
            rows.append(dict(seq=s, frame=i, hand="right", hand_px=hand_px,
                             img=os.path.join(dep_dir_name(cam_dir), "color_%06d.jpg" % i),
                             box=[bx0, by0, bx1, by1],
                             joints=J3.tolist(), uv=J2.tolist(),
                             R0_gt=R0.tolist()))
            stem = "%s_f%06d" % (seg, i)
            cv2.imwrite(os.path.join(sdir, stem + "_orig.jpg"), crop)
            cv2.imwrite(os.path.join(sdir, stem + "_blur.jpg"),
                        cv2.GaussianBlur(crop, (15, 15), 4.0))
        # fast：隔 FAST_STEP 取 orig 的复制（图像同 orig；评分按 fast 组算相邻帧转角 ×FAST_STEP）
        rows_s = sorted([r for r in rows if r["seq"] == s], key=lambda r: r["frame"])
        for r in rows_s[::FAST_STEP]:
            stem = "%s_f%06d" % (seg, r["frame"])
            src = os.path.join(sdir, stem + "_orig.jpg")
            if os.path.exists(src):
                cv2.imwrite(os.path.join(sdir, stem + "_fast.jpg"), cv2.imread(src))
        print("  %s: 保留 %d 帧" % (s, kept))
    manifest = dict(fast_step=FAST_STEP, rescale=RESCALE, entries=rows,
                    note="真值框裁剪（joint_2d 外扩 %.1f）；手长原生不缩放" % RESCALE)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8"))
    N = len(rows)
    gt = dict(joints=np.zeros((N, 21, 3), np.float32), uv=np.zeros((N, 21, 2), np.float32),
              R0_gt=np.zeros((N, 3, 3), np.float32), hand_px=np.zeros(N, np.float32),
              seq=np.zeros(N, object), frame=np.zeros(N, np.int64), hand=np.zeros(N, object),
              img=np.zeros(N, object), box=np.zeros((N, 4), np.float32))
    for i, r in enumerate(rows):
        gt["joints"][i] = r["joints"]; gt["uv"][i] = r["uv"]
        gt["R0_gt"][i] = r["R0_gt"]; gt["hand_px"][i] = r["hand_px"]
        gt["seq"][i] = r["seq"]; gt["frame"][i] = r["frame"]; gt["hand"][i] = r["hand"]
        gt["img"][i] = r["img"]; gt["box"][i] = r["box"]
    np.savez_compressed(os.path.join(a.out, "gt.npz"), **gt)
    print("PREP_OK %d 帧，变体图在 %s" % (N, vdir))


def dep_dir_name(cam_dir):
    """原始 color 路径（相对服务器根）。"""
    return cam_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--work", required=True)
    ap.add_argument("--cal", default="")
    ap.add_argument("--max-seq", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mano = HM.Mano(os.environ.get("HAND43_MANO"))
    return run_prep(a, mano)


if __name__ == "__main__":
    main()
