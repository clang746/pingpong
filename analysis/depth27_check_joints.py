#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检查三：手臂朝镜头时，关节前后顺序和 4D-Humans 对不对得上。

    python analysis/depth27_check_joints.py --model dav2_l
    python analysis/depth27_check_joints.py --model vda_l --clips 14,73

## 原理

这是这次真正要用的东西：深度模型说"手腕比肘离镜头近"，4D-Humans 也这么说吗？
**两边都不是真值**，所以只报一致率，不下"谁对"的结论。

  1. `_wb_011/clips/<id>_kp.npz`：frames、kpts、scores（平台 2D 骨架，Halpe26：
     5 左肩、6 右肩、7 左肘、8 右肘、9 左腕、10 右腕）；
  2. `_wb_011/clips/<id>_3d.npz`：joints3d（原图相机坐标，第 3 列 Z 就是离镜头远近；
     OpenPose BODY_25：2 右肩、3 右肘、4 右腕、5 左肩、6 左肘、7 左腕）；
  3. "手臂朝镜头"：前臂方向和光轴夹角余弦 ≥ 0.7（任务-011 的算法）；
  4. 比较点对：腕-肘、肘-肩（左右手各算）。只算 4D-Humans 认为前后差 ≥ 5 厘米
     的点对，只算 2D 置信度 > 0.3 的点；
  5. 方向：反深度要反过来比（数大的近），米制直接比；
  6. 每个模型报一致率和用了多少对，再按余弦分四档（0–0.3 / 0.3–0.5 / 0.5–0.7 / 0.7–1）。

瞎猜是 50%，明显高于 50%（比如 70% 以上）才说明两边看到的是同一件事。

## 输出

  - `关节一致性_<model>.csv`：每 (段, 手, 点对, 余弦档) 一行
  - `关节一致性_汇总_<model>.csv`：按档合计
"""
import argparse
import csv
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import depth27_run as R       # noqa: E402
import depth27_paths as P     # noqa: E402

BINS = [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0001)]
BIN_NAME = ["0-0.3", "0.3-0.5", "0.5-0.7", "0.7-1"]
# 手 → (2D 肩/肘/腕 Halpe26, 3D 肩/肘/腕 BODY_25)
HANDS = {
    "左": ((5, 7, 9), (5, 6, 7)),
    "右": ((6, 8, 10), (2, 3, 4)),
}


def bin_of(cos):
    for i, (a, b) in enumerate(BINS):
        if a <= cos < b:
            return i
    return None


def load_clips():
    p = os.path.join(P.out_dir(), "clips.csv")
    rows = []
    if os.path.isfile(p):
        with io.open(p, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    return {int(r["id"]): r for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(R.MODELS))
    ap.add_argument("--clips", default="")
    ap.add_argument("--input-size", type=int, default=518)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = a.out or P.out_dir()
    os.makedirs(out, exist_ok=True)

    clips = load_clips()
    ids = sorted(clips) if not a.clips else [int(x) for x in a.clips.split(",")]

    import torch
    if torch.cuda.is_available():
        fb, tb = torch.cuda.mem_get_info()
        print("GPU %s 空闲 %.2f/%.2f GB" % (torch.cuda.get_device_name(0),
                                          fb / 1e9, tb / 1e9))
    fam = R.MODELS[a.model][0]
    model, ckpt, kind, extra = R.build_model(a.model, "cuda")
    print("模型 %s kind=%s  输入尺寸 %d" % (a.model, kind, a.input_size))

    rows = []
    for vid in ids:
        c = clips.get(vid)
        if c is None:
            print("[跳] v%d 不在 clips.csv" % vid)
            continue
        p_kp = os.path.join(P.wb11(), "clips", "%d_kp.npz" % vid)
        p_3d = os.path.join(P.wb11(), "clips", "%d_3d.npz" % vid)
        if not (os.path.isfile(p_kp) and os.path.isfile(p_3d)):
            print("[跳] v%d 缺 kp/3d npz" % vid)
            continue
        kp = np.load(p_kp, allow_pickle=True)
        td = np.load(p_3d, allow_pickle=True)
        frames = np.asarray(kp["frames"]).astype(int)
        kpts, scores = kp["kpts"], kp["scores"]
        j3 = td["joints3d"]
        n = min(len(frames), len(j3))
        if len(frames) != len(j3):
            print("  [注意] v%d kp %d 行 / 3d %d 行，取前 %d 行"
                  % (vid, len(frames), len(j3), n))
        frames, kpts, scores, j3 = frames[:n], kpts[:n], scores[:n], j3[:n]

        # 只跑窗口里的帧（clips.csv 的窗口；窗口外不测）
        ws, we = int(c["win_start"]), int(c["win_end"])
        sel = np.where((frames >= ws) & (frames <= we))[0]
        print("v%d 骨架 %d 帧，窗口内 %d 帧" % (vid, n, len(sel)))

        vp = P.video_path(vid, c["path"])
        if not vp:
            print("[跳] v%d 视频不在" % vid)
            continue
        want = [int(frames[i]) for i in sel]
        fr_list, fps, (h, w), got = R.read_frames(vp, want)
        row_of = {f: i for i, f in enumerate(want)}

        # 深度
        if fam in ("dav2", "dav2m", "depthpro"):
            ds = [np.asarray(model.infer_image(fr.astype(np.float32) / 255.0,
                                               a.input_size), np.float32)
                  for fr in fr_list]
            ds = np.stack(ds)
        else:
            arr = np.stack(fr_list)
            d, _ = model.infer_video_depth(arr, fps, input_size=a.input_size,
                                           device="cuda", fp32=False)
            ds = np.asarray(d, np.float32)

        # 每帧每只手算 3 个关节深度 + 点对
        stats = {}   # (hand, pair, bin) -> [agree, total]
        for fid, di in zip(got, range(len(got))):
            i = row_of[fid]
            k2 = kpts[sel[i]].astype(np.float32)
            s2 = scores[sel[i]].astype(np.float32)
            jd = R.sample_joints(ds[di], k2, s2)
            jj = j3[sel[i]]
            for hand, (h2, h3) in HANDS.items():
                sh2, el2, wr2 = h2
                sh3, el3, wr3 = h3
                # 前臂方向余弦（3D）
                dvec = jj[wr3] - jj[el3]
                nv = float(np.linalg.norm(dvec))
                if nv < 1e-6:
                    continue
                cos = abs(float(dvec[2])) / nv
                b = bin_of(cos)
                if b is None:
                    continue
                for pair, (i2a, i2b, i3a, i3b) in (
                        ("腕-肘", (wr2, el2, wr3, el3)),
                        ("肘-肩", (el2, sh2, el3, sh3))):
                    if s2[i2a] <= 0.3 or s2[i2b] <= 0.3:
                        continue
                    if not (np.isfinite(jd[i2a]) and np.isfinite(jd[i2b])):
                        continue
                    dz = float(jj[i3a][2] - jj[i3b][2])
                    if abs(dz) < 0.05:
                        continue
                    near_3d = dz < 0            # z 小 = 离镜头近
                    if kind == "rel_inverse":
                        near_dm = jd[i2a] > jd[i2b]   # 数大 = 近
                    else:
                        near_dm = jd[i2a] < jd[i2b]
                    key = (hand, pair, b)
                    st = stats.setdefault(key, [0, 0])
                    st[1] += 1
                    if near_3d == near_dm:
                        st[0] += 1

        for (hand, pair, b), (ag, tot) in sorted(stats.items()):
            rows.append(dict(vid=vid, model=a.model, hand=hand, pair=pair,
                             cos_bin=BIN_NAME[b], n=tot, agree=ag,
                             rate=round(ag / tot, 4) if tot else ""))

    # 汇总
    agg = {}
    for r in rows:
        for key in [(r["cos_bin"],), ("ALL",)]:
            k = key + (r["hand"], r["pair"]) if key != ("ALL",) else ("ALL", r["hand"], r["pair"])
            d = agg.setdefault(k, [0, 0])
            d[0] += r["agree"]; d[1] += r["n"]
    agg_rows = []
    for k, (ag, tot) in sorted(agg.items()):
        if k[0] == "ALL":
            agg_rows.append(dict(model=a.model, cos_bin="ALL", hand=k[1], pair=k[2],
                                 n=tot, agree=ag, rate=round(ag / tot, 4) if tot else ""))
    for k, (ag, tot) in sorted(agg.items()):
        if k[0] != "ALL":
            agg_rows.append(dict(model=a.model, cos_bin=k[0], hand=k[1], pair=k[2],
                                 n=tot, agree=ag, rate=round(ag / tot, 4) if tot else ""))

    if rows:
        p = os.path.join(out, "关节一致性_%s.csv" % a.model)
        with io.open(p, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print("写出", p)
        p2 = os.path.join(out, "关节一致性_汇总_%s.csv" % a.model)
        with io.open(p2, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(agg_rows[0]))
            w.writeheader(); w.writerows(agg_rows)
        print("写出", p2)
        tot = sum(r["n"] for r in rows)
        ag = sum(r["agree"] for r in rows)
        print("总体: %d 对，一致 %d，%.1f%%" % (tot, ag, 100.0 * ag / max(tot, 1)))
    else:
        print("[空] 没有可用点对")
    return 0


if __name__ == "__main__":
    sys.exit(main())
