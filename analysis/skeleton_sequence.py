#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
骨架序列表示 —— 不再手工设计特征,把整段动作原样交给模型。

动机(用户 2026-08-29 提出):
    "能不能让机器更智能一些,就像人眼能看出一个动作是否标准一样"。
    现在的做法是把一次挥拍压成 15 个人手挑的统计量(肘角均值/极值/幅度…),
    设计不到的信息模型永远看不见。这就是正手攻球与弧圈分不开的原因 ——
    区别在球拍怎么走,而统计量里根本没有"怎么走"这回事。
    实测把轨迹形状补进去,准确率 27.5% → 55.9%(+28 点),证明"多给信息"
    的收益是实打实的。本模块是同一方向更彻底的一步:把 12 个关节点的
    完整时间序列直接交出去,让模型自己学时序结构。

表示方法(每一拍 → 一个 T×J×2 的张量):
    ① 取触球前后 ±0.5s 的关键点序列
    ② 以髋中点为原点、躯干长为单位 —— 消掉人在画面里的位置和机位远近
    ③ 左右规范化 —— **实测有害,默认关闭**。原想着"同一个动作从球台两侧拍
       会镜像,统一朝向能让两边素材互相帮忙",但正手和反手的区别本来就在
       手臂从身体哪一侧过来,镜像等于把这两类对调。关掉后准确率
       80.7% → 88.6%。留着开关是为了让这个结论可复现,不是给人用的。
    ④ 时间轴重采样到固定 T 帧 —— 抹平不同帧率与挥拍快慢

诚实边界:
    我们只有几百拍标注,这个规模**训不动**真正的图网络(ST-GCN 那类),
    它会把训练集背下来。所以这里只负责产出"没有人为压缩的表示",
    下游用什么模型由 test_skeleton_model.py 用实验决定,
    而不是直接上一个撑不住的大模型。

依赖: batch_reference 2026-08-29 起输出的 <名字>_keypoints.npz
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Halpe26 里我们要的 12 个关节(躯干+四肢;脸和脚趾对判技术没用还添噪声)
JOINTS = {
    "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
    "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12,
    "l_knee": 13, "r_knee": 14, "l_ankle": 15, "r_ankle": 16,
}
JOINT_ORDER = [JOINTS[k] for k in
               ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
                "l_wrist", "r_wrist", "l_hip", "r_hip",
                "l_knee", "r_knee", "l_ankle", "r_ankle")]
N_JOINTS = len(JOINT_ORDER)
MIN_SCORE = 0.3
HALF_WIN_S = 0.5
T_RESAMPLE = 16


def load_keypoints(video_dir, name=None):
    """读 <名字>_keypoints.npz → (kpts[N,26,2], scores[N,26], frames[N], fps)。

    没有该文件(2026-08-29 之前分析的视频)返回 None。
    """
    import glob
    if name is None:
        cands = glob.glob(os.path.join(video_dir, "*_keypoints.npz"))
        if not cands:
            return None
        p = cands[0]
    else:
        p = os.path.join(video_dir, f"{name}_keypoints.npz")
        if not os.path.exists(p):
            return None
    try:
        z = np.load(p)
        return (z["kpts"].astype(float), z["scores"].astype(float),
                z["frames"].astype(int), float(z["fps"]))
    except Exception:
        return None


def _clean(seq, scores):
    """低置信度的点置 NaN,再沿时间轴线性插补;整条都缺的关节保留 NaN。"""
    seq = seq.copy()
    seq[scores < MIN_SCORE] = np.nan
    T = seq.shape[0]
    idx = np.arange(T)
    for j in range(seq.shape[1]):
        for c in range(2):
            v = seq[:, j, c]
            ok = ~np.isnan(v)
            if ok.sum() >= 2:
                seq[:, j, c] = np.interp(idx, idx[ok], v[ok])
    return seq


def normalize(seq, canonical_side=False):
    """(T,J,2) 画面坐标 → 归一化坐标。失败返回 None。

    原点=髋中点、尺度=躯干长(肩中点到髋中点),所以输出的单位是"躯干长",
    与机位远近、人高矮无关。y 轴翻号,正数=向上(图像 y 是向下增长的)。
    """
    ls, rs = 0, 1          # JOINT_ORDER 里的下标
    lh, rh = 6, 7
    sh_mid = (seq[:, ls] + seq[:, rs]) / 2.0
    hip_mid = (seq[:, lh] + seq[:, rh]) / 2.0
    torso = np.linalg.norm(sh_mid - hip_mid, axis=1)
    scale = np.nanmedian(torso)
    if not np.isfinite(scale) or scale <= 1e-6:
        return None
    out = (seq - hip_mid[:, None, :]) / scale
    out[..., 1] = -out[..., 1]
    if canonical_side:
        # 【实测有害,默认关闭】按"右肩相对左肩在哪一侧"统一朝向。
        # 本意是消掉机位在球台哪一侧的影响,但它同时抹掉了"手臂从身体
        # 哪一侧过来"——而这正是正手与反手的本质区别。开启后
        # 准确率 88.6% → 80.7%。
        face = np.nanmedian(seq[:, rs, 0] - seq[:, ls, 0])
        if np.isfinite(face) and face < 0:
            out[..., 0] = -out[..., 0]
    return out


def _resample(seq, T=T_RESAMPLE):
    """时间轴重采样到 T 帧(抹平帧率与挥拍快慢差异)。"""
    n = seq.shape[0]
    if n == T:
        return seq
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, T)
    out = np.empty((T,) + seq.shape[1:], dtype=float)
    for j in range(seq.shape[1]):
        for c in range(seq.shape[2]):
            out[:, j, c] = np.interp(dst, src, seq[:, j, c])
    return out


def stroke_tensors(video_dir, contact_times, name=None,
                   half_win_s=HALF_WIN_S, T=T_RESAMPLE,
                   canonical_side=False):
    """每个触球时刻 → 一个 (T,J,2) 张量。缺数据的那拍给 None。

    contact_times: 秒(由角度CSV的腕速峰给出,与现有管线同一套定义)
    返回 [tensor 或 None],长度与 contact_times 一致。
    """
    got = load_keypoints(video_dir, name)
    if got is None:
        return [None] * len(contact_times)
    kpts, scores, frames, fps = got
    sel = kpts[:, JOINT_ORDER, :]
    sel_sc = scores[:, JOINT_ORDER]
    seq = _clean(sel, sel_sc)

    out = []
    hw = half_win_s * fps
    for t in contact_times:
        cf = t * fps
        m = (frames >= cf - hw) & (frames <= cf + hw)
        if m.sum() < 6:
            out.append(None)
            continue
        w = normalize(seq[m], canonical_side)
        if w is None or not np.isfinite(w).all():
            out.append(None)
            continue
        out.append(_resample(w, T))
    return out


def flatten(tensors, T=T_RESAMPLE):
    """[tensor|None] → (n, T*J*2) 矩阵 + 有效掩码。给传统分类器直接用。"""
    n = len(tensors)
    X = np.full((n, T * N_JOINTS * 2), np.nan)
    ok = np.zeros(n, bool)
    for i, t in enumerate(tensors):
        if t is not None:
            X[i] = t.reshape(-1)
            ok[i] = True
    return X, ok


def feature_names(T=T_RESAMPLE):
    names = [k for k in ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
                         "l_wrist", "r_wrist", "l_hip", "r_hip",
                         "l_knee", "r_knee", "l_ankle", "r_ankle")]
    return [f"t{ti:02d}_{j}_{c}" for ti in range(T) for j in names
            for c in ("x", "y")]


def main():
    import glob
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if len(sys.argv) < 2:
        sys.exit("用法: python skeleton_sequence.py <视频分析目录>")
    vd = sys.argv[1]
    got = load_keypoints(vd)
    if got is None:
        sys.exit("[跳过] 该目录没有 *_keypoints.npz。\n"
                 "       用 batch_reference.py --force 重跑该视频即可。")
    kpts, scores, frames, fps = got
    print(f"关键点序列: {kpts.shape[0]} 帧 × {kpts.shape[1]} 点, fps={fps:.0f}")
    print(f"平均置信度: {scores.mean():.2f}, "
          f"低于{MIN_SCORE}的点占 {(scores < MIN_SCORE).mean()*100:.0f}%")

    from compare_to_reference import read_angle_csv, find_contacts, infer_fps
    ac = glob.glob(os.path.join(vd, "*_angles.csv"))
    if not ac:
        return
    cols = read_angle_csv(ac[0])
    f2 = infer_fps(cols)
    times = [c / f2 for c in find_contacts(cols["wrist_speed_px_s"], f2)]
    ts = stroke_tensors(vd, times)
    n_ok = sum(t is not None for t in ts)
    print(f"挥拍 {len(ts)} 拍, 可用张量 {n_ok} 个, "
          f"每拍形状 {T_RESAMPLE}×{N_JOINTS}×2 = "
          f"{T_RESAMPLE*N_JOINTS*2} 个数")
    if n_ok:
        t0 = next(t for t in ts if t is not None)
        print("\n第一拍的右腕轨迹(躯干长为单位, 正y=向上):")
        wr = t0[:, JOINT_ORDER.index(JOINTS["r_wrist"])]
        for i in range(0, T_RESAMPLE, 2):
            print(f"    t={i:2d}  x={wr[i,0]:+.2f}  y={wr[i,1]:+.2f}")


if __name__ == "__main__":
    main()
