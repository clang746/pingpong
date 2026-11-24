# -*- coding: utf-8 -*-
"""球台外参 + 骨长先验的单目 3D 姿态还原（原型，只读）。

动机：VideoPose3D 黑盒提升已证无效，根因是"全局朝向最不可靠"。这里换路：
1. 球台（已知尺寸 2.74×1.525 的平面矩形）当标定物 → solvePnP 解相机外参 R,t，
   把"朝向 + 尺度"这两个单目最不可靠的量，换成由球台几何**确定性**给出。
2. 每个关键点在画面上是一条射线（缺深度）。用"骨长恒定 + 关节角度范围"
   人体先验，从根节点（髋中点）逐级解深度，还原每个关节的 3D 坐标。

自洽性检查（几何真值，不是分类分数）：
  - 球台四角重投影误差（应 ≈0）
  - 关节角（肘/肩/膝）是否在解剖合理范围
  - 左右骨长是否对称、逐帧是否稳定

只读，不改线上代码。用法：
  python analysis/table_pose3d.py                 # 跑 db 里所有 human 标定
  python analysis/table_pose3d.py --frames 20     # 每个视频看 20 帧
"""
import os
import sys
import argparse
import json

import numpy as np
import cv2
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "backend"))
import table_detect as TD

TABLE_L = TD.TABLE_L   # 2.74 长边（米）
TABLE_W = TD.TABLE_W   # 1.525 短边（米）

# Halpe26 前 17 点 = COCO17（lift3d.check_layout 已验）
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16

# 名义骨长（米，成人均值）—— 可调参数，只接受几何约束校验
BONE = [
    ("hip_mid", "shoulder_mid", 0.52),   # 躯干
    ("shoulder_mid", "l_shoulder", 0.19),
    ("shoulder_mid", "r_shoulder", 0.19),
    ("l_shoulder", "l_elbow", 0.30),     # 上臂
    ("r_shoulder", "r_elbow", 0.30),
    ("l_elbow", "l_wrist", 0.27),        # 前臂
    ("r_elbow", "r_wrist", 0.27),
    ("hip_mid", "l_hip", 0.10),          # 半髋宽
    ("hip_mid", "r_hip", 0.10),
    ("l_hip", "l_knee", 0.44),           # 大腿
    ("r_hip", "r_knee", 0.44),
    ("l_knee", "l_ankle", 0.42),         # 小腿
    ("r_knee", "r_ankle", 0.42),
]

# 根节点（髋中点）相对球台面的高度（米）。人站立打球，髋与球台面大致齐平。
HIP_HEIGHT = 0.15


def _load_calib():
    """从 db 读 src='human' 的球台标定。只读连接。"""
    import sqlite3
    p = os.environ.get("PINGPONG_DB", DATA_ROOT + "/platform\pingpong.db")
    con = sqlite3.connect("file:" + p.replace("\\", "/") + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    out = []
    for r in con.execute("SELECT * FROM table_calib WHERE src='human'"):
        d = dict(r)
        d["corners"] = np.array(json.loads(d["corners"]), float)
        out.append(d)
    con.close()
    return out


def _video_by_id(vid):
    import sqlite3
    p = os.environ.get("PINGPONG_DB", DATA_ROOT + "/platform\pingpong.db")
    con = sqlite3.connect("file:" + p.replace("\\", "/") + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    r = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    con.close()
    return dict(r) if r else None


def intrinsics(corners, W, H, focal_guess=None):
    """球台四角 → 相机内参 K（方像素、主点在画面中心）。

    先用 table_detect.rect_aspect（Zhang & He 2003）反算焦距 f；
    机位接近正对时它会退化（对边平行），退回到 focal_guess（默认画面宽度）。
    焦距是可调参数，真正的校验靠"骨长逐帧恒定"，不靠这里。
    corners 按 [左上,右上,右下,左下] 图像顺序喂给 rect_aspect。
    """
    ys = corners[:, 1]
    xs = corners[:, 0]
    tl = corners[np.lexsort((xs, ys))[0]]          # y 最小（上），x 较小
    tr = corners[np.lexsort((-xs, ys))[0]]         # y 最小，x 较大
    br = corners[np.lexsort((-xs, -ys))[0]]        # y 最大，x 较大
    bl = corners[np.lexsort((xs, -ys))[0]]         # y 最大，x 较小
    quad = np.array([tl, tr, br, bl])
    aspect, f = TD.rect_aspect(quad, W, H)
    if f is not None and 0.3 * W <= f <= 4.0 * W:
        K = np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]], float)
        return K, aspect, "rect_aspect"
    # 退化：焦距反算不出，用假设值
    f = float(focal_guess or W)
    K = np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]], float)
    return K, aspect, "假设f=%d" % int(f)


def extrinsics(corners, K, flip):
    """球台四角 + 内参 → 外参 R, t（球台系 → 相机系）。"""
    if flip:
        dst = np.array([[0, 0], [0, TABLE_W], [TABLE_L, TABLE_W],
                        [TABLE_L, 0]], np.float32)
    else:
        dst = np.array([[0, 0], [TABLE_L, 0], [TABLE_L, TABLE_W],
                        [0, TABLE_W]], np.float32)
    obj = np.hstack([dst, np.zeros((4, 1), np.float32)])   # z=0 台面
    ok, rvec, tvec = cv2.solvePnP(obj, corners.astype(np.float32),
                                  K.astype(np.float64), None)
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.reshape(3)


def reproject_error(corners, K, R, t, flip):
    """把球台四角重投影回像素，算平均误差（应≈0）。"""
    if flip:
        dst = np.array([[0, 0], [0, TABLE_W], [TABLE_L, TABLE_W],
                        [TABLE_L, 0]], np.float32)
    else:
        dst = np.array([[0, 0], [TABLE_L, 0], [TABLE_L, TABLE_W],
                        [0, TABLE_W]], np.float32)
    obj = np.hstack([dst, np.zeros((4, 1), np.float32)])
    img, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K.astype(np.float64), None)
    img = img.reshape(-1, 2)
    return float(np.mean(np.linalg.norm(img - corners, axis=1)))


def node_2d(kpts):
    """17 关键点 + 两个虚拟点（hip_mid, shoulder_mid）的 2D 位置。→ dict"""
    n = {}
    for name, i in [("l_shoulder", L_SHO), ("r_shoulder", R_SHO),
                    ("l_elbow", L_ELB), ("r_elbow", R_ELB),
                    ("l_wrist", L_WRI), ("r_wrist", R_WRI),
                    ("l_hip", L_HIP), ("r_hip", R_HIP),
                    ("l_knee", L_KNE), ("r_knee", R_KNE),
                    ("l_ankle", L_ANK), ("r_ankle", R_ANK)]:
        n[name] = kpts[i]
    n["hip_mid"] = (kpts[L_HIP] + kpts[R_HIP]) / 2.0
    n["shoulder_mid"] = (kpts[L_SHO] + kpts[R_SHO]) / 2.0
    return n


def lift_frame(kpts2d, R, t, K):
    """一帧关键点 → 3D 关节坐标（球台系，米）。失败返回 None。

    kpts2d: (26,2)。缺深度，用骨长先验逐级解。
    """
    Kinv = np.linalg.inv(K)
    nodes = node_2d(kpts2d)

    # 各节点世界系射线方向（单位向量）
    def ray(p2):
        h = np.array([p2[0], p2[1], 1.0])
        d_cam = Kinv @ h                       # 相机系方向（z=1）
        d_w = R.T @ d_cam                      # 世界系方向
        return d_w / np.linalg.norm(d_w)

    d = {name: ray(p2) for name, p2 in nodes.items()}
    # 相机光心在世界系
    p_cam = -R.T @ t

    # 任何关键点 NaN 都会让它的射线无意义
    if any(not np.all(np.isfinite(v)) for v in d.values()):
        return None

    # 根节点（髋中点）深度：用"髋高≈HIP_HEIGHT"锚定
    droot = d["hip_mid"]
    if abs(droot[2]) < 1e-6:
        return None
    t_root = (HIP_HEIGHT - p_cam[2]) / droot[2]
    if t_root <= 0:
        return None
    p3 = {"hip_mid": p_cam + t_root * droot}

    # 逐级解深度：已知父 3D + 子射线 + 骨长 L → 子深度。
    # 名义骨长是"先验下界"，不是精确值：关键点有噪声时，射线与"半径 L 的球面"
    # 可能刚好不相交（最近距离略大于 L）。这时取射线上最近点（t=-b），
    # 让实际骨长略超名义值 —— 是不是真还原对了，交给"骨长逐帧恒定"去验。
    def solve(parent, child, child_dir, L):
        v = p_cam - p3[parent]
        b = float(np.dot(v, child_dir))
        c = float(np.dot(v, v) - L * L)
        disc = b * b - c
        if disc < 0:
            tt = -b                                  # 射线离父节点最近的点
            return tt if tt > 0 else None
        sq = np.sqrt(disc)
        ts = [tt for tt in (-b + sq, -b - sq) if tt > 0]
        if not ts:
            return None
        return min(ts)                               # 取近解

    for parent, child, L in BONE:
        if child not in d:
            continue
        td = solve(parent, child, d[child], L)
        if td is None:
            return None
        p3[child] = p_cam + td * d[child]
    return p3


def orientation_diag(p3):
    """朝向诊断：人站在球台哪一侧、躯干是否竖直、面朝哪个方向。→ 字符串

    球台坐标系：x=长边[0,2.74]，y=短边[0,1.525]，z 向上（台面 z=0）。
    """
    hip = p3["hip_mid"]
    sho = p3["shoulder_mid"]
    trunk = sho - hip
    trunk = trunk / np.linalg.norm(trunk)
    shl = p3["r_shoulder"] - p3["l_shoulder"]     # 左肩→右肩
    shl = shl / np.linalg.norm(shl)
    face = np.cross(trunk, shl)                    # 躯干(上) × 肩线(左→右) = 面朝
    face = face / np.linalg.norm(face)
    return (f"髋={np.round(hip, 2)}  躯干向={np.round(trunk, 2)}  "
            f"面朝向={np.round(face, 2)}")


def draw_views(p3, out_path):
    """画俯视(X-Y) + 侧视(X-Z)两张，球台画成绿框，红箭头=面朝方向。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    edges = [("hip_mid", "shoulder_mid"), ("shoulder_mid", "l_shoulder"),
             ("shoulder_mid", "r_shoulder"), ("l_shoulder", "l_elbow"),
             ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"),
             ("r_elbow", "r_wrist"), ("hip_mid", "l_hip"), ("hip_mid", "r_hip"),
             ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
             ("r_hip", "r_knee"), ("r_knee", "r_ankle")]
    hip = p3["hip_mid"]
    sho = p3["shoulder_mid"]
    trunk = (sho - hip) / np.linalg.norm(sho - hip)
    shl = p3["r_shoulder"] - p3["l_shoulder"]
    shl = shl / np.linalg.norm(shl)
    face = np.cross(trunk, shl)
    face = face / np.linalg.norm(face)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    ax = axes[0]                                   # 俯视 X-Y
    ax.add_patch(plt.Rectangle((0, 0), TABLE_L, TABLE_W, fill=False,
                               ec="green", lw=2))
    for a, b in edges:
        ax.plot([p3[a][0], p3[b][0]], [p3[a][1], p3[b][1]], "o-", ms=3)
    ax.arrow(hip[0], hip[1], face[0] * 0.6, face[1] * 0.6,
             head_width=0.1, color="red", lw=2)
    ax.set_title("俯视 X-Y（绿框=球台，红箭头=面朝）")
    ax.set_aspect("equal")
    ax.set_xlabel("长边 X (m)")
    ax.set_ylabel("短边 Y (m)")

    ax = axes[1]                                   # 侧视 X-Z
    ax.plot([0, TABLE_L], [0, 0], color="green", lw=4)   # 台面
    for a, b in edges:
        ax.plot([p3[a][0], p3[b][0]], [p3[a][2], p3[b][2]], "o-", ms=3)
    ax.set_title("侧视 X-Z（绿线=台面）")
    ax.set_aspect("equal")
    ax.set_xlabel("长边 X (m)")
    ax.set_ylabel("高度 Z (m)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=90)
    plt.close()


def joint_angles(p3):
    """从 3D 关节点算肘/肩/膝角（度）。缺哪个返回 NaN。"""
    def ang(a, b, c):
        if any(k not in p3 for k in (a, b, c)):
            return float("nan")
        v1 = p3[a] - p3[b]
        v2 = p3[c] - p3[b]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            return float("nan")
        return float(np.degrees(np.arccos(np.clip(
            np.dot(v1, v2) / (n1 * n2), -1, 1))))

    return {
        "r_elbow": ang("r_shoulder", "r_elbow", "r_wrist"),
        "l_elbow": ang("l_shoulder", "l_elbow", "l_wrist"),
        "r_shoulder": ang("r_hip", "r_shoulder", "r_elbow"),
        "l_shoulder": ang("l_hip", "l_shoulder", "l_elbow"),
        "r_knee": ang("r_hip", "r_knee", "r_ankle"),
        "l_knee": ang("l_hip", "l_knee", "l_ankle"),
    }


def bone_lengths(p3):
    """还原出的各段实际骨长（用于查"左右对称 / 逐帧稳定"）。"""
    out = {}
    for a, b, _ in BONE:
        if a in p3 and b in p3:
            out[f"{a}-{b}"] = float(np.linalg.norm(p3[b] - p3[a]))
    return out


def run_video(calib, nframes, focal=None, draw=None):
    v = _video_by_id(calib["ref_video_id"])
    if not v:
        print("  无 ref_video:", calib["ref_video_id"])
        return
    wd = v.get("work_dir")
    if not wd or not os.path.isdir(wd):
        print("  work_dir 不存在")
        return
    npz = [f for f in os.listdir(wd) if f.endswith("_keypoints.npz")]
    if not npz:
        print("  无 keypoints.npz")
        return
    z = np.load(os.path.join(wd, npz[0]))
    kpts = z["kpts"]                     # (T, 26, 2)
    W, H = v.get("width") or 1280, v.get("height") or 720
    corners = calib["corners"]
    flip = bool(calib["flip"])

    print(f"\n=== {v['orig_name']}  {W}x{H}  flip={flip} ===")

    K, aspect, src = intrinsics(corners, W, H, focal_guess=focal)
    print(f"  焦距来源: {src}  f={K[0,0]:.0f}px  "
          f"反算长宽比={aspect if aspect else '退化'} "
          f"(球台真实 {TABLE_L/TABLE_W:.3f})")

    R, t = extrinsics(corners, K, flip)
    err = reproject_error(corners, K, R, t, flip)
    print(f"  球台四角重投影误差 = {err:.3f}px  (应≈0)")
    print(f"  相机光心(世界系,米) = {(-R.T@t).round(3)}")

    # 采样几帧做还原
    T = len(kpts)
    idx = np.linspace(0, T - 1, min(nframes, T)).astype(int)
    n_ok = 0
    angle_bad = 0
    bones_over_frames = {f"{a}-{b}": [] for a, b, _ in BONE}
    for i in idx:
        p3 = lift_frame(kpts[i], R, t, K)
        if p3 is None:
            continue
        n_ok += 1
        a = joint_angles(p3)
        # 解剖合理性：肘/肩/膝都该在 [25, 185] 度（不反折、不过分）
        if not all((25 <= a[k] <= 185) for k in a if np.isfinite(a[k])):
            angle_bad += 1
        bl = bone_lengths(p3)
        for k in bones_over_frames:
            if k in bl:
                bones_over_frames[k].append(bl[k])
        if i == idx[0]:
            print(f"  帧{i}: 肘 R={a['r_elbow']:.0f}° L={a['l_elbow']:.0f}°  "
                  f"肩 R={a['r_shoulder']:.0f}° 膝 R={a['r_knee']:.0f}°")
            print(f"        {orientation_diag(p3)}")
            bl = bone_lengths(p3)
            print(f"        骨长(米) 上臂L/R={bl['l_shoulder-l_elbow']:.3f}/"
                  f"{bl['r_shoulder-r_elbow']:.3f}  "
                  f"前臂L/R={bl['l_elbow-l_wrist']:.3f}/{bl['r_elbow-r_wrist']:.3f}")
            if draw:
                draw_views(p3, draw)
                print(f"        已画俯视/侧视图: {draw}")
    print(f"  还原成功 {n_ok}/{len(idx)} 帧；关节角超出[25,185]°的 {angle_bad} 帧")

    # 骨长逐帧恒定：这是核心自洽性指标（同一段骨，逐帧算出来应稳定）
    print("  各段骨长逐帧变异系数(越小越恒定,>5%说明还原不稳):")
    cvs = []
    for k in BONE:
        name = f"{k[0]}-{k[1]}"
        vals = bones_over_frames[name]
        if len(vals) >= 3:
            m = float(np.mean(vals))
            cv = float(np.std(vals)) / m * 100 if m > 0 else float("nan")
            cvs.append(cv)
            flag = "  <-- 不稳" if cv > 5 else ""
            print(f"    {name:<24} 均值 {m:.3f}m  CV {cv:.1f}%{flag}")
    if cvs:
        avg_cv = float(np.mean(cvs))
        max_cv = float(np.max(cvs))
        print(f"  [汇总] f={K[0,0]:.0f} 重投影={err:.2f}px 平均骨长CV={avg_cv:.1f}% "
              f"最大CV={max_cv:.1f}% 角度bad={angle_bad}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--focal", type=float, default=None,
                    help="手动指定焦距（像素）。默认先用 rect_aspect 反算，退化时用画面宽度")
    ap.add_argument("--draw", type=str, default=None,
                    help="把第一帧的俯视/侧视图存成 png 路径")
    args = ap.parse_args()
    cals = _load_calib()
    if not cals:
        print("库里没有 src='human' 的球台标定。")
        return
    print(f"共 {len(cals)} 条 human 标定")
    for c in cals:
        run_video(c, args.frames, focal=args.focal, draw=args.draw)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
