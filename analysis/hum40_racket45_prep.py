# -*- coding: utf-8 -*-
"""任务-045 第 1 步 · 把 racket45 的拍子压成"页面够用"的模板（跟着手一起转，不逐帧塞）。

输入（Claude 的产物，只读）：
  E:\\pingpong_data\\_claude_手部诊断\\racket\\racket45_<段>.npz
    blade (T,36,3) 拍面中面轮廓（相机系，米）、handle (T,2,3) 柄尾/拍肩、normal (T,3) 正手面法向、
    grip_theta (45,) 让位后握拍手指、hand/grip、hand3d_cam (T,21,3)
  E:\\pingpong_data\\_claude_手部诊断\\out\\hand43_<段>.npz（只为拿该段手的大小 mano_scale）

输出：E:\\pingpong_data\\_wb_040\\rack\\<段>.npz
  T (21,3) int16 握拍手模板关节（显示系、腕原点、毫米）
  V (778,3) int16 握拍手模板网格（grip_theta 让位后的手形）
  blade (36,3) float 拍面轮廓、handle8 (8,3) 拍柄方条 8 角、normal (3,) 正手面法向
    —— 都在**手模板坐标系**（= T/V 那一套）、毫米
  stab_mm 拍面点逐帧漂移的中位（验证"拍子真的锁在手上"）
  hand / grip / conf

为什么这样：拍子和手是刚体，页面只要把手模板换成 grip_theta 的手形、把拍子几何存一份在手模板系里，
渲染时用页面已有的 frameRotation(handFrame(T), handFrame(HJ)) 一起转即可，绝不逐帧塞点。

左手：hand43/racket45 的相机系结果已是真实手性；模板系里按任务单把 x 取反、面片顺序渲染时反过来。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

DATA = os.environ.get("PINGPONG_DATA", r"E:\pingpong_data")
RACK_SRC = os.path.join(DATA, "_claude_手部诊断", "racket")
H43_SRC = os.path.join(DATA, "_claude_手部诊断", "out")
DST = os.path.join(DATA, "_wb_040", "rack")

sys.path.insert(0, r"E:\乒乓球动作识别\analysis")          # hand43_mano（只读）
import hand43_mano as HM                                    # noqa: E402

HANDLE_W = 28.0      # 拍柄宽（x，毫米，按标准横板柄）
HANDLE_T = 17.0      # 拍柄厚（z，毫米）


def to_disp(a):
    """相机系 → 页面显示系 (x, z, -y)。"""
    a = np.asarray(a, np.float64)
    return np.stack([a[..., 0], a[..., 2], -a[..., 1]], axis=-1)


def hand_frame(J):
    """和页面 handFrame() 完全一致：rows = (腕→中指根, 食指根→小指根 正交化, 叉积)。"""
    J = np.asarray(J, np.float64)
    e1 = J[9] - J[0]
    e1 = e1 / (np.linalg.norm(e1) + 1e-12)
    e2 = J[5] - J[17]
    e2 = e2 - (e2 @ e1) * e1
    e2 = e2 / (np.linalg.norm(e2) + 1e-12)
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3])          # (3,3) rows


def prep_one(name, mano):
    rp = os.path.join(RACK_SRC, "racket45_%s.npz" % name)
    d = np.load(rp, allow_pickle=True)
    blade_c = np.asarray(d["blade"], np.float64)          # (T,36,3) 相机系
    handle_c = np.asarray(d["handle"], np.float64)        # (T,2,3) 柄尾/拍肩
    normal_c = np.asarray(d["normal"], np.float64)        # (T,3)
    hand = int(d["hand"]); grip = str(d["grip"])
    theta = np.asarray(d["grip_theta"], np.float64)       # (45,)
    hand3d = np.asarray(d["hand3d_cam"], np.float64)      # (T,21,3)
    src = np.asarray(d["src"], np.int8)
    # 该段手的大小（hand43 的 mano_scale，按手别取）
    sc = 1.0
    hp = os.path.join(H43_SRC, "hand43_%s.npz" % name)
    if os.path.exists(hp):
        h = np.load(hp, allow_pickle=True)
        if "mano_scale" in h.files:
            ms = np.asarray(h["mano_scale"], np.float64)
            sc = float(ms[hand]) if ms.size > 1 else float(ms)

    # --- 握拍手模板（grip_theta 让位后的手形），右手约定算，最后左手 x 取反 ---
    if "grip_verts" in d.files and "grip_joints" in d.files:
        # 11-14 负责人加：用户调的标准直板手可能带"掌弓"（小指、无名指掌骨弯），MANO 的 45 维姿态表示不了，
        # racket45 直接存了模板网格（右手约定、腕原点、已按手大小放缩），有就用它
        v = np.asarray(d["grip_verts"], np.float64)
        j = np.asarray(d["grip_joints"], np.float64)
    else:
        Rs = mano.Rs_of(np.eye(3), theta)
        v, j = mano.forward(Rs, scale=sc)                  # 腕原点、相机系（R0=I 即模板朝向）
    Vd = to_disp(v) * 1000.0
    Jd = to_disp(j) * 1000.0
    if hand == 0:                                          # 左手：模板系 x 取反
        Vd[:, 0] *= -1.0
        Jd[:, 0] *= -1.0

    T = hand_frame(Jd)

    # --- 拍子几何：逐帧用「手模板系」表达，再取中位（顺带量漂移=是否真的锁住） ---
    T_len = blade_c.shape[0]
    Jall = to_disp(hand3d) * 1000.0                       # (T,21,3) 显示系 毫米
    blade_d = to_disp(blade_c) * 1000.0
    handle_d = to_disp(handle_c) * 1000.0
    normal_d = to_disp(normal_c)
    if hand == 0:
        Jall[..., 0] *= -1.0
        blade_d[..., 0] *= -1.0
        handle_d[..., 0] *= -1.0
        normal_d[..., 0] *= -1.0

    blade_t, handle_t, normal_t = [], [], []
    for t in range(T_len):
        if not np.isfinite(Jall[t]).all() or not np.isfinite(blade_d[t]).all():
            continue
        F = hand_frame(Jall[t])
        w = Jall[t, 0]
        # p_tpl = T^T F (p - 腕)
        # 列向量：v = T^T F p；行向量写法即 p_row @ F.T @ T
        blade_t.append((blade_d[t] - w) @ F.T @ T)
        handle_t.append((handle_d[t] - w) @ F.T @ T)
        normal_t.append(normal_d[t] @ F.T @ T)
    blade_t = np.asarray(blade_t); handle_t = np.asarray(handle_t); normal_t = np.asarray(normal_t)
    if len(blade_t) < 5:
        raise SystemExit("%s 有效帧太少" % name)
    blade_m = np.median(blade_t, 0)
    handle_m = np.median(handle_t, 0)
    normal_m = np.median(normal_t, 0)
    normal_m /= (np.linalg.norm(normal_m) + 1e-12)
    stab = float(np.median(np.linalg.norm(blade_t - blade_m[None], axis=-1)))

    # --- 拍柄方条 8 角：柄轴 = 柄尾→拍肩，截面宽 28 / 厚 17，厚方向用正手面法向 ---
    butt, shoulder = handle_m[0], handle_m[1]
    ey = shoulder - butt
    L = float(np.linalg.norm(ey))
    ey = ey / (L + 1e-12)
    ez = normal_m - (normal_m @ ey) * ey
    ez /= (np.linalg.norm(ez) + 1e-12)
    ex = np.cross(ey, ez)
    ex /= (np.linalg.norm(ex) + 1e-12)
    corners = []
    for base in (butt, shoulder):                          # 柄尾端 / 拍肩端
        for sx in (-0.5, 0.5):
            for sz in (-0.5, 0.5):
                corners.append(base + ex * (sx * HANDLE_W) + ez * (sz * HANDLE_T))
    corners = np.asarray(corners)

    os.makedirs(DST, exist_ok=True)
    np.savez_compressed(os.path.join(DST, name + ".npz"),
                        T=np.round(Jd, 1).astype(np.float32),
                        V=np.round(Vd, 1).astype(np.float32),
                        blade=np.round(blade_m, 2), handle8=np.round(corners, 2),
                        shoulder=np.round(shoulder, 2), normal=np.round(normal_m, 4),
                        handle_len=np.float32(L), stab_mm=np.float32(stab),
                        hand=np.int8(hand), grip=grip, conf=np.float32(1.0),
                        # 11-13：握法来源与动作判据（Claude 在 racket45 npz 里新增的三项）
                        grip_source=np.str_(str(d["grip_source"]) if "grip_source" in d.files else ""),
                        grip_auto=np.str_(str(d["grip_auto"]) if "grip_auto" in d.files else ""),
                        twist_med=np.float32(float(d["twist_med"]) if "twist_med" in d.files else np.nan),
                        # 11-13 负责人加：动作判据第二条（桡尺偏中位，+ = 往拇指侧）
                        dev_med=np.float32(float(d["dev_med"]) if "dev_med" in d.files else np.nan),
                        src_frac=np.round([(src == 0).mean(), (src == 1).mean(), (src == 2).mean()], 3))
    return dict(name=name, hand=hand, grip=grip,
                grip_source=str(d["grip_source"]) if "grip_source" in d.files else "",
                grip_auto=str(d["grip_auto"]) if "grip_auto" in d.files else "",
                twist=float(d["twist_med"]) if "twist_med" in d.files else float("nan"),
                stab=stab, n=len(blade_t), L=L,
                blade_span=float(np.linalg.norm(blade_m.max(0) - blade_m.min(0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", default=None)
    ap.add_argument("--src", default=None, help="racket45_*.npz 所在目录（默认 Claude 原产物）")
    ap.add_argument("--only", default="", help="只处理名字含这些串的段（逗号分隔）")
    a = ap.parse_args()
    global RACK_SRC
    if a.src:
        RACK_SRC = a.src
    names = sorted(os.path.basename(p)[9:-4] for p in glob.glob(os.path.join(RACK_SRC, "racket45_*.npz")))
    if a.only:
        keys = [k.strip() for k in a.only.split(",") if k.strip()]
        names = [n for n in names if any(k in n for k in keys)]
    if a.one:
        names = [a.one]
    mano = HM.Mano(os.environ.get("HAND43_MANO"))
    rows = []
    for n in names:
        r = prep_one(n, mano)
        rows.append(r)
        print("  %-24s 手=%s %-5s 拍面漂移 %.2f mm（%d 帧）柄长 %.0f mm" % (
            r["name"], "右" if r["hand"] else "左", r["grip"], r["stab"], r["n"], r["L"]), flush=True)
    print("\n13 段：拍面点在手模板系里的逐帧漂移 中位 %.2f mm（越小越说明拍子锁住了）" % (
        np.median([r["stab"] for r in rows])))
    if not a.only and not a.one:
        # 全量才重写 summary.json；--one/--only 只是单段补算，不能把全量摘要覆盖成 1 条
        json.dump([{k: (v if not isinstance(v, float) else round(v, 3)) for k, v in r.items()} for r in rows],
                  open(os.path.join(DST, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
