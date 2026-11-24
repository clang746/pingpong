#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任务-032 · 第 4 步：把各方案的 3D 结果做成一个能逐帧看的对比网页。

为什么是网页而不是一堆图
------------------------
任务单第 5 步要「等用户看图」。静态图只能看几个瞬间，而「人做得准不准」
恰恰要看连续帧里的手脚有没有跳、有没有反关节、深度有没有突然翻面。
所以做成一个能拖时间轴、能切方案、能三视图同看的小页面，用户自己翻。

页面内容
--------
- 左：2D 面板，画平台骨架 kp2d（Halpe26 前 17 点）与人框，和模型看到的输入一致
- 右上：三视图（正视 X-Y / 侧视 Z-Y / 俯视 X-Z），同一帧同时看
- 右下：指标卡（重投影、IoU、身高、骨长CV、着地离散、焦距来源）
- 顶部：片段选择 + 方案切换 + 播放

所有数据内嵌成一个 JSON，不依赖网络，直接双击能开。

用法
----
  python hum32_view.py --npz-dir E:/pingpong_data/_wb_032/npz --out 任务032-对比.html
  python hum32_view.py --self-test
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

import hum40_contact as C

COCO17 = ["nose", "l_eye", "r_eye", "l_ear", "r_ear",
          "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip",
          "l_knee", "r_knee", "l_ankle", "r_ankle"]

BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


_CFG = C.load_cfg()

# 任务-043 第 1 步：Claude 的 hand43 产物经 hum40_hand43_prep.py 压成紧凑包后放这里。
# 只在本目录、只按段名同名匹配，不改动 040 的任何既有产物。
H43_DIR = os.path.join(os.environ.get("PINGPONG_DATA", r"E:\pingpong_data"),
                       "_wb_040", "h43")

# 任务-045：racket45 的拍子模板（hum40_racket45_prep.py 产出，手模板系里一份）
RACK_DIR = os.path.join(os.environ.get("PINGPONG_DATA", r"E:\pingpong_data"),
                        "_wb_040", "rack")
# 握法唯一配置（Claude 11-13 建）：source=用户确认 的优先于程序自动判断。
# 页面不再写死任何握法，全部从 _wb_040/rack/*.npz（由 racket45 npz 带过来）读：
#   grip=最终采用、grip_source=来源、grip_auto=动作判据（前臂旋后）、twist_med=旋后中位
GRIP_CFG = os.path.join(os.environ.get("PINGPONG_DATA", r"E://pingpong_data"),
                        "_claude_手部诊断", "grip_truth.json")


def load_grip_cfg():
    """{视频: {hand, grip, source}}；读不到就返回空（页面只有 npz 里的 grip 可用）。"""
    try:
        with open(GRIP_CFG, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return {}
    return {k: v for k, v in d.items() if isinstance(v, dict) and "grip" in v}
# 负责人反馈跟踪质量差的段（只做页面提示，不改几何）
RACKET_WARN = {
    "v66": "负责人反馈：此段右手跟踪抖动较大，拍子会跟着抖",
}

HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
              (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]


def _nan_none(a):
    """(N,2,21,3) → 嵌套 list，NaN → None（JSON 不支持 NaN 字面量）。"""
    out = []
    for fr in a:                                  # (2,21,3)
        hands = []
        for hand in fr:
            pts = []
            for pt in hand:
                pts.append([None if not np.isfinite(v) else round(float(v), 4) for v in pt])
            hands.append(pts)
        out.append(hands)
    return out


def load_item(path, hand_dir=None):
    """读一个 npz，压成前端够用的最小结构（3 位小数，够看不够撑）。"""
    d = np.load(path, allow_pickle=True)
    st = {}
    if "settings" in d:
        try:
            st = json.loads(str(d["settings"]))
        except Exception:
            st = {}
    j = np.asarray(d["joints_cam"], dtype=np.float64)
    # 统一到「z 向上」的右手系，和 _wb_011/对照/3D查看.html 完全一致：
    #   (X, Y, Z) = (x_cam, z_cam, -y_cam)
    # 相机系是 x 右 / y 下 / z 前；Z=-y 让头在上，X×Y=-y=Z 仍是右手系。
    # 早先我改成 y 向上却没同步改 makeBasis 里的退化判断（原版判 f[2]），
    # 结果俯仰接近竖直时基向量会算歪——这就是「拖动时感觉怪」的原因。
    jz = np.stack([j[..., 0], j[..., 2], -j[..., 1]], axis=-1)
    flat = jz.reshape(-1, 3)
    okp = np.isfinite(flat).all(1)
    if okp.any():
        p_ok = flat[okp]
        lo, hi = p_ok.min(0), p_ok.max(0)
        center = (lo + hi) / 2.0
        radius = float(np.linalg.norm(p_ok - center, axis=1).max())
    else:
        center, radius = np.zeros(3), 1.0

    item = {
        "name": os.path.basename(path).replace(".npz", ""),
        "method": str(d["method"]) if "method" in d else "",
        "video_id": st.get("video_id"), "start": st.get("start"), "end": st.get("end"),
        "track_id": int(d["track_id"]) if "track_id" in d else None,
        "focal": st.get("focal"), "focal_source": st.get("focal_source"),
        "focal_note": st.get("focal_note", ""),
        "session_key": st.get("session_key", ""),
        "width": st.get("width"), "height": st.get("height"),
        "person_confidence": st.get("person_confidence"),
        "votes": st.get("votes"),
        "frames": int(j.shape[0]),
        "fps": float(d["fps"]) if "fps" in d.files else 30.0,
        "first_frame": int(d["frames"][0]) if "frames" in d else 0,
        "j": np.round(jz, 3).tolist(),
        # 包围球：前端按它自动取景，保证人正好填满画面
        "center": [round(float(v), 3) for v in center],
        "radius": round(float(radius), 3),
        # 地板网格的高度：用这段里最低的关节点，网格就画在脚下
        "ground_z": round(float(np.nanmin(flat[okp][:, 2])) if okp.any() else 0.0, 3),
    }
    if "kp2d" in d:
        kp = np.asarray(d["kp2d"], dtype=np.float64)
        item["kp"] = np.round(kp, 1).tolist()
        # 本段下肢有没有真的入镜（膝/踝在画面内且置信达标）。
        # 没入镜的段，踝点 2D 是模型沿腿外推的，脚的任何「离地/穿地」读数都不可信。
        try:
            vis = C.leg_visibility(kp, st.get("width"), st.get("height"), _CFG)
            item["leg_vis"] = vis["ratio"]
            item["leg_ok"] = vis["ok"]
            item["leg_knee_v"] = vis["knee_v_med"]
            item["leg_ankle_v"] = vis["ankle_v_med"]
        except Exception:
            item["leg_ok"] = True
    if "bbx_xyxy" in d:
        item["bbx"] = np.round(np.asarray(d["bbx_xyxy"], dtype=np.float64), 1).tolist()
    # F 档（按人体比例猜脚）：把它的诊断摊到前端，页面上直接给出「猜的依据 + 代价」
    f = st.get("F")
    if isinstance(f, dict):
        dg = f.get("diag", {}) or {}
        item["F"] = {
            "r": f.get("r_measured"),
            "r_used": f.get("r_used"), "r_src": f.get("r_source"),
            "r_frames": f.get("r_frames"),
            "ground": f.get("ground_z"),
            "ground_source": f.get("ground_source"),
            "L1": dg.get("L1_cm"), "L2": dg.get("L2_cm"), "ah": dg.get("a_h_cm"),
            "drop": (dg.get("dz_cm") or [None, None])[1],
            "drop_min": (dg.get("dz_cm") or [None])[0],
            "knee_shift": dg.get("knee_shift_cm"),
            "lift": dg.get("lift_ratio"),
            "steps": dg.get("segments"),
            "reach": dg.get("reach_ratio_p50"),
            "flex": dg.get("knee_flex_deg_p50"),
            "z_err": dg.get("foot_z_err_cm"),
            "knee_vis": (f.get("leg_view") or {}).get("knee_ratio"),
            "bone_err": dg.get("bone_err_mm"),
            "lifted": dg.get("lifted_frames"), "pull": dg.get("anchor_pull_max_cm"),
        }
    # G 档（先定脚、再定胯、最后解膝）：把「改了多少、守住了什么」摊到页面上
    g = st.get("G")
    if isinstance(g, dict):
        dg = g.get("diag", {}) or {}
        item["G"] = {
            "from": g.get("input", "F"),
            "rounds": dg.get("rounds"),
            "bone": dg.get("bone_err_mm_max"),
            "bone_change": dg.get("bone_change_mm_max"),
            "slip": dg.get("foot_slip_max_cm"),
            "step": dg.get("foot_step_cm"),
            "below": dg.get("ankle_below_floor_cm"),
            "root_move": dg.get("root_move_cm"),
            "root_pull": dg.get("root_want_cm"),
            "frozen": dg.get("frozen_runs"), "kept": dg.get("kept_runs"),
            "at_vmax": dg.get("at_vmax_ratio"),
            "unreach": dg.get("unreachable_frames"),
            "dirty": dg.get("dirty_frames"), "segs": dg.get("dirty_segments"),
            "deflicker": dg.get("deflicker_flips"),
            "before": dg.get("jump_before"), "after": dg.get("jump_after"),
        }
    # H 档（G3：置信度加权 + 生物力学约束的整段拟合）
    h = st.get("H")
    if isinstance(h, dict):
        dg = h.get("diag", {}) or {}
        item["H"] = {
            "from": h.get("input", "F"),
            "rounds": dg.get("rounds"),
            "bone": dg.get("bone_err_mm_max"), "bone_all": dg.get("bone_err_all_mm"),
            "limit": dg.get("limit_violations"), "bend": dg.get("bend_violations"),
            "below": dg.get("below_floor"),
            "knee_min": dg.get("knee_min_deg"), "knee_p50": dg.get("knee_p50_deg"),
            "reproj": dg.get("reproj_med_px"),
            "move_p50": dg.get("move_p50_cm"), "move_max": dg.get("move_max_cm"),
            "before": dg.get("jump_before"), "after": dg.get("jump_after"),
            # 净指标（排除脏帧±2）+ 关节角速度 + 脏帧数
            "p95b": dg.get("all_p95_clean_before"), "p95a": dg.get("all_p95_clean_after"),
            "amaxb": dg.get("ankle_max_clean_before"), "amaxa": dg.get("ankle_max_clean_after"),
            "angb": dg.get("angvel_before"), "anga": dg.get("angvel_after"),
            "dirty": dg.get("dirty_frames"),
            "sw": dg.get("swivel"),
        }
    # 腕角与发力指标（hum40_wrist_metrics.py 写进 settings["W"]，H 档专用）
    if "W" in st:
        item["wrist"] = st["W"]
    # C 档 OpenSim 逆动力学逐帧力矩（hum40_opensim_c.py 写进 settings["T"]，H 档专用）。
    # ID 输出比骨架帧数少 1（差分/滤波），前端按 series 自身长度画、当前帧取 min(t,N-1)。
    # 只保留上肢+躯干可用列；无实测外力，下肢/骨盆力矩作废（note 里写明，页面照抄口径）。
    t = st.get("T")
    if isinstance(t, dict) and isinstance(t.get("series"), dict):
        ser = {}
        for k, arr in t["series"].items():
            a = np.asarray(arr, dtype=np.float64).ravel()
            ser[k] = [None if not np.isfinite(v) else round(float(v), 2) for v in a]
        w = st.get("W")
        item["torque"] = {
            "series": ser,
            "peaks": t.get("peaks") or {},
            "note": t.get("note", ""),
            "dom_arm": w.get("dom_arm") if isinstance(w, dict) else None,
            "fps": float(d["fps"]) if "fps" in d.files else 30.0,
        }
    if hand_dir:
        nm = os.path.basename(path).replace(".npz", "")
        hp = os.path.join(hand_dir, "hand_" + nm + ".npz")
        if os.path.exists(hp):
            hd = np.load(hp, allow_pickle=True)
            # 手在相机系（2026-11-10 修正：锚到 joints_cam 的腕，与身体同系），
            # 必须和身体一样做 (x, z, -y) 显示变换——漏做会把画到别的位置。
            # 旧字段 hand3d_world 是世界系错位数据，不认（有它没 hand3d_cam 就跳过）。
            j = np.asarray(hd["hand3d_cam"], np.float64) if "hand3d_cam" in hd.files else None
            det = np.asarray(hd["detected"], bool)
            if j is not None and j.size and det.any():
                jz = np.stack([j[..., 0], j[..., 2], -j[..., 1]], axis=-1)
                # 三态掩码：det=检出（真值）、itp=插值、inf=推测（GLAMR 思想的轻量版，
                # 只补手形，位置永远来自 H 的腕）。页面上推测帧画半透明虚线。
                itp = (np.asarray(hd["interpolated"], bool)
                       if "interpolated" in hd.files else np.zeros(det.shape, bool))
                inf = (np.asarray(hd["inferred"], bool)
                       if "inferred" in hd.files else np.zeros(det.shape, bool))
                item["hand"] = {
                    "j": _nan_none(jz),
                    "det": det.astype(int).tolist(),
                    "itp": itp.astype(int).tolist(),
                    "inf": inf.astype(int).tolist(),
                    "bones": HAND_BONES,
                    "info": str(hd["attach_info"]) if "attach_info" in hd.files else "",
                }
                # 左手逐帧「原始识别形状」：诊断开关用，默认不显示。从只读基线
                # hands_hamer_raw/hand3d_rel 读（未经指形冻结/朝向模型），缺帧沿时间插值，
                # 转到显示系后仍锚到骨架左腕。用来观察非握拍手真正被识别成什么样。
                rp = os.path.join(r"E:\pingpong_data\_wb_040\hands_hamer_raw",
                                  "hand_" + nm + ".npz")
                if os.path.exists(rp):
                    rd = np.load(rp, allow_pickle=True)
                    if "hand3d_rel" in rd.files:
                        rel = np.asarray(rd["hand3d_rel"], np.float64)[:, 0, :, :].copy()
                        Tn = rel.shape[0]
                        flat = rel.reshape(Tn, -1)
                        for c in range(flat.shape[1]):
                            v = flat[:, c]
                            ok = np.isfinite(v)
                            if ok.sum() >= 2:
                                v[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], v[ok])
                            elif ok.sum() == 1:
                                v[~ok] = v[ok][0]
                            else:
                                v[:] = 0.0
                        rel = np.nan_to_num(flat.reshape(Tn, 21, 3))
                        # 原始逐帧观测实测有 18–26% 帧掌方向反向/手性翻转（掌方向逐帧
                        # 跳 160°），直接展示全是噪声。这里用「整段掌方向 + 逐帧跳变」
                        # 筛出可信帧，其余按相邻可信帧线性插值——数据驱动的时序多数
                        # 投票，不是生物力学硬矫正。清洗后掌方向跳变 157°→68°。
                        e1 = rel[:, 9, :2] - rel[:, 0, :2]
                        e1 = e1 / (np.linalg.norm(e1, axis=1, keepdims=True) + 1e-9)
                        ref = np.median(e1, axis=0)
                        ref = ref / (np.linalg.norm(ref) + 1e-9)
                        dd = np.degrees(np.arccos(np.clip(e1 @ ref, -1, 1)))
                        stp = np.r_[0, np.degrees(np.arccos(np.clip(
                            np.einsum("ij,ij->i", e1[:-1], e1[1:]), -1, 1)))]
                        gi = np.where((dd < 70) & (stp < 50))[0]
                        if len(gi) >= 2:
                            clean = rel.copy()
                            for j in range(21):
                                for c in range(3):
                                    clean[:, j, c] = np.interp(np.arange(Tn), gi, rel[gi, j, c])
                            rel = clean
                        rel_d = np.stack([rel[..., 0], rel[..., 2], -rel[..., 1]], axis=-1)
                        Xw = np.asarray(d["joints_cam"], np.float64)[:, 9, :]
                        wr_d = np.stack([Xw[:, 0], Xw[:, 2], -Xw[:, 1]], axis=-1)
                        item["hand"]["jRawL"] = np.round(rel_d + wr_d[:, None, :], 3).tolist()
                # MANO 网格（低多边形渲染的升级档）：hum40_mesh_export.py 产出，
                # 已 Kabsch 对齐到段中位模板、并转到页面显示系 (x,z,-y)
                mp = os.path.join(hand_dir, "mesh_" + nm + ".npz")
                if os.path.exists(mp):
                    md = np.load(mp, allow_pickle=True)
                    mesh = {"f": np.asarray(md["f"], int).tolist()}
                    for kk in ("L", "R"):
                        if ("v" + kk) in md.files:
                            vd = np.asarray(md["v" + kk], np.float64)
                            vd_disp = np.stack([vd[:, 0], vd[:, 2], -vd[:, 1]], axis=-1)
                            mesh["v" + kk] = np.round(vd_disp, 3).tolist()
                            mesh["T" + kk] = np.round(
                                np.stack([np.asarray(md["T" + kk])[:, 0],
                                          np.asarray(md["T" + kk])[:, 2],
                                          -np.asarray(md["T" + kk])[:, 1]], axis=-1), 3).tolist()
                    item["hand"]["mesh"] = mesh

    # ---- 任务-043 第 1 步：hand43 第二种手 ----
    # 只按段名同名匹配 13 段 H 档；默认不显示，由页面「手：现在的 / hand43」切换。
    # j 是「绝对显示系」整数毫米（不减腕），e2e 才能真验「腕点贴骨架腕 ≤1cm」；
    # T/V 是「规范系腕原点」整数毫米，每手只有一份（不逐帧塞 778 顶点）。
    # 左手顶点在 hand43 里已镜像回真实手性，这里绝不再取反 x。
    h43p = os.path.join(H43_DIR, os.path.basename(path).replace(".npz", "") + ".npz")
    if os.path.exists(h43p):
        z = np.load(h43p, allow_pickle=True)
        item["h43"] = {
            "j": np.asarray(z["j"], np.int16).tolist(),
            "src": np.asarray(z["src"], np.int8).tolist(),
            "T": np.asarray(z["T"], np.int16).tolist(),   # (2,21,3) 规范系模板关节
            "V": np.asarray(z["V"], np.int16).tolist(),   # (2,778,3) 规范系中位手形
            "chi": np.asarray(z["chi"], np.int8).tolist(),
            "bones": HAND_BONES,
        }
    # ---- 任务-045：拍子（按握法锁在手上，跟着握拍手的手模板一起转） ----
    # 拍子几何只在手模板系里存一份（blade 36 点 + 拍柄 8 角 + 正手面法向），
    # 渲染时和握拍手的网格用同一个 frameRotation 一起转，绝不逐帧塞点。
    rp = os.path.join(RACK_DIR, os.path.basename(path).replace(".npz", "") + ".npz")
    if os.path.exists(rp):
        z = np.load(rp, allow_pickle=True)
        item["rack"] = {
            "hand": int(z["hand"]),                       # 0 左 / 1 右
            "grip": str(z["grip"]),                       # shake 横板 / pen 直板
            "T": np.round(np.asarray(z["T"], np.float64), 1).tolist(),     # 让位后手模板 21 点（mm）
            "V": np.round(np.asarray(z["V"], np.float64), 1).tolist(),     # 让位后手模板 778 顶点（mm）
            "blade": np.round(np.asarray(z["blade"], np.float64), 2).tolist(),
            "handle8": np.round(np.asarray(z["handle8"], np.float64), 2).tolist(),
            "normal": np.round(np.asarray(z["normal"], np.float64), 4).tolist(),
            "shoulder": np.round(np.asarray(z["shoulder"], np.float64), 2).tolist(),
            "stab": float(z["stab_mm"]),
            # 持拍手把握：任务-045 单给的数；<0.7 时页面写明「证据不足，按右手先验」
            # 握法两栏：来源 + 动作判据（前臂旋后中位，度；+ = 手心朝上方向）
            "grip_source": str(z["grip_source"]) if "grip_source" in z.files else "",
            "grip_auto": str(z["grip_auto"]) if "grip_auto" in z.files else "",
            "twist": (float(z["twist_med"]) if "twist_med" in z.files
                      and np.isfinite(float(z["twist_med"])) else None),
            # 11-13 负责人加：动作判据第二条，桡尺偏中位（度；+ = 往拇指侧）
            "dev": (float(z["dev_med"]) if "dev_med" in z.files
                    and np.isfinite(float(z["dev_med"])) else None),
            # 把握：用户确认即 1.0；只有动作判据时按 0.7（页面写明"自动判断"）
            "conf": 1.0 if "确认" in (str(z["grip_source"]) if "grip_source" in z.files else "")
                    else 0.7,
            "warn": (RACKET_WARN.get(os.path.basename(path).replace(".npz", ""))
                     or RACKET_WARN.get(os.path.basename(path).split("_")[2], "")),
        }
    return item


def build_html(items, videos=None, title="任务-040 · 3D 人对比（批注存本机）"):
    """把数据塞进 HTML 模板（任务-040 用的那份，批注只存本机）。"""
    # MANO 面片是全局常量，只放一份，避免 13 段各存一遍
    fp = os.path.join(H43_DIR, "faces.json")
    faces = json.load(open(fp, encoding="utf-8")) if os.path.exists(fp) else []
    data = json.dumps({"items": items, "bones": BONES, "joints": COCO17,
                       "videos": videos or {}, "h43_faces": faces},
                      ensure_ascii=False, separators=(",", ":"))
    tpl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "hum40_view_template.html")
    with open(tpl_path, encoding="utf-8") as fh:
        tpl = fh.read()
    return tpl.replace("__TITLE__", title).replace("__DATA__", data)


def self_test():
    ok = True
    # 1) 骨架边数应与 COCO17 的 16 根骨一致
    print("  1) 骨数 = %d（应为 16）" % len(BONES))
    ok &= len(BONES) == 16
    # 2) 所有端点都在 0..16 内
    flat = [i for b in BONES for i in b]
    print("  2) 端点范围 = %d..%d" % (min(flat), max(flat)))
    ok &= min(flat) >= 0 and max(flat) <= 16
    # 3) 造一个最小 item，生成的 HTML 必须自包含（无外链）且能塞进 JSON
    n = 3
    item = {"name": "t", "video_id": 1, "start": 0, "end": 2, "track_id": 0,
            "focal": 1000.0, "focal_source": "pnp", "width": 1280, "height": 720,
            "frames": n, "first_frame": 0,
            "j": np.zeros((n, 17, 3)).tolist(),
            "kp": np.zeros((n, 17, 3)).tolist(),
            "bbx": np.zeros((n, 4)).tolist(),
            "metrics": {"height_m": 1.7}}
    html = build_html([item])
    # 「无外链」= 不引用任何外部资源。批注接口 http://127.0.0.1:8620 是本机平台，
    # 不算外链（页面在 file:// 下要跨源写库，必须写全地址），单独放行。
    import re as _re
    exts = _re.findall(r'(?:src|href)\s*=\s*["\']https?://', html)
    hosts = [u for u in _re.findall(r'https?://[^\s"\'<>)]+', html)
             if "127.0.0.1:8620" not in u]
    print("  3) HTML 长度 %d 字节，外部资源 %d 处、非本机地址 %d 个（都应为 0）"
          % (len(html), len(exts), len(hosts)))
    ok &= (len(html) > 4000 and not exts and not hosts)
    # 4) 内嵌 JSON 必须能被解析回来
    i0 = html.index('type="application/json">') + len('type="application/json">')
    i1 = html.index('</script>', i0)
    parsed = json.loads(html[i0:i1])
    print("  4) 内嵌数据可解析，items = %d" % len(parsed["items"]))
    ok &= len(parsed["items"]) == 1
    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", default=r"E:\pingpong_data\_wb_032\npz")
    ap.add_argument("--npz", nargs="*", default=[])
    ap.add_argument("--out", default=r"E:\pingpong_data\_wb_040\对比页\compare.html")
    ap.add_argument("--frames-dir", default=r"E:\pingpong_data\_wb_032\frames",
                    help="每片段一张代表帧 jpg，文件名与 npz 同名（不含 .npz）")
    ap.add_argument("--videos", default=r"E:\pingpong_data\_wb_032\clips\web",
                    help="压缩后的片段视频目录，文件名 <video_id>_<start>_<end>.mp4")
    ap.add_argument("--hands", default=None,
                    help="手部 21 点目录（hum40_hand_attach.py 的输出），文件名 hand_<npz名>.npz")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    # 显式给了 --npz 就只跑那些，不再叠加目录里的（否则 try/探针稿会混进来）
    files = list(args.npz)
    if not files and args.npz_dir and os.path.isdir(args.npz_dir):
        files = sorted(glob.glob(os.path.join(args.npz_dir, "*.npz")))
    # 腕部接口文件（*_wrist.npz）没有 joints_cam，不能当结果读
    files = [f for f in files if os.path.exists(f) and "_wrist" not in os.path.basename(f)]
    if not files:
        print("没找到 npz")
        return 1

    items = [load_item(f, args.hands) for f in files]
    # 指标直接复用 hum32_metrics.compute，保证网页上的数和命令行报表是同一份算法
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import hum32_metrics as M
        for it, f in zip(items, files):
            try:
                it["metrics"] = M.compute(f)
            except Exception as e:
                it["metrics"] = {}
                print("  指标失败 %s：%s" % (os.path.basename(f), e))
    except Exception as e:
        print("  没加载到 hum32_metrics（%s），网页将不显示指标" % e)
    # 片段视频内嵌成 base64：2D 面板要跟骨架逐帧同步，只靠一张静态帧看不出动作。
    # 同一个片段跑了多个方案（M2/M3/M0），视频只存一份，按 video_id_start_end 索引。
    import base64
    videos, nvid = {}, 0
    for it in items:
        key = "%s_%s_%s" % (it["video_id"], it["start"], it["end"])
        if key in videos:
            continue
        # 文件名带 v 前缀（v21_115_205.mp4），key 里没有
        vp = os.path.join(args.videos, "v" + key + ".mp4")
        if os.path.exists(vp):
            with open(vp, "rb") as fh:
                videos[key] = base64.b64encode(fh.read()).decode("ascii")
            nvid += 1
    print("  内嵌片段视频 %d 个（%.2f MB）" % (nvid, sum(len(v) for v in videos.values()) / 1048576))

    # 只有拿不到视频的片段才退回静态帧当封面
    nimg = 0
    for it in items:
        key = "%s_%s_%s" % (it["video_id"], it["start"], it["end"])
        if key in videos:
            continue
        cand = [os.path.join(args.frames_dir, it["name"] + ".jpg"),
                os.path.join(args.frames_dir,
                             it["name"].replace("M3_", "").replace("M0_", "").replace("B_", "") + ".jpg")]
        jp = next((c for c in cand if os.path.exists(c)), "")
        if jp:
            with open(jp, "rb") as fh:
                it["img"] = base64.b64encode(fh.read()).decode("ascii")
            nimg += 1
    if nimg:
        print("  内嵌代表帧 %d / %d 张（没有视频的片段）" % (nimg, len(items)))

    items.sort(key=lambda x: (str(x.get("video_id")), x.get("start") or 0))
    html = build_html(items, videos)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(html)
    print("写出 %s（%d 个片段，%.2f MB）" % (args.out, len(items),
                                          os.path.getsize(args.out) / 1048576))
    return 0


if __name__ == "__main__":
    sys.exit(main())
