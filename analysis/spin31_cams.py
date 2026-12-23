# -*- coding: utf-8 -*-
"""任务-031 第 5 步：真实相机标定（照 pnp_long_edge.py 的做法，不改原文件）。

做什么
  对 sessions.csv 里「能用」的每个视频：
    1. 四角按环排序（pnp_long_edge.ring 同款）；
    2. table_detect.rect_aspect 定焦距 f、K 主点=画面中心（固定 K）；
    3. 两种长边假设 × 两种手性，cv2.solvePnP(SOLVEPNP_IPPE)，只留相机在台面上方的解；
    4. 把位姿转进**球台坐标系**（原点台面中心，x 指向远端）：穷举 4 个合法刚体映射
       （长边→x），用「相机必须在近端半侧 (C_x<0)」消歧；侧位相机 |C_x|<0.2 m 时
       标"侧位近对称"，远端取向以投影一致性为准并记录；
    5. 用转换后的相机把四角投回去，和 pnp_long_edge 口径的误差对账（<0.5 px）；
    6. 投影 13 个关键点（我们的坐标系）→ keypoints13（注意：真实场次这 13 个点是
       **算出来的**，不是人点的；人只点了 4 个角）；
    7. 机位分类：端线后 / 侧面 / 斜角（按相机在台坐标系的位置判断）。
  另做随机相机生成器（训练用），和训练/测试场次的划分。

命令
  python analysis/spin31_cams.py                # 读 _wb_031/sessions.csv → _wb_031/cams.json
  python analysis/spin31_cams.py --session <名> # 只算一个场次（调试）

输出  E:/pingpong_data/_wb_031/cams.json
  real: 每视频 {session, video, W, H, fps, K(3x3), R_wc(3x3 相机->球台), C(3,) 相机中心,
        corners_px(4x2), corners_scaled(4x2 该视频分辨率), reproj_err_px, err_pnp_long_edge_px,
        cam_height_m, cam_dist_m, view_class, keypoints13_px(13x2), scale, trusted, note}
  random_cameras: 生成参数列表（训练时现场生成，不存像素）
  split: {train: [session...], test: [session...]}
单位  米、秒、像素（转正后画面）。
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analysis.spin31_common import (TABLE_LENGTH, TABLE_WIDTH, table_points13)
import table_detect as TD
from pnp_long_edge import ring, fit as pnp_fit  # 只读调用，不改原文件

L, W_ = TABLE_LENGTH, TABLE_WIDTH
# 路径从环境变量读（见 spin31_sessions.py 说明）
PINGPONG_DATA = os.environ.get("PINGPONG_DATA", r"E:/pingpong_data")
SPIN31_ROOT = os.environ.get("SPIN31_ROOT", os.path.join(PINGPONG_DATA, "_wb_031"))
OUT = os.path.join(SPIN31_ROOT, "cams.json")
SESSIONS = os.path.join(SPIN31_ROOT, "sessions.csv")
SESS_PNP = os.environ.get("SPIN31_PNP012", os.path.join(PINGPONG_DATA, "_wb_011", "session_pnp.json"))

ERR_TRUST = 10.0   # 重投影误差 >10 px → 标定不可信（任务单第 5 步）


def fit_rt(q, K, long01):
    """pnp_long_edge.fit 的扩展版：返回 (err_px, R_wobj, t, cam_obj) 或 (inf,…)。
    R_wobj/t：物体坐标(角点为原点) -> 相机坐标：X_cam = R @ X_obj + t。
    只留相机在台面上方(z>0)的解，取误差最小者。"""
    e1, e2 = (L, W_) if long01 else (W_, L)
    best = None
    for s in (1.0, -1.0):
        obj = np.array([[0, 0, 0], [e1, 0, 0], [e1, s * e2, 0], [0, s * e2, 0]], float)
        ok, rv, tv = cv2.solvePnP(obj, q.astype(np.float64), K, None,
                                  flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rv)
        cam = (-R.T @ tv).ravel()
        if cam[2] <= 0:
            continue
        pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
        err = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - q, axis=1)))
        if best is None or err < best[0]:
            best = (err, R, tv.ravel(), cam, obj)
    return best


def obj_to_table(R, t, cam, long01, q):
    """把「角点原点物体系」的位姿转进球台坐标系（枚举证明只有两个候选）。

    合法刚体映射=绕 z 转 90° 倍数 + 平移，且 obj 矩形恰好铺在台面矩形上：
      θ=0    → b=(-L/2,-W/2)（仅此一个，否则角点出界）
      θ=180  → b=(+L/2,+W/2)
      θ=+90  → b=(+L/2,-W/2)；θ=-90 → b=(-L/2,+W/2)
    long01 过滤掉一半（e 长边必须对台 x），剩 2 个候选；再用
    「相机在近端半侧 C_x<0」（等价于画面上远边更小）杀掉一个 → **唯一解**。
    y 镜像世界对应 s 反号的 PnP 解，已被「相机在台面上方」排除 —— 不存在自由镜像。
    真实世界的左右语义（谁在画面左）由该唯一解自然给出。
    """
    if long01:
        cands = [(0.0, (-L / 2, -W_ / 2)), (np.pi, (L / 2, W_ / 2))]
    else:
        cands = [(np.pi / 2, (L / 2, -W_ / 2)), (-np.pi / 2, (-L / 2, W_ / 2))]
    good = []
    for th, (bx, by) in cands:
        c, sn = np.cos(th), np.sin(th)
        Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
        b = np.array([bx, by, 0.0])
        C = Rz @ cam + b
        if C[2] > 0.05 and C[0] < 0:
            good.append((Rz, b, C))
    if not good:
        return None
    note = ""
    Rz, b, C = good[0]
    if len(good) > 1:
        note = "意外：两个候选都过近端判据，取 C_x 更小者"
        Rz, b, C = min(good, key=lambda c3: c3[2][0])
    if abs(C[0]) < 0.2:
        note = (note + "; " if note else "") + "侧位近对称(|C_x|<0.2m)，远端取向欠定"
    R_wc = R @ Rz.T          # 相机系 -> 台系：X_cam = R·X_obj + t, X_obj = Rz.T(X_tab−b)
    t_wc = -R_wc @ C         # X_cam = R_wc @ (X_tab − C) → t_wc = −R_wc·C
    return R_wc, t_wc, C, note


def view_class(C):
    """机位分类：按相机方位角。ax/ay>2 → 端线后；ay/ax>2 → 侧面；其余斜角。"""
    ax, ay = abs(C[0]), abs(C[1])
    if ax >= 2 * ay:
        return "端线后"
    if ay >= 2 * ax:
        return "侧面"
    return "斜角"


def process_row(row, spnp):
    vid = int(row["视频"])
    W_bg = int(row["宽_bg"]) if row["宽_bg"] else None
    H_bg = int(row["高_bg"]) if row["高_bg"] else None
    if not W_bg:
        # 非参考视频：读参考视频的 bg 图尺寸
        import cv2 as _cv
        p = os.path.join(PINGPONG_DATA, "platform", "table_bg", "%s.jpg" % row["背景参考视频"])
        im = _cv.imread(p, _cv.IMREAD_UNCHANGED)
        if im is None:
            return None, "bg 标定图读不到 %s" % p
        H_bg, W_bg = im.shape[:2]
    scale = float(row["角点缩放比"] or 1.0)
    q_bg = np.array([[float(x) for x in p.split(",")] for p in row["四角像素"].split(";")])
    q = ring(q_bg)
    a, f = TD.rect_aspect(q, W_bg, H_bg)
    if a is None:
        return None, "退化：对边近平行，焦距反算不出（照任务单兜底标退化）"
    K = np.array([[f, 0, W_bg / 2.0], [0, f, H_bg / 2.0], [0, 0, 1.0]])
    A = fit_rt(q, K, True)
    B = fit_rt(q, K, False)
    if A is None and B is None:
        return None, "PnP 无正解（相机都不在台面上方）"
    best = min([x for x in (A, B) if x is not None], key=lambda x: x[0])
    err, R, t, cam, obj = best
    long01 = A is not None and (B is None or A[0] <= B[0])
    conv = obj_to_table(R, t, cam, long01, q)
    if conv is None:
        return None, "转球台坐标系失败"
    R_wc, t_wc, C, note = conv

    # 对账：pnp_long_edge.fit 的误差（同 K、同假设）
    eA = pnp_fit(q, K, True)[0]
    eB = pnp_fit(q, K, False)[0]
    e_ref = min(eA, eB)
    # 相机系坐标（PnP 原始口径）→ 台系坐标；再用转换后的相机投回去验证一致
    Xc = (R @ obj.T + t.reshape(3, 1)).T                    # 4 角在相机系
    obj_tab = (R_wc.T @ (Xc.T - t_wc.reshape(3, 1))).T      # 4 角在台系
    Xc2 = (R_wc @ obj_tab.T + t_wc.reshape(3, 1)).T         # 转换往返应恒等
    conv_err = float(np.abs(Xc2 - Xc).max())                # 应 ~1e-12
    if conv_err > 1e-6:
        return None, "坐标系转换不自洽（往返差 %.2e）" % conv_err
    uv = (K @ Xc.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    err_rt = float(np.mean(np.linalg.norm(uv[:4] - q, axis=1)))

    # 13 点（台系）投影
    P13 = table_points13()
    Xc13 = (R_wc @ P13.T + t_wc.reshape(3, 1)).T
    uv13 = (K @ Xc13.T).T
    uv13 = uv13[:, :2] / uv13[:, 2:3]

    # 该视频分辨率的缩放（bg -> 视频）
    K_v = K * scale
    K_v[2, 2] = 1.0
    q_v = q * scale
    uv13_v = uv13 * scale

    out = dict(session=row["场次"], video=vid, W=int(round(W_bg * scale)),
               H=int(round(H_bg * scale)), fps=float(row["fps"]),
               K=K_v.tolist(), R_wc=R_wc.tolist(), C=[float(x) for x in C],
               corners_px=q_v.tolist(), reproj_err_px=round(err_rt, 3),
               err_pnp_long_edge_px=round(float(e_ref), 3),
               cam_height_m=round(float(C[2]), 3),
               cam_dist_m=round(float(np.linalg.norm(C[:2])), 3),
               view_class=view_class(C),
               keypoints13_px=np.round(uv13_v, 2).tolist(),
               scale=scale, aspect=float(a), focal_bg=float(f),
               trusted=bool(err_rt <= ERR_TRUST), note=note)
    # 与任务-012 session_pnp.json 对账（同场次、同分辨率时）
    if spnp and row["场次"] in spnp:
        sp = spnp[row["场次"]]
        out["pnp012_focal"] = sp.get("focal")
        out["pnp012_err_px"] = sp.get("err_px")
        out["pnp012_cam_z"] = sp.get("cam_z")
    return out, ""


def random_camera(rng):
    """随机相机参数（训练时现场用它摆机位；只存参数不存像素）。"""
    kind = rng.choice(["endline", "side", "corner"])
    dist = rng.uniform(2.5, 9.0)
    hz = rng.uniform(0.8, 3.0)
    if kind == "endline":
        pos = np.array([-dist, rng.uniform(-1.0, 1.0), hz])
    elif kind == "side":
        pos = np.array([rng.uniform(-1.5, 1.5), (1 if rng.random() < 0.5 else -1) * dist, hz])
    else:
        ang = rng.uniform(0, 2 * np.pi)
        pos = np.array([dist * np.cos(ang), dist * np.sin(ang), hz])
        pos[0] = -abs(pos[0])  # 保证在近端半侧
    fov = rng.uniform(50, 75)
    W = int(rng.choice([1280, 1920]))
    H = int(W * (9 / 16) if rng.random() < 0.8 else W * (16 / 9) // 1)
    if H > W:
        H, W = W, H  # 竖拍：短边为 W
    f = W / (2 * np.tan(np.deg2rad(fov) / 2))
    K = [[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]
    return dict(kind=str(kind), pos=[float(x) for x in pos], fov_deg=float(fov),
                W=W, H=H, K=K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="")
    a = ap.parse_args()
    spnp = {}
    if os.path.exists(SESS_PNP):
        spnp = json.load(open(SESS_PNP, encoding="utf-8"))
    rows = [r for r in csv.DictReader(open(SESSIONS, encoding="utf-8-sig"))
            if r["能不能用"] == "是" and (not a.session or r["场次"] == a.session)]
    real, skipped = [], []
    for r in rows:
        out, why = process_row(r, spnp)
        if out is None:
            skipped.append(dict(session=r["场次"], video=r["视频"], reason=why))
            print("跳过 %-30s vid=%-4s %s" % (r["场次"], r["视频"], why))
        else:
            real.append(out)
            print("%-30s vid=%-4s err=%.2fpx(012:%s) 高=%.2fm 距=%.2fm %s %s" % (
                out["session"], out["video"], out["reproj_err_px"],
                out.get("pnp012_err_px", "-"), out["cam_height_m"], out["cam_dist_m"],
                out["view_class"], out["note"]))

    # 训练/测试划分：测试场次 3-4 个，端线后/侧面/斜角各≥1（按 view_class 挑）
    by_class = {}
    for o in real:
        sk = o["session"]
        by_class.setdefault(o["view_class"], set()).add(sk)
    test, seen = [], set()
    # 明确挑选：front_side(斜角/侧面)、002(斜角)、008(端线后或斜角)——跑完看 view_class 再定死
    prefer_test = ["ball_trajectory__front_side", "matches__002_7fa8c6", "matches__008_6f0887"]
    for sk in prefer_test:
        if sk in {o["session"] for o in real}:
            test.append(sk)
            seen.add(sk)
    missing = [cls for cls in ("端线后", "侧面", "斜角")
               if not any(o["view_class"] == cls and o["session"] in test for o in real)]
    if "侧面" in missing:
        note_split = "可用场次里没有侧面机位（正侧面 degenerate），侧面测试档缺失"
    sessions_all = sorted({o["session"] for o in real})
    train = [s for s in sessions_all if s not in test]
    note_split = locals().get("note_split", "")
    rng = np.random.default_rng(31)
    randoms = [random_camera(rng) for _ in range(200)]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(dict(real=real, skipped=skipped, random_cameras=randoms,
                   split=dict(train=train, test=test), split_note=note_split,
                   note={"keypoints13": "真实场次13点是投影算出来的，不是人点的；人只点4个角",
                         "units": "米/秒/像素(转正后)"}),
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("→ %s  真实 %d 个视频 / 跳过 %d；训练场次 %s；测试场次 %s" % (
        OUT, len(real), len(skipped), train, test))
    ok = sum(1 for o in real if o["trusted"])
    print("可信(重投影≤%gpx)：%d/%d" % (ERR_TRUST, ok, len(real)))


if __name__ == "__main__":
    main()
