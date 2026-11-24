# -*- coding: utf-8 -*-
"""任务-056：组员球台线 → 每段视频的相机标定 v5（rect_aspect + IPPE，044 口径）。

为什么 v5（11-19 深夜）
----------------------
· v1 直接用 tbl50_ident 的位姿：48/167 帧是镜像/退化解（8 对称枚举代价全 0，先到先得）。
· v2 单应闭式解：Zhang 公式写错过一次；修对后发现**主点未必在画面中心**——
  单张图在「主点=中心」假设下解出的 f 与 session_pnp 差 20–50%。
· v3 cv2.calibrateCamera 每视频联合解：2 帧×4 点=16 残差喂 15 自由度，OpenCV 直接拒绝；
  放宽后 f 与相机距离纠缠（f_ratio 0.02–1.28，相机位置差几十米）——平面目标 2 视图
  本来就病态。
· v4 rect_aspect + IPPE 方向对了，但「相机在台面上方」的判断写反：
  **canon 角序是从上往下看顺时针，obj z 指向台下**——台面上方的相机在 obj 系里
  cam_z 是负的。v5 枚举 obj 的 y 符号（s=±1，等价 011 的「y 取负」），
  取「相机 z>0 且重投影最小」的解。

最终口径（写进 json "world"，058 直接读）：
  · **011/session_pnp 约定（主）**：原点 = 画面 corner0 对应的台角；x = corner0→corner1、
    y = corner0→corner3（方向跟画面角序，y 符号逐帧存在 y_sign）；z = 台面法线向上。
    台面 z=0，外沿 2.74×1.525 m，单位米。R_011/t_011 = 世界→相机。
    焦距/主点 = 原视频像素（f 来自 rect_aspect，主点假设在画面中心）。
  · 画面 corner0 对应哪个**物理**角有 4 重歧义（矩形 D2 对称），单张图定不了；
    同视频内由 canon 角序规则保证自洽；跨视频的左右手未统一（044 的 handed 字段
    即为此设），留给 058 用画面内容（网在画面哪侧）定。AI 不看画面。
  · cam_center_m = 相机中心在各自 obj 系里的坐标；跨视频对比见 comparison_session_pnp。

用法（CPU，服务器）：
  /gemini/code/envs/zs10/bin/python tbl56_calib.py
"""
import itertools
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tbl50_ident import identifiability, corner_fn_factory  # noqa: E402

A = "/gemini/data-1/tbl50_human_all"
OUT = "/gemini/data-1/tbl56"
VID = "/gemini/data-1/videos"
PNP11 = "/gemini/data-1/tbl56/session_pnp.json"

L, WDT = 2.74, 1.525
ROT_THR_DEG, TRANS_THR_M = 2.0, 0.20
BORROW_MED_PX = 8.0

CORNERS_C = [(-L / 2, -WDT / 2, 0), (L / 2, -WDT / 2, 0),
             (L / 2, WDT / 2, 0), (-L / 2, WDT / 2, 0)]
MX = np.diag([1.0, 1.0, -1.0])


def project_xy(X, R, t, f, cx, cy):
    Xc = np.asarray(X, float) @ R.T + t
    z = np.clip(Xc[:, 2], 1e-6, None)
    return np.stack([f * Xc[:, 0] / z + cx, f * Xc[:, 1] / z + cy], axis=1)


def cam_center(R, t):
    return (-R.T @ np.asarray(t, float)).ravel()


def rot_deg(R1, R2):
    d = R1.T @ R2
    return float(np.degrees(np.arccos(np.clip((np.trace(d) - 1) / 2.0, -1, 1))))


def rect_aspect(corners, img_w, img_h):
    """Zhang & He (2003)：平面矩形四角 + 方像素 + 主点在中心 → (长宽比, 焦距)。
    从 table_detect.py（044 线）移植；比值 = corner0→corner1 真实长度 ÷ corner0→corner3。
    两组对边都平行（仿射退化）时返回 (None, None)。"""
    c = np.asarray(corners, float)
    m1 = np.array([c[0][0], c[0][1], 1.0])
    m2 = np.array([c[1][0], c[1][1], 1.0])
    m4 = np.array([c[2][0], c[2][1], 1.0])
    m3 = np.array([c[3][0], c[3][1], 1.0])
    d2 = np.dot(np.cross(m2, m4), m3)
    d3 = np.dot(np.cross(m3, m4), m2)
    if abs(d2) < 1e-9 or abs(d3) < 1e-9:
        return None, None
    k2 = np.dot(np.cross(m1, m4), m3) / d2
    k3 = np.dot(np.cross(m1, m4), m2) / d3
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1
    u0, v0 = img_w / 2.0, img_h / 2.0
    if abs(n2[2]) < 1e-6 or abs(n3[2]) < 1e-6:
        return None, None
    f2 = -((n2[0] - u0 * n2[2]) * (n3[0] - u0 * n3[2]) +
           (n2[1] - v0 * n2[2]) * (n3[1] - v0 * n3[2])) / (n2[2] * n3[2])
    if f2 <= 0:
        return None, None
    f = float(np.sqrt(f2))

    def qv(n):
        return np.array([(n[0] - u0 * n[2]) / f, (n[1] - v0 * n[2]) / f, n[2]])
    a = float(np.linalg.norm(qv(n2)) / max(float(np.linalg.norm(qv(n3))), 1e-9))
    return a, f


def pose_from_quad(quad, W, H):
    """044 口径：rect_aspect 定 f → 固定 K → IPPE PnP。
    枚举 obj 的 y 符号（s=±1），取「相机 z>0（台面上方）且重投影最小」的解。
    返回 dict(R,t,f,err_corner,a,long01,y_sign,obj,edges4,center_line) 或 None。"""
    cx, cy = W / 2.0, H / 2.0
    q = np.asarray(quad, float).reshape(4, 2)
    a, f = rect_aspect(q, W, H)
    if a is None or f is None or not (0.1 * W <= f <= 8.0 * W):
        return None
    if not (0.9 <= max(a, 1 / a) / 1.797 <= 1.15):   # 长宽比必须是球台的
        return None
    long01 = a >= 1.0                                # corner0→corner1 是长边？
    e1, e2 = (L, WDT) if long01 else (WDT, L)
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], float)
    best = None
    for s_y in (1.0, -1.0):
        obj = np.array([[0, 0, 0], [e1, 0, 0], [e1, s_y * e2, 0], [0, s_y * e2, 0]], float)
        sols, rvs, tvs, _re = cv2.solvePnPGeneric(
            obj, q.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
        for rv, tv in zip(rvs, tvs):
            r_ = np.asarray(rv).flatten()
            t_ = np.asarray(tv).flatten()
            R, _ = cv2.Rodrigues(r_)
            t = t_
            C = cam_center(R, t)
            if C[2] <= 0.05:                          # 只要台面上方的解
                continue
            pr, _ = cv2.projectPoints(obj, r_, t, K, None)
            err = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - q, axis=1)))
            if best is None or err < best["err_corner"]:
                e4 = [(obj[0], obj[1]), (obj[1], obj[2]), (obj[2], obj[3]), (obj[3], obj[0])]
                mid = [(obj[0] + obj[1]) / 2.0, (obj[3] + obj[2]) / 2.0]
                best = dict(R=R, t=t, f=f, err_corner=err, a=round(a, 3),
                            long01=bool(long01), y_sign=s_y, obj=obj, edges4=e4,
                            center_line=mid, cam_z=round(float(C[2]), 3))
    return best


def line_res(R, t, f, cx, cy, segs, edges):
    """线端点到投影台边的距离；指派取 N! 种里最小。edges 与位姿同一坐标系。"""
    proj = [project_xy(np.asarray(X, float), R, t, f, cx, cy) for X in edges]
    best = None
    for perm in itertools.permutations(range(len(proj))):
        ds = []
        for seg, k in zip(segs, perm):
            a, bq = proj[k][0], proj[k][1]
            n = np.array([-(bq - a)[1], (bq - a)[0]])
            n /= (np.linalg.norm(n) + 1e-9)
            ds.append(np.abs((np.asarray(seg, float) - a) @ n))
        m = float(np.concatenate(ds).mean())
        if best is None or m < best:
            best = m
    return best


def orig_size(vid, cache):
    if vid not in cache:
        cap = cv2.VideoCapture(os.path.join(VID, "v%d.mp4" % vid))
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        cache[vid] = [int(w), int(h)]
    return cache[vid]


def main():
    os.makedirs(OUT, exist_ok=True)
    labels = json.load(open(os.path.join(A, "labels.json"), encoding="utf-8"))
    quads = json.load(open(os.path.join(A, "gt_quad_all.json"), encoding="utf-8"))
    byvid = {}
    for r in labels:
        byvid.setdefault(str(r["video_id"]), []).append(r)

    pnp11 = json.load(open(PNP11, encoding="utf-8")) if os.path.exists(PNP11) else None
    dims = {}
    out_calib, uncalibratable, borrow_rej = [], [], []
    n4 = n3b = 0
    for vid in sorted(byvid, key=int):
        rows = byvid[vid]
        f4 = [r for r in rows if len(r["lines"]) >= 4 and r["frame_id"] in quads]
        f3 = [r for r in rows if len(r["lines"]) < 4]
        if not f4:
            uncalibratable.append(dict(video_id=int(vid),
                                       frames=[r["frame_id"] for r in rows],
                                       n_lines=[len(r["lines"]) for r in rows],
                                       why="只有 %d 线帧（3 线单独解不唯一：60 指派 25 个精确拟合）"
                                           % (min(len(r["lines"]) for r in rows) if rows else 0)))
            continue
        W, H = f4[0]["W"], f4[0]["H"]
        cx, cy = W / 2.0, H / 2.0
        p4 = []
        for r in f4:
            s = pose_from_quad(quads[r["frame_id"]], W, H)
            if s is None:
                continue
            s["r"] = r
            s["line_res"] = line_res(s["R"], s["t"], s["f"], cx, cy,
                                     r["lines"][:4], s["edges4"])

            def res(th6, obj=s["obj"], q=np.asarray(quads[r["frame_id"]], float).reshape(4, 2),
                    cx=cx, cy=cy, fe=s["f"]):
                KK = np.array([[fe, 0, cx], [0, fe, cy], [0, 0, 1]], float)
                pr, _ = cv2.projectPoints(obj, cv2.Rodrigues(np.array(th6[:3]))[0],
                                          np.array(th6[3:6]), KK, None)
                return (pr.reshape(-1, 2) - q).reshape(-1)

            def corner(th6, cc, cx=cx, cy=cy, fe=s["f"]):
                KK = np.array([[fe, 0, cx], [0, fe, cy], [0, 0, 1]], float)
                p, _ = cv2.projectPoints(np.array(cc, float)[None],
                                         cv2.Rodrigues(np.array(th6[:3]))[0],
                                         np.array(th6[3:6]), KK, None)
                return p.reshape(2)
            th6 = np.concatenate([cv2.Rodrigues(s["R"])[0].reshape(3), s["t"]])
            side = float(np.linalg.norm(
                project_xy(np.array([[L / 2, -WDT / 2, 0]]), s["R"], s["t"], s["f"], cx, cy)[0]
                           - project_xy(np.array([[-L / 2, -WDT / 2, 0]]), s["R"], s["t"],
                                        s["f"], cx, cy)[0]))
            cf = corner_fn_factory(s["f"], cx, cy, use_f=False)
            s["ident"] = identifiability(res, cf, th6, side)
            p4.append(s)
        p4 = [p for p in p4 if p.get("ident") is not None] or p4
        if not p4:
            uncalibratable.append(dict(video_id=int(vid),
                                       frames=[r["frame_id"] for r in f4],
                                       why="位姿解失败"))
            continue

        moving, diffs = False, []
        for i in range(len(p4)):
            for j in range(i + 1, len(p4)):
                rd = rot_deg(p4[i]["R"], p4[j]["R"])
                td = float(np.linalg.norm(cam_center(p4[i]["R"], p4[i]["t"])
                                          - cam_center(p4[j]["R"], p4[j]["t"])))
                diffs.append(dict(frames=[p4[i]["r"]["frame_id"], p4[j]["r"]["frame_id"]],
                                  rot_deg=round(rd, 2), trans_m=round(td, 3)))
                if rd > ROT_THR_DEG or td > TRANS_THR_M:
                    moving = True

        W0, H0 = orig_size(int(vid), dims)
        scale = W0 / W
        orient = "landscape"
        if abs(W0 / H0 - W / H) >= 0.05:
            orient = "portrait? (aspect %.3f vs %.3f，旋转方向需人工确认)" % (W0 / H0, W / H)
            scale = max(W0, H0) / max(W, H)
        f_orig = float(np.median([p["f"] for p in p4])) * scale

        borrowed, rej = [], []
        for r in f3:
            src = min(p4, key=lambda p: abs(p["r"]["frame_no"] - r["frame_no"]))
            med = line_res(src["R"], src["t"], src["f"], cx, cy, r["lines"],
                           src["edges4"] + [src["center_line"]])
            if med <= BORROW_MED_PX:
                borrowed.append(dict(frame_id=r["frame_id"], frame_no=r["frame_no"],
                                     pose_source_frame=src["r"]["frame_id"],
                                     med_px=round(med, 2)))
            else:
                rej.append(dict(frame_id=r["frame_id"], frame_no=r["frame_no"],
                                med_px=round(med, 2),
                                why="对借用位姿残差大：机位动过或画的不是同一张台"))
        n3b += len(borrowed)

        frames_out = []
        for p in p4:
            K_f = p["f"] * scale
            K = np.array([[K_f, 0, cx * scale], [0, K_f, cy * scale], [0, 0, 1]], float)
            pr, _ = cv2.projectPoints(p["obj"], cv2.Rodrigues(p["R"])[0], p["t"], K, None)
            frames_out.append(dict(
                frame_id=p["r"]["frame_id"], frame_no=p["r"]["frame_no"], tier="4线",
                a_measured=p["a"], long01=p["long01"], y_sign=p["y_sign"],
                R_011=[[round(x, 6) for x in row] for row in p["R"].tolist()],
                t_011=[round(x, 4) for x in p["t"].tolist()],
                f_orig=round(K_f, 1), cx_orig=round(cx * scale, 1),
                cy_orig=round(cy * scale, 1),
                err_corner_px=round(p["err_corner"], 2),
                line_res_px=round(p["line_res"], 2),
                corner_unc_pct=round(p["ident"], 2) if p["ident"] is not None else None,
                quad_proj_orig=[[round(x * scale, 1) for x in pt]
                                for pt in pr.reshape(-1, 2).tolist()],
                cam_center_m=[round(x, 3) for x in cam_center(p["R"], p["t"]).tolist()]))
            n4 += 1
        for b in borrowed:
            src = next(p for p in p4 if p["r"]["frame_id"] == b["pose_source_frame"])
            K_f = src["f"] * scale
            frames_out.append(dict(
                frame_id=b["frame_id"], frame_no=b["frame_no"], tier="3线借用",
                pose_source_frame=b["pose_source_frame"], med_px=b["med_px"],
                a_measured=src["a"], long01=src["long01"], y_sign=src["y_sign"],
                R_011=[[round(x, 6) for x in row] for row in src["R"].tolist()],
                t_011=[round(x, 4) for x in src["t"].tolist()],
                f_orig=round(K_f, 1), cx_orig=round(cx * scale, 1),
                cy_orig=round(cy * scale, 1)))

        out_calib.append(dict(
            video_id=int(vid), source="edge_lines",
            session_keys=sorted({r["session_key"] for r in rows if r.get("session_key")}),
            edge_size=[W, H], orig_size=[W0, H0], orientation=orient,
            moving=moving, pose_diffs=diffs, f_orig=round(f_orig, 1),
            ref_frame_id=frames_out[0]["frame_id"] if frames_out else None,
            frames=frames_out, borrow_rejected=rej))
        for b in rej:
            borrow_rej.append(dict(video_id=int(vid), **b))

    # ---- 与 session_pnp.json 对比（枚举 obj 四种约定，取最小差）----
    cmp_out = []
    if pnp11:
        for sk, v11 in pnp11.items():
            vid = str(v11.get("video"))
            mine = next((c for c in out_calib if c["video_id"] == int(vid)), None)
            if not mine or not mine["frames"]:
                cmp_out.append(dict(session_key=sk, video_id=int(vid), note="056 没解出这段"))
                continue
            R11 = np.array(v11["R"], float)
            t11 = np.array(v11["t"], float)
            f11 = v11["focal"]
            W0, H0 = v11["size"]
            K11 = np.array([[f11, 0, W0 / 2.0], [0, f11, H0 / 2.0], [0, 0, 1]], float)
            their_corners = np.array(v11["corners"], float).reshape(4, 2)
            best = None
            for long01 in (True, False):
                e1, e2 = (L, WDT) if long01 else (WDT, L)
                for s in (1.0, -1.0):
                    obj = np.array([[0, 0, 0], [e1, 0, 0],
                                    [e1, s * e2, 0], [0, s * e2, 0]], float)
                    pr, _ = cv2.projectPoints(obj, cv2.Rodrigues(R11)[0], t11, K11, None)
                    dmax = float(np.max(np.linalg.norm(
                        pr.reshape(-1, 2) - their_corners, axis=1)))
                    if best is None or dmax < best[0]:
                        best = (dmax, long01, s, obj)
            if best is None or best[0] > 8.0:
                cmp_out.append(dict(session_key=sk, video_id=int(vid),
                                    note="session_pnp 角序对不上（最大角差 %.1fpx）"
                                         % (best[0] if best else -1)))
                continue
            dmax, long01, s, obj = best
            ref = mine["frames"][0]
            Rm = np.array(ref["R_011"], float)
            tm = np.array(ref["t_011"])
            Cm = cam_center(Rm, tm)
            f_mine = ref["f_orig"]
            # 他们的相机中心换到「固定摆放」中心系：枚举 corner0 的 4 个物理位置 × 2 个 x 方向
            bestC = None
            for c0 in CORNERS_C:
                for sx in (1.0, -1.0):
                    ex = np.array([sx * L, 0, 0])
                    ey = np.array([0, sx * WDT, 0])
                    ez = np.cross(ex, ey)
                    if ez[2] < 0:
                        ey = -ey
                        ez = np.cross(ex, ey)
                    M11 = np.stack([ex / L, ey / WDT, ez], axis=1)
                    C = M11 @ cam_center(R11, t11) + np.array(c0)
                    dd = float(np.linalg.norm(C - Cm))
                    if bestC is None or dd < bestC[0]:
                        bestC = (dd, C)
            cmp_out.append(dict(
                session_key=sk, video_id=int(vid), f_ratio=round(f11 / f_mine, 3),
                cam_pos_diff_m=round(bestC[0], 3),
                cam_z_their=round(float(bestC[1][2]), 3),
                cam_z_mine=round(float(Cm[2]), 3),
                obj_proj_dmax_px=round(dmax, 2)))

    errs = [f["err_corner_px"] for c in out_calib for f in c["frames"]]
    lres = [f["line_res_px"] for c in out_calib for f in c["frames"]]
    ids = [f["corner_unc_pct"] for c in out_calib for f in c["frames"]
           if f.get("corner_unc_pct") is not None]
    stat = dict(
        videos_calibrated=len(out_calib), videos_uncalibratable=len(uncalibratable),
        frames_4line=n4, frames_3line_borrowed=n3b, borrow_rejected=len(borrow_rej),
        moving_videos=sum(1 for c in out_calib if c["moving"]),
        err_corner_px_median=round(float(np.median(errs)), 2) if errs else None,
        line_res_px_median=round(float(np.median(lres)), 2) if lres else None,
        ident_pct_median=round(float(np.median(ids)), 2) if ids else None,
        orientations={o: sum(1 for c in out_calib if c["orientation"].startswith(o))
                      for o in ("landscape", "portrait", "unknown")})

    world = dict(
        table="外沿 2.74 m × 1.525 m，台面 z=0，单位米",
        main="011/session_pnp 约定：原点=画面 corner0 对应的台角；x=corner0→corner1、"
             "y=corner0→corner3（方向跟画面角序，y 符号逐帧存 y_sign，即 011 的「y 取负」）；"
             "z=台面法线向上。R_011/t_011 = 世界→相机；焦距/主点 = 原视频像素",
        f_method="f 来自 rect_aspect（Zhang & He 2003，与 044/session_pnp 同源），"
                 "主点假设在画面中心；每帧独立解，不依赖帧数；同视频报中位",
        ambiguity="画面 corner0 对应哪个物理角有 4 重歧义（矩形 D2 对称），单张图定不了；"
                  "同视频内由 canon 角序规则保证自洽；跨视频的左右手未统一"
                  "（044 的 handed 字段即为此设），留给 058 用画面内容定",
        cam_center_m="相机中心在各自 obj 系里的坐标；跨视频对比见 comparison_session_pnp",
        v5="v5 修「obj z 指向台下」的方向 bug（canon 角序从上往下看顺时针）："
           "枚举 y 符号取相机 z>0 的解")

    out = dict(world=world, stats=stat, calibrated=out_calib,
               uncalibratable=uncalibratable, borrow_rejected=borrow_rej,
               comparison_session_pnp=cmp_out, video_dims=dims)
    json.dump(out, open(os.path.join(OUT, "calib_edge.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("标定视频 %d / 不能标定 %d；4线帧 %d、借用 %d、借用拒绝 %d、动机位视频 %d"
          % (stat["videos_calibrated"], stat["videos_uncalibratable"], n4, n3b,
             len(borrow_rej), stat["moving_videos"]))
    print("角重投影中位 %.2f px；线残差中位 %.2f px；角点不确定度中位 %.2f%% 台长"
          % (stat["err_corner_px_median"] or -1, stat["line_res_px_median"] or -1,
             stat["ident_pct_median"] or -1))
    print("方向分布：", stat["orientations"])
    for c in cmp_out:
        print("  ", c)
    print("CALIB_OK → %s/calib_edge.json" % OUT)


if __name__ == "__main__":
    main()
