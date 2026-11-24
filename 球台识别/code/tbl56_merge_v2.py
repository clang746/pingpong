# -*- coding: utf-8 -*-
"""任务-056 第二步 · 阶段六：合并出 calib_edge_v2.json（v1 不动）。

来源
----
· v1（`calib_edge.json`，72 段 / 112 帧）：056 的 rect_aspect + IPPE 位姿，**原样保留**；
· 050 ident v2（`ident.json`，167 帧）：补上 v1 拒掉的 55 帧 → 新增 21 个视频；
· `profile_frames.json`：剖面似然的 σ(f)/f、σ(c)；
· `consistency.json`：同视频 ORB 背景 + f 一致性（动机位 vs 画线不一致）。

为什么 two 法都有时仍用 v1 的位姿（而不是「取 σ_c 小的」）
--------------------------------------------------------
两法的 σ(c) 中位只差 6%（0.193 vs 0.192），112 帧里 A 更小 42 帧、B 更小 70 帧——
按这个差异切换世界系（obj 系 ↔ 中心系）得不偿失，058 会在坐标上看到跳变。
所以：**both 帧 = v1 的 R_011/t_011/f_orig 原样**，把两法的 f、高度、σ 都写进 json 供核对。

质量分档（按 167 帧的分布定，见结果文档）
----------------------------------------
  good：σ(f)/f ≤ 10% 且 σ(c) ≤ 0.30 m
  ok  ：σ(f)/f ≤ 20% 且 σ(c) ≤ 0.50 m
  low ：其余
视频级再叠两条：moving（机位动过）与 line_inconsistent（机位没动但 f 不一致）
→ 整段降一档，并在视频记录里写明原因。

用法（CPU，服务器）：
  /gemini/code/envs/zs10/bin/python tbl56_merge_v2.py
"""
import json
import os

import numpy as np

A = "/gemini/data-1/tbl50_human_all"
OUT = "/gemini/data-1/tbl56/calib_edge_v2.json"
V1 = "/gemini/data-1/tbl56/calib_edge.json"
PROF = "/gemini/data-1/tbl56/profile_frames.json"
CONS = "/gemini/data-1/tbl56/consistency.json"
IDENT = "/gemini/data-1/tbl50_human_all/ident.json"
VID = "/gemini/data-1/videos"

L, WDT = 2.74, 1.525
A2, B2 = L / 2.0, WDT / 2.0
CORNERS_C = [[A2, B2, 0.0], [A2, -B2, 0.0], [-A2, -B2, 0.0], [-A2, B2, 0.0]]

# 中心系 → corner0 原点系：u=(-1,0,0) 沿长边、v=(0,-1,0) 沿短边，u×v=(0,0,1) 指向上
# obj 四角 = [0,0] / [0,WDT] / [L,WDT] / [L,0]，对应 CORNERS 的 C0/C1/C2/C3
M_CO = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
C0_CO = np.array(CORNERS_C[0])
OBJ4 = np.array([[0, 0, 0], [0, WDT, 0], [L, WDT, 0], [L, 0, 0]], float)

THR_GOOD = (10.0, 0.30)
THR_OK = (20.0, 0.50)


def orig_size(vid, cache):
    if vid not in cache:
        import cv2
        cap = cv2.VideoCapture(os.path.join(VID, "v%d.mp4" % vid))
        cache[vid] = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                      int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        cap.release()
    return cache[vid]


def center_to_obj(theta):
    """050 中心系 θ → (R_011, t_011)（corner0 原点系，z 向上）。"""
    import cv2
    R, _ = cv2.Rodrigues(np.asarray(theta[:3], float).reshape(3))
    t = np.asarray(theta[3:6], float)
    R11 = R @ M_CO
    t11 = R @ C0_CO + t
    return R11, t11


def grade(sf, sc, moving, line_inc):
    if sf is None or sc is None:
        return "low"
    if sf <= THR_GOOD[0] and sc <= THR_GOOD[1]:
        g = "good"
    elif sf <= THR_OK[0] and sc <= THR_OK[1]:
        g = "ok"
    else:
        g = "low"
    if moving or line_inc:
        g = {"good": "ok", "ok": "low", "low": "low"}[g]
    return g


def obj_of(long01, sy):
    """056 v1 的 obj 四角（corner0 原点，x 沿 0->1，sy 是 y 符号）。"""
    e1, e2 = (L, WDT) if long01 else (WDT, L)
    return [[0, 0, 0], [e1, 0, 0], [e1, sy * e2, 0], [0, sy * e2, 0]]


def selftest():
    """验证 center_to_obj 的刚体变换：obj 四角的投影必须与中心系 CORNERS 完全一致。"""
    import cv2
    R, _ = cv2.Rodrigues(np.array([0.3, -0.5, 0.8]))
    t = np.array([1.0, -2.0, 6.0])
    f = 900.0
    R11, t11 = center_to_obj([0.3, -0.5, 0.8, 1.0, -2.0, 6.0, f])
    C = np.array(CORNERS_C, float)

    def pr(X, R, t):
        Xc = X @ R.T + t
        return np.stack([f * Xc[:, 0] / Xc[:, 2] + 480, f * Xc[:, 1] / Xc[:, 2] + 270], 1)
    d = float(np.max(np.abs(pr(OBJ4, R11, t11) - pr(C, R, t))))
    assert d < 1e-6, "center_to_obj 变换不对：最大投影差 %.3g px" % d
    return d


def main():
    err = selftest()
    print("自检：world 变换投影最大差 %.2e px（应 <1e-6）" % err)
    v1 = json.load(open(V1, encoding="utf-8"))
    prof = {r["frame_id"]: r for r in json.load(open(PROF, encoding="utf-8"))["rows"]
            if r.get("ok")}
    cons = {r["video_id"]: r for r in json.load(open(CONS, encoding="utf-8"))["rows"]}
    ident = json.load(open(IDENT, encoding="utf-8"))

    dims = {}
    videos = {}

    # ---- v1 的视频（72 段）：位姿原样 ----
    for c in v1["calibrated"]:
        vid = str(c["video_id"])
        W0, H0 = c["orig_size"]
        scale = W0 / c["edge_size"][0]
        cst = cons.get(vid, {})
        line_inc = cst.get("verdict", "").startswith("机位没动但 f 不一致")
        frames = []
        for fr in c["frames"]:
            if fr.get("tier") != "4线":
                continue
            p = prof.get(fr["frame_id"], {})
            sf = p.get("sigma_f_pct_prof")
            sc = p.get("sigma_c_m")
            fA = p.get("f_best")
            # agree：两法 f 差 ≤10% 且高度差 ≤15cm（用 profile 的最优 f 与 v1 的 f_orig 比）
            fA_edge = float(fr["f_orig"]) / scale
            hA = float(fr["cam_center_m"][2])
            fB, hB = p.get("f_best"), p.get("h_best")
            agree = None
            if fB and hB is not None:
                agree = bool(abs(fB / fA_edge - 1) <= 0.10 and abs(hB - hA) <= 0.15)
            frames.append(dict(
                frame_id=fr["frame_id"], frame_no=fr["frame_no"], tier="4线",
                method="both", pose_from="rect_aspect",
                R_011=fr["R_011"], t_011=fr["t_011"],
                f_orig=fr["f_orig"], cx_orig=fr["cx_orig"], cy_orig=fr["cy_orig"],
                cam_center_m=fr["cam_center_m"],
                line_res_px=fr["line_res_px"], corner_unc_pct=fr.get("corner_unc_pct"),
                err_corner_px=fr.get("err_corner_px"),
                sigma_f_pct=round(sf, 2) if sf is not None else None,
                sigma_c_m=round(sc, 3) if sc is not None else None,
                sigma_f_pct_other=round(p["sigma_f_pct_local"], 2) if p.get("sigma_f_pct_local") else None,
                f_ident_v2_edge=round(fB, 1) if fB else None,
                h_ident_v2=round(hB, 3) if hB is not None else None,
                agree=agree,
                wide_angle=bool(fA_edge / c["edge_size"][0] < 0.6),
                f_over_w=round(fA_edge / c["edge_size"][0], 3),
                quality=grade(sf, sc, c.get("moving"), line_inc),
                obj_corners=obj_of(bool(fr.get("long01", True)), float(fr.get("y_sign", 1.0))),
                quad_proj_orig=fr.get("quad_proj_orig")))
        videos[vid] = dict(
            video_id=int(vid), source="edge_lines", n_frames=len(frames),
            session_keys=c["session_keys"], edge_size=c["edge_size"],
            orig_size=[W0, H0], orientation=c["orientation"],
            moving=c.get("moving"), line_inconsistent=line_inc,
            bg_evidence=cst.get("bg"), f_ratio_same_video=cst.get("f_ratio"),
            f_orig=c["f_orig"], ref_frame_id=c["ref_frame_id"], frames=frames,
            borrow_rejected=c.get("borrow_rejected", []))

    # ---- 补上 050 解出、v1 没收的帧（可能落在已有视频里，也可能开新视频） ----
    byvid = {}
    for fid, v in ident.items():
        if v.get("ok") and v.get("tier") == "4线":
            byvid.setdefault(str(v["video_id"]), []).append(fid)
    added_vid, added_frames = 0, 0

    def make_frame(fid, scale, W, H0, line_inc, W0):
        iv = ident[fid]
        p = prof.get(fid, {})
        R11, t11 = center_to_obj(np.array(iv["theta"], float))
        fB = p.get("f_best") or iv["f"]
        return dict(
            frame_id=fid, frame_no=int(fid.split("_f")[1]), tier="4线",
            method="ident_v2", pose_from="ident_v2",
            R_011=[[round(x, 6) for x in row] for row in R11.tolist()],
            t_011=[round(x, 4) for x in t11.tolist()],
            f_orig=round(fB * scale, 1), cx_orig=round(W / 2.0 * scale, 1),
            cy_orig=round(H0 / 2.0, 1),
            cam_center_m=[round(x, 3) for x in (-R11.T @ t11).tolist()],
            line_res_px=round(p["rms_best"], 2) if p.get("rms_best") else None,
            corner_unc_pct=iv.get("ident_pct"), err_corner_px=None,
            sigma_f_pct=round(p["sigma_f_pct_prof"], 2) if p.get("sigma_f_pct_prof") else None,
            sigma_c_m=round(p["sigma_c_m"], 3) if p.get("sigma_c_m") else None,
            sigma_f_pct_other=round(p["sigma_f_pct_local"], 2) if p.get("sigma_f_pct_local") else None,
            f_ident_v2_edge=round(fB, 1), h_ident_v2=round(p.get("h_best") or 0, 3),
            agree=None, wide_angle=bool(fB / W < 0.6), f_over_w=round(fB / W, 3),
            quality=grade(p.get("sigma_f_pct_prof"), p.get("sigma_c_m"), False, line_inc),
            obj_corners=OBJ4.tolist())

    for vid, fids in sorted(byvid.items(), key=lambda x: int(x[0])):
        fids = sorted(fids)
        cst = cons.get(vid, {})
        line_inc = cst.get("verdict", "").startswith("机位没动但 f 不一致")
        if vid in videos:
            v = videos[vid]
            have = {f["frame_id"] for f in v["frames"]}
            miss = [f for f in fids if f not in have]
            if not miss:
                continue
            scale = v["orig_size"][0] / v["edge_size"][0]
            for fid in miss:
                v["frames"].append(make_frame(fid, scale, v["edge_size"][0],
                                              v["orig_size"][1], line_inc, v["orig_size"][0]))
                added_frames += 1
            v["frames"].sort(key=lambda f: f["frame_no"])
            v["n_frames"] = len(v["frames"])
            v["line_inconsistent"] = line_inc
            continue
        W0, H0 = orig_size(int(vid), dims)
        W, H = ident[fids[0]]["W"], ident[fids[0]]["H"]
        scale = W0 / W
        frames = [make_frame(fid, scale, W, H0, line_inc, W0) for fid in fids]
        videos[vid] = dict(
            video_id=int(vid), source="edge_lines", n_frames=len(frames),
            session_keys=sorted({ident[f].get("session_key") for f in fids if ident[f].get("session_key")}),
            edge_size=[W, H], orig_size=[W0, H0],
            orientation="landscape" if W0 >= H0 else "portrait",
            moving=None, line_inconsistent=line_inc,
            bg_evidence=cst.get("bg"), f_ratio_same_video=cst.get("f_ratio"),
            f_orig=round(float(np.median([fr["f_orig"] for fr in frames])), 1),
            ref_frame_id=frames[0]["frame_id"], frames=frames, borrow_rejected=[])
        added_frames += len(frames)
        added_vid += 1

    # ---- 统计 ----
    have_vid = {v["video_id"] for v in videos.values()}
    uncal = [u for u in v1["uncalibratable"] if u["video_id"] not in have_vid]
    allf = [f for v in videos.values() for f in v["frames"]]
    from collections import Counter
    gc = Counter(f["quality"] for f in allf)
    mc = Counter(f["method"] for f in allf)
    wide = [f for f in allf if f["wide_angle"]]
    wl = [f["line_res_px"] for f in wide if f.get("line_res_px")]
    nl = [f["line_res_px"] for f in allf if f.get("line_res_px") and not f["wide_angle"]]
    sf_all = [f["sigma_f_pct"] for f in allf if f.get("sigma_f_pct") is not None]
    sc_all = [f["sigma_c_m"] for f in allf if f.get("sigma_c_m") is not None]

    stat = dict(
        videos_calibrated=len(videos),
        videos_v1=len(v1["calibrated"]),
        videos_added=added_vid,
        videos_uncalibratable=len(uncal),
        uncalibratable_why={},
        frames_total=len(allf), frames_added=added_frames,
        by_method=dict(mc), by_quality=dict(gc),
        agree_rate=dict(n=sum(1 for f in allf if f.get("agree") is True),
                        of=sum(1 for f in allf if f.get("agree") is not None)),
        wide_angle_frames=len(wide),
        line_res_wide_px=round(float(np.median(wl)), 2) if wl else None,
        line_res_normal_px=round(float(np.median(nl)), 2) if nl else None,
        sigma_f_pct_median=round(float(np.median(sf_all)), 2) if sf_all else None,
        sigma_c_m_median=round(float(np.median(sc_all)), 3) if sc_all else None,
        moving_videos=sum(1 for v in videos.values() if v.get("moving")),
        line_inconsistent_videos=sorted(int(v) for v in videos
                                        if videos[v].get("line_inconsistent")),
        thresholds=dict(good=THR_GOOD, ok=THR_OK,
                        note="σ(f)/f 剖面 Δχ²=9 区间；σ(c) 用同一膨胀因子；视频级 moving/"
                             "line_inconsistent 再降一档"))

    world = dict(v1["world"])
    world.update(dict(
        v2="v2 在 v1 基础上：①补上 050 ident v2 解出、v1 拒掉的帧（method=ident_v2），"
           "标定视频 72→%d；②每帧加 sigma_f_pct（剖面似然 Δχ²=9 区间）、sigma_c_m、"
           "agree（两法 f 差≤10%% 且高度差≤15cm）、wide_angle（f/W<0.6）；"
           "③视频级加 line_inconsistent（机位没动但同视频 f 差>15%%=画线不一致）" % len(videos),
        pose_choice="both 帧一律用 v1 的 rect_aspect 位姿（两法 σ(c) 只差 6%%，"
                    "按它切世界系会让 058 看到坐标跳变）；ident_v2 帧用 050 的位姿，"
                    "已转到同一 corner0 原点约定（obj x 沿短边、y 取负、z 向上）",
        ident_v2_convention="corner0=(A,B,0)；x=(0,-1,0)（沿短边 WDT）；y=(1,0,0)；z=(0,0,1)"))

    out = dict(world=world, stats=stat,
               calibrated=[videos[k] for k in sorted(videos, key=int)],
               uncalibratable=uncal,
               borrow_rejected=v1["borrow_rejected"],
               comparison_session_pnp=v1["comparison_session_pnp"],
               video_dims=dims)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("标定视频 %d（v1 %d + 新增 %d）；帧 %d（新增 %d）"
          % (stat["videos_calibrated"], stat["videos_v1"], added_vid,
             len(allf), added_frames))
    print("method：", dict(mc), " quality：", dict(gc))
    print("agree：%d/%d（两法 f 差≤10%% 且高度差≤15cm）"
          % (stat["agree_rate"]["n"], stat["agree_rate"]["of"]))
    print("σ(f)/f 中位 %.2f%%；σ(c) 中位 %.3f m"
          % (stat["sigma_f_pct_median"], stat["sigma_c_m_median"]))
    print("超广角 f/W<0.6：%d 帧，线残差中位 %s px（其余 %s px）"
          % (stat["wide_angle_frames"], stat["line_res_wide_px"], stat["line_res_normal_px"]))
    print("机位动过 %d 段；画线不一致 %s"
          % (stat["moving_videos"], stat["line_inconsistent_videos"]))
    print("不能标定 %d 段（v1 是 %d 段，其中 %d 段被 050 的解救回来了）"
          % (len(uncal), len(v1["uncalibratable"]),
             len(v1["uncalibratable"]) - len(uncal)))
    print("MERGE_OK -> %s" % OUT)


if __name__ == "__main__":
    main()
