# -*- coding: utf-8 -*-
"""任务-050 第五步：把服务器跟踪结果定稿成「贴视频的轨迹」（本机，纯 cv2）。

事实基线（先量再写，别猜）
--------------------------
* 固定机位 13 场：整段视频球台不动 → 一个位姿解释全片，证据叠加 100+ 帧，
  044 白线精配准能收敛到 0.1–2px。**这是可靠的主交付。**
* 手持/移动机位 7 场：逐帧模型四角彼此差 40–400px（实测），白线分数也不区分对错
  → 逐帧四角不可信。改法：挑帧精配准，再把「互相一致且残差小」的位姿聚成主位姿；
  聚不出来就照实标「未定稿」，不硬画。

输出 timeline.json：
  {sk, kind, W, H, video_w, mode: "fixed"|"clustered"|"failed",
   segs: [{frames, quad(原视频坐标), res_med, white, ok_ratio, support, refined}],
   timeline: [{f, seg, quad, inferred, white}]}
用法：
  python analysis/tbl50_timeline.py
"""
import argparse
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = r"E:/乒乓球动作识别"
for p in (MAIN + "/analysis", MAIN + "/backend", os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import tbl44_geom as G        # noqa: E402
import tbl44_pipeline as PL   # noqa: E402
from tbl44_posegrid import load_grays  # noqa: E402

OUT50 = DATA_ROOT + "/_wb_050"
RES_OK = 2.0        # 白线级残差阈值
RES_MAX = 4.0       # 超过就不算「贴住」
CLUSTER_PX = 12.0   # 位姿一致性：四角平均点距 ≤12px 算同一个位姿


def try_refine(gs, q0, coarse=0.10):
    """一次精配准（带撒候选）→ dict 或 None。"""
    H, W = gs[0].shape[:2]
    ff = G.fit_pose_f(gs[0], q0, W, H)
    f0 = (ff or {}).get("f")
    if f0 is None:
        b = PL.quad_to_pose(np.asarray(q0, float), W, H) if hasattr(PL, "quad_to_pose") else None
        f0 = b[2] if b else None
    try:
        q, pose, info, f2 = PL.refine_from_quad(gs, q0, f0, multi=True, coarse_rel=coarse)
    except Exception:
        return None
    if q is None:
        return None
    # ⚠ 精配准把位姿定在**白线内沿**（L_INNER/W_INNER）上；quad_from_pose 默认给外沿，
    # 直接用会把四条边系统性地推到白线外侧约半个线宽（实测 +2.5px）。这里改投影内沿。
    q_in = G.project_rect(pose, float(f2), W, H, G.L_INNER, G.W_INNER)
    return dict(quad=np.asarray(q_in, float), pose=pose, f=float(f2),
                res=info.get("res_med"), white=info.get("white_score"),
                ok_ratio=info.get("ok_ratio"), conf=info.get("conf"))


def cluster_poses(cands, px=CLUSTER_PX):
    """把若干候选位姿按四角一致性聚类 → [(成员, 代表位姿)]，按成员数降序。"""
    groups = []
    for c in cands:
        placed = False
        for g in groups:
            d = float(np.mean(np.linalg.norm(c["quad"] - g["ref"]["quad"], axis=1)))
            if d <= px:
                g["mem"].append(c)
                # 代表位姿取成员里残差最小的
                if (c["res"] or 99) < (g["ref"]["res"] or 99):
                    g["ref"] = c
                placed = True
                break
        if not placed:
            groups.append(dict(mem=[c], ref=c))
    groups.sort(key=lambda g: -len(g["mem"]))
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default=os.path.join(OUT50, "track"))
    ap.add_argument("--out", default=os.path.join(OUT50, "timeline"))
    ap.add_argument("--session", nargs="*", default=None)
    ap.add_argument("--probe", type=int, default=6, help="移动机位挑几帧做精配准")
    ap.add_argument("--attempts", type=int, default=2, help="同一初值撒候选的重复次数（撒候选有随机性）")
    ap.add_argument("--run-quads", default=os.path.join(OUT50, "eval", "quads_mv.json"),
                    help="第三轮模型直接出的四角（精配准的另一个起手，044 用它收敛得很好）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vs = json.load(open(os.path.join(a.track, "_videosize.json"), encoding="utf-8"))
    runq = {}
    if os.path.exists(a.run_quads):
        for r in json.load(open(a.run_quads, encoding="utf-8")):
            if r.get("ok") and r.get("quad") and r.get("W"):
                runq[r["sk"]] = (np.asarray(r["quad"], float), int(r["W"]), int(r["H"]))
    files = sorted(f for f in os.listdir(a.track)
                   if f.endswith(".json") and not f.startswith("_"))
    rows = []
    for fn in files:
        rec = json.load(open(os.path.join(a.track, fn), encoding="utf-8"))
        sk = rec["sk"]
        if a.session and sk not in set(a.session):
            continue
        quads = rec.get("quads") or []
        if not quads:
            rows.append(dict(sk=sk, ok=False, mode="failed", reason="跟踪无可信四角"))
            print("%-26s 无可信四角" % sk, flush=True)
            continue
        gs = load_grays(sk, 6)
        if not gs:
            rows.append(dict(sk=sk, ok=False, mode="failed", reason="本机无帧"))
            print("%-26s 本机无帧" % sk, flush=True)
            continue
        Hf, Wf = gs[0].shape
        vw = (vs.get(sk) or {}).get("W") or Wf
        s = Wf / float(vw)                      # 本机帧空间 → 原视频坐标
        ent = [dict(f=int(e["f"]), quad=np.asarray(e["quad"], float) * s,
                    white=e.get("score"), inferred=bool(e.get("inferred", False)))
               for e in quads]
        kind = rec.get("kind", "fixed")
        Q = np.array([e["quad"] for e in ent])
        med = np.median(Q, axis=0)
        # 第三轮模型单帧四角（换算到同一个帧空间）——044 用它当起手收敛最好
        alt = None
        if sk in runq:
            q_a, w_a, h_a = runq[sk]
            if abs(w_a - Wf) <= 2 and abs(h_a - Hf) <= 2:
                alt = q_a
        fixed = None
        if kind == "fixed":
            # 起手：模型单帧四角 > 白线分最高的采样帧 > 多帧中位；撒候选是随机的，多试几次取最好
            order = np.argsort([-(e.get("white") or 0) for e in ent])
            starts = ([alt] if alt is not None else []) + [ent[i]["quad"] for i in order[:2]] + [med]
            cands = []
            for q0 in starts:
                for _ in range(a.attempts):
                    c = try_refine(gs, q0, coarse=0.10)
                    if c is not None:
                        cands.append(c)
                    if c is not None and (c["res"] or 99) <= RES_OK:
                        break
                if cands and min((c["res"] or 99) for c in cands) <= RES_OK:
                    break
            if cands:
                best = min(cands, key=lambda c: (99 if c["res"] is None else c["res"]))
                if (best["res"] or 99) <= RES_MAX:
                    fixed = best
            mode = "fixed" if fixed else "failed"
        else:
            # 移动机位：模型四角 + 白线分最高的若干帧分别精配准，按四角一致性聚位姿。
            # 单帧能收敛到白线级也算一条证据（support 会照实记下来）。
            order = np.argsort([-(e.get("white") or 0) for e in ent])[:a.probe]
            starts = ([alt] if alt is not None else []) + [ent[i]["quad"] for i in order]
            cands = [c for c in (try_refine(gs, q0, coarse=0.10) for q0 in starts)
                     if c is not None]
            groups = cluster_poses(cands) if cands else []
            good = [g for g in groups if (g["ref"]["res"] or 99) <= RES_MAX]
            if good:
                fixed = good[0]["ref"]
                fixed["support"] = len(good[0]["mem"])
                mode = "clustered"
            else:
                mode = "failed"
        if fixed is None:
            rows.append(dict(sk=sk, ok=False, mode="failed",
                             reason="精配准定不了稿（白线证据不足或位姿互相矛盾）",
                             W=Wf, H=Hf, video_w=vw, n_frames=rec.get("n_frames"),
                             n_est=len(ent), kind=kind))
            print("%-26s %-6s 未定稿（白线证据不足/位姿矛盾）" % (sk, kind), flush=True)
            continue
        q_vid = (fixed["quad"] / s)
        seg = dict(frames=[e["f"] for e in ent], n=len(ent), quad=q_vid.tolist(),
                   pose={k: np.asarray(fixed["pose"][k]).tolist() for k in ("rvec", "tvec")},
                   f_used=fixed.get("f"),
                   res_med=fixed["res"], white=fixed["white"], ok_ratio=fixed["ok_ratio"],
                   conf=fixed.get("conf"), f=fixed.get("f"),
                   support=fixed.get("support", len(ent)), refined=True)
        tl = [dict(f=e["f"], seg=0, quad=seg["quad"], ok=True,
                   inferred=bool(e.get("inferred", False)), white=e.get("white"))
              for e in ent]
        tl.sort(key=lambda x: x["f"])
        rows.append(dict(sk=sk, ok=True, mode=mode, kind=kind, n_frames=rec.get("n_frames"),
                         step=rec.get("step"), n_est=len(ent), n_good=rec.get("n_good"),
                         W=Wf, H=Hf, video_w=vw, n_seg=1, segs=[seg], timeline=tl,
                         res_med=fixed["res"], white=fixed["white"],
                         ok_ratio=fixed["ok_ratio"], support=seg["support"],
                         frames_ok=len(tl)))
        print("%-26s %-8s %-7s res %5s px  白线 %.2f  支持 %d 帧  覆盖 %d 帧"
              % (sk, kind, mode,
                 "-" if fixed["res"] is None else "%.2f" % fixed["res"],
                 fixed["white"] or 0, seg["support"], len(tl)), flush=True)
    pj = os.path.join(a.out, "timeline.json")
    json.dump(rows, open(pj, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_ok = sum(1 for r in rows if r.get("ok"))
    print("TIMELINE_OK %d/%d 场定稿 → %s" % (n_ok, len(rows), pj))


if __name__ == "__main__":
    main()
