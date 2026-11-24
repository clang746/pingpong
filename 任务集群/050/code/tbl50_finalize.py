# -*- coding: utf-8 -*-
"""任务-050 第六步：把「所有已经验证过的位姿」合成最终时间线（本机，纯 cv2）。

为什么要合并
------------
同一个固定机位场次，历史上算过好几种位姿，彼此不是替代关系而是**候选**：
  ① 第三轮评测（eval_mv.json）里已经精配准成功并**存下来的位姿**（15 场 res≤2px）
  ② 本次跟踪定稿（timeline.json）重算出来的位姿
  ③ 服务器跟踪的聚合四角（没有精配准，作为兜底）
精配准的撒候选带随机性，重跑会得到不同结果——所以正确做法不是「重跑一次定输赢」，
而是把所有算出来过的位姿都当候选，**按各自的边缘残差挑最小的那个**，并且把残差写进
时间线里，谁都能复核。

输出：timeline/final.json
  {sk, kind, ok, mode, res_med, white, source, W, H, video_w,
   timeline:[{f, quad(原视频坐标), inferred, white}]}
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
from tbl44_posegrid import load_grays  # noqa: E402

OUT50 = DATA_ROOT + "/_wb_050"
RES_OK = 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=os.path.join(OUT50, "eval", "eval_mv.json"))
    ap.add_argument("--timeline", default=os.path.join(OUT50, "timeline", "timeline.json"))
    ap.add_argument("--track", default=os.path.join(OUT50, "track"))
    ap.add_argument("--out", default=os.path.join(OUT50, "timeline", "final.json"))
    a = ap.parse_args()
    vs = json.load(open(os.path.join(a.track, "_videosize.json"), encoding="utf-8"))
    ev = {}
    if os.path.exists(a.eval):
        for r in json.load(open(a.eval, encoding="utf-8"))["rows"]:
            if r.get("ok") and r.get("pose"):
                ev[r["sk"]] = r
    tl = {}
    if os.path.exists(a.timeline):
        for r in json.load(open(a.timeline, encoding="utf-8")):
            tl[r["sk"]] = r
    files = sorted(f for f in os.listdir(a.track)
                   if f.endswith(".json") and not f.startswith("_"))
    out = []
    for fn in files:
        rec = json.load(open(os.path.join(a.track, fn), encoding="utf-8"))
        sk = rec["sk"]
        quads = rec.get("quads") or []
        if not quads:
            out.append(dict(sk=sk, ok=False, reason="跟踪无可信四角"))
            continue
        gs = load_grays(sk, 1)
        if not gs:
            out.append(dict(sk=sk, ok=False, reason="本机无帧"))
            continue
        Hf, Wf = gs[0].shape
        vw = (vs.get(sk) or {}).get("W") or Wf
        s = Wf / float(vw)
        cands = []
        # ① 评测阶段存下来的位姿
        r = ev.get(sk)
        if r is not None:
            try:
                pose = {k: np.asarray(r["pose"][k], float) for k in ("rvec", "tvec")}
                # 用白线内沿投影（位姿就定在内沿上），否则四条边系统性外移半个线宽
                q = G.project_rect(pose, float(r["f"]), Wf, Hf, G.L_INNER, G.W_INNER)
                cands.append(dict(src="eval_mv", quad=q, res=r.get("res_med"),
                                  white=r.get("white"), ok_ratio=r.get("ok_ratio")))
            except Exception:
                pass
        # ② 本次跟踪定稿
        t = tl.get(sk)
        if t and t.get("ok") and t.get("segs"):
            sg = t["segs"][0]
            if sg.get("pose") and sg.get("f_used"):
                pw = {k: np.asarray(sg["pose"][k], float) for k in ("rvec", "tvec")}
                q_ref = G.project_rect(pw, float(sg["f_used"]), Wf, Hf, G.L_INNER, G.W_INNER)
            else:
                q_ref = np.asarray(sg["quad"], float) * s
            cands.append(dict(src="track_refine", quad=q_ref,
                              res=sg.get("res_med"), white=sg.get("white"),
                              ok_ratio=sg.get("ok_ratio"), support=sg.get("support")))
        # ③ 兜底：跟踪聚合四角
        med = np.median(np.array([e["quad"] for e in quads]), axis=0) * s
        wmed = float(np.median([e.get("score") or 0 for e in quads])) / 100.0
        cands.append(dict(src="track_raw", quad=med, res=None, white=wmed, ok_ratio=None))
        with_res = [c for c in cands if c.get("res") is not None]
        if with_res:
            best = min(with_res, key=lambda c: c["res"])
        else:
            best = cands[-1]
        ok = bool(best.get("res") is not None and best["res"] <= 4.0)
        q_vid = (np.asarray(best["quad"], float) / s)
        timeline = [dict(f=int(e["f"]), quad=q_vid.tolist(),
                         inferred=bool(e.get("inferred", False)),
                         white=e.get("score")) for e in quads]
        out.append(dict(sk=sk, ok=ok, kind=rec.get("kind"), mode=best["src"],
                        res_med=best.get("res"), white=best.get("white"),
                        ok_ratio=best.get("ok_ratio"), source=best["src"],
                        support=best.get("support"),
                        W=Wf, H=Hf, video_w=vw, n_frames=rec.get("n_frames"),
                        step=rec.get("step"), n_est=len(quads), timeline=timeline))
        print("%-26s %-6s %-13s res %7s  白线 %5s  覆盖 %d 帧  %s"
              % (sk, rec.get("kind"), best["src"],
                 "-" if best.get("res") is None else "%.2f" % best["res"],
                 "-" if best.get("white") is None else "%.2f" % best["white"],
                 len(timeline), "白线级" if ok else "仅兜底"), flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_ok = sum(1 for r in out if r.get("ok"))
    n_fix = sum(1 for r in out if r.get("ok") and r.get("kind") == "fixed")
    n_mov = sum(1 for r in out if r.get("ok") and r.get("kind") == "moving")
    print("FINAL_OK %d/%d（固定机位 %d，移动机位 %d）→ %s"
          % (n_ok, len(out), n_fix, n_mov, a.out))


if __name__ == "__main__":
    main()
