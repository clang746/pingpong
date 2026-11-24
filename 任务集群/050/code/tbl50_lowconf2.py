# -*- coding: utf-8 -*-
"""任务-050 第十六轮：用「锚点质量 + 相邻锚点一致性」做低把握判据，并在 101 帧上验。

负责人 11-18 第 3 条：先把每个锚点的 t/conf/in5/med/面积 存下来，再做一致性判据。
`tbl50_vtrack.py` 现在会写 `anchors_meta` 与 `anchor_consistency`，这个脚本是消费端。

判据（全部只看跟踪结果，不看真值）：
  整段级：pass_rate = 锚点数/采样数、锚点 conf 中位、缺口占比、面积离群帧占比
  局部级：覆盖该帧的那一对锚点，单应补偿后四角残差 resid_pct（% 台面长边）
  低把握 = 整段级不合格 或 局部 resid 超阈值

验证：用 101 帧组员的线当尺子，看「判成低把握」与「实际误差 >5%」的重合度。

用法：
  python tbl50_lowconf2.py --track /gemini/data-1/tbl50_human/tracks_all_v2.json \
      --eval /gemini/data-1/tbl50_human/eval_track_all_v2.json
"""
import argparse
import json

import numpy as np

H = "/gemini/data-1/tbl50_human"


def base_key(sk):
    p = sk.rsplit("_", 1)
    return p[0] if len(p) == 2 and len(p[1]) == 6 and all(c in "0123456789abcdef" for c in p[1]) else sk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default=H + "/tracks_all_v2.json")
    ap.add_argument("--human", default=H + "/labels.json")
    ap.add_argument("--eval", default=H + "/eval_track_all_v2.json")
    ap.add_argument("--resid-thr", type=float, default=3.0, help="相邻锚点残差上限（%% 长边）")
    ap.add_argument("--pass-rate-min", type=float, default=0.15)
    ap.add_argument("--conf-min", type=float, default=0.60)
    ap.add_argument("--out", default=H + "/lowconf_v2.json")
    a = ap.parse_args()
    T = json.load(open(a.track, encoding="utf-8"))
    rows = json.load(open(a.human, encoding="utf-8"))
    ev = {}
    try:
        ev = {r["frame_id"]: r["pct"] for r in json.load(open(a.eval, encoding="utf-8"))}
    except Exception:
        pass

    # ---------- 整段级 ----------
    per = {}
    print("%-4s %6s %7s %7s %8s %9s %9s %8s" % (
        "vid", "锚", "通过率", "conf中位", "缺口%", "残差p90", "残差max", "低把握"))
    for k in sorted(T, key=lambda x: int(x)):
        v = T[k]
        am = v.get("anchors_meta") or []
        cons = [c["resid_pct"] for c in (v.get("anchor_consistency") or [])
                if c.get("resid_pct") is not None]
        n = v.get("n") or 1
        confs = [x["conf"] for x in am if x.get("conf") is not None]
        pass_rate = (len(am) / float(v.get("sampled") or 1)) if v.get("ok") else 0.0
        gap_pct = 100.0 * (v.get("max_gap") or 0) / n
        r90 = float(np.percentile(cons, 90)) if cons else 0.0
        rmax = float(np.max(cons)) if cons else 0.0
        reasons = []
        if not v.get("ok"):
            reasons.append("无锚点")
        else:
            if pass_rate < a.pass_rate_min:
                reasons.append("通过率低")
            if confs and float(np.median(confs)) < a.conf_min:
                reasons.append("conf低")
            if gap_pct > 15:
                reasons.append("缺口大")
            if r90 > a.resid_thr:
                reasons.append("锚点不一致")
        per[k] = dict(reasons=reasons, pass_rate=pass_rate,
                      conf_med=float(np.median(confs)) if confs else None,
                      gap_pct=gap_pct, resid_p90=r90, resid_max=rmax)
        print("%-4s %6d %6.2f %8s %7.0f %8.2f %9.2f %8s" % (
            k, len(am), pass_rate,
            "%.2f" % per[k]["conf_med"] if confs else "-", gap_pct, r90, rmax,
            ",".join(reasons) or "-"))

    nflag = sum(1 for p in per.values() if p["reasons"])
    print("整段级低把握：%d/%d 段" % (nflag, len(per)))

    # ---------- 局部级（只看被标过的帧） ----------
    scored = []
    for r in rows:
        fid, vid, fno = r["frame_id"], str(r["video_id"]), int(r["frame_no"])
        v = T.get(vid) or {}
        am = v.get("anchors_meta") or []
        if not am:
            scored.append(dict(frame_id=fid, low=True, why="无锚点", pct=ev.get(fid)))
            continue
        ts = [int(x["t"]) for x in am]
        lo = max([t for t in ts if t <= fno], default=ts[0])
        hi = min([t for t in ts if t >= fno], default=ts[-1])
        resid = None
        for c in (v.get("anchor_consistency") or []):
            if int(c["a"]) == lo and int(c["b"]) == hi:
                resid = c.get("resid_pct")
                break
        low = bool(per.get(vid, {}).get("reasons")) or (resid is not None and resid > a.resid_thr)
        why = []
        if per.get(vid, {}).get("reasons"):
            why += per[vid]["reasons"]
        if resid is not None and resid > a.resid_thr:
            why.append("局部残差%.1f%%" % resid)
        scored.append(dict(frame_id=fid, low=low, why=",".join(why), pct=ev.get(fid), resid=resid))

    # ---------- 验：低把握 vs 实际 >5% ----------
    has = [s for s in scored if s["pct"] is not None]
    tp = sum(1 for s in has if s["low"] and s["pct"] > 5)
    fp = sum(1 for s in has if s["low"] and s["pct"] <= 5)
    fn = sum(1 for s in has if (not s["low"]) and s["pct"] > 5)
    tn = sum(1 for s in has if (not s["low"]) and s["pct"] <= 5)
    print("\n== 在 %d 帧上验（真值：误差 >5%% 算坏帧）" % len(has))
    print("   判低把握且真差 %d（TP）、判低把握但没错 %d（FP）、漏掉 %d（FN）、正确放行 %d（TN）"
          % (tp, fp, fn, tn))
    print("   精确率 %.2f、召回 %.2f" % (tp / max(tp + fp, 1), tp / max(tp + fn, 1)))
    miss = [s for s in has if (not s["low"]) and s["pct"] > 5]
    if miss:
        print("   漏掉的坏帧：%s" % ", ".join("%s %.1f%%" % (s["frame_id"], s["pct"]) for s in miss))
    json.dump(dict(per_video=per, per_frame=scored), open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("LOWCONF2_OK → %s" % a.out)


if __name__ == "__main__":
    main()
