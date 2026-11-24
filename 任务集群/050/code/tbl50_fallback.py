# -*- coding: utf-8 -*-
"""任务-050 第十六轮：**视频级只当兜底**（负责人 11-18 核对件第 2 条）。

规则（按负责人给的顺序）：
  1. 每帧先用**单帧**结果；
  2. 单帧没过质量门槛（conf≥0.55 且 in5≥0.50 且 med≤6）→ 才用视频级覆盖；
  3. 用视频级之前，先看**覆盖它的那一对锚点经单应补偿后是否一致**（`anchor_consistency`）；
     不一致就当没把握——不输出，产品上进 /edge 让组员画线（页面已上线）。

为什么不再"整段都视频级"：第十五节实测那样会把 6 帧好帧弄坏（锚点框到隔壁台/框歪），
净 −2 帧。兜底只在单帧本来就不行的地方出手，好帧一个都不动。

用法：
  python tbl50_fallback.py --single pred_seg960.json --single-ref pred_seg960_ref.json \
      --track tracks_all.json --out pred_fallback.json
"""
import argparse
import json
import os

D = "/gemini/data-1/tbl50_human"
CONF_T, IN5_T, MED_T = 0.55, 0.50, 6.0      # 第十轮在 101 帧上标定的合格标准


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default=os.path.join(D, "labels.json"))
    ap.add_argument("--single", default=os.path.join(D, "pred_seg960.json"))
    ap.add_argument("--single-ref", default=os.path.join(D, "pred_seg960_ref.json"))
    ap.add_argument("--track", default=os.path.join(D, "tracks_all.json"))
    ap.add_argument("--track-pred", default=os.path.join(D, "pred_track_all.json"),
                    help="视频级在 101 帧上的四角（tarck→pred 产物），为空则用 track 里该帧原始四角")
    ap.add_argument("--out", default=os.path.join(D, "pred_fallback.json"))
    ap.add_argument("--consistency-thr", type=float, default=3.0,
                    help="相邻锚点残差上限（%% 台面长边），超过就不用视频级；>100 等于关掉这条检查")
    ap.add_argument("--conf-t", type=float, default=CONF_T)
    ap.add_argument("--in5-t", type=float, default=IN5_T)
    ap.add_argument("--med-t", type=float, default=MED_T)
    a = ap.parse_args()
    rows = json.load(open(a.human, encoding="utf-8"))
    S = json.load(open(a.single, encoding="utf-8"))
    sdiag = {d["frame_id"]: d for d in S.get("diag", [])}
    sq = S["frames"] if "frames" in S else S
    sr = {}
    if a.single_ref and os.path.exists(a.single_ref):
        j = json.load(open(a.single_ref, encoding="utf-8"))
        sr = j["frames"] if "frames" in j else j
    T = json.load(open(a.track, encoding="utf-8"))
    tp = {}
    if a.track_pred and os.path.exists(a.track_pred):
        j = json.load(open(a.track_pred, encoding="utf-8"))
        tp = j["frames"] if "frames" in j else j

    out, diag = {}, []
    n_single = n_track = n_low = n_none = 0
    for r in rows:
        fid, vid, fno = r["frame_id"], str(r["video_id"]), int(r["frame_no"])
        d = sdiag.get(fid) or {}
        okq = (d.get("ok") and float(d.get("conf", 0)) >= a.conf_t
               and float(d.get("in5", 0)) >= a.in5_t and float(d.get("med", 99)) <= a.med_t)
        if okq and fid in sq:
            out[fid] = sr.get(fid, sq[fid])          # 单帧（有精配准就用精配准的）
            diag.append(dict(frame_id=fid, source="single", conf=d.get("conf"),
                             in5=d.get("in5"), med=d.get("med")))
            n_single += 1
            continue
        # ---- 兜底：视频级 ----
        v = T.get(vid) or {}
        am = v.get("anchors_meta") or []
        if not v.get("ok") or not am:
            diag.append(dict(frame_id=fid, source="none", reason="整段没有合格锚点"))
            n_none += 1
            continue
        ts = [int(x["t"]) for x in am]
        lo = max([t for t in ts if t <= fno], default=None)
        hi = min([t for t in ts if t >= fno], default=None)
        if lo is None:
            lo = ts[0]
        if hi is None:
            hi = ts[-1]
        resid = None
        for c in (v.get("anchor_consistency") or []):
            if (int(c["a"]) == lo and int(c["b"]) == hi) or (int(c["a"]) == hi and int(c["b"]) == lo):
                resid = c.get("resid_pct")
                break
        if resid is not None and resid > a.consistency_thr:
            diag.append(dict(frame_id=fid, source="lowconf",
                             reason="相邻锚点补偿后残差 %.2f%% > %.2f%%" % (resid, a.consistency_thr),
                             resid_pct=resid))
            n_low += 1
            continue
        q = tp.get(fid)
        if q is None:
            q = (v.get("frames") or {}).get(str(fno))
        if q is None:
            diag.append(dict(frame_id=fid, source="none", reason="取不到该帧四角"))
            n_none += 1
            continue
        out[fid] = q
        diag.append(dict(frame_id=fid, source="vtrack", resid_pct=resid,
                         conf=d.get("conf"), in5=d.get("in5"), med=d.get("med")))
        n_track += 1
    json.dump(dict(frames=out, diag=diag), open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("FALLBACK_OK 出结果 %d/%d 帧：单帧 %d、视频级兜底 %d、低把握不输出 %d、无锚点 %d → %s"
          % (len(out), len(rows), n_single, n_track, n_low, n_none, a.out))


if __name__ == "__main__":
    main()
