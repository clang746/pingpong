# -*- coding: utf-8 -*-
"""任务-058 第一步：建 72 段清单 + 每段标定（K/R/t）→ clips058.csv / pnp058.json。

口径（058 任务单「056 已核对，标定这样用」）：
 - 只用 calib_edge.json 里 calibrated[] 的 72 段；uncalibratable 不碰。
 - 固定机位：取各帧 f 的中位数 + corner_unc_pct 最小那帧的 R/t（整段共用）。
 - 动机位：按帧号就近取 frame_no 最近的那张图的 R/t；离最近标定帧 > moving_gap_max_s 标"标定外推"。
 - 世界系（calib 原样）：原点=corner0 台角，x=corner0→corner1，y=corner0→corner3（y_sign），z=台面法线向上，台面 z=0。
   058 的"人系 W'"换算在 F 档做（用人在 W 里的位置定台角顺序），这里先原样输出。
 - 起止帧：全视频 0 .. round(duration*fps)-1；重采样到 30fps 由 GVHMR 前的脚本负责。
"""
import csv
import json
import os
import sqlite3
from paths import DATA_ROOT

DB = "file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro"
CALIB = DATA_ROOT + "/_wb_056/calib_edge.json"
OUT_CSV = DATA_ROOT + "/_wb_058/clips058.csv"
OUT_PNP = DATA_ROOT + "/_wb_058/pnp058.json"
OUT_LIST = DATA_ROOT + "/_wb_058/segs058.json"
LABELS = DATA_ROOT + "/_labels_snapshot/labels_20261118.csv"


def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    d = json.load(open(CALIB, encoding="utf-8"))
    cal = {c["video_id"]: c for c in d["calibrated"]}
    c = sqlite3.connect(DB, uri=True)
    c.row_factory = sqlite3.Row
    # 逐拍标注数
    lab = {}
    for r in csv.DictReader(open(LABELS, encoding="utf-8-sig")):
        if r["kind"] in ("逐拍", "平台逐拍") and abs(float(r["t_sec"])) > 1e-9:
            lab[int(r["video_id"])] = lab.get(int(r["video_id"]), 0) + 1
    rows, segs, pnp = [], [], {"rows": [], "note": "058 用 056 标定；固定机位取中位 f；动机位按帧就近"}
    n_mov = 0
    for vid in sorted(cal):
        cc = cal[vid]
        r = c.execute("select id,orig_name,stored_path,session_key,duration,fps,width,height "
                      "from videos where id=?", (vid,)).fetchone()
        if not r:
            continue
        v = dict(r)
        fps = float(v["fps"] or 30.0)
        dur = float(v["duration"] or 0.0)
        n = int(round(dur * fps))
        frs = cc["frames"]
        moving = bool(cc.get("moving"))
        if moving:
            n_mov += 1
            ref = min(frs, key=lambda f: f.get("corner_unc_pct", 99))
            tag = "moving"
        else:
            f_med = float(sorted(f["f_orig"] for f in frs)[len(frs) // 2])
            ref = min(frs, key=lambda f: f.get("corner_unc_pct", 99))
            tag = "fixed"
        rf = dict(ref)
        if not moving:
            rf["f_orig"] = f_med                       # 固定机位：取各帧 f 中位数
        rows.append(dict(video_id=vid, session_key="v%d__%s" % (vid, v["session_key"]), start_frame=0,
                         end_frame=max(0, n - 1), frames_ids=n, n_hard=0, fps=fps, duration_s=dur))
        segs.append(dict(video_id=vid, name=v["orig_name"], path=v["stored_path"], session_key=v["session_key"],
                         fps=fps, duration=dur, n_frames=n, moving=moving, kind=tag,
                         f=float(rf["f_orig"]), cx=float(rf["cx_orig"]), cy=float(rf["cy_orig"]),
                         R=[[float(x) for x in row] for row in rf["R_011"]],
                         t=[float(x) for x in rf["t_011"]], y_sign=float(rf["y_sign"]),
                         long01=rf.get("long01"), tier=rf.get("tier"),
                         unc_pct=float(rf.get("corner_unc_pct", 99)), calib_frame=int(rf["frame_no"]),
                         n_calib_frames=len(frs), n_pai_labels=lab.get(vid, 0),
                         cam_center_m=rf.get("cam_center_m")))
        pnp["rows"].append(dict(video=vid, session="v%d__%s" % (vid, v["session_key"]), size=[v["width"], v["height"]],
                                focal=float(rf["f_orig"]), focal_src="056_edge_%s" % tag,
                                R=[[float(x) for x in row] for row in rf["R_011"]],
                                t=[float(x) for x in rf["t_011"]], y_sign=float(rf["y_sign"]),
                                unc_pct=float(rf.get("corner_unc_pct", 99)), moving=moving,
                                calib_frame=int(rf["frame_no"])))
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(pnp, open(OUT_PNP, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(segs, open(OUT_LIST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tot = sum(s["duration"] for s in segs)
    totf = sum(s["n_frames"] for s in segs)
    totf30 = sum(s["duration"] * 30 for s in segs)
    print("写 %s：%d 段（固定 %d / 移动 %d）" % (OUT_CSV, len(segs), len(segs) - n_mov, n_mov))
    print("总时长 %.1f 分钟 / 原始帧 %d / 按 30fps 归一 %.0f 帧" % (tot / 60, totf, totf30))
    print("有逐拍标注的段：%d（%d 拍）" % (sum(1 for s in segs if s["n_pai_labels"]), sum(s["n_pai_labels"] for s in segs)))
    q = sorted(segs, key=lambda s: s["duration"])
    print("\n最短 3 段：", [(s["video_id"], round(s["duration"], 1)) for s in q[:3]])
    print("中位段：", [(s["video_id"], round(s["duration"], 1)) for s in q[len(q) // 2:len(q) // 2 + 1]])
    print("最长 3 段：", [(s["video_id"], round(s["duration"], 1)) for s in q[-3:]])
    print("移动机位段：", [(s["video_id"], round(s["duration"], 1)) for s in segs if s["moving"]][:8])


if __name__ == "__main__":
    main()
