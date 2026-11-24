# -*- coding: utf-8 -*-
"""任务-053 · 组员逐拍技术标注 → 规则 6 的窗口表（只读数据库，不写真库）。

口径（任务单第三节，照做不放宽）：
  - 只取 label_provenance.kind = 「逐拍」/「平台逐拍」的标注；「整段」「平台批量」「来源不明」不算一拍。
  - t_sec 正好 0.00 的标注不算一拍（平台里 0.00 是"整段/起点"位置，不是这一拍的时刻）。
  - 按 video_id + 视频帧号落到 H 档片段上：frame = round(t_sec × fps) − start。
  - 击球帧不在这里定：它要用骨架的前向腕速（标注 ±15 帧里最大那帧），在 hand43_prior.tech_windows() 里算，
    和 exam.py 的 hits 同一口径。

输出：<DATA_ROOT>/_wb_053/tech_labels.json
  {"H_hum40_v72_0_367": [{"frame": 120, "t_sec": 4.0, "tech": "正手快搓", "kind": "逐拍"}]}

用法：python analysis/hum53_tech_labels.py
"""
import glob
import json
import os
import sqlite3

import numpy as np
from paths import DATA_ROOT

DB = DATA_ROOT + "/platform/pingpong.db"
NPZ = DATA_ROOT + "/_wb_040/npz"
OUT = DATA_ROOT + "/_wb_053/tech_labels.json"
KEEP = ("逐拍", "平台逐拍")


def main():
    segs = []
    for f in sorted(glob.glob(os.path.join(NPZ, "H_hum40_v*.npz"))):
        name = os.path.basename(f)[:-4]
        try:
            st = json.loads(str(np.load(f, allow_pickle=True)["settings"]))
            fps = float(np.load(f, allow_pickle=True)["fps"])
        except Exception:
            fps, st = 30.0, {}
        p = name[8:].split("_")
        segs.append(dict(name=name, vid=int(p[0][1:]), a=int(p[1]), b=int(p[2]), fps=fps))
    c = sqlite3.connect("file:%s?mode=ro" % DB, uri=True)
    c.row_factory = sqlite3.Row
    q = """select l.id,l.video_id,l.t_sec,l.technique,l.source,p.kind
           from labels l join label_provenance p on p.label_id=l.id
           where l.deleted_at is null and l.superseded_by is null
           order by l.video_id,l.t_sec"""
    rows = [dict(r) for r in c.execute(q)]
    out, dropped = {}, []
    for s in segs:
        got = []
        for r in rows:
            if r["video_id"] != s["vid"]:
                continue
            vf = round(float(r["t_sec"]) * s["fps"])
            if not (s["a"] <= vf <= s["b"]):
                continue
            if r["kind"] not in KEEP:
                dropped.append((s["name"], r["t_sec"], r["technique"], r["kind"], "出处不是逐拍"))
                continue
            if abs(float(r["t_sec"])) < 1e-9:
                dropped.append((s["name"], r["t_sec"], r["technique"], r["kind"], "t_sec=0.00 不算一拍"))
                continue
            got.append(dict(frame=vf - s["a"], t_sec=float(r["t_sec"]), tech=r["technique"], kind=r["kind"]))
        if got:
            out[s["name"]] = got
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写 %s：%d 段 / %d 拍" % (OUT, len(out), sum(len(v) for v in out.values())))
    for k, v in out.items():
        print("  %-22s %s" % (k[8:], "、".join("%s@f%d" % (x["tech"], x["frame"]) for x in v)))
    if dropped:
        print("\n排除（不算一拍）：")
        for d in dropped:
            if d[0][8:] in [x[8:] for x in out]:
                print("  %-22s t=%-6s %-8s %-6s %s" % (d[0][8:], d[1], d[2], d[3], d[4]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
