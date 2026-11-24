# -*- coding: utf-8 -*-
"""把 040 compare.html 的 106 条片段导成 058 页面的数据格式（含视频解码），
使 040 与 058 的 3D 骨架核对合并在同一页。

- 数据：`<script id="data" type="application/json">` 里的 items
- 视频：`videos` 字段是 base64 mp4（21 个），解码写到 v040/<key>.mp4
- 输出：page_data040/<name>.json（字段照 058 的格式，name 作主键以兼容 040 历史判断）
"""
import base64
import io
import json
import os
import re
import sqlite3

import numpy as np
from paths import DATA_ROOT

SRC = DATA_ROOT + "/_wb_040/对比页/compare.html"
W = DATA_ROOT + "/_wb_058"
OUT = os.path.join(W, "page_data040")
VOUT = os.path.join(W, "v040")
DB = "file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro"


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(VOUT, exist_ok=True)
    s = io.open(SRC, encoding="utf-8", errors="replace").read()
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', s, re.S)
    d = json.loads(m.group(1))
    items = d["items"]
    vids = d.get("videos", {})
    print("items %d，videos %d" % (len(items), len(vids)))
    # 视频解码（base64）
    nv = 0
    for k, b64 in vids.items():
        p = os.path.join(VOUT, k + ".mp4")
        if os.path.exists(p):
            continue
        raw = base64.b64decode(b64)
        open(p, "wb").write(raw)
        nv += 1
    print("解码视频 %d 个" % nv)
    # uploaded_at
    c = sqlite3.connect(DB, uri=True)
    meta = {int(r[0]): dict(id=int(r[0]), up=r[1], orig=r[2], dur=r[3])
            for r in c.execute("select id,uploaded_at,orig_name,duration from videos")}
    out = []
    for it in items:
        name = it["name"]                     # 如 "18_1032_1236"
        vid = int(it["video_id"])
        j = it["j"]
        rec = dict(name=name, video_id=str(vid), start=int(it["start"]), end=int(it["end"]),
                   track_id=int(it.get("track_id", -1)),
                   focal=round(float(it.get("focal", 0)), 2),
                   session_key=it.get("session_key", ""),
                   width=int(it.get("width", 0)), height=int(it.get("height", 0)),
                   frames=int(it.get("frames", len(j))), fps=round(float(it.get("fps", 30)), 3),
                   first_frame=int(it.get("first_frame", it["start"])),
                   j=j, center=it.get("center", [1.37, 0.76, 0.7]),
                   radius=round(float(it.get("radius", 1.5)), 3),
                   ground_z=round(float(it.get("ground_z", -0.76)), 3),
                   metrics=it.get("metrics", {}), n_labels=0, labels=[],
                   video_key=name if name in vids else "",
                   src_task="040")
        json.dump(rec, open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8"),
                  ensure_ascii=False)
        m2 = meta.get(vid, {})
        out.append(dict(video_id=vid, name=name, uploaded_at=m2.get("up", ""),
                        duration=round(float(m2.get("dur") or 0), 2),
                        frames=rec["frames"], fps=rec["fps"], start=rec["start"],
                        n_labels=0, track_id=rec["track_id"],
                        session_key=rec["session_key"], video_ok=bool(rec["video_key"]),
                        orig_name=m2.get("orig", ""), src_task="040"))
    json.dump(out, open(os.path.join(W, "index040.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("导出 %d 条 → %s" % (len(out), OUT))
    print("样例：", [(x["video_id"], x["name"], x["uploaded_at"][:10]) for x in out[:3]])


if __name__ == "__main__":
    main()
