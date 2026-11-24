# -*- coding: utf-8 -*-
"""把视频级跟踪结果（每个帧号一个四角）取到组员标过的那 101 帧上，交给 lineeval 评分。"""
import argparse
import json
import os

import numpy as np

D = "/gemini/data-1/tbl50_human"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default=os.path.join(D, "tracks.json"))
    ap.add_argument("--human", default=os.path.join(D, "labels.json"))
    ap.add_argument("--out", default=os.path.join(D, "pred_track.json"))
    ap.add_argument("--fill", default="nearest", choices=["nearest", "none"],
                    help="取不到该帧时用最近帧（nearest）还是不输出（none）")
    a = ap.parse_args()
    tr = json.load(open(a.track, encoding="utf-8"))
    rows = json.load(open(a.human, encoding="utf-8"))
    out, miss, used_fill = {}, [], 0
    for r in rows:
        t = tr.get(str(r["video_id"]))
        if not t or not t.get("frames"):
            miss.append(r["frame_id"])
            continue
        fr = t["frames"]
        f = str(r["frame_no"])
        if f in fr:
            out[r["frame_id"]] = fr[f]
            continue
        if a.fill == "none":
            miss.append(r["frame_id"])
            continue
        keys = np.array([int(k) for k in fr.keys()])
        k = int(keys[np.argmin(np.abs(keys - r["frame_no"]))])
        out[r["frame_id"]] = fr[str(k)]
        used_fill += 1
    json.dump(dict(frames=out), open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("TRACK2PRED_OK 取到 %d/%d 帧（其中靠最近帧补 %d，缺 %d）→ %s"
          % (len(out), len(rows), used_fill, len(miss), a.out))


if __name__ == "__main__":
    main()
