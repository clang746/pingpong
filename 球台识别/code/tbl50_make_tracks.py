# -*- coding: utf-8 -*-
"""把「整段一个解」的新四角写成渲染用的 tracks 格式（全帧覆盖、show 全 1）。

用法
  python tbl50_make_tracks.py --pick /gemini/data-1/tbl50_human/mv_pick.json \
      --out /gemini/data-1/tbl50_human/tracks_mv.json
"""
import argparse
import json
import os

D = "/gemini/data-1/tbl50_human"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", required=True)
    ap.add_argument("--tracks", default=os.path.join(D, "tracks_stab.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = json.load(open(a.pick, encoding="utf-8"))
    T = json.load(open(a.tracks, encoding="utf-8"))
    T = T.get("videos", T)
    out = {}
    for vid, rec in P.items():
        q = rec.get("q")
        if not q:
            continue
        n = int(T[vid]["n"])
        out[vid] = dict(ok=True, n=n, frozen=True,
                        frames={str(k): q for k in range(n)},
                        show={str(k): 1 for k in range(n)})
        print("v%s 全帧 %d → 一个解" % (vid, n))
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("写出", a.out, len(out), "段")


if __name__ == "__main__":
    main()
