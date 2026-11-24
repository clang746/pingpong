# -*- coding: utf-8 -*-
"""任务-050 第十七轮：从一份预测里只取指定帧（学习曲线/任意子集用）。

用法：
  python tbl50_subset_frames.py --pred pred_curve20.json \
      --frames /gemini/data-1/tbl50_cv/curve_eval20.txt --out pred_curve20_ho.json
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--frames", required=True, help="一行一个 frame_id 的文本文件")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    want = {x.strip() for x in open(a.frames, encoding="utf-8") if x.strip()}
    p = json.load(open(a.pred, encoding="utf-8"))
    frames = p["frames"] if isinstance(p, dict) and "frames" in p else p
    keep = {k: v for k, v in frames.items() if k in want}
    out = dict(frames=keep)
    if isinstance(p, dict) and "diag" in p:
        out["diag"] = [d for d in p["diag"] if d.get("frame_id") in keep]
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("SUBSET_OK %d/%d 帧（清单 %d）→ %s" % (len(keep), len(frames), len(want), a.out))


if __name__ == "__main__":
    main()
