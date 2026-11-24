# -*- coding: utf-8 -*-
"""050 v2 收尾：低置信段不挂框 → 生成渲染用 tracks → 渲染全 57 段。

用法（服务器）
  python tbl50_apply_v2.py --render --of 4 --shard 0
  python tbl50_apply_v2.py --finalize           # 只生成 tracks + 报告
"""
import argparse
import json
import os
import subprocess
import sys

D = "/gemini/data-1/tbl50_human"
TR = os.path.join(D, "tracks_v2.json")
RP = os.path.join(D, "pipeline_v2_report.json")
OUT = os.path.join(D, "tracks_v2_render.json")
PAGE = os.path.join(D, "page_v2")
FFMPEG = "/gemini/code/envs/d1_video_check/bin/ffmpeg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args()
    T = json.load(open(TR, encoding="utf-8"))
    R = json.load(open(RP, encoding="utf-8"))
    out = {}
    stats = dict(freeze=0, track=0, noframe=0, high=0, mid=0, low=0)
    for vid, t in T.items():
        r = R.get(vid, {})
        conf = r.get("conf") or "低"
        show = dict(t.get("show") or {})
        if conf != "高":
            # 用户 11-22 定：宁缺毋滥 —— 只有高置信才挂框，中/低都不挂
            show = {k: 0 for k in show}
            stats["noframe"] += 1
        out[vid] = dict(ok=True, n=t["n"], frames=t["frames"], show=show,
                        conf=conf, edge_score=t.get("edge_score"), mode=t.get("mode"))
        stats["freeze" if t.get("mode") == "freeze" else "track"] += 1
        if conf != "高":
            out[vid]["mode"] = t.get("mode")
        stats[{"高": "high", "中": "mid", "低": "low"}[conf]] += 1
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print("写出 %s ｜ 段=%d ｜ 冻结 %d、逐帧 %d ｜ 高 %d、中 %d、低(不挂框) %d"
          % (OUT, len(out), stats["freeze"], stats["track"], stats["high"], stats["mid"], stats["low"]))
    if not a.render:
        return
    os.makedirs(PAGE, exist_ok=True)
    vids = sorted(out, key=int)
    mine = [v for i, v in enumerate(vids) if i % a.of == a.shard]
    cmd = ["/gemini/code/envs/rv48/bin/python", "/gemini/code/zoo/tbl50/tbl50_render_video.py",
           "--tracks", OUT, "--quad-space", "960", "--width", str(a.width), "--fps", str(a.fps),
           "--outdir", PAGE, "--vids", ",".join(mine)]
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
    print("渲染 %d 段：%s" % (len(mine), ",".join(mine)), flush=True)
    subprocess.run(cmd, env=env, check=False)


if __name__ == "__main__":
    main()
