#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-028 汇总：把各段 check.json + meta.json 汇成一张表（Markdown + JSON）。

用法（服务器）：

    python analysis/sam28_summary.py --root /gemini/code/zoo/sam28/out --out /gemini/code/zoo/sam28/summary

读 `<root>/<段>/{meta.json,check.json}`，写 `<out>.md` 和 `<out>.json`。
"""

import argparse
import json
import os
import sys


def one(seg_dir):
    m = json.load(open(os.path.join(seg_dir, "meta.json"), encoding="utf-8"))
    c = None
    p = os.path.join(seg_dir, "check.json")
    if os.path.isfile(p):
        c = json.load(open(p, encoding="utf-8"))
    e = m.get("elapsed", {})
    nf = m["n_frames"] if "n_frames" in m else None
    f0, f1 = m.get("frames_processed", [0, 0])
    frames = (c["n_frames"] if c else max(1, f1 - f0))
    prop = e.get("propagate_s") or 0
    return {
        "seg": os.path.basename(seg_dir),
        "video_id": m.get("video_id"),
        "model": m.get("model", {}).get("model"),
        "reprompt_sec": m.get("reprompt_sec"),
        "frames": frames,
        "read_s": e.get("read_jpeg_s"), "init_s": e.get("init_state_s"),
        "prop_s": e.get("propagate_s"), "total_s": e.get("total_s"),
        "fps": round(frames / prop, 2) if prop else None,
        "vram_peak_gb": round((m.get("vram", {}).get("peak_alloc_bytes") or 0) / 1e9, 2),
        "vram_free_gb": round((m.get("vram", {}).get("free_at_start_bytes") or 0) / 1e9, 2),
        "area_abn": (c or {}).get("area_abnormal_frac_excl_cross_occl"),
        "area_abn_all": {k: v.get("abnormal_frac") for k, v in (c or {}).get("area", {}).items()},
        "kp_in": {k: (c["kp"][k]["kp_in_median"] if c and c["kp"].get(k) else None)
                  for k in ("P0", "P1")},
        "kp_parts": {k: (c["kp"][k]["kp_in_by_part"] if c and c["kp"].get(k) else None)
                     for k in ("P0", "P1")},
        "cross_mask": {k: (c["kp"][k]["cross_mask_median"] if c and c["kp"].get(k) else None)
                       for k in ("P0", "P1")},
        "swap_frames": {k: (c["kp"][k]["cross_mask_gt02_frames"] if c and c["kp"].get(k) else [])
                        for k in ("P0", "P1")},
        "lost": (c or {}).get("lost_rate"),
        "table": (c or {}).get("table"),
        "crossing": (c or {}).get("crossing"),
        "occ": (c or {}).get("occlusion_by_table"),
        "prompt_rule": (m.get("person_prompt") or {}).get("prompt_rule"),
        "players": (m.get("person_prompt") or {}).get("player_ids"),
        "format": (c or {}).get("format"),
        "n_prompts": len(m.get("prompts") or []),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/gemini/code/zoo/sam28/out")
    ap.add_argument("--out", default="/gemini/code/zoo/sam28/summary")
    args = ap.parse_args()
    segs = [os.path.join(args.root, d) for d in sorted(os.listdir(args.root))
            if os.path.isfile(os.path.join(args.root, d, "meta.json"))]
    rows = [one(s) for s in segs]

    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)

    md = []
    md.append("| 段 | 视频 | 提示 | 帧数 | 读帧s | init_s | 跟s | 总计s | 帧/秒 | 峰值GB | 开跑空闲GB |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        md.append("| %s | v%s | %s | %d | %s | %s | %s | %s | %s | %.2f | %.2f |" % (
            r["seg"], r["video_id"],
            ("每%gs" % r["reprompt_sec"]) if r["reprompt_sec"] else "一次",
            r["frames"], r["read_s"], r["init_s"], r["prop_s"], r["total_s"],
            r["fps"], r["vram_peak_gb"], r["vram_free_gb"]))
    md.append("")
    md.append("| 段 | 面积异常%(交叉/遮挡外) | kp在己掩码中位 P0/P1 | 落进对方 | 跟丢 P0/P1 | 台子 IoU | 覆盖率 | 精度 | 首秒覆盖 | 漂移中位/末/最大 px | 交叉段 |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        t = r["table"] or {}
        kp = "%s / %s" % (r["kp_in"]["P0"], r["kp_in"]["P1"])
        cm = "%s / %s" % (r["cross_mask"]["P0"], r["cross_mask"]["P1"])
        lost = r["lost"] or {}
        md.append("| %s | %s / %s | %s | %s | %s / %s | %s | %s | %s | %s | %s / %s / %s | %d |" % (
            r["seg"], (r["area_abn"] or {}).get("P0"), (r["area_abn"] or {}).get("P1"),
            kp, cm, lost.get("P0"), lost.get("P1"),
            t.get("iou_median"), t.get("recall_median"), t.get("prec_median"),
            t.get("recall_first1s_median"),
            t.get("drift_median_px"), t.get("drift_end_px"), t.get("drift_max_px"),
            (r["crossing"] or {}).get("n_segments", 0)))
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print("\n写出：%s.md / .json（%d 段）" % (args.out, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
