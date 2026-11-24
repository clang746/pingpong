# -*- coding: utf-8 -*-
"""看视频级跟踪 per-video 质量（锚点数/采样数/最大缺口），挑出可疑段。"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="/gemini/data-1/tbl50_human/tracks_all.json")
    a = ap.parse_args()
    d = json.load(open(a.track, encoding="utf-8"))
    print("%-4s %7s %6s %8s %8s %9s %8s  %s" % (
        "vid", "n", "ok", "anchors", "sampled", "max_gap", "med_gap", "flag"))
    bad = []
    for k in sorted(d, key=lambda x: int(x)):
        v = d[k]
        n, ok = v.get("n"), v.get("ok")
        an, sp = v.get("anchors"), v.get("sampled")
        mg, md = v.get("max_gap"), v.get("med_gap")
        flag = ""
        if not ok:
            flag = "NO_ANCHOR"
        elif (an or 0) <= 6:
            flag = "FEW_ANCHOR"
        if mg and mg > 600:
            flag += " BIG_GAP"
        if flag:
            bad.append((k, flag))
        print("%-4s %7s %6s %8s %8s %9s %8s  %s" % (k, n, ok, an, sp, mg, md, flag))
    print("总 %d 段；可疑 %d 段：%s" % (len(d), len(bad), bad))


if __name__ == "__main__":
    main()
