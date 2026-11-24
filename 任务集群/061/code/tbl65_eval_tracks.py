# -*- coding: utf-8 -*-
"""任务-061 轨迹级评测：只看 tracks json（不用 GPU、不看画面）。

对每个有标注的帧：取该帧四角 + show 标记，算四角平均误差（占该帧参考最长边 %）。
分两个口径：
  all   —— 有轨迹的全部标注帧（含 show=0 的，代表算法内部值）
  shown —— 真正画了框、用户会看到的帧（这才是用户感受到的准确率）
"""
import argparse
import json

import numpy as np


def quad_err(pred, gt):
    p = np.asarray(pred, float).reshape(4, 2)
    g = np.asarray(gt, float).reshape(4, 2)
    L = max(float(np.linalg.norm(g[i] - g[(i + 1) % 4])) for i in range(4))
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            e = np.linalg.norm(p - np.roll(gg, s, axis=0), axis=1)
            if best is None or e.mean() < best:
                best = float(e.mean())
    return 100.0 * best / max(L, 1e-6)


def agg(v):
    if not v:
        return dict(n=0)
    v = sorted(v)
    return dict(n=len(v), median=round(float(np.median(v)), 2),
                le2=sum(x <= 2 for x in v), le5=sum(x <= 5 for x in v),
                gt10=sum(x > 10 for x in v), worst=round(v[-1], 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--gt", default="/gemini/data-1/tbl50_human/gt_quad.json")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    T = json.load(open(a.tracks, encoding="utf-8"))
    GT = json.load(open(a.gt, encoding="utf-8"))
    allv, shownv, rows = [], [], {}
    for fid, g in sorted(GT.items()):
        vid = str(int(fid[1:].split("_f")[0])); fno = int(fid.split("_f")[1])
        t = T.get(vid)
        if not t:
            continue
        q = t["frames"].get(str(fno))
        if q is None:
            continue
        e = quad_err(q, g)
        sh = int(t.get("show", {}).get(str(fno), 1))
        rows[fid] = dict(vid=vid, fno=fno, err=round(e, 2), show=sh)
        allv.append(e)
        if sh:
            shownv.append(e)
    print("== 轨迹评测 %s ==" % a.tracks.split("/")[-1])
    print("全部标注帧 %s" % agg(allv))
    print("实际画框帧 %s" % agg(shownv))
    if a.out:
        json.dump(dict(rows=rows, all=agg(allv), shown=agg(shownv)),
                  open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("写出", a.out)


if __name__ == "__main__":
    main()
