# -*- coding: utf-8 -*-
"""任务-061 §9 五：把 57 段扫描结果汇成「可分辨的几类」+ 分母 + 无法判定清单。

分类只用扫描出来的几何量，不拿框自身形状自证完整（负责人要求），一律标「疑似」：

  F 同帧互补（D 第一对照）  同一帧里有多块可判同台、合并后面积至少 +12%
  C 跨帧互补（D 第二对照）  同一段里缺失侧在变（左/右沿标准差 ≥15px）且并集明显大于单帧
  S 持续单侧缺（A 的靶子）  缺失侧稳定不动，但原图上那条线外还有长直边 → 外沿证据可复核
  M 疑多桌混                同帧出现互不重叠、尺寸相近的第二块
  U 无法判定               有掩膜帧太少、或上述信号互相矛盾
  N 无异常信号              以上都不成立（不代表一定准，只代表这套诊断没抓到问题）
"""
import argparse
import json
import os

D = "/gemini/data-1/tbl50_human"


def load(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default=os.path.join(D, "task061", "scan57.json"))
    ap.add_argument("--mask", default=os.path.join(D, "task061", "mask_vs_gt.json"))
    ap.add_argument("--evalH", default=os.path.join(D, "task061", "eval_H.json"))
    ap.add_argument("--trackH", default=os.path.join(D, "task061", "tracks_H.json"))
    ap.add_argument("--out", default=os.path.join(D, "task061", "scan57_summary.json"))
    a = ap.parse_args()
    S = load(a.scan)
    MV = load(a.mask) or {}
    EH = (load(a.evalH) or {}).get("rows", {})
    TR = load(a.trackH) or {}

    cats = {}
    for vid, r in S.items():
        tags = []
        if r.get("n_fuse", 0) >= 1 and (r.get("fuse_gain") or 0) >= 1.12:
            tags.append("F")
        if (r.get("union_gain") or 0) >= 1.12 and max(r.get("left_std") or 0, r.get("right_std") or 0) >= 15:
            tags.append("C")
        bp = r.get("best_probe")
        stable = max(r.get("left_std") or 0, r.get("right_std") or 0) < 15
        if bp and stable:
            tags.append("S")
        if r.get("n_suspect", 0) >= 1:
            tags.append("M")
        if (r.get("n_ok") or 0) < 10:
            tags.append("U")
        if not tags:
            tags.append("N")
        cats[vid] = tags

    order = ["F", "C", "S", "M", "U", "N"]
    name = {"F": "同帧互补（D 可救）", "C": "跨帧互补（D 可救）", "S": "持续单侧缺 + 外沿有证据（A 可救）",
            "M": "疑多桌混", "U": "无法判定", "N": "无异常信号"}
    total = len(S)
    print("== 57 段分类（一段可属多类）==")
    for t in order:
        v = [k for k in cats if t in cats[k]]
        print("  %s %-34s %2d/%d  %s" % (t, name[t], len(v), total, " ".join(sorted(v, key=int)[:14]) + (" ..." if len(v) > 14 else "")))
    only = {t: [k for k in cats if cats[k] == [t]] for t in order}
    print("\n== 只属一类（互斥口径）==")
    for t in order:
        print("  %s %-34s %2d/%d" % (t, name[t], len(only[t]), total))

    # 有真值帧的补充：覆盖率/精确率/最差单角/是否显示
    gt_rows = {}
    for fid, mv in MV.items():
        vid = fid[1:].split("_f")[0].lstrip("0") or "0"
        e = EH.get(fid)
        tr = TR.get(vid, {}).get("show", {})
        fno = int(fid.split("_f")[1])
        gt_rows.setdefault(vid, []).append(dict(
            fid=fid, recall=mv["recall"], precision=mv["precision"],
            err=None if not e else e["err"],
            show=None if not tr else int(tr.get(str(fno), 1))))
    print("\n== 有真值帧的段（%d 段 / %d 帧）==" % (len(gt_rows), sum(len(v) for v in gt_rows.values())))
    for vid in sorted(gt_rows, key=int):
        rows = gt_rows[vid]
        rec = [x["recall"] for x in rows]
        err = [x["err"] for x in rows if x["err"] is not None]
        shown = [x["show"] for x in rows if x["show"] is not None]
        print("  v%-3s 类别%-6s 覆盖率 %s  最差四角 %s  显示 %s" % (
            vid, ",".join(cats.get(vid, [])),
            "/".join("%.2f" % x for x in rec),
            "-" if not err else "/".join("%.1f" % x for x in err),
            "-" if not shown else "/".join(str(x) for x in shown)))

    # 最能区分 D 与 A 的样本
    d_best = max(S.items(), key=lambda kv: max(kv[1].get("fuse_gain") or 0, kv[1].get("union_gain") or 0))
    a_best = None
    for vid, r in S.items():
        bp = r.get("best_probe")
        if bp and max(r.get("left_std") or 0, r.get("right_std") or 0) < 15:
            sc = bp["score"] * bp["support"]
            if a_best is None or sc > a_best[1]["score"] * a_best[1]["support"]:
                a_best = (vid, bp, r)
    print("\n== 最能区分 D 和 A 的样本 ==")
    if d_best:
        kv = d_best[1]
        print("  D（合并即补）：v%s  同帧融合增益 %.2f / 跨帧并集增益 %.2f  多实例帧 %d/%d" % (
            d_best[0], kv.get("fuse_gain") or 0, kv.get("union_gain") or 0, kv.get("n_fuse") or 0, kv.get("n_samp")))
    if a_best:
        vid, bp, r = a_best
        print("  A（外沿证据）：v%s  %s 侧 %d px、支撑 %.2f、中位梯度 %.0f，出现在第 %d 帧 ≈ %.1f 秒（左沿σ%.0f 右沿σ%.0f）" % (
            vid, {"left": "左", "right": "右", "top": "上", "bottom": "下"}[bp["side"]],
            bp["dx"], bp["support"], bp["med"], bp["k"], bp["sec"], r.get("left_std") or 0, r.get("right_std") or 0))
    json.dump(dict(cats=cats, only=only, gt=gt_rows), open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n写出", a.out)


if __name__ == "__main__":
    main()
