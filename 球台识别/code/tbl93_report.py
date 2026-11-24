# -*- coding: utf-8 -*-
"""把 d_compare.json + eval_H.json + gt_quad.json 汇成 §11.3-4 要求的结果表。"""
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

D = "D:/pingpong_data/_wb_050"
CMP = os.path.join(D, "d_compare2.json")
EH = os.path.join(D, "eval_H.json")
GTF = os.path.join(D, "stab", "gt_quad.json")
ORDER = ["1", "39", "45", "16", "17", "18", "22", "53", "55"]
GRP = {"1": "同帧", "39": "同帧", "45": "同帧", "16": "跨帧", "17": "跨帧", "18": "跨帧",
       "22": "对照(借不到)", "53": "对照(防误扩)", "55": "对照(防误扩)"}
METHODS = ["M1", "M2", "M3", "M4"]
NAME = {"M1": "单帧最大块", "M2": "同帧候选合并", "M3": "自动选一参考帧", "M4": "跨帧掩膜合并"}


def main():
    C = json.load(open(CMP, encoding="utf-8"))
    HB = json.load(open(EH, encoding="utf-8"))["rows"]
    GT = json.load(open(GTF, encoding="utf-8"))

    out = []
    W = out.append

    # 每段两端 GT 的真实位移（判断「借框」是否合法）
    W("## A. 各段人工四角之间的真实位移（借框前提）\n")
    W("| 段 | 组 | GT 帧 | 两帧间四角最大位移(px) | 折算%宽 | 台面是否静止 |")
    W("|---|---|---|---:|---:|---|")
    seg_move = {}
    for vid in ORDER:
        fs = sorted(int(f.split("_f")[1]) for f in GT if f.startswith("v%04d_f" % int(vid)))
        if len(fs) >= 2:
            g0 = np.asarray(GT["v%04d_f%07d" % (int(vid), fs[0])], float)
            g1 = np.asarray(GT["v%04d_f%07d" % (int(vid), fs[-1])], float)
            d = float(np.max(np.linalg.norm(g0 - g1, axis=1)))
            seg_move[vid] = d
            W("| v%s | %s | %s | **%.1f** | %.2f%% | %s |" % (
                vid, GRP[vid], fs, d, 100 * d / 960.0,
                "是（<1%宽）" if d < 0.01 * 960 else "否"))
        else:
            seg_move[vid] = None
            W("| v%s | %s | %s | — | — | 只有一个标注帧 |" % (vid, GRP[vid], fs))
    W("")

    # B. 汇总表
    W("## B. 同一源帧上的四方法汇总（含失败行）\n")
    W("口径：覆盖率/精确率是预测四边形与人工四边形的像素交集比；误差为平均角误差（%）与最差单角（%）；")
    W("画框=cover≥0.80 且 spill≤0.25 且 corners≥1（与 H 发布版一致）。H 为已发布轨迹在该帧的实际输出，仅作基线。\n")
    W("| 段 | 组 | 方法 | GT帧 | 覆盖率 | 精确率 | 平均误差 | 最差单角 | 画框 | 错框(>10%) | 最长缺框(s) | 备注 |")
    W("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    detail = {}
    for vid in ORDER:
        d = C.get(vid)
        if not d:
            continue
        gt = d["gt"]
        n = len(gt)
        rows_here = []
        # H baseline
        hs = []
        for key in gt:
            e = HB.get(key)
            if e:
                hs.append((e["err"], e["show"]))
        if hs:
            W("| v%s | %s | H（已发布轨迹） | %d | — | — | **%.2f** | — | %d/%d | %d | %s | 基线 |" % (
                vid, GRP[vid], n, float(np.mean([x[0] for x in hs])),
                sum(x[1] for x in hs), len(hs), sum(1 for x in hs if x[0] > 10),
                d["gaps"].get("M1", {}).get("max_sec", "-")))
        for m in METHODS:
            vals = [(k, gt[k][m]) for k in gt if gt[k].get(m, {}).get("err") is not None]
            nquad = len(vals)
            reasons = {}
            for k in gt:
                vv = gt[k].get(m) or {}
                if vv.get("err") is None:
                    why = vv.get("why") or "无四边形"
                    reasons[why] = reasons.get(why, 0) + 1
            if not vals:
                W("| v%s | %s | %s | %d | — | — | — | — | 0/%d | — | %s | **全部拒判**：%s |" % (
                    vid, GRP[vid], NAME[m], n, n,
                    d["gaps"][m]["max_sec"],
                    (next(iter(gt.values())).get(m) or {}).get("why", "无四边形")))
                continue
            cov = float(np.mean([v[1]["cov"] for v in vals]))
            prec = float(np.mean([v[1]["prec"] for v in vals]))
            err = float(np.mean([v[1]["err"] for v in vals]))
            erw = float(np.max([v[1]["errw"] for v in vals]))
            show = sum(v[1]["show"] for v in vals)
            bad = sum(1 for v in vals if v[1]["err"] > 10)
            note = []
            # 误并 / 误扩标记
            if m == "M2":
                for k, v in vals:
                    fr = d["frames"].get(str(int(k.split("_f")[1]))) or {}
                    if fr.get("merge_n", 1) > 1:
                        note.append("并%d块" % fr["merge_n"])
            if m in ("M2", "M4"):
                for k, v in vals:
                    kk = int(k.split("_f")[1])
                    fr = d["frames"].get(str(kk)) or {}
                    base = fr.get("M1") or {}
                    if base.get("ev") and v["cov"] - (gt[k]["M1"]["cov"] if gt[k].get("M1") else 0) < 0.03 \
                            and v["prec"] < (gt[k]["M1"]["prec"] if gt[k].get("M1") else 1) - 0.08:
                        note.append("疑误扩@%.1fs" % fr.get("sec", 0))
            if m == "M3":
                refs = set((d["frames"].get(str(int(k.split("_f")[1]))) or {}).get("M3", {}).get("ref")
                           for k, _ in vals)
                if refs and None not in refs:
                    note.append("自选参考帧 %s" % ",".join(str(x) for x in sorted(refs)))
                else:
                    note.append("部分帧无合格参考")
            rtxt = "；".join("拒判 %s ×%d" % (k, v) for k, v in reasons.items()) if reasons else ""
            W("| v%s | %s | %s | %d | %.3f | %.3f | **%.2f** | %.2f | %d/%d | %d | %s | %s |" % (
                vid, GRP[vid], NAME[m], nquad, cov, prec, err, erw, show, nquad,
                bad, d["gaps"][m]["max_sec"],
                "；".join(([rtxt] if rtxt else []) + note) if (rtxt or note) else ""))
        detail[vid] = gt
        W("")

    # C. 逐帧明细（保留失败行）
    W("## C. 逐帧明细（同一源帧）\n")
    W("| 段 | 帧 | 秒 | 方法 | 平均误差 | 最差单角 | 覆盖率 | 精确率 | 画框 | 参考帧/说明 |")
    W("|---|---:|---:|---|---:|---:|---:|---:|---|---|")
    for vid in ORDER:
        d = C.get(vid)
        if not d:
            continue
        for key, row in sorted(d["gt"].items(), key=lambda kv: int(kv[0].split("_f")[1])):
            kk = str(int(key.split("_f")[1]))
            fr = d["frames"].get(kk) or {}
            for m in METHODS:
                v = row.get(m) or {}
                if v.get("err") is None:
                    W("| v%s | %s | %.2f | %s | — | — | — | — | 0 | 拒判：%s |" % (
                        vid, kk, row["sec"], NAME[m], v.get("why", "无四边形")))
                    continue
                extra = ""
                if m == "M3":
                    it = fr.get("M3") or {}
                    extra = "自选 f%s (%.1fs) 分数%s 位移%s IoU%s" % (
                        it.get("ref"), it.get("ref_sec"), it.get("ref_score"),
                        it.get("ref_mot"), it.get("ref_miou"))
                elif m == "M4":
                    it = fr.get("M4") or {}
                    extra = "并入 %s 帧 并集/单帧%s 填充%s" % (
                        it.get("n_frame"), it.get("union_ratio"), it.get("fill"))
                W("| v%s | %s | %.2f | %s | %.2f | %.2f | %.3f | %.3f | %d | %s |" % (
                    vid, kk, row["sec"], NAME[m], v["err"], v["errw"], v["cov"],
                    v["prec"], v["show"], extra))
    W("")

    # D. 好框退化
    W("## D. 好框退化（M1 已经 ≤3% 的帧，其余方法是否改坏）\n")
    W("| 段 | 帧 | 秒 | M1 | M2 | M3 | M4 | 结论 |")
    W("|---|---:|---:|---:|---:|---:|---:|---|")
    for vid in ORDER:
        d = C.get(vid)
        if not d:
            continue
        for key, row in sorted(d["gt"].items(), key=lambda kv: int(kv[0].split("_f")[1])):
            m1 = row.get("M1") or {}
            if m1.get("err") is None or m1["err"] > 3.0:
                continue
            cells = []
            worse = []
            for m in METHODS:
                v = row.get(m) or {}
                cells.append("%.2f" % v["err"] if v.get("err") is not None else "拒判")
                if v.get("err") is not None and v["err"] > max(5.0, m1["err"] + 3.0):
                    worse.append(NAME[m])
            W("| v%s | %s | %.2f | %s | 好框 | %s |" % (
                vid, key.split("_f")[1], row["sec"], " / ".join(cells),
                ("**退化**：" + "、".join(worse)) if worse else "无退化"))
    W("")

    # E. 疑误并 / 疑多桌
    W("## E. 疑多桌与疑误并（逐帧标记，不并入）\n")
    W("| 段 | 帧 | 秒 | 实例数 | 并入块数 | 多余实例 | 标记 |")
    W("|---|---:|---:|---:|---:|---|---|")
    for vid in ORDER:
        d = C.get(vid)
        if not d:
            continue
        for kk, fr in sorted(d["frames"].items(), key=lambda kv: int(kv[0])):
            if fr.get("n_inst", 0) > 1:
                W("| v%s | %s | %.2f | %d | %d | %s | %s |" % (
                    vid, kk, fr.get("sec", 0), fr["n_inst"], fr.get("merge_n", 0),
                    "是" if fr.get("extra_inst") else "否",
                    "**疑多桌**（未并入）" if fr.get("extra_inst") else "同台拆分，已并"))
    W("")

    # F. 回答两个直接问题
    W("## F. 直接回答\n")
    def fmt(v):
        return "拒判" if v is None else "%.2f%%" % v
    for vid in ("18",):
        d = C.get(vid)
        if not d:
            continue
        for key, row in sorted(d["gt"].items(), key=lambda kv: int(kv[0].split("_f")[1])):
            kk = str(int(key.split("_f")[1]))
            fr = d["frames"].get(kk) or {}
            it = fr.get("M3") or {}
            W("- **v%s 第 %s 帧（%.2f 秒）**：M1 %s / M2 %s / M3 %s（自选参考帧 f%s，%.1f 秒，"
              "位移 %s px，掩膜 IoU %s）/ M4 %s（%s）。" % (
                  vid, kk, row["sec"], fmt((row.get("M1") or {}).get("err")),
                  fmt((row.get("M2") or {}).get("err")), fmt((row.get("M3") or {}).get("err")),
                  it.get("ref"), it.get("ref_sec") or -1, it.get("ref_mot"),
                  it.get("ref_miou"), fmt((row.get("M4") or {}).get("err")),
                  (fr.get("M4") or {}).get("why") or ("并入 %s 帧" % (fr.get("M4") or {}).get("n_frame"))))
    W("")
    W("人工事后参照（§11.2 给的早帧，不是程序选的）：v18 早帧 f260 的 M1=%.2f%%；v22 早帧 f64 的 M1=%.2f%%。\n" % (
        (C.get("18", {}).get("gt", {}).get("v0018_f0000260", {}).get("M1") or {}).get("err", -1),
        (C.get("22", {}).get("gt", {}).get("v0022_f0000064", {}).get("M1") or {}).get("err", -1)))

    out_txt = "\n".join(out)
    p = os.path.join(D, "d_compare_report.md")
    open(p, "w", encoding="utf-8").write(out_txt)
    print(out_txt)
    print("\n写出", p)


if __name__ == "__main__":
    main()
