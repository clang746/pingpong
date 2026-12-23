#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 8 步：总清单。一个片段一行，把片段表、类名映射、跑骨架的读数拼起来。

用法：
    python analysis/pub_manifest.py --npz-dir E:/pingpong_data/public_datasets/T3Set/keypoints \
        --report E:/pingpong_data/_wb_017/_dl/all.csv \
        --out E:/pingpong_data/_wb_017/pub_manifest.csv
"""
import argparse
import csv
import os

SEG = r"E:\pingpong_data\_wb_017\pub_segments_T3Set.csv"
MAP = r"E:\pingpong_data\_wb_017\pub_label_map.csv"
VIEW = {"remote": "side_fixed_remote", "right": "side_fixed_right"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", default=SEG)
    ap.add_argument("--map", default=MAP)
    ap.add_argument("--report", default=r"E:\pingpong_data\_wb_017\_dl\all.csv")
    ap.add_argument("--npz-dir", default=r"E:\pingpong_data\public_datasets\T3Set\keypoints")
    ap.add_argument("--out", default=r"E:\pingpong_data\_wb_017\pub_manifest.csv")
    a = ap.parse_args()

    labels = {}
    for r in csv.DictReader(open(a.map, encoding="utf-8-sig")):
        labels[(r["dataset"], r["label_raw"])] = (r["我们的slug"], r["我们的中文名"], r["状态"])

    report = {}
    if os.path.exists(a.report):
        for r in csv.DictReader(open(a.report, encoding="utf-8-sig")):
            report[r["clip_id"]] = r

    rows, pulled = [], 0
    for r in csv.DictReader(open(a.segments, encoding="utf-8-sig")):
        if r["dataset"] != "T3Set":
            continue
        slug, cn, st = labels.get((r["dataset"], r["label_raw"]), ("", "", "未映射"))
        name = r["clip_id"] + "_keypoints.npz"
        local = os.path.join(a.npz_dir, name)
        ok = os.path.exists(local)
        if not ok:
            continue          # manifest 只列真正转出骨架的片段，行数 = npz 个数
        rep = report.get(r["clip_id"], {})
        n_person = rep.get("n_person", "")
        mean_score = rep.get("mean_score", "")
        bbox_h = ""
        if ok:
            # 报告里没有的（提前跑完的那批）直接从 npz 里读，保证 manifest 不缺数
            import numpy as np
            d = np.load(local, allow_pickle=False)
            n_person = len(d["frames"])
            mean_score = float(np.mean(np.max(d["scores"], axis=1)))
            valid = d["kpts"][d["scores"] >= 0.3]
            if len(valid):
                box = []
                for i in range(len(d["kpts"])):
                    v = d["kpts"][i][d["scores"][i] >= 0.3]
                    if len(v) >= 5:
                        box.append(float(np.ptp(v[:, 1])))
                bbox_h = float(np.median(box)) if box else ""
        rows.append(dict(
            dataset=r["dataset"], clip_id=r["clip_id"], src_video=r["src_video"],
            start_frame=r["start_frame"], end_frame=r["end_frame"], fps=r["fps"],
            width=r["width"], height=r["height"],
            viewpoint=VIEW.get(r["src_video"].split("/")[4], "unknown"),
            label_raw=r["label_raw"], our_slug=slug, our_cn=cn, map_status=st,
            player_pick="largest",
            npz_path=local,
            n_frames_total=rep.get("n_total") or (int(r["end_frame"]) - int(r["start_frame"]) + 1
                                                  + 2 * int(round(0.5 * float(r["fps"])))),
            n_frames_person=n_person,
            mean_score=(f"{float(mean_score):.3f}" if mean_score != "" else ""),
            person_bbox_h=(f"{bbox_h:.0f}" if bbox_h != "" else ""),
            pulled="已拉回" if ok else "未拉回"))
        pulled += ok

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"manifest {len(rows)} 行，已拉回 {pulled} 行 → {a.out}")


if __name__ == "__main__":
    main()
