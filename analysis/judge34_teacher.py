#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-034 第 5 步：路线 T —— 大骨架模型当老师，谁离老师最近谁更像对的。

老师：ViTPose+ huge（usyd-community/vitpose-plus-huge，Apache-2.0，transformers 自带）。
候选 balanced/performance/wholebody 只读；锚点用平台 balanced 跟的那个人，
老师必须锁在同一个人身上（躯干中心距离 < 0.5 躯干长，否则该帧老师作废）。

判定门槛写死在 analysis/judge34_cfg_pose025.json 的 teacher.decide，第 6 步前不改。

命令（服务器，显存 <3 GB，不用套锁；外面仍建议 flock 以防万一）：
    python judge34_teacher.py --out /gemini/code/zoo/judge34/out/judge_T.csv
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import judge34_render as R   # noqa: E402

J12 = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
JARM = [5, 6, 7, 8, 9, 10]


def torso(kp, sc, thr=0.3):
    if min(sc[5], sc[6], sc[11], sc[12]) < thr:
        return None
    s = (kp[5] + kp[6]) / 2; h = (kp[11] + kp[12]) / 2
    return float(np.hypot(*(s - h))), s, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work025", default="/gemini/code/zoo/judge34/inputs")
    ap.add_argument("--videos", default="/gemini/data-1/videos")
    ap.add_argument("--model-path", default="/gemini/code/zoo/judge34/weights/vitpose_huge")
    ap.add_argument("--out", default="/gemini/code/zoo/judge34/out/judge_T.csv")
    ap.add_argument("--cfg", default=os.path.join(HERE, "judge34_cfg_pose025.json"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg = json.load(open(args.cfg, encoding="utf-8"))
    rules = cfg["teacher"]["decide"]

    from transformers import AutoProcessor, VitPoseForPoseEstimation
    proc = AutoProcessor.from_pretrained(args.model_path)
    model = VitPoseForPoseEstimation.from_pretrained(
        args.model_path, dtype=torch.float32, device_map="cuda")
    model.eval()
    print("老师加载完成", flush=True)

    rows = list(csv.DictReader(open(os.path.join(args.work025, "挑中的画面.csv"),
                                    encoding="utf-8-sig")))
    anchor = R.load_npz(os.path.join(args.work025, "anchor.npz"))
    aidx = R.index_of(anchor)
    cands = {
        "balanced": R.load_npz(os.path.join(args.work025, "res_platform", "balanced.npz")),
        "performance": R.load_npz(os.path.join(args.work025, "res_local", "performance.npz")),
        "wholebody": R.load_npz(os.path.join(args.work025, "res_local", "wholebody.npz")),
    }
    byvid = {}
    for r in rows:
        byvid.setdefault(r["video_id"], []).append(r)

    out_rows = []
    n = 0
    for vid, rs in sorted(byvid.items()):
        frames, _ = R.read_frames(os.path.join(args.videos, "v%s.mp4" % vid),
                                  {int(r["frame"]) for r in rs})
        for r in rs:
            f = int(r["frame"])
            img = frames.get(f)
            if img is None:
                continue
            fn = "%s_%06d.jpg" % (vid, f)
            ai = aidx.get(fn)
            if ai is None:
                c = [x for x in anchor["files"] if x.startswith("%s_%06d" % (vid, f))]
                ai = anchor["files"].index(c[0]) if c else None
            if ai is None:
                continue
            ak, asc = anchor["k"][ai], anchor["s"][ai]
            tk = torso(ak, asc)
            if tk is None:
                out_rows.append(_row(r, "abstain", "", "锚点躯干不足"))
                continue
            tl_anchor, s_mid, h_mid = tk
            box = R.crop_box(ak, asc, img.shape[1], img.shape[0], margin=0.12)
            if box is None:
                out_rows.append(_row(r, "abstain", "", "锚点有效点不足"))
                continue
            x0, y0, x1, y1 = box
            rgb = img[:, :, ::-1].copy()
            inputs = proc(images=[rgb], boxes=[[[x0, y0, x1, y1]]], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                # ViTPose+ huge 是 6 专家的 MoE，官方顺序第 0 个是 COCO（17 点）
                outputs = model(**inputs, dataset_index=torch.tensor([0], device="cuda"))
            res = proc.post_process_pose_estimation(outputs, boxes=[[[x0, y0, x1, y1]]],
                                                    kernel_size=5)
            kp_t = np.array(res[0][0]["keypoints"], dtype=float)
            sc_t = np.array(res[0][0]["scores"], dtype=float)
            tt = torso(kp_t, sc_t, thr=0.5)
            if tt is None:
                out_rows.append(_row(r, "abstain", "", "老师躯干不足"))
                continue
            tl_t, s_t, h_t = tt
            c_t = (s_t + h_t) / 2; c_a = (s_mid + h_mid) / 2
            dev = float(np.hypot(*(c_t - c_a))) / max(1e-6, tl_anchor)
            if dev > 0.5:
                out_rows.append(_row(r, "abstain", "", "老师没锁在同一个人（偏移 %.2f 躯干长）" % dev))
                continue

            ds, d_arms, detail = {}, {}, []
            for name, res_c in cands.items():
                i = R.index_of(res_c).get(fn)
                if i is None:
                    continue
                kp = res_c["k"][i]; sc = res_c["s"][i]
                sel = [j for j in J12 if sc_t[j] >= 0.5 and sc[j] >= 0.3]
                if len(sel) < 6:
                    continue
                dd = np.linalg.norm(kp[sel] - kp_t[sel], axis=1) / max(1e-6, tl_t)
                ds[name] = float(np.median(dd))
                sel2 = [j for j in JARM if sc_t[j] >= 0.5 and sc[j] >= 0.3]
                if sel2:
                    d_arms[name] = float(np.median(
                        np.linalg.norm(kp[sel2] - kp_t[sel2], axis=1) / max(1e-6, tl_t)))
                detail.append("%s=%.3f" % (name[0], ds[name]))
            if len(ds) < 2:
                out_rows.append(_row(r, "abstain", "", "有效候选不足"))
                continue

            choice, note = decide(ds, rules)
            reason = "d: " + " ".join(detail) + "；老师=ViTPose+ huge；偏移 %.2f" % dev
            if d_arms:
                reason += "；d_arm " + " ".join("%s=%.3f" % (k[0], v) for k, v in d_arms.items())
            out_rows.append(_row(r, choice, "", reason, ds))
            n += 1
            if n % 10 == 0:
                print("已判 %d 帧" % n, flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["category", "video_id", "frame", "t", "choice",
                                          "confidence", "n_consistent", "reason"])
        w.writeheader(); w.writerows(out_rows)
    print("写出 %s（%d 行）" % (args.out, len(out_rows)))
    return 0


def decide(ds, rules):
    vals = sorted(ds.values())
    if vals[0] > 0.35:
        return "bad", "最小 d > 0.35"
    if vals[-1] - vals[0] < 0.05:
        return "tie", "max-min < 0.05"
    order = sorted(ds.items(), key=lambda kv: kv[1])
    if order[1][1] - order[0][1] < 0.03:
        return "abstain", "前两名差 < 0.03"
    return order[0][0], "d 最小"


def _row(r, choice, conf, reason, ds=None):
    return {"category": r["category"], "video_id": r["video_id"],
            "frame": int(r["frame"]), "t": r["t"], "choice": choice,
            "confidence": conf, "n_consistent": "", "reason": reason}


if __name__ == "__main__":
    sys.exit(main())
