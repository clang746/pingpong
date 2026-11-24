# -*- coding: utf-8 -*-
"""任务-050 第十轮 第 4 步：微调后的分割模型出四角，并给"把握度"。

链路：YOLO11-seg → 台面掩膜（可能多块）→ 每块用 044 的矩形位姿拟合 → 完整球台四角
→ 按拟合质量选最好的那块；把握度 = 掩膜与拟合四边形的吻合度 + 边界解释率 + 检测分。

「没把握就标出来，不要硬给错的」（用户 11-17）：`flag` 为 True 的帧表示低把握，
产品上应进 /edge 页让组员画两笔兜底，而不是把错误四角直接给下游。

用法（服务器，GPU 或 CPU）：
  /gemini/code/envs/zs10/bin/python tbl50_segrun.py --model out_seg/run/weights/best.pt \
      --out /gemini/data-1/tbl50_human/pred_seg.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tbl50_zs import fit_from_mask, hold_lock   # noqa: E402

HUMAN = "/gemini/data-1/tbl50_human/labels.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default=HUMAN)
    ap.add_argument("--model", default="/gemini/code/zoo/tbl50/out_seg/run/weights/best.pt")
    ap.add_argument("--out", default="/gemini/data-1/tbl50_human/pred_seg.json")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-inst", type=int, default=3)
    ap.add_argument("--device", default="0")
    ap.add_argument("--holdout-only", action="store_true")
    ap.add_argument("--holdout", default="ball_trajectory__front_side,school_team__closeup,matches__004_17961f")
    ap.add_argument("--lock", default="/gemini/code/zoo/gpu_big.lock")
    ap.add_argument("--lock-wait", type=int, default=1200)
    # 实例选择（用户 11-20 定口径：**近处的台子一定是主台**）
    #   score = 旧行为（in5/med/iou/conf 混合分），保持默认，避免改变已有结果的语义
    #   area  = 按选中四边形的画面占比选，近处=面积大=主台；质量项降为否决门槛
    ap.add_argument("--select", default="score", choices=["score", "area"])
    # 视频级实例锁定：同视频内优先沿用 anchor（面积/中心相近的那个实例），
    # 连续 5 帧都对不上才允许换台，并把 swap 记进 diag —— 「不允许台面突变」。
    ap.add_argument("--lock-instance", action="store_true")
    # 稀疏标注帧专用：同视频两帧的 frame_no 差超过这个值就重建锚（默认 0 = 不限）。
    # 标注帧常隔几百帧，按「相邻帧」锁会把切镜后的新台硬拉回旧锚。
    ap.add_argument("--anchor-gap", type=int, default=0)
    a = ap.parse_args()
    if a.lock and hold_lock(a.lock, a.lock_wait) is None:
        print("等锁超时，退出码 2", flush=True)
        sys.exit(2)
    # GPU 可能被平台按空闲收回（用户 11-19 提醒）：拿锁后先确认 CUDA 还在，
    # 不在就返回退出码 2（与等锁超时同路），队列会睡 5 分钟重试，而不是当失败跳过。
    import torch as _torch
    if not _torch.cuda.is_available():
        print('GPU 已被收回/不可用（cuda=False），退出码 2 等重试', flush=True)
        sys.exit(2)
    from ultralytics import YOLO
    model = YOLO(a.model)
    rows = json.load(open(a.human, encoding="utf-8"))
    ho = [h for h in a.holdout.split(",") if h]
    if a.holdout_only:
        rows = [r for r in rows if any(r["session_key"].startswith(h) for h in ho)]
    base = os.path.dirname(a.human)
    if a.select == "area" or a.lock_instance:
        rows.sort(key=lambda r: (str(r.get("video_id", "")), int(r.get("frame_no", 0))))
    out, diag = {}, []
    anc = dict(vid=None, area=None, cx=None, cy=None, miss=0)
    for i, r in enumerate(rows):
        img = cv2.imread(os.path.join(base, r["img"]))
        if img is None:
            continue
        H, W = img.shape[:2]
        vid = str(r.get("video_id", ""))
        fn = int(r.get("frame_no", 0) or 0)
        if vid != anc["vid"]:
            anc = dict(vid=vid, area=None, cx=None, cy=None, miss=0, fn=None)
        elif a.anchor_gap > 0 and anc.get("fn") is not None and abs(fn - anc["fn"]) > a.anchor_gap:
            # 隔太远（可能是切镜/换机位），不能当连续帧——重建锚
            anc.update(area=None, cx=None, cy=None, miss=0)
        anc["fn"] = fn
        res = model.predict(img, conf=a.conf, imgsz=a.imgsz, verbose=False, device=a.device)[0]
        if res.masks is None or len(res.masks) == 0:
            diag.append(dict(frame_id=r["frame_id"], ok=False, reason="没检出"))
            continue
        ms = res.masks.data.cpu().numpy()
        cs = res.boxes.conf.cpu().numpy()
        cands = []
        for k in range(min(a.max_inst, len(ms))):
            mk = ms[k]
            if mk.shape[:2] != (H, W):
                mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
            q, info = fit_from_mask(mk, W, H)
            if q is None:
                continue
            in5 = float(info.get("in5", 0.0))
            med = float(info.get("med", 99.0))
            inner = np.zeros((H, W), np.uint8)
            cv2.fillPoly(inner, [np.round(q).astype(np.int32)], 1)
            mkb = (mk > 0.5).astype(np.uint8)
            inter = float((inner & mkb).sum())
            union = float((inner | mkb).sum()) + 1e-6
            iou = inter / union
            score = in5 * 0.45 + max(0.0, 1 - med / 12.0) * 0.25 + iou * 0.15 + min(1.0, float(cs[k]) / 0.6) * 0.15
            qq = np.asarray(q, float).reshape(4, 2)
            area_pct = abs(0.5 * ((qq[:, 0] * np.roll(qq[:, 1], -1)).sum()
                                  - (np.roll(qq[:, 0], -1) * qq[:, 1]).sum())) / float(W * H)
            # ★ 几何健全性（2026-11-21）：拟合偶尔把某个角飞到几万像素外（面积到 2500% 画面），
            #   而 --select area 会优先选"面积最大"的那个 → 必须在这里丢掉。
            if (area_pct > 1.2 or qq[:, 0].min() < -W or qq[:, 0].max() > 2 * W
                    or qq[:, 1].min() < -H or qq[:, 1].max() > 2 * H):
                continue
            cands.append(dict(score=score, q=q, conf=float(cs[k]), in5=in5, med=med,
                              iou=iou, area_pct=float(area_pct),
                              cx=float(qq[:, 0].mean()), cy=float(qq[:, 1].mean())))
        if not cands:
            diag.append(dict(frame_id=r["frame_id"], ok=False, reason="拟合失败"))
            continue
        swap = False
        if a.select == "area":
            # 质量项降为否决门槛；全部被否决才退回全部候选
            pool = [c for c in cands
                    if c["in5"] >= 0.35 and c["med"] <= 8.0 and c["area_pct"] >= 0.005] or cands
            pick = max(pool, key=lambda c: c["area_pct"])       # 近处 = 面积大 = 主台
            if a.lock_instance and anc["area"] is not None:
                diag_len = (W * W + H * H) ** 0.5
                same = [c for c in pool
                        if 1 / 1.6 <= c["area_pct"] / anc["area"] <= 1.6
                        and ((c["cx"] - anc["cx"]) ** 2 + (c["cy"] - anc["cy"]) ** 2) ** 0.5
                        <= 0.15 * diag_len]
                if same:
                    pick = max(same, key=lambda c: c["score"])   # 优先沿用同一张台
                    anc["miss"] = 0
                else:
                    anc["miss"] += 1
                    swap = anc["miss"] >= 5                      # 连续 5 帧对不上才允许换
            anc.update(area=pick["area_pct"], cx=pick["cx"], cy=pick["cy"])
            if swap:
                anc["miss"] = 0
        else:
            pick = max(cands, key=lambda c: c["score"])
        score, q, conf, in5, med, iou = (pick["score"], pick["q"], pick["conf"],
                                         pick["in5"], pick["med"], pick["iou"])
        flag = (score < 0.45) or (in5 < 0.35) or (med > 8.0)
        out[r["frame_id"]] = q.tolist()
        diag.append(dict(frame_id=r["frame_id"], ok=True, conf=conf, in5=in5, med=med,
                         iou=iou, score=score, flag=bool(flag),
                         area_pct=round(pick["area_pct"], 4), swap=bool(swap)))
        if i % 10 == 0:
            print("  %3d/%d %-20s score %.2f in5 %.2f med %.1f iou %.2f area %.3f%s%s"
                  % (i, len(rows), r["frame_id"], score, in5, med, iou, pick["area_pct"],
                     " [低把握]" if flag else "", " [换台]" if swap else ""),
                  flush=True)
    json.dump(dict(frames=out, diag=diag), open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    nf = sum(1 for d in diag if d.get("ok") and d.get("flag"))
    print()
    print("SEGRUN_OK %d/%d 帧出四角（其中 %d 帧标为低把握）→ %s" % (len(out), len(rows), nf, a.out))


if __name__ == "__main__":
    main()
