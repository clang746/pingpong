# -*- coding: utf-8 -*-
"""任务-050 第十轮 第 5 步：接 044 精配准（纯几何，CPU，不碰 torch）。

为什么还要这一步
----------------
零样本/微调的起点中位 3.7% 台长，已经"大致对"，但下游要的是能挂住视频的位姿。
044 的白线精配准在**起点对的时候**能到 0.3%–3.3% 台长（负责人 11-17 量的）。
所以链路固定为：模型出起点 → 044 精配准（长宽比 1.797、网在正中、台面是平面）。

做法：四角 → 扫焦距定 f → PnP 得外沿位姿 → 多尺度沿法向找"白带→台面"下降沿
（`refine_pose_ms`，内部换内沿矩形）→ 投回外沿四角。

用法（CPU）：
  /gemini/code/envs/tbl36/bin/python tbl50_refine.py --pred <pred.json> --out <refined.json>
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G     # noqa: E402

HUMAN = "/gemini/data-1/tbl50_human/labels.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="/gemini/data-1/tbl50_human/pred_zs.json")
    ap.add_argument("--human", default=HUMAN)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = {r["frame_id"]: r for r in json.load(open(a.human, encoding="utf-8"))}
    base = os.path.dirname(a.human)
    P = json.load(open(a.pred, encoding="utf-8"))
    frames = P["frames"] if isinstance(P, dict) and "frames" in P else P
    out, diag = {}, []
    for fid, q in frames.items():
        r = rows.get(fid)
        if not r:
            continue
        img = cv2.imread(os.path.join(base, r["img"]))
        if img is None:
            continue
        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        q = np.asarray(q, float).reshape(4, 2)
        f0 = G.focal_from_quad(q, W, H)
        try:
            ff = G.fit_pose_f(gray, q, W, H)
            f0 = (ff or {}).get("f") or f0 if isinstance(ff, dict) else (ff or f0)
        except Exception:
            pass
        if not f0:
            diag.append(dict(frame_id=fid, ok=False, reason="焦距估不出"))
            continue
        pose0 = G.pose_from_quad(q, f0, W, H, G.L_TABLE, G.W_TABLE)
        if pose0 is None:
            diag.append(dict(frame_id=fid, ok=False, reason="Pose 初值失败"))
            continue
        try:
            pose, info = G.refine_pose_ms(gray, f0, pose0, W, H)
        except Exception as e:
            diag.append(dict(frame_id=fid, ok=False, reason="精配准异常 %s" % str(e)[:30]))
            continue
        q2 = G.quad_from_pose(pose, f0, W, H)
        out[fid] = np.asarray(q2, float).tolist()
        diag.append(dict(frame_id=fid, ok=True, res_med=float(info.get("res_med", 999)),
                         ok_ratio=float(info.get("ok_ratio", 0)), f=float(f0),
                         ok_refine=bool(info.get("ok", False))))
    dst = a.out or (os.path.splitext(a.pred)[0] + "_ref.json")
    json.dump(dict(frames=out, diag=diag), open(dst, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    okr = sum(1 for d in diag if d.get("ok_refine"))
    print("REFINE_OK %d/%d 帧收敛 → %s" % (okr, len(frames), dst))


if __name__ == "__main__":
    main()
