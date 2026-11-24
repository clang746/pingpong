# -*- coding: utf-8 -*-
"""任务-060 第三步：用 3D 矩形重投影修角（不往掩膜里拖）。

实体台面在 T 系是 2.74 x 1.525 的矩形、z=0。对单帧四角 q：
  pose_from_quad(q, f) → 3D 位姿 → quad_from_pose → 自洽四角 q'
q' 必然是「相邻两条实体边的投影交点」，因此沿边滑移的角会被拉回矩形角，
而不会被拖进掩膜内部（掩膜只用来选主台/检查，不参与角点位置）。

输出 /gemini/data-1/tbl50_human/task060/v19_rectify.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl44_geom as G  # noqa: E402

D = "/gemini/data-1/tbl50_human"


def quad_err(pred, gt):
    p = np.asarray(pred, float).reshape(4, 2)
    g = np.asarray(gt, float).reshape(4, 2)
    L = max(float(np.linalg.norm(g[i] - g[(i + 1) % 4])) for i in range(4))
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            d = float(np.mean(np.linalg.norm(p - np.roll(gg, s, axis=0), axis=1)))
            if best is None or d < best:
                best = d
    return 100.0 * best / max(L, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", default=os.path.join(D, "task060", "v19_ledger.json"))
    ap.add_argument("--out", default=os.path.join(D, "task060", "v19_rectify.json"))
    ap.add_argument("--vids", default="19")
    ap.add_argument("--gt", default=os.path.join(D, "task060", "gt_subset.json"))
    a = ap.parse_args()
    L = json.load(open(a.ledger, encoding="utf-8"))
    GTj = json.load(open(a.gt, encoding="utf-8"))
    W0, H0 = L["orig_wh"]
    out = {}
    for r in L["ledger"]:
        q = r.get("single_orig")
        if not q:
            continue
        fid = "v%04d_f%07d" % (int(L["video"]), r["idx"])
        gt = GTj.get(fid)
        if gt is None:
            continue
        q = np.asarray(q, float).reshape(4, 2)
        e_before = quad_err(q, gt)
        # 原图像素系 → 960 推理系（W0=960 通常不变）
        q960 = q * np.array([960.0 / W0, (H0 * 960.0 / W0) / H0])
        H960 = int(round(H0 * 960.0 / W0 / 2.0)) * 2
        q960 = q * np.array([960.0 / W0, H960 / H0])
        try:
            f = G.focal_from_quad(q960, 960, H960)
            if f is None or not (0.2 * 960 <= f <= 4.0 * 960):
                f = 0.9 * 960
            pose = G.pose_from_quad(q960, f, 960, H960)
            if pose is None:
                out[fid] = dict(before=round(e_before, 2), after=None, why="pose_from_quad 无解")
                continue
            q2 = G.quad_from_pose(pose, f, 960, H960)
            q2_orig = np.asarray(q2, float) * np.array([W0 / 960.0, H0 / H960])
            e_after = quad_err(q2_orig, gt)
            out[fid] = dict(before=round(e_before, 2), after=round(e_after, 2),
                            f=round(float(f), 1),
                            shift_px=round(float(np.mean(np.linalg.norm(q2_orig - q, axis=1))), 2))
            print("%s  原 %5.2f%% → 矩形重投影 %5.2f%%  位移 %.1fpx  f=%.0f"
                  % (fid, e_before, e_after, out[fid]["shift_px"], f), flush=True)
        except Exception as e:
            out[fid] = dict(before=round(e_before, 2), after=None, why=str(e)[:80])
            print("%s 异常 %s" % (fid, e), flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
