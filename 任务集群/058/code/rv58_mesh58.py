# -*- coding: utf-8 -*-
"""给 058 的 14 段导出 MANO 手掌模板（页面的"粉色那层"）。

页面结构（040 的 `hand.mesh`）：{f: 面(1538,3), vL/vR: 778 顶点, TL/TR: 21 关节}
—— 都是**腕原点、米**的"中位手形"模板，每帧用 frameRotation 驱动。

来源：hand43 的 `verts_cam`（绝对相机系，已验）+ `hand3d_cam`（绝对）。
做法：取该段该手所有"真观测 + 高置信"帧，逐顶点取中位 → 减腕点中位 → 模板。
输出：/gemini/data-1/wb058/mesh58.json
"""
import glob
import json
import os
import re

import numpy as np

DATA = "/gemini/data-1/wb058"
OUT = os.path.join(DATA, "mesh58.json")
FACES = "/gemini/data-1/wb058/mano_faces.json"      # MANO 1538 面（从 040 提取）


def main():
    if not os.path.exists(FACES):
        print("缺 %s —— 先从 040 的 hand.mesh.f 提取" % FACES)
        return
    faces = json.load(open(FACES, encoding="utf-8"))
    out = {}
    for p in sorted(glob.glob(os.path.join(DATA, "hand43", "hand43_H_hum40_*.npz"))):
        m = re.match(r"hand43_H_hum40_v(\d+)_(\d+)_(\d+)\.npz", os.path.basename(p))
        vid = int(m.group(1))
        A = np.load(p, allow_pickle=True)
        V = np.asarray(A["verts_cam"], np.float64)
        J = np.asarray(A["hand3d_cam"], np.float64)
        st = np.asarray(A["state"]); cf = np.asarray(A["conf"])
        rec = {"f": faces}
        ok_any = False
        for hk, tag in ((0, "L"), (1, "R")):
            good = np.where((st[:, hk] == 0) & (cf[:, hk] > 0.6))[0]
            if len(good) < 3:
                good = np.where(st[:, hk] == 0)[0]
            if len(good) < 1:
                print("v%-4d %s 手无观测帧，跳过" % (vid, tag))
                continue
            v = np.median(V[good, hk], axis=0)          # (778,3) 相机系绝对
            j = np.median(J[good, hk], axis=0)          # (21,3)
            w = j[0]                                    # 腕点
            tpl_v = v - w
            tpl_j = j - w
            rec["v" + tag] = [[round(float(x), 4) for x in pt] for pt in tpl_v]
            rec["T" + tag] = [[round(float(x), 4) for x in pt] for pt in tpl_j]
            ok_any = True
        if ok_any:
            out["v%d" % vid] = rec
            print("v%-4d 模板导出（L %d 帧 / R %d 帧观测）" %
                  (vid, int((st[:, 0] == 0).sum()), int((st[:, 1] == 0).sum())), flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print("写 %s：%d 段，%.2f MB" % (OUT, len(out), os.path.getsize(OUT) / 1e6))


if __name__ == "__main__":
    main()
