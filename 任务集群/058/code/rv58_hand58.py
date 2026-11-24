# -*- coding: utf-8 -*-
"""给 058 的段生成 040 页面的 `hand` 字段（21 点世界系，米）。

hand43 的 hand3d_cam 是**腕原点相对**（HaMeR rel = j − j[0]），所以要：
  1) 加 H 档腕关节（COCO17 左9/右10，相机系绝对）→ 21 点相机系绝对
  2) 世界系：p_W = (p_C − t) @ R
  3) 只导出骨架（不给 verts 778 点网格，页面 meshOn 无 mesh 时不画）

输出：/gemini/data-1/wb058/hand58.json
  { "v105": {"j": [T][2][21][3] 米, "det": [T][2], "itp": [T][2], "inf": [T][2],
             "bones": [[0,1],...]}, ... }
"""
import glob
import json
import os
import re

import numpy as np

DATA = "/gemini/data-1/wb058"
PNP = "/gemini/code/zoo/rv58_pnp.json"
OUT = os.path.join(DATA, "hand58.json")
BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
         [0, 9], [9, 10], [10, 11], [11, 12], [0, 13], [13, 14], [14, 15], [15, 16],
         [0, 17], [17, 18], [18, 19], [19, 20], [5, 9], [9, 13], [13, 17]]


def main():
    pnp = json.load(open(PNP, encoding="utf-8"))
    out = {}
    for p in sorted(glob.glob(os.path.join(DATA, "hand43", "hand43_H_hum40_*.npz"))):
        m = re.match(r"hand43_H_hum40_v(\d+)_(\d+)_(\d+)\.npz", os.path.basename(p))
        vid, s0, s1 = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hp = os.path.join(DATA, "f", "H_hum40_v%d_%d_%d.npz" % (vid, s0, s1))
        if not os.path.exists(hp):
            print("v%d 缺 H 档，跳过" % vid)
            continue
        A = np.load(p, allow_pickle=True)
        H = np.load(hp, allow_pickle=True)
        st = json.loads(str(H["settings"]))
        sk = st.get("session_key", "")
        if sk not in pnp:
            continue
        R = np.asarray(pnp[sk]["R"], np.float64)
        t = np.asarray(pnp[sk]["t"], np.float64).reshape(3)
        Xc = np.asarray(H["joints_cam"], np.float64)
        rel = np.asarray(A["hand3d_cam"], np.float64)          # (T,2,21,3) 腕原点相对
        state = np.asarray(A["state"])
        inf = np.asarray(A["inferred"]).astype(bool)
        T = min(len(rel), len(Xc))
        rel, state, inf = rel[:T], state[:T], inf[:T]
        # ⚠ hand3d_cam 的腕点**已经是绝对相机系坐标**（实测 rel[0,0,0] 与 H 的腕关节一字不差），
        # 不能再加一次腕点——11-22 我第一次就是加了两遍，手被平移了一个腕点的量，页面看不到手。
        W = np.stack([Xc[:, 9], Xc[:, 10]], axis=1)
        Xc21 = rel                                                # 直接用（相机系绝对）
        Xw = (Xc21 - t[None, None, None, :]) @ R                 # 世界系
        j = [[[[round(float(v), 4) for v in pt] for pt in h] for h in fr] for fr in Xw]
        itp = [[1 if int(state[i, k]) == 1 else 0 for k in range(2)] for i in range(T)]
        inf_l = [[1 if inf[i, k] else 0 for k in range(2)] for i in range(T)]
        det = [[0 if int(state[i, k]) == 4 else 1 for k in range(2)] for i in range(T)]
        out["v%d" % vid] = dict(j=j, det=det, itp=itp, inf=inf_l, bones=BONES)
        print("v%-4d T=%d 导出（观测 %d/%d 帧有手）" %
              (vid, T, int((np.asarray(state) == 0).any(1).sum()), T), flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print("写 %s：%d 段，%.1f MB" % (OUT, len(out), os.path.getsize(OUT) / 1e6))


if __name__ == "__main__":
    main()
