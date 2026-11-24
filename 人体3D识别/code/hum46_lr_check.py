# -*- coding: utf-8 -*-
"""任务-046：左右手标志核对（照 043 第 2 步的办法）。

判据：右手手性 χ = sign( cross(J5-J0, J17-J0) · (J4-J0) ) 应为 +1、左手为 −1。
对每个 (段, k) 取观测帧的多数符号，和「k=1 对应人右臂」对一遍，报 26 只手的通过数。

用法：python analysis/hum46_lr_check.py --hamer-dir <DATA_ROOT>/_wb_046/hamer_center
"""
import argparse
import glob
import os
import sys

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hamer-dir", required=True)
    a = ap.parse_args()
    fs = sorted(glob.glob(os.path.join(a.hamer_dir, "hamer_H_*.npz")))
    ok_n = tot = 0
    print("%-24s %-3s %-8s %-10s %-10s %s" % ("段", "k", "帧", "χ=+1 比例", "χ=−1 比例", "判定"))
    for p in fs:
        seg = os.path.basename(p)[6:-4]
        d = np.load(p, allow_pickle=True)
        J = np.asarray(d["joints"], float)
        meta = list(d["meta"])
        for k in (0, 1):
            idx = [n for n, m in enumerate(meta) if int(m["k"]) == k and np.isfinite(J[n]).all()]
            if len(idx) < 10:
                print("%-24s %-3d %-8d %-10s %-10s %s" % (seg[8:], k, len(idx), "-", "-", "帧太少"))
                continue
            JJ = J[idx]
            chi = np.sign(np.einsum("ni,ni->n", np.cross(JJ[:, 5] - JJ[:, 0], JJ[:, 17] - JJ[:, 0]),
                                    JJ[:, 4] - JJ[:, 0]))
            pos = float((chi > 0).mean())
            guess = 1 if pos >= 0.5 else 0
            good = (guess == k)
            ok_n += int(good)
            tot += 1
            print("%-24s %-3d %-8d %-10.2f %-10.2f %s" % (
                seg[8:], k, len(idx), pos, 1 - pos, "✓" if good else "✗ 反了"))
    print("\nLR_CHECK %d/%d 与手臂一致" % (ok_n, tot))


if __name__ == "__main__":
    main()
