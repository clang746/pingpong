# -*- coding: utf-8 -*-
"""任务-043 第 5 步：旧裁法（以腕为中心）与居中重裁的对照。

比较三组量：
  A. HaMeR 逐帧原始输出质量：手长、χ 手性、骨长稳定、掌法向抖动
  B. hand43（vote off）跑完后的结果：观测/改判/推测占比、掌法向抖动
  C. 两种裁法下 hand43 的整手朝向差异（R0 逐帧夹角）

用法：
  python analysis/hum40_hand43_center_check.py --old-hamer <旧> --new-hamer <新> \
      --old-h43 <旧 hand43 目录> --new-h43 <新 hand43 目录> --segs ...
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
import hand43_mano as HM                        # noqa: E402

PALM = [0, 5, 9, 13, 17]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10),
         (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18),
         (18, 19), (19, 20)]


def hand_len(J):
    """J (n,21,3) → 腕→中指尖骨链总长（米）。"""
    return (np.linalg.norm(J[:, 9] - J[:, 0], axis=-1)
            + np.linalg.norm(J[:, 10] - J[:, 9], axis=-1)
            + np.linalg.norm(J[:, 11] - J[:, 10], axis=-1)
            + np.linalg.norm(J[:, 12] - J[:, 11], axis=-1))


def chi(J):
    a = J[..., 5, :] - J[..., 0, :]
    b = J[..., 17, :] - J[..., 0, :]
    c = J[..., 4, :] - J[..., 0, :]
    return np.sign(np.einsum("...i,...i->...", np.cross(a, b), c))


def palm_n(J):
    P = J[..., PALM, :]
    v1 = P[..., 1, :] - P[..., 0, :]
    v2 = P[..., 2, :] - P[..., 0, :]
    n = np.cross(v1, v2)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


def jitter(J):
    n = palm_n(J)
    c = np.clip((n[1:] * n[:-1]).sum(-1), -1, 1)
    return float(np.median(np.degrees(np.arccos(c))))


def load_hamer(path):
    d = np.load(path, allow_pickle=True)
    J = np.asarray(d["joints"], float)
    meta = d["meta"]
    out = {}
    for n, m in enumerate(meta):
        out[(int(m["i"]), int(m["k"]))] = J[n]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-hamer", required=True)
    ap.add_argument("--new-hamer", required=True)
    ap.add_argument("--old-h43", required=True)
    ap.add_argument("--new-h43", required=True)
    ap.add_argument("--segs", nargs="*", required=True)
    a = ap.parse_args()
    mano = HM.Mano(os.environ.get("HAND43_MANO"))

    print("| 段 | 裁法 | 手长中位/IQR (mm) | 骨长std (mm) | χ 违例 | 掌法向抖动 (°) | n |")
    print("|---|---|---|---|---|---|---|")
    store = {}
    for seg in a.segs:
        for tag, root in (("旧(腕居中)", a.old_hamer), ("新(手居中)", a.new_hamer)):
            p = os.path.join(root, "hamer_%s.npz" % seg)
            if not os.path.exists(p):
                print("| %s | %s | 缺 | | | | |" % (seg, tag))
                continue
            m = load_hamer(p)
            keys = sorted(m)
            J = np.stack([m[k] for k in keys])
            ok = np.isfinite(J).all(axis=(1, 2))
            J = J[ok]
            if len(J) < 5:
                print("| %s | %s | 有效帧太少 | | | | |" % (seg, tag))
                continue
            hl = hand_len(J) * 1000
            bl = np.stack([np.linalg.norm(J[:, b] - J[:, aa], axis=-1) for aa, b in BONES], 1)
            # χ 违例：右手应为 +1、左手 −1（按 k 分组判断）
            kk = np.asarray([k[1] for k in keys])[ok]
            ch = chi(J)
            bad = int(((kk == 1) & (ch != 1)).sum() + ((kk == 0) & (ch != -1)).sum())
            store[(seg, tag)] = J
            print("| %s | %s | %.1f / %.1f | %.2f | %d/%d | %.1f | %d |" % (
                seg, tag, np.median(hl), np.percentile(hl, 75) - np.percentile(hl, 25),
                np.median(bl.std(0)) * 1000, bad, len(J), jitter(J), len(J)))

    print()
    print("hand43 跑完后的结果（同一算法、只换裁剪）：")
    print("| 段 | 裁法 | 观测/改判/推测 | 掌法向抖动 (°) |")
    print("|---|---|---|---|")
    for seg in a.segs:
        for tag, root, nm in (("旧(腕居中)", a.old_h43, "hand43_%s.npz" % seg),
                              ("新(手居中)", a.new_h43, "hand43_%s.npz" % seg)):
            p = os.path.join(root, nm)
            if not os.path.exists(p):
                print("| %s | %s | 缺 | |" % (seg, tag))
                continue
            d = np.load(p, allow_pickle=True)
            src = np.asarray(d["src"])
            J = np.asarray(d["hand3d_cam"], float)
            out = []
            for k in (0, 1):
                ok = np.isfinite(J[:, k]).all(axis=(1, 2))
                out.append(jitter(J[ok, k]) if ok.sum() > 3 else float("nan"))
            print("| %s | %s | %.3f / %.3f / %.3f | 左 %.1f / 右 %.1f |" % (
                seg, tag, (src == 0).mean(), (src == 1).mean(), (src == 2).mean(),
                out[0], out[1]))

    print()
    print("两种裁法下 hand43 的整手朝向差（逐帧 R0 夹角，度）：")
    for seg in a.segs:
        p1 = os.path.join(a.old_h43, "hand43_%s.npz" % seg)
        p2 = os.path.join(a.new_h43, "hand43_%s.npz" % seg)
        if not (os.path.exists(p1) and os.path.exists(p2)):
            continue
        d1, d2 = np.load(p1, allow_pickle=True), np.load(p2, allow_pickle=True)
        R1, R2 = np.asarray(d1["mano_R0"], float), np.asarray(d2["mano_R0"], float)
        T = min(len(R1), len(R2))
        angs = {0: [], 1: []}
        for t in range(T):
            for k in (0, 1):
                A, B = R1[t, k], R2[t, k]
                if np.isfinite(A).all() and np.isfinite(B).all():
                    c = np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)
                    angs[k].append(np.degrees(np.arccos(c)))
        print("  %-28s 左 中位 %.1f° / p90 %.1f°；右 中位 %.1f° / p90 %.1f°（n=%d/%d）" % (
            seg, np.median(angs[0]) if angs[0] else float("nan"),
            np.percentile(angs[0], 90) if angs[0] else float("nan"),
            np.median(angs[1]) if angs[1] else float("nan"),
            np.percentile(angs[1], 90) if angs[1] else float("nan"),
            len(angs[0]), len(angs[1])))


if __name__ == "__main__":
    main()
