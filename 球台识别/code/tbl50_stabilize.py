# -*- coding: utf-8 -*-
"""把视频级跟踪的四角做「时间稳定化」，并给每帧一个「显示/不显示」标记。

用户 11-22 反馈（28 段里 25 段判「框歪/抖」；v16「机位没动，框不该动」；v17「点在飘」；
v20「置信度低就不显示，宁缺毋滥」）。实测这些视频**在组员标注帧上误差大多 <2%**，
但逐帧四角抖动 20–120 px（960 空间），个别帧退化（v29 抖动 4 千 px、v38 7.6 万 px）。

做法（不重新推理，只用已有逐帧四角）：
  1. 滑动窗口中位（默认 15 帧）：角点先按循环平移对齐到当前帧，再逐分量取中位
     —— 固定机位会被压成几乎不动的一根线，动机位只保留缓慢变化（约 0.5 s 滞后）；
  2. 每帧算「原始 vs 稳定」的偏差，>6% 画面宽 → 该帧不画框；面积偏离中位 0.45–2.2 倍 → 不画；
  3. 输出统计：帧间跳动（相邻帧四角平均位移）稳定前/后、隐藏帧比例。

输出 /gemini/data-1/tbl50_human/tracks_stab.json
"""
import json
import os

import numpy as np

A = "/gemini/data-1/tbl50_human"
THR_PX = 0.06 * 960.0
WIN = 15


def align(ref, q):
    best, out = None, q
    for s in range(4):
        qq = np.roll(q, s, axis=0)
        d = float(np.mean(np.linalg.norm(qq - ref, axis=1)))
        if best is None or d < best:
            best, out = d, qq
    return out


def area(q):
    q = np.asarray(q, float)
    return abs(0.5 * ((q[:, 0] * np.roll(q[:, 1], -1)).sum() - (np.roll(q[:, 0], -1) * q[:, 1]).sum()))


def main():
    T = json.load(open(os.path.join(A, "tracks_all.json"), encoding="utf-8"))
    out, stats = {}, []
    for vid in sorted(T, key=int):
        v = T[vid]
        if not v.get("ok") or not v.get("frames"):
            out[vid] = dict(ok=False)
            continue
        ks = sorted(int(k) for k in v["frames"])
        Q = {k: np.asarray(v["frames"][str(k)], float).reshape(4, 2) for k in ks}
        ar = np.array([area(Q[k]) for k in ks])
        med_area = float(np.median(ar))
        good = set(k for k in ks if 0.45 * med_area <= area(Q[k]) <= 2.2 * med_area)

        # 机位基本没动（帧间跳动 p90 < 1.5 px）→ 整段冻结成同一个中位四角，
        # 直接满足用户 v16 的要求「摄像头没动，框就不该动」
        jumps = [float(np.mean(np.linalg.norm(Q[ks[i + 1]] - Q[ks[i]], axis=1)))
                 for i in range(len(ks) - 1)] or [0.0]
        frozen = float(np.percentile(jumps, 90)) < 1.5
        frozen_q = None
        if frozen:
            frozen_q = np.median(np.stack([align(Q[ks[0]], Q[k]) for k in ks if k in good]), axis=0)

        stab, show, hidden = {}, {}, 0
        devs = []
        for i, k in enumerate(ks):
            if frozen:
                stab[k] = frozen_q
            else:
                win = [Q[x] for x in ks[max(0, i - WIN // 2): i + WIN // 2 + 1] if x in good]
                stab[k] = (np.median(np.stack([align(Q[k], q) for q in win]), axis=0)
                           if win else Q[k])
            dev = float(np.mean(np.linalg.norm(Q[k] - stab[k], axis=1)))
            devs.append(dev)
            if k not in good or dev > THR_PX:
                show[str(k)] = 0
                hidden += 1
            else:
                show[str(k)] = 1

        def motion(seq):
            if len(seq) < 2:
                return 0.0
            d = [float(np.mean(np.linalg.norm(seq[i + 1] - seq[i], axis=1))) for i in range(len(seq) - 1)]
            return float(np.median(d))

        before = motion([Q[k] for k in ks])
        after = motion([stab[k] for k in ks])
        out[vid] = dict(ok=True, frozen=bool(frozen), n=int(v.get("n") or (ks[-1] + 1)), hidden=hidden,
                        hidden_frac=round(hidden / float(len(ks)), 3),
                        jump_before=round(before, 2), jump_after=round(after, 2),
                        frames={str(k): [[round(x, 2) for x in p] for p in stab[k]] for k in ks},
                        show=show)
        stats.append((vid, len(ks), hidden, before, after))
        print("v%-4s 帧%5d 隐藏%4d(%3.0f%%) 帧间跳动 %6.1f → %5.2f px"
              % (vid, len(ks), hidden, 100.0 * hidden / len(ks), before, after), flush=True)

    json.dump(dict(thr_px=THR_PX, win=WIN, videos=out),
              open(os.path.join(A, "tracks_stab.json"), "w", encoding="utf-8"), ensure_ascii=False)
    jb = np.median([s[3] for s in stats])
    ja = np.median([s[4] for s in stats])
    print("STAB_OK %d 段；帧间跳动中位 %.1f → %.2f px；隐藏帧中位 %.0f%%"
          % (len(stats), jb, ja, 100 * np.median([s[2] / float(s[1]) for s in stats])))


if __name__ == "__main__":
    main()
