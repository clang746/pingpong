# -*- coding: utf-8 -*-
"""任务-049 · 第 1d 步：在 **3D**（GVHMR 出来的 joints_cam）上量「腕速峰 vs 真实击球帧」。

和第 1b 步的区别：那次是 2D（YOLO 关键点直接投影速度），被用户指出是拿错坐标系下结论。
这次用的是和我们 040 同一条链路的 M2（GVHMR → COCO17 3D），敲定的是 3D 速度。

口径（先写死）：
  - 击球帧 = 扩充标注里的帧级击球；片段里对应下标 `impact_idx`（30 fps，±36 帧窗口）；
  - 3D 腕速 = 相邻帧位移 / 时间，取 3 帧中值；两只腕取"击球 ±2 帧最快"的那只；
  - 峰只在击球 ±--win 帧内找（默认 10）；
  - lag = 峰 − 击球（帧，30 fps；1 帧 = 33 ms）；负数=峰在击球前；
  - 击球帧速度/峰 = 触球那一刻还剩多少速度（<1 说明已在减速）。

用法：
  python hum49_lag3d.py --dir /gemini/code/zoo/rv49/out/gvhmr --out /gemini/code/zoo/rv49/out/lag3d.json
"""
import argparse
import glob
import json
import os

import numpy as np


def speed3(J, fps):
    v = np.linalg.norm(np.diff(J, axis=0), axis=-1) * fps      # (T-1, 17)
    if len(v) >= 3:
        v = np.median(np.stack([v[:-2], v[1:-1], v[2:]]), 0)
        v = np.vstack([v[:1], v, v[-1:]])
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/gemini/code/zoo/rv49/out/gvhmr")
    ap.add_argument("--out", default="/gemini/code/zoo/rv49/out/lag3d.json")
    ap.add_argument("--win", type=int, default=10)
    ap.add_argument("--vmin", type=float, default=1.0)          # m/s
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.dir, "M2_*.npz"))):
        d = np.load(f, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        J = np.asarray(d["joints_cam"], float)
        fps = float(d["fps"])
        c = int(st["impact_idx"])
        if c >= len(J):
            continue
        sp = speed3(J, fps)
        lo, hi = max(0, c - 2), min(len(sp), c + 3)
        # 只在两只腕里挑（9=左腕、10=右腕）；早先写成对 17 个关节 argmax，索引直接越界
        who = int(np.argmax(sp[lo:hi][:, [9, 10]].max(0)))
        s = sp[:, 9 + who]
        lo2, hi2 = max(0, c - a.win), min(len(s), c + a.win + 1)
        pk = lo2 + int(np.argmax(s[lo2:hi2]))
        rows.append(dict(video=st["video"], frame=st["impact_frame"], tech=st.get("tech"),
                         hand=st.get("hand"), ok=bool(s[pk] >= a.vmin),
                         lag=int(pk - c), peak=float(s[pk]), at_impact=float(s[c]),
                         wrist="L" if who == 0 else "R", nframes=len(J),
                         wrist_ball_px=st.get("wrist_ball_px")))
    ok = [r for r in rows if r["ok"]]
    if not ok:
        print("没有有效样本（%d 段全部峰速 < %.1f m/s）" % (len(rows), a.vmin))
        return
    L = np.array([r["lag"] for r in ok])
    print("有效 %d / %d；lag 中位 %.1f 帧，p10 %.1f，p90 %.1f；|lag|≤1 帧占 %.0f%%；击球时速度/峰 = %.2f"
          % (len(ok), len(rows), np.median(L), np.percentile(L, 10), np.percentile(L, 90),
             100 * np.mean(np.abs(L) <= 1), np.median([r["at_impact"] / max(r["peak"], 1e-9) for r in ok])))
    print("\n%-7s %-10s %4s %7s %6s %6s %8s" % ("技术", "正反手", "n", "lag中位", "p10", "p90", "≤1帧"))
    for tech in ["serve", "push", "block", "loop", "chop", "lob", "flick", "smash"]:
        for hand in ("forehand", "backhand"):
            sub = [r for r in ok if r["tech"] == tech and r["hand"] == hand]
            if not sub:
                continue
            l = np.array([r["lag"] for r in sub])
            print("%-7s %-10s %4d %7.1f %6.1f %6.1f %7.0f%%"
                  % (tech, hand, len(sub), np.median(l), np.percentile(l, 10),
                     np.percentile(l, 90), 100 * np.mean(np.abs(l) <= 1)))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rows, open(a.out, "w"), ensure_ascii=False)
    print("\n明细 →", a.out)
    print("LAG3D_OK")


if __name__ == "__main__":
    main()
