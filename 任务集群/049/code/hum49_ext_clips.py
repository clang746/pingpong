# -*- coding: utf-8 -*-
"""任务-049：给"新标了球台"的视频自动定「分析谁 + 切哪一段」，产 person_map_ext.json。

公开数据那边我用的是"球当 anchor 投票"；我们自己的视频**没有球轨迹**，所以这里退回
平台自己的口径（和标注台默认值一致，`label_ui.html:1222`）：
  人高占画面 >= 0.25 且 手腕活动量 >= 0.3 → 可当候选人，再取活动量最大的一条。
这不是新发明，是把平台上"默认勾谁"那条规则算成数字。

切段：在候选轨迹的手腕活动量上滑一个 W 帧窗口，取**总量最大**的那一段
（保证段里确实有挥拍，而不是站着）。

用法（服务器）：
  python hum49_ext_clips.py --videos 57 68 29 30 --out person_map_ext.json
"""
import argparse
import json
import os

import numpy as np

POSE = "/gemini/data-1/pose"
W = 200            # 段长（**帧**）
MIN_H = 0.25       # 人高占画面下限
MIN_ACT = 0.30     # 手腕活动量下限


def load(vid):
    p = os.path.join(POSE, "v%d_persons.npz" % vid)
    d = np.load(p, allow_pickle=True)
    out = {}
    for tid in [int(t) for t in d["ids"]]:
        out[tid] = {"fr": d["fr_%d" % tid], "kp": d["kp_%d" % tid], "sc": d["sc_%d" % tid]}
    return out


def summarize(t, H):
    kp, sc, fr = t["kp"], t["sc"], t["fr"]
    ok = sc > 0.3
    hs = []
    for i in range(len(fr)):
        m = ok[i]
        if m.sum() >= 4:
            ys = kp[i][m][:, 1]
            hs.append((ys.max() - ys.min()) / H)
    hand_h = float(np.median(hs)) if hs else 0.0
    # 手腕活动量：两只腕里大的那只，p90 位移 / 躯干长
    act = 0.0
    for w in (9, 10):
        p = kp[:, w].astype(float).copy()
        p[sc[:, w] < 0.3] = np.nan
        dd = np.linalg.norm(np.diff(p, axis=0), axis=1)
        dd = dd[np.isfinite(dd)]
        torso = np.nanmedian(np.linalg.norm(
            (kp[:, 5] + kp[:, 6]) / 2 - (kp[:, 11] + kp[:, 12]) / 2, axis=1))
        if len(dd) > 5 and torso and np.isfinite(torso) and torso > 4:
            act = max(act, float(np.nanpercentile(dd, 90) / torso))
    return hand_h, act


def best_window(t, W):
    """按两腕位移滑窗取最活跃的一段，返回 (s0, s1)。

    ⚠ persons.npz 是**每 step 帧采样一次**（通常 step=4），所以"200 帧的窗"
    对应 W/step 个采样点。早先直接拿 W 当采样点数，窗口实际是 4 倍长（v57 切出 425 帧）。
    """
    kp, sc, fr = t["kp"], t["sc"], t["fr"]
    n = len(fr)
    step = float(np.median(np.diff(fr))) if n > 1 else 1.0
    step = max(1.0, step)
    Ws = max(3, int(round(W / step)))          # 采样点数
    if n <= Ws:
        return int(fr[0]), int(fr[-1])
    sp = np.zeros(n)
    for w in (9, 10):
        p = kp[:, w].astype(float)
        good = sc[:, w] > 0.3
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        d[~good[1:] | ~good[:-1]] = 0
        sp[1:] += np.nan_to_num(d)
    k = np.convolve(sp, np.ones(Ws), mode="valid")
    i = int(np.argmax(k))
    return int(fr[i]), int(fr[i + Ws - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", type=int, required=True)
    ap.add_argument("--session", nargs="+", default=[], help="与 --videos 一一对应的 session_key")
    ap.add_argument("--out", required=True)
    ap.add_argument("--h", nargs="+", type=int, default=None, help="与 --videos 一一对应的画面高")
    ap.add_argument("--min-h", type=float, default=MIN_H, help="人高占画面下限（远景视频可放宽）")
    a = ap.parse_args()

    clips = []
    for i, vid in enumerate(a.videos):
        tr = load(vid)
        H = a.h[i] if (a.h and i < len(a.h)) else 1080
        sk = a.session[i] if i < len(a.session) else ""
        rows = []
        for tid, t in tr.items():
            hh, act = summarize(t, H)
            rows.append((tid, hh, act, len(t["fr"])))
        rows.sort(key=lambda r: -r[2])
        print("v%-3d %-24s 轨迹 %d 条" % (vid, sk, len(rows)))
        for tid, hh, act, n in rows[:5]:
            flag = "候选" if (hh >= MIN_H and act >= MIN_ACT) else ""
            print("   track %-2d 人高%.2f 腕动%.2f 帧数%4d %s" % (tid, hh, act, n, flag))
        # 轨迹必须够长：至少覆盖 200 帧的跨度，否则是碎片（v57 的 track 42 只有 107 个采样点
        # 却活动量最高，选它等于给一个只出现半秒的人做整段拟合）
        span = {r[0]: (float(tr[r[0]]["fr"][-1] - tr[r[0]]["fr"][0]) if len(tr[r[0]]["fr"]) else 0)
                for r in rows}
        ok = [r for r in rows if r[1] >= a.min_h and r[2] >= MIN_ACT and span[r[0]] >= 200]
        if not ok:
            print("   → 没有满足条件的轨迹，跳过")
            continue
        tid = ok[0][0]
        s0, s1 = best_window(tr[tid], W)
        clips.append({"video_id": str(vid), "session_key": sk,
                      "start_frame": s0, "end_frame": s1,
                      "n_anchor": 0, "votes": {str(tid): 1}, "weighted": {str(tid): 1.0},
                      "target_track": tid, "confidence": "ok",
                      "note": "hum49_ext_clips 自动：人高%.2f 腕动%.2f，取最活跃 %d 帧"
                              % (ok[0][1], ok[0][2], s1 - s0 + 1)})
        print("   → 选 track %d，切 %d-%d（%d 帧）" % (tid, s0, s1, s1 - s0 + 1))

    json.dump({"clips": clips}, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n写出 %s，%d 段" % (a.out, len(clips)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
