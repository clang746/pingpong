#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H 模型 · 自动选段选人（把 ks2 上的 hum49_ext_clips 搬回仓库并加校验）。

输入：平台骨架 `v<id>_persons.npz`（每 step 帧采样一次，Halpe26 前 17=COCO17）。本机没有
这份数据，所以 h_model.py 会把它传到 ks2 上用 `/root/miniconda3/bin/python` 跑。

规则（沿平台默认口径，用户 2026-12-21 定）：
  · 人高（躯干像素高/画面高）>= 0.25，手腕活动量（p90 帧间位移/躯干长）>= 0.30，
    轨迹跨度 >= 200 帧 → 候选；
  · 候选里取腕动最大的一条；在它的腕动曲线上滑 200 帧窗口取最活跃的一段。
兜底（2026-12-22 批量 7 段实测腕动 0.14–0.29，按 B2 口径放宽）：
  · 严格档没有候选时，放宽到 人高 >= 0.15、腕动 >= 0.10 再选（tier=relaxed）。

**v151 教训（2026-12-22）→ 新增 4 项校验，防止选到碎片/远景/断采样轨迹**：
  1. 肩宽（肩 5-6 像素距离中位）>= 8 px —— v151 选错的 track 8 肩宽只有 4 px（远处小人）；
  2. 窗口内采样密度 >= 0.80 —— track 8 只有 69 帧/592 帧跨度，密度 0.40，是断断续续的碎片；
  3. 窗口内骨架覆盖（>=4 个点可见的帧比例）>= 0.80；
  4. 轨迹本身 span >= 200 且帧数 >= 30。
v151 的 track 8 被 1/2 两项拒掉，改选 track 0（肩宽 58 px、人高 0.57、腕动 0.80）。

输出 JSON：`{"clips":[...], "failed": {video_id: 原因}}`，clips 字段与
hum49_ext_clips / person_map 兼容（video_id, session_key, start_frame, end_frame,
n_anchor, votes, weighted, target_track, confidence, note），另带 quality 明细。

用法（ks2）:
  /root/miniconda3/bin/python h_model_select.py --videos 151 94 --h 720 540 \
      --session web_78Z6wNY7O6Q_cam1 students__015_7c69e6 --out /tmp/sel.json
"""
import argparse
import json
import os

import numpy as np

POSE = "/gemini/data-1/pose"
STEP0 = 4.0        # 平台骨架的标准采样步长（帧）
W = 200            # 段长（帧）
MIN_H = 0.25       # 人高占画面下限
MIN_ACT = 0.30     # 手腕活动量下限
RELAX_H = 0.15
RELAX_ACT = 0.10
MIN_SPAN = 200     # 轨迹跨度下限（帧）
MIN_SHOULDER_PX = 8.0
MIN_DENSITY = 0.80
MIN_COVER = 0.80
MIN_N = 30


def load(vid, pose_dir=POSE):
    p = os.path.join(pose_dir, "v%d_persons.npz" % int(vid))
    d = np.load(p, allow_pickle=True)
    out = {}
    for tid in [int(t) for t in d["ids"]]:
        out[tid] = {"fr": d["fr_%d" % tid], "kp": d["kp_%d" % tid], "sc": d["sc_%d" % tid]}
    return out


def summarize(t, H, W=W):
    """一条轨迹的体检数据：人高、腕动、肩宽、帧数、跨度、步长、窗口。"""
    kp, sc, fr = t["kp"], t["sc"], t["fr"]
    n = len(fr)
    if n == 0:
        return None
    ok = sc > 0.3
    hs, sh = [], []
    for i in range(n):
        m = ok[i]
        if m.sum() >= 4:
            ys = kp[i][m][:, 1]
            hs.append((ys.max() - ys.min()) / float(H))
        if ok[i][5] and ok[i][6]:
            sh.append(float(np.linalg.norm(kp[i][5] - kp[i][6])))
    hand_h = float(np.median(hs)) if hs else 0.0
    shoulder = float(np.median(sh)) if sh else 0.0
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
    step = float(np.median(np.diff(fr))) if n > 1 else 1.0
    step = max(1.0, step)
    span = float(fr[-1] - fr[0]) if n > 1 else 0.0
    s0, s1, dens, cover = best_window(t, H, W)
    return dict(tid=None, n=n, step=step, span=span, height=hand_h, act=act,
                shoulder_px=shoulder, s0=s0, s1=s1, density=dens, coverage=cover)


def best_window(t, H, W=W):
    """按两腕位移在轨迹上滑 W 帧窗口取最活跃一段。

    返回 (s0, s1, density, coverage)：
      density = 窗口内实际采样帧数 / 按步长应有的帧数（<0.8 说明轨迹断断续续 = 碎片）；
      coverage = 窗口内 >=4 个点可见的帧比例。
    """
    kp, sc, fr = t["kp"], t["sc"], t["fr"]
    n = len(fr)
    step = float(np.median(np.diff(fr))) if n > 1 else 1.0
    step = max(1.0, step)
    Ws = max(3, int(round(W / step)))
    if n <= Ws:
        i = 0
        cnt = n
    else:
        sp = np.zeros(n)
        for w in (9, 10):
            p = kp[:, w].astype(float)
            good = sc[:, w] > 0.3
            d = np.linalg.norm(np.diff(p, axis=0), axis=1)
            d[~good[1:] | ~good[:-1]] = 0
            sp[1:] += np.nan_to_num(d)
        k = np.convolve(sp, np.ones(Ws), mode="valid")
        i = int(np.argmax(k))
        cnt = Ws
    s0, s1 = int(fr[i]), int(fr[min(n - 1, i + min(Ws, n) - 1)])
    # 采样密度：窗口内实际采样帧数 / 正常采样步长(STEP0=4 帧)下应有的帧数。
    # v151 的 track 8 是断断续续的碎片（69 个采样点摊在 592 帧跨度上）→ 每 200 帧窗口只剩 ~23 个点 → 0.45。
    expect = min(W, float(s1 - s0)) / float(STEP0) + 1.0
    density = float(cnt / max(1.0, expect))
    m = (fr >= s0) & (fr <= s1)
    okw = sc[m] > 0.3
    cover = float((okw.sum(axis=1) >= 4).mean()) if m.any() else 0.0
    return s0, s1, density, cover


def reject_reason(st):
    """校验：返回拒绝原因（None = 通过候选校验）。"""
    if st is None:
        return "空轨迹"
    if st["n"] < MIN_N:
        return "帧太少(%d)" % st["n"]
    if st["span"] < MIN_SPAN:
        return "跨度太短(%.0f)" % st["span"]
    if st["shoulder_px"] < MIN_SHOULDER_PX:
        return "肩宽太小(%.0fpx)" % st["shoulder_px"]
    if st["density"] < MIN_DENSITY:
        return "采样太稀(%.2f)" % st["density"]
    if st["coverage"] < MIN_COVER:
        return "骨架覆盖低(%.2f)" % st["coverage"]
    return None


def select_one(tr, H, W=W):
    """返回 (clip dict, None) 或 (None, 失败原因)。"""
    rows = []
    for tid, t in tr.items():
        st = summarize(t, H, W)
        if st is None:
            continue
        st["tid"] = tid
        st["reject"] = reject_reason(st)
        rows.append(st)
    rows.sort(key=lambda r: -r["act"])
    for tier, (min_h, min_act) in (("strict", (MIN_H, MIN_ACT)),
                                    ("relaxed", (RELAX_H, RELAX_ACT))):
        ok = [r for r in rows if r["reject"] is None and r["height"] >= min_h
              and r["act"] >= min_act]
        if ok:
            r = ok[0]
            return dict(
                target_track=int(r["tid"]), start_frame=int(r["s0"]), end_frame=int(r["s1"]),
                tier=tier,
                quality=dict(height=round(r["height"], 3), act=round(r["act"], 2),
                             shoulder_px=round(r["shoulder_px"], 1),
                             density=round(r["density"], 2), coverage=round(r["coverage"], 2)),
                n_frames_track=int(r["n"]), span=round(r["span"], 0)), None
    why = []
    for r in rows[:4]:
        why.append("track %d: 人高%.2f 腕动%.2f %s" % (
            r["tid"], r["height"], r["act"], r["reject"] or "低于门槛"))
    return None, "无合格轨迹（" + "；".join(why) + "）"


def selftest():
    ok = True
    rng = np.random.default_rng(0)
    T = 120

    def fake(n, step, shoulder=60.0, h=0.45, act=0.8):
        fr = np.arange(0, n * step, step)
        kp = np.zeros((n, 26, 2))
        sc = np.full((n, 26), 0.9)
        kp[:, :, 0] = 300.0
        kp[:, :, 1] = np.linspace(100, 100 + h * 720, 26)[None, :]
        kp[:, 5, 0] = 300 - shoulder / 2; kp[:, 6, 0] = 300 + shoulder / 2
        # 锯齿位移：相邻采样相差 amp 像素 → p90(帧间位移)=amp；torso = 6*(h*720/25)
        torso = 6.0 * (h * 720.0 / 25.0)
        amp = act * torso
        zig = np.array([0.0, 1.0] * (n // 2 + 1))[:n]
        kp[:, 9, 0] += amp * zig
        kp[:, 10, 0] += amp * zig
        return {"fr": fr, "kp": kp, "sc": sc}

    # 1) 两条都合格时选腕动大的
    a = fake(T, 4, act=1.0)
    a["kp"][:, 9, 0] += 10 * np.sin(np.linspace(0, 50, T))
    b = fake(T, 4, act=0.6)
    tr = {1: a, 2: b}
    c, e = select_one(tr, 720)
    ok &= (c is not None and c["target_track"] == 1)
    print("  1) 选腕动大的: %s" % (c["target_track"] if c else e))

    # 2) 腕动高但肩宽 4 px 的碎片（v151 track8 复现）应被拒
    frag = fake(30, 4, shoulder=4.0, h=0.27, act=1.2)
    good = fake(T, 4, shoulder=58.0, h=0.57, act=0.8)
    tr = {8: frag, 0: good}
    c, e = select_one(tr, 720)
    ok &= (c is not None and c["target_track"] == 0 and c["tier"] == "strict")
    print("  2) 拒碎片选好人: %s" % (c["target_track"] if c else e))
    ok &= c["start_frame"] >= 0

    # 3) 稀疏采样（每 34 帧一采样）应被拒
    sparse = fake(30, 34, shoulder=20.0, h=0.3, act=1.5)
    tr = {9: sparse}
    c, e = select_one(tr, 720)
    ok &= (c is None)
    print("  3) 稀疏碎片被拒: %s" % (e or "FAIL 未拒"))

    # 4) 严格档没有 → relaxed（腕动 0.2、人高 0.2）
    weak = fake(T, 4, shoulder=40.0, h=0.2, act=0.2)
    c, e = select_one({3: weak}, 720)
    ok &= (c is not None and c["tier"] == "relaxed")
    print("  4) 放宽档: %s" % ("tier=" + c["tier"] if c else e))

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", type=int, required=True)
    ap.add_argument("--session", nargs="+", default=[], help="与 --videos 一一对应的 session_key")
    ap.add_argument("--h", nargs="+", type=int, default=None, help="与 --videos 一一对应的画面高")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pose-dir", default=POSE)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return selftest()

    clips, failed = [], {}
    for i, vid in enumerate(a.videos):
        H = a.h[i] if (a.h and i < len(a.h)) else 1080
        sk = a.session[i] if i < len(a.session) else ""
        try:
            tr = load(vid, a.pose_dir)
        except Exception as e:
            failed[str(vid)] = "读骨架失败: %s" % str(e)[:120]
            print("v%-4d 读骨架失败: %s" % (vid, str(e)[:120]))
            continue
        if not tr:
            failed[str(vid)] = "没有轨迹"
            print("v%-4d 没有轨迹" % vid)
            continue
        for tid, t in tr.items():
            st = summarize(t, H)
            if st is None:
                continue
            rej = reject_reason(st)
            print("v%-4d track %-3d 人高%.2f 腕动%.2f 肩宽%5.1fpx 帧%4d 跨%.0f 密度%.2f 覆盖%.2f %s" % (
                vid, tid, st["height"], st["act"], st["shoulder_px"], st["n"], st["span"],
                st["density"], st["coverage"], rej or "可用"))
        sel, why = select_one(tr, H)
        if sel is None:
            failed[str(vid)] = why
            print("v%-4d → 选不出：%s" % (vid, why))
            continue
        q = sel["quality"]
        clip = {
            "video_id": str(vid), "session_key": sk,
            "start_frame": sel["start_frame"], "end_frame": sel["end_frame"],
            "n_anchor": 0,
            "votes": {str(sel["target_track"]): 1},
            "weighted": {str(sel["target_track"]): 1.0},
            "target_track": sel["target_track"], "confidence": "ok",
            "note": ("h_model_select %s：人高%.2f 腕动%.2f 肩宽%.0fpx 密度%.2f 帧%d"
                     % (sel["tier"], q["height"], q["act"], q["shoulder_px"],
                        q["density"], sel["n_frames_track"])),
            "quality": q, "tier": sel["tier"],
        }
        clips.append(clip)
        print("v%-4d → 选 track %d，切 %d-%d（%d 帧，%s）" % (
            vid, sel["target_track"], sel["start_frame"], sel["end_frame"],
            sel["end_frame"] - sel["start_frame"] + 1, sel["tier"]))
    json.dump({"clips": clips, "failed": failed}, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n写出 %s：%d 段选出，%d 段失败" % (a.out, len(clips), len(failed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())