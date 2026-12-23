#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-015 第 5–8 步：声峰对腕速峰、对组员标注、分击球/落台、找漏检候选。

为什么：
- 腕速峰是帧级的（30fps 一帧 33 ms），是现在手上最精确的「这一刻在挥拍」。
  如果声音真能定击球时刻，「声峰时刻 − 腕速峰时刻」应该在某固定偏移附近出现
  一个很窄的尖峰。**必须和随机对照比**——每秒 1 个峰的视频，随便挑个时刻，
  ±0.15 s 内也有约 30% 概率碰上一个峰。
- 组员标注 98.6% 是整秒，只能当「这一秒附近有一拍」用；先用腕速峰判断整秒是
  截掉小数还是四舍五入，才知道窗口该往哪边开。
- 一回合的声音顺序是：A 击球 → 球落 B 台 → B 击球 → 球落 A 台 ……，相邻两声
  0.3–0.6 s。本人击球就是离他腕速峰最近的那一声。
- find_contacts 要求峰高过整段腕速第 80 百分位、两峰隔 0.6 s，小动作和快速连击
  会被漏掉；如果某处有清楚的击球声、腕速也有局部高点但没被检出，就是漏检候选。

产物：_wb_015\\对挥拍.csv、偏移直方图*.png、对标注.csv、击球落台.csv、
      漏检候选.csv、漏检看图\\*.png
只读，不写库，不改任何判据。
"""

import argparse
import csv
import json
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audio_hits as AH
from compare_to_reference import (read_angle_csv, find_contacts, infer_fps,
                                  load_ball_hits)
from stroke_features import extract_strokes_ex, ball_info, BALL_TRUST_MIN_RATIO

DB = r"E:/pingpong_data/platform/pingpong.db"
ROOT = r"E:/pingpong_data/_wb_015"
K_LIST = (4, 6, 8)


# ------------------------------------------------------------------ 基础
def read_inv(root=ROOT):
    with open(os.path.join(root, "inventory.csv"), encoding="utf-8-sig") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def sound_ids(root=ROOT):
    inv = read_inv(root)
    return sorted(i for i, r in inv.items() if r["状态"] == "有声音")


def read_hits(vid, k, feat="d", root=ROOT):
    p = os.path.join(root, "hits", "%d_k%d%s.csv" % (vid, k, "" if feat == "d" else "flux"))
    if not os.path.exists(p):
        return np.zeros(0), np.zeros(0), np.zeros(0)
    with open(p, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    t = np.array([float(r["时刻_s"]) for r in rows])
    d = np.array([float(r["突跳量"]) for r in rows])
    w = np.array([float(r["半高宽_ms"]) for r in rows])
    return t, d, w


def angles_path(row):
    wd = row.get("work_dir") or ""
    if not wd or not os.path.isdir(wd):
        return None
    for f in sorted(os.listdir(wd)):
        if f.endswith("_angles.csv"):
            return os.path.join(wd, f)
    return None


def ball_path(row):
    wd = row.get("work_dir") or ""
    if not wd or not os.path.isdir(wd):
        return None
    for f in sorted(os.listdir(wd)):
        if f.endswith("_ball.csv"):
            return os.path.join(wd, f)
    return None


def nearest_signed(strokes, peaks):
    """每个 stroke 到最近 peak 的带符号偏移(peak − stroke)，没有 peak 时 inf。"""
    strokes = np.asarray(strokes, float)
    if len(peaks) == 0:
        return np.full(len(strokes), np.inf)
    p = np.sort(np.asarray(peaks, float))
    i = np.searchsorted(p, strokes)
    li = np.clip(i - 1, 0, len(p) - 1)
    ri = np.clip(i, 0, len(p) - 1)
    dl = strokes - p[li]
    dr = p[ri] - strokes
    out = np.where(np.abs(dl) <= np.abs(dr), -dl, dr)
    return out


def match_rate(strokes, peaks, tol):
    if len(strokes) == 0:
        return np.nan
    d = nearest_signed(strokes, peaks)
    return float(np.mean(np.abs(d) <= tol))


def control_rate(strokes, peaks, dur, tol, n=20, seed=0):
    """把声峰整体循环平移 5–20 s 的随机量，重复 n 次，算同样的匹配率。"""
    if len(peaks) == 0 or len(strokes) == 0 or dur <= 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n):
        s = rng.uniform(5.0, 20.0)
        rs.append(match_rate(strokes, np.mod(peaks + s, dur), tol))
    return float(np.mean(rs)), float(np.std(rs))


def labels_of(vid):
    con = sqlite3.connect("file:%s?mode=ro" % DB, uri=True)
    rows = con.execute("SELECT t_sec, technique, quality, nonpose FROM labels "
                       "WHERE video_id=? AND deleted_at IS NULL ORDER BY t_sec",
                       (vid,)).fetchall()
    con.close()
    return rows


# ------------------------------------------------------------------ 第 5 步
VARIANTS = [(4, "d"), (6, "d"), (8, "d"), (4, "flux"), (6, "flux"), (8, "flux")]


def _judge(x):
    return (isinstance(x["倍数_0.15"], (int, float)) and x["倍数_0.15"] >= 2.0
            and isinstance(x["差值_0.15"], (int, float)) and x["差值_0.15"] >= 0.20
            and isinstance(x["偏移IQR_ms"], (int, float)) and x["偏移IQR_ms"] < 60)


def step_match(root=ROOT, variants=VARIANTS, rec=("6", "d"), out_name="对挥拍.csv"):
    inv = read_inv(root)
    rows = []
    hist = {v: [] for v in variants}
    for vid in sound_ids(root):
        r = inv[vid]
        ap = angles_path(r)
        if ap is None:
            continue
        bp = ball_path(r)
        X, times, fps, ok, info = extract_strokes_ex(ap, bp)
        env = AH.load_env(vid, root)
        dur = float(env["t"][-1]) if env is not None and len(env["t"]) else 0.0
        if len(times) == 0:
            rows.append({"id": vid, "orig_name": r["orig_name"], "挥拍数": 0,
                         "备注": "没有检出挥拍"})
            continue
        for (k, feat) in variants:
            pk, _, _ = read_hits(vid, k, feat, root)
            tag = "%dd" % k if feat == "d" else "%dflux" % k
            m10 = match_rate(times, pk, 0.10)
            m15 = match_rate(times, pk, 0.15)
            c10, _ = control_rate(times, pk, dur, 0.10, seed=vid * 10 + k)
            c15, s15 = control_rate(times, pk, dur, 0.15, seed=vid * 10 + k)
            d = nearest_signed(times, pk)
            dd = d[np.abs(d) <= 0.5]
            med = float(np.median(dd)) if dd.size else np.nan
            iqr = float(np.percentile(dd, 75) - np.percentile(dd, 25)) if dd.size else np.nan
            if dd.size:
                hist[(k, feat)].append(dd)
            rows.append({
                "id": vid, "orig_name": r["orig_name"], "秒": r["视频时长_s"],
                "变体": tag, "k": k, "特征": feat,
                "挥拍数": len(times), "球验证留下": int(np.sum(ok)),
                "球文件可信": info.get("可信"), "球击球数": info.get("击球数"),
                "声峰数": len(pk),
                "峰每秒": round(len(pk) / max(dur, 1e-6), 2),
                "匹配率_0.10": round(m10, 3), "匹配率_0.15": round(m15, 3),
                "对照_0.10": round(c10, 3), "对照_0.15": round(c15, 3),
                "对照std_0.15": round(s15, 3),
                "倍数_0.15": round(m15 / c15, 2) if c15 and c15 > 0 else "",
                "差值_0.15": round(m15 - c15, 3) if c15 == c15 else "",
                "偏移中位数_ms": round(med * 1000, 1) if med == med else "",
                "偏移IQR_ms": round(iqr * 1000, 1) if iqr == iqr else "",
                "备注": "",
            })
        print("id=%-4d %-34s 挥拍 %3d 峰(k6d) %4d" % (
            vid, r["orig_name"][:34], len(times), len(read_hits(vid, 6, "d", root)[0])))

    # 判定
    for x in rows:
        if "变体" not in x:
            x["判定"] = ""
            continue
        x["判定"] = "能用" if _judge(x) else "不能用"
    keys = ["id", "orig_name", "秒", "变体", "k", "特征", "挥拍数", "球验证留下",
            "球文件可信", "球击球数", "声峰数", "峰每秒", "匹配率_0.10", "匹配率_0.15",
            "对照_0.10", "对照_0.15", "对照std_0.15", "倍数_0.15", "差值_0.15",
            "偏移中位数_ms", "偏移IQR_ms", "判定", "备注"]
    p = os.path.join(root, out_name)
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("→", p)

    # 直方图（推荐变体）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        key = (int(rec[0]), rec[1])
        dd = np.concatenate(hist[key]) if hist.get(key) and len(hist[key]) else np.zeros(0)
        if dd.size:
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.hist(dd, bins=np.arange(-0.5, 0.51, 0.01), color="#c0392b", alpha=0.85)
            ax.set_xlabel("声峰时刻 − 腕速峰时刻 (s)，10 ms 一格")
            ax.set_ylabel("挥拍数")
            ax.set_title("全体偏移分布 %s（%d 拍）" % ("".join(rec), len(dd)))
            fig.tight_layout()
            fig.savefig(os.path.join(root, "偏移直方图_推荐.png"), dpi=110)
            plt.close(fig)
            print("→ 偏移直方图_推荐.png")

        # 每个变体各一张对照图（±0.5s 内）
        fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, sharey=True)
        for ax, (k, feat) in zip(axes.ravel(), variants):
            d2 = np.concatenate(hist[(k, feat)]) if hist.get((k, feat)) else np.zeros(0)
            ax.hist(d2, bins=np.arange(-0.5, 0.51, 0.01), color="#34495e")
            ax.set_title("%dd" % k if feat == "d" else "%d flux" % k, fontsize=10)
            ax.grid(alpha=0.3)
        fig.suptitle("各变体：声峰 − 腕速峰 偏移分布（±0.5 s 内）")
        fig.tight_layout()
        fig.savefig(os.path.join(root, "偏移直方图_各变体.png"), dpi=105)
        plt.close(fig)
        print("→ 偏移直方图_各变体.png")
    except Exception as e:
        print("直方图失败:", e)

    # 汇总
    print("\n变体     有挥拍视频  能用视频  能用占比   中位倍数   中位差值")
    for (k, feat) in variants:
        s2 = [x for x in rows if x.get("变体") == ("%dd" % k if feat == "d" else "%dflux" % k)
              and x.get("挥拍数")]
        o2 = [x for x in s2 if x.get("判定") == "能用"]
        mult = [x["倍数_0.15"] for x in s2 if isinstance(x["倍数_0.15"], (int, float))]
        dif = [x["差值_0.15"] for x in s2 if isinstance(x["差值_0.15"], (int, float))]
        print("%-8s %8d %8d %7.0f%% %9.2f %9.3f" % (
            "%dd" % k if feat == "d" else "%dflux" % k, len(s2), len(o2),
            100.0 * len(o2) / max(len(s2), 1),
            np.median(mult) if mult else float("nan"),
            np.median(dif) if dif else float("nan")))
    return rows


# ------------------------------------------------------------------ 第 6 步
def step_labels(root=ROOT, k=6, feat="d"):
    inv = read_inv(root)
    out = []
    offs_all = []
    for vid in sound_ids(root):
        r = inv[vid]
        ap = angles_path(r)
        if ap is None:
            continue
        cols = read_angle_csv(ap)
        fps = infer_fps(cols)
        pk, _, _ = read_hits(vid, k, feat, root)
        labs = labels_of(vid)
        if not labs:
            continue
        strokes = find_contacts(cols["wrist_speed_px_s"], fps) / float(fps)
        for (t, tech, qual, nonpose) in labs:
            d = nearest_signed(np.array([t]), strokes)[0]
            if not np.isfinite(d) or abs(d) > 1.5:
                d = np.nan
            else:
                offs_all.append((vid, t, d))
            out.append({"id": vid, "orig_name": r["orig_name"], "t_sec": t,
                        "技术": tech or "", "quality": qual or "",
                        "最近腕速峰偏移_s": "" if not np.isfinite(d) else round(float(d), 3)})

    # 判整秒来源：偏移 = 腕速峰 − 标注。截断 → 主要落在 [0,1)；四舍五入 → ±0.5
    d = np.array([x[2] for x in offs_all], float)
    frac_trunc = float(np.mean((d >= 0) & (d < 1.0))) if d.size else float("nan")
    frac_round = float(np.mean(np.abs(d) <= 0.5)) if d.size else float("nan")
    med = float(np.median(d)) if d.size else float("nan")
    q1, q3 = (float(np.percentile(d, 25)), float(np.percentile(d, 75))) if d.size else (np.nan, np.nan)
    verdict = ("截掉小数" if frac_trunc >= 0.7 and frac_trunc > frac_round
               else ("四舍五入" if frac_round >= 0.7 else "判不出"))
    print("整秒来源：n=%d  落在[0,1) %.1f%%  落在±0.5 %.1f%%  中位 %.3fs IQR %.3f  → %s"
          % (len(d), frac_trunc * 100, frac_round * 100, med, q3 - q1, verdict))
    lo, hi = ((0.0, 1.0) if verdict == "截掉小数"
              else ((-0.5, 0.5) if verdict == "四舍五入" else (0.0, 1.0)))

    # 按窗口统计
    n_suggest = 0
    n_sound_videos = 0
    per_video = {}
    for x in out:
        vid = x["id"]
        if vid not in per_video:
            r = inv[vid]
            ap = angles_path(r)
            cols = read_angle_csv(ap)
            fps = infer_fps(cols)
            pk, _, _ = read_hits(vid, k, feat, root)
            strokes = find_contacts(cols["wrist_speed_px_s"], fps) / float(fps)
            per_video[vid] = (strokes, pk)
        strokes, pk = per_video[vid]
        t = x["t_sec"]
        a, b = t + lo, t + hi
        inside = strokes[(strokes >= a) & (strokes < b)]
        pin = pk[(pk >= a) & (pk < b)]
        x["窗口"] = "[%.2f,%.2f)" % (a, b)
        x["窗口内挥拍数"] = len(inside)
        x["窗口内声峰数"] = len(pin)
        sug = ""
        if len(inside) == 1:
            near = pin[np.abs(pin - inside[0]) <= 0.15] if len(pin) else np.zeros(0)
            if len(near):
                sug = "%.3f" % float(near[np.argmin(np.abs(near - inside[0]))])
        x["建议精确时刻"] = sug
        if sug:
            n_suggest += 1
        x["能用"] = "是" if sug else ""

    # 9 条带小数的标注
    frac_ids = sorted({x["id"] for x in out if abs(x["t_sec"] - round(x["t_sec"])) > 1e-6})
    for x in out:
        if abs(x["t_sec"] - round(x["t_sec"])) > 1e-6:
            vid = x["id"]
            strokes, pk = per_video[vid]
            near = pk[np.abs(pk - x["t_sec"]) <= 0.5] if len(pk) else np.zeros(0)
            x["小数组_最近声峰偏移_s"] = (
                round(float(near[np.argmin(np.abs(near - x["t_sec"]))] - x["t_sec"]), 3)
                if len(near) else "")
    keys = ["id", "orig_name", "t_sec", "技术", "quality", "最近腕速峰偏移_s",
            "窗口", "窗口内挥拍数", "窗口内声峰数", "建议精确时刻", "能用",
            "小数组_最近声峰偏移_s"]
    p = os.path.join(root, "对标注.csv")
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    print("→ %s   共 %d 条标注，能给出建议精确时刻 %d 条（%.0f%%）"
          % (p, len(out), n_suggest, 100.0 * n_suggest / max(len(out), 1)))
    summ = {"整秒来源": verdict, "样本数": len(d),
            "落在[0,1)_比例": round(frac_trunc, 3),
            "落在±0.5_比例": round(frac_round, 3),
            "偏移中位数_s": round(med, 3), "IQR_s": round(q3 - q1, 3),
            "标注总数": len(out), "建议精确时刻条数": n_suggest,
            "带小数标注的视频": frac_ids}
    with open(os.path.join(root, "对标注_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False))
    return summ


# ------------------------------------------------------------------ 第 7 步
def step_roles(root=ROOT, k=6, feat="d"):
    inv = read_inv(root)
    roles_out = []
    rates = []
    for vid in sound_ids(root):
        r = inv[vid]
        ap = angles_path(r)
        if ap is None:
            continue
        cols = read_angle_csv(ap)
        fps = infer_fps(cols)
        strokes = find_contacts(cols["wrist_speed_px_s"], fps) / float(fps)
        pk, pd, pw = read_hits(vid, k, feat, root)
        if len(pk) == 0 or len(strokes) == 0:
            continue
        mine = np.zeros(len(pk), bool)
        for i, p in enumerate(pk):
            if np.min(np.abs(strokes - p)) <= 0.10:
                mine[i] = True
        role = np.array(["?"] * len(pk), dtype=object)
        role[mine] = "本人击球"
        idx = np.where(mine)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            gap = list(range(a + 1, b))
            names = ["落对方台", "对方击球", "落本方台"]
            if len(gap) == 3:
                for j, g in enumerate(gap):
                    role[g] = names[j]
            elif len(gap) < 3:
                for j, g in enumerate(gap):
                    role[g] = names[j] if j < 2 else "不确定"
                for j in range(len(gap), 3):
                    role_stub = None  # 缺一声，不补
            else:
                for g in gap:
                    role[g] = "不确定"
        for i in range(len(pk)):
            roles_out.append({"id": vid, "orig_name": r["orig_name"],
                              "时刻_s": round(float(pk[i]), 3),
                              "角色": role[i], "突跳量": round(float(pd[i]), 3),
                              "半高宽_ms": round(float(pw[i]), 1)})

        # 校验：可信球文件
        bp = ball_path(r)
        info = ball_info(bp, len(strokes))
        if info.get("可信") and info.get("hits") is not None and len(info["hits"]):
            bh = np.sort(info["hits"])
            for lab in ("本人击球", "落对方台", "落本方台"):
                m = (role == lab)
                if not m.any():
                    continue
                tt = pk[m]
                idx2 = np.searchsorted(bh, tt)
                dl = bh[np.clip(idx2 - 1, 0, len(bh) - 1)]
                dr = bh[np.clip(idx2, 0, len(bh) - 1)]
                dist = np.minimum(np.abs(tt - dl), np.abs(dr - tt))
                rates.append({"id": vid, "orig_name": r["orig_name"],
                              "角色": lab, "峰数": int(m.sum()),
                              "吻合球击打_0.1": float(np.mean(dist <= 0.10)),
                              "距离中位数_ms": round(float(np.median(dist)) * 1000, 1)})
        print("id=%-4d 峰 %4d 本人击球 %3d 落台 %3d 对方击球 %3d 不确定 %3d" % (
            vid, len(pk), int(np.sum(role == "本人击球")),
            int(np.sum(role == "落对方台")) + int(np.sum(role == "落本方台")),
            int(np.sum(role == "对方击球")), int(np.sum(role == "不确定"))))

    p1 = os.path.join(root, "击球落台.csv")
    with open(p1, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "orig_name", "时刻_s", "角色",
                                          "突跳量", "半高宽_ms"])
        w.writeheader()
        w.writerows(roles_out)
    p2 = os.path.join(root, "击球落台_校验.csv")
    with open(p2, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "orig_name", "角色", "峰数",
                                          "吻合球击打_0.1", "距离中位数_ms"])
        w.writeheader()
        w.writerows(rates)
    # 汇总
    agg = {}
    for lab in ("本人击球", "落对方台", "对方击球", "落本方台", "不确定"):
        sub = [x for x in rates if x["角色"] == lab]
        if sub:
            n = sum(x["峰数"] for x in sub)
            wt = sum(x["吻合球击打_0.1"] * x["峰数"] for x in sub) / n
            agg[lab] = {"视频数": len(sub), "峰数": n, "吻合率": round(wt, 3)}
    print("校验汇总:", json.dumps(agg, ensure_ascii=False))
    p3 = os.path.join(root, "击球落台_summary.json")
    with open(p3, "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=1)
    # 角色总数
    tot = {}
    for x in roles_out:
        tot[x["角色"]] = tot.get(x["角色"], 0) + 1
    print("角色分布:", json.dumps(tot, ensure_ascii=False), "→", p1, p2)
    return tot, agg


# ------------------------------------------------------------------ 补充：标注窗口里的声音能量
def step_label_energy(root=ROOT, k=6, feat="d"):
    """补充检查（任务单没要求，为了分清「声音没用」还是「腕速参照不准」）：
    组员标注那一秒（±0.5 s）里声音的突跳量，和随机时刻比，有没有更高。
    → 对标注_能量.csv
    """
    inv = read_inv(root)
    out = []
    rng = np.random.default_rng(0)
    for vid in sound_ids(root):
        r = inv[vid]
        env = AH.load_env(vid, root)
        if env is None:
            continue
        labs = labels_of(vid)
        if not labs:
            continue
        t, d = env["t"], env["d"]
        if len(t) < 1000:
            continue
        av = float(r["起点的差_s"] or 0.0)
        tt = t + av
        dur = float(tt[-1])
        idx_lab, idx_rand = [], []
        for (L, _tech, _q, _n) in labs:
            m = (tt >= L - 0.5) & (tt < L + 0.5)
            if m.any():
                idx_lab.append(float(d[m].max()))
        for _ in range(len(labs) * 3):
            L = rng.uniform(2.0, max(3.0, dur - 2.0))
            m = (tt >= L - 0.5) & (tt < L + 0.5)
            if m.any():
                idx_rand.append(float(d[m].max()))
        if not idx_lab or not idx_rand:
            continue
        a, b = np.median(idx_lab), np.median(idx_rand)
        # 简易 AUC：标注窗口的最大突跳量 > 随机窗口 的比例
        auc = float(np.mean(np.array(idx_lab)[:, None] > np.array(idx_rand)[None, :]))
        out.append({"id": vid, "orig_name": r["orig_name"], "标注数": len(idx_lab),
                    "随机窗口数": len(idx_rand),
                    "标注窗口_d中位": round(float(a), 3),
                    "随机窗口_d中位": round(float(b), 3),
                    "差": round(float(a - b), 3), "AUC": round(auc, 3)})
    p = os.path.join(root, "对标注_能量.csv")
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "orig_name", "标注数", "随机窗口数",
                                          "标注窗口_d中位", "随机窗口_d中位", "差", "AUC"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    if out:
        auc = np.array([x["AUC"] for x in out])
        print("→ %s  %d 个视频；AUC 中位 %.3f，>0.6 的 %d 个，>0.7 的 %d 个"
              % (p, len(out), float(np.median(auc)),
                 int(np.sum(auc > 0.6)), int(np.sum(auc > 0.7))))
    return out


# ------------------------------------------------------------------ 第 8 步
def load_person_track(row):
    """读 persons.npz 的 track0 关键点 → (kp[N,26,2], frameno[N])。没有就 (None,None)"""
    wd = row.get("work_dir") or ""
    if not wd or not os.path.isdir(wd):
        return None, None
    p = [f for f in os.listdir(wd) if f.endswith("_persons.npz")]
    if not p:
        return None, None
    z = np.load(os.path.join(wd, p[0]), allow_pickle=True)
    if "kp_0" not in z.files:
        return None, None
    return z["kp_0"], z["fr_0"]


def crop_person(img, kp, fr, target_fr, expand=1.35):
    """把画面裁到被追踪的人身上（人太小看不出挥没挥拍）。找不到人就不裁。"""
    if kp is None or fr is None:
        return img
    j = int(np.argmin(np.abs(np.asarray(fr) - target_fr)))
    k = np.asarray(kp[j], float)
    ok = np.isfinite(k[:, 0]) & np.isfinite(k[:, 1])
    if ok.sum() < 4:
        return img
    x0, x1 = k[ok, 0].min(), k[ok, 0].max()
    y0, y1 = k[ok, 1].min(), k[ok, 1].max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * expand
    h, w = img.shape[:2]
    a = int(max(0, max(cx - side, 0)))
    b = int(min(w, min(cx + side, w)))
    c0 = int(max(0, max(cy - side, 0)))
    d0 = int(min(h, min(cy + side, h)))
    if b - a < 40 or d0 - c0 < 40:
        return img
    return img[c0:d0, a:b].copy()


def step_missed(root=ROOT, k=6, feat="d", n_pick=10, seed=15, ids=None):
    import cv2
    inv = read_inv(root)
    # 「能用」的视频
    ev = os.path.join(root, "对挥拍.csv")
    usable = set()
    if ids:
        usable = set(int(x) for x in ids)
    elif os.path.exists(ev):
        with open(ev, encoding="utf-8-sig") as f:
            for x in csv.DictReader(f):
                if x.get("k") == str(k) and x.get("判定") == "能用":
                    usable.add(int(x["id"]))
    cands = []
    per = []
    for vid in sorted(usable):
        r = inv[vid]
        ap = angles_path(r)
        if ap is None:
            continue
        cols = read_angle_csv(ap)
        fps = infer_fps(cols)
        sp = np.nan_to_num(cols["wrist_speed_px_s"])
        t_s = cols["time_s"]
        strokes = find_contacts(sp, fps) / float(fps)
        pk, pd, pw = read_hits(vid, k, feat, root)
        if len(pk) == 0:
            continue
        p50 = float(np.nanpercentile(sp, 50))
        n = 0
        for i, p in enumerate(pk):
            if len(strokes) and np.min(np.abs(strokes - p)) <= 0.15:
                continue
            m = (t_s >= p - 0.15) & (t_s <= p + 0.15)
            if not m.any():
                continue
            loc = np.where(m)[0]
            j = loc[np.argmax(sp[loc])]
            if sp[j] < p50:
                continue
            n += 1
            cands.append({"id": vid, "orig_name": r["orig_name"],
                          "时刻_s": round(float(p), 3),
                          "声峰突跳量": round(float(pd[i]), 3),
                          "半高宽_ms": round(float(pw[i]), 1),
                          "腕速局部极大": round(float(sp[j]), 1),
                          "腕速分位": round(float((sp < sp[j]).mean() * 100), 1),
                          "腕速峰时刻": round(float(t_s[j]), 3)})
        per.append({"id": vid, "orig_name": r["orig_name"],
                    "检出挥拍": len(strokes), "漏检候选": n,
                    "比例": round(n / max(len(strokes), 1), 3)})
        print("id=%-4d 检出 %3d，漏检候选 %2d (%.0f%%)" % (
            vid, len(strokes), n, 100.0 * n / max(len(strokes), 1)))

    p = os.path.join(root, "漏检候选.csv")
    keys = ["id", "orig_name", "时刻_s", "声峰突跳量", "半高宽_ms", "腕速局部极大",
            "腕速分位", "腕速峰时刻", "人眼判断"]
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(cands)
    p2 = os.path.join(root, "漏检候选_汇总.csv")
    with open(p2, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "orig_name", "检出挥拍", "漏检候选", "比例"])
        w.writeheader()
        w.writerows(per)
    tot_c = len(cands)
    tot_s = sum(x["检出挥拍"] for x in per)
    print("漏检候选合计 %d，检出挥拍合计 %d，比例 %.1f%% → %s"
          % (tot_c, tot_s, 100.0 * tot_c / max(tot_s, 1), p))

    # 抽 10 个截 3 帧
    os.makedirs(os.path.join(root, "漏检看图"), exist_ok=True)
    rng = np.random.default_rng(seed)
    pick = (rng.choice(len(cands), size=min(n_pick, len(cands)), replace=False)
            if cands else [])
    out = []
    for rank, i in enumerate(sorted(pick), 1):
        c = cands[i]
        vid = c["id"]
        r = inv[vid]
        path = r["stored_path"]
        kpf, tfr = load_person_track(r)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or float(r["fps"] or 30)
        tiles = []
        for off in (-0.2, 0.0, 0.2):
            fr = int(round((float(c["腕速峰时刻"]) + off) * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fr))
            okf, img = cap.read()
            if not okf:
                img = np.zeros((240, 320, 3), np.uint8)
            img = crop_person(img, kpf, tfr, fr)
            sc = 560.0 / max(img.shape[0], 1)
            img = cv2.resize(img, (int(img.shape[1] * sc), int(img.shape[0] * sc)))
            cv2.putText(img, "%+.1fs" % off, (8, 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 255), 2)
            tiles.append(img)
        cap.release()
        hh = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 6,
                                    cv2.BORDER_CONSTANT, value=(30, 30, 30))
                 for t in tiles]
        comp = np.hstack(tiles)
        cv2.putText(comp, "id%d t=%.2fs k=%d" % (vid, float(c["时刻_s"]), k),
                    (8, hh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        name = "候选%02d_id%d_%.2fs.png" % (rank, vid, float(c["时刻_s"]))
        cv2.imencode(".png", comp)[1].tofile(
            os.path.join(root, "漏检看图", name))
        c["图"] = name
        out.append(c)
    with open(os.path.join(root, "漏检候选_抽查.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys + ["图"], extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    print("抽查 %d 个 → 漏检看图\\" % len(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["match", "labels", "roles", "missed", "lenergy"],
                    required=True)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--feat", default="d", choices=["d", "flux"])
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    if a.step == "match":
        step_match(a.root, rec=(str(a.k), a.feat))
    elif a.step == "labels":
        step_labels(a.root, a.k, a.feat)
    elif a.step == "lenergy":
        step_label_energy(a.root, a.k, a.feat)
    elif a.step == "roles":
        step_roles(a.root, a.k, a.feat)
    else:
        step_missed(a.root, a.k, a.feat,
                    ids=[int(x) for x in a.ids.split(",") if x.strip()])


if __name__ == "__main__":
    sys.exit(main())
