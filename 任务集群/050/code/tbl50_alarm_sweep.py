# -*- coding: utf-8 -*-
"""任务-050 续单 · 报警对比：三种处理在「同样自动放行比例」下漏放的坏帧。

指标（都用 I 系，u 右 v 下，像素）：
  · B  shift_pct    前后 k 帧的台角位移 / L（已用背景特征扣掉相机运动）
  · C1 d_max        其他模型与主模型的对应角点平均距离 / L 的最大值
  · C2 area_dev     其他模型选区面积比偏离 1 的程度（max(|r−1|, |1/r−1|)）
  · C3 组合         shift_pct > θB 或 d_max > θD

门槛与考试隔开：按**场次**排序后奇偶切两半，前半扫阈值定门槛，后半报结果；
另外报「用全体定门槛」的数字（标注为乐观，供对照）。

用法：
  /gemini/code/envs/zs10/bin/python tbl50_alarm_sweep.py
"""
import json
import os

import numpy as np

A = "/gemini/data-1/tbl50_human_all"
FR = os.path.join(A, "alarm_frames.json")
NB = os.path.join(A, "neighbor_shift.json")
OUT = os.path.join(A, "alarm_sweep.json")


def load():
    rows = json.load(open(FR, encoding="utf-8"))
    nb = json.load(open(NB, encoding="utf-8"))
    for r in rows:
        r["shift_pct"] = (nb.get(r["frame_id"]) or {}).get("shift_pct")
        ds = [v["d_pct"] for v in r["per_model"].values()]
        ars = [v["area_ratio"] for v in r["per_model"].values()]
        r["d_max"] = max(ds) if ds else None
        r["d_med"] = float(np.median(ds)) if ds else None
        r["area_dev"] = max([max(abs(x - 1), abs(1.0 / max(x, 1e-9) - 1)) for x in ars]) if ars else None
    return rows


def evaluate(rows, key, thr):
    """thr=None 表示无报警（全部放行）。返回四格 + 放行率。"""
    good_rel = good_blk = bad_catch = bad_pass = miss = 0
    for r in rows:
        v = r.get(key)
        if thr is None:
            alarm = False
        elif v is None:
            miss += 1          # 缺依据：保守起见算"未放行"，单列
            continue
        else:
            alarm = v > thr
        if r["bad"]:
            if alarm:
                bad_catch += 1
            else:
                bad_pass += 1
        else:
            if alarm:
                good_blk += 1
            else:
                good_rel += 1
    return dict(good_rel=good_rel, good_blk=good_blk, bad_catch=bad_catch,
                bad_pass=bad_pass, miss=miss,
                release_pct=100.0 * good_rel / max(good_rel + good_blk, 1))


def curve(rows, key, thrs):
    out = []
    for t in thrs:
        e = evaluate(rows, key, t)
        e["thr"] = t
        out.append(e)
    return out


def show(title, rows, key, thrs):
    print("\n=== %s（%d 帧，坏帧 %d）===" % (title, len(rows), sum(1 for r in rows if r["bad"])))
    print("  %-8s %7s %7s %7s %7s %7s" % ("阈值", "放行%", "放好", "误拦", "拦到", "漏放"))
    for e in curve(rows, key, thrs):
        print("  %-8s %6.0f%% %7d %7d %7d %7d"
              % ("—" if e["thr"] is None else "%.1f" % e["thr"], e["release_pct"],
                 e["good_rel"], e["good_blk"], e["bad_catch"], e["bad_pass"]))


def main():
    rows = load()
    rows = [r for r in rows if r["shift_pct"] is not None or r["d_max"] is not None]
    rows.sort(key=lambda r: (str(r["session"]), r["frame_no"]))
    # 按场次切两半（定门槛 / 考试）
    sess = []
    for r in rows:
        if not sess or sess[-1] != r["session"]:
            sess.append(r["session"])
    tune_s = set(sess[0::2])
    tune = [r for r in rows if r["session"] in tune_s]
    test = [r for r in rows if r["session"] not in tune_s]
    print("总 %d 帧、%d 个场次；定门槛 %d 帧（%d 场次）、考试 %d 帧（%d 场次）"
          % (len(rows), len(sess), len(tune), len(tune_s), len(test), len(sess) - len(tune_s)))

    THR_B = [0, 1, 2, 3, 5, 8, 12, 20, 30]
    THR_D = [0, 2, 4, 6, 10, 15, 25, 40]
    for title, sub in (("全体（探索，含定门槛数据）", rows), ("考试集（没参与定门槛）", test)):
        print("\n" + "=" * 62)
        print(title)
        print("=" * 62)
        show("A 无报警", sub, "shift_pct", [None])
        show("B 只看前后时刻 shift_pct", sub, "shift_pct", THR_B)
        show("C1 多模型角点距离 d_max", sub, "d_max", THR_D)
        show("C2 多模型面积比 area_dev", sub, "area_dev", [0.05, 0.1, 0.2, 0.3, 0.5, 1.0])

    json.dump(dict(n=len(rows), tune=len(tune), test=len(test),
                   rows=[{k: r[k] for k in ("frame_id", "session", "video_id", "err", "bad",
                                            "shift_pct", "d_max", "area_dev")} for r in rows]),
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nSWEEP_OK -> %s" % OUT)


if __name__ == "__main__":
    main()
