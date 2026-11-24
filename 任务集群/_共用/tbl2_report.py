# -*- coding: utf-8 -*-
"""任务-014 第 9 步：出跟踪拼图 + 汇总表。

每个跟踪过的场次一张拼图：均匀取 12 帧 + 每个标注窗口 1 帧，缩到 320 宽，
把四角框画上，左上角写帧号和 verdict。→ _wb_014\\跟踪拼图\\<场次>.jpg

另外把 loso.json / track_summary.json / proposals.json 汇总成一张文字表，
方便往结果文件里抄（也存一份 _wb_014\\汇总.txt）。

用法：python analysis/tbl2_report.py
      python analysis/tbl2_report.py --mosaic-only
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tbl2_track as T  # noqa: E402

OUT = DATA_ROOT + "/_wb_014"


def load_npz(p):
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


def mosaic_one(npz_path, width=320, n_even=12):
    d = load_npz(npz_path)
    sk, vid = os.path.basename(npz_path)[:-4].rsplit("__", 1)
    vid = int(vid)
    info = T.video_row(vid)
    frames = d["frames"]
    corners = d["corners"]
    verdict = d["verdict"]
    lab = d.get("lab")
    pick = set(np.linspace(0, len(frames) - 1, n_even).astype(int).tolist())
    if lab is not None:
        # 每个标注窗口取 1 帧（窗口内 verdict 最好的一帧）
        idx = np.where(lab == 1)[0]
        if len(idx):
            runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            for r in runs:
                pick.add(int(r[len(r) // 2]))
    cap = T.open_video(info["path"])
    tiles = []
    for i in sorted(pick):
        f = int(frames[i])
        fr = T.grab(cap, f)
        if fr is None:
            continue
        q = corners[i]
        txt = "%d %s" % (f, verdict[i])
        vis = T.draw_frame(fr, q, txt)
        h, w = vis.shape[:2]
        tiles.append(cv2.resize(vis, (width, max(1, int(h * width / w)))))
    cap.release()
    if not tiles:
        return None
    hmax = max(t.shape[0] for t in tiles)
    tiles = [t if t.shape[0] == hmax else cv2.copyMakeBorder(
        t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in tiles]
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    out = os.path.join(OUT, "跟踪拼图", "%s.jpg" % sk if vid == 0 else
                       "%s__%d.jpg" % (sk, vid))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imencode(".jpg", np.vstack(rows))[1].tofile(out)
    return out


def main():
    mosaic_only = "--mosaic-only" in sys.argv
    made = []
    for p in sorted(glob.glob(os.path.join(OUT, "track", "*.npz"))):
        o = mosaic_one(p)
        if o:
            made.append(o)
            print("  →", o)
    print("拼图 %d 张" % len(made))
    if mosaic_only:
        return

    lines = []
    loso = os.path.join(OUT, "loso.json")
    if os.path.exists(loso):
        rows = json.load(open(loso, encoding="utf-8"))
        good = [r for r in rows if r.get("err") is not None]
        e = [r["err"] for r in good]
        lines.append("== 留一场次（%d 折）==" % len(good))
        for r in rows:
            if r.get("err") is None:
                lines.append("%-28s 失败：%s" % (r["session_key"], r.get("failed")))
            else:
                lines.append("%-28s 平均角误差 %7.1f px@1280  单角最大 %7.1f  %s  峰值 %.2f"
                             % (r["session_key"], r["err"], r["max_corner"],
                                r["check"]["verdict"] if r.get("check") else "-",
                                float(np.mean(r["peak"]))))
        if e:
            lines.append("中位 %.1f  范围 %.1f–%.1f  均值 %.1f；4 角全在 25px 内 %d/%d"
                         % (float(np.median(e)), min(e), max(e), float(np.mean(e)),
                            sum(r["max_corner"] <= 25 for r in good), len(good)))
    for name, title in (("track_summary.json", "== 跟踪 =="), ("control_summary.json", "== 对照组 ==")):
        p = os.path.join(OUT, name)
        if not os.path.exists(p):
            continue
        lines.append(title)
        for r in json.load(open(p, encoding="utf-8")):
            if not r.get("ok", True):
                lines.append("%-24s 跳过：%s" % (r.get("session_key"), r.get("why")))
                continue
            lines.append(
                "%-24s vid %-3d 锚帧 %-5d 内点 %-4s 处理 %4d 帧 | 过 %.0f%% 不过 %.0f%% 断 %.0f%% "
                "说不准 %.0f%% | 无出画帧里的过 %.0f%% | 漂移中位 %s p95 %s | 标注窗口过 %s | %.0f 分"
                % (r["session_key"], r["vid"], r["anchor_frame"], r["anchor_inliers"], r["n"],
                   100.0 * r["n_pass"] / max(r["n"], 1), 100.0 * r["n_fail"] / max(r["n"], 1),
                   100.0 * r["n_break"] / max(r["n"], 1), 100.0 * r["n_unknown"] / max(r["n"], 1),
                   100.0 * r["pass_ratio_inframe"],
                   "-" if r["drift_median"] is None else "%.1f" % r["drift_median"],
                   "-" if r["drift_p95"] is None else "%.1f" % r["drift_p95"],
                   "-" if r["lab_pass"] is None else "%.0f%%" % (100 * r["lab_pass"]),
                   (r.get("sec") or 0) / 60.0))
    p = os.path.join(OUT, "proposals_meta.json")
    if os.path.exists(p):
        m = json.load(open(p, encoding="utf-8"))
        lines.append("== 提议 ==")
        lines.append("候选 %d 个，没背景帧跳过 %d 个，判定 %s" % (
            m["n_todo"], m["n_no_bg"], m["counts"]))
    txt = "\n".join(lines)
    open(os.path.join(OUT, "汇总.txt"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
