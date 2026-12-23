# -*- coding: utf-8 -*-
"""任务-038 第 4 步：生成合成页 _wb_038\\3D火柴人.html。

数据：data\\seg_<场次>.npz（view38_build 产出）+ selection.json + build_report.json。
页面模板：analysis\\_view38_template.html；生成时把 __DATA__/__ORDER__ 换成真数据。
同时把 review35_autosave.js 拷一份到 _wb_038（不改原文件；等 036 放手后由 Claude
把 review35_server.py 的 PAGES / js 的 CFG 接上）。
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = r"E:\pingpong_data\_wb_038"
D = os.path.join(OUT, "data")

NAME = {
    "ball_trajectory__front_side": "正面机位 ball_trajectory__front_side",
    "matches__001_e6d12a": "比赛 001（手持摇镜）",
    "matches__002_7fa8c6": "比赛 002",
    "matches__006_944c3d": "比赛 006",
    "matches__007_c93429": "比赛 007",
    "matches__008_6f0887": "比赛 008（只拍上半身）",
    "matches__009_8dc3d0": "比赛 009",
    "matches__010_d3938c": "比赛 010",
}


def ang(a, b, c):
    u, w = a - b, c - b
    d = float(np.degrees(np.arccos(np.clip(
        np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-9), -1, 1))))
    return round(d, 0)


def j2l(j):
    """NaN → [999]*3（JSON 安全，页面按 |v|>50 跳过）。"""
    return [999, 999, 999] if not np.isfinite(j).all() else [round(float(x), 3) for x in j]


def mask_of(vis_row):
    m = 0
    for j in range(25):
        if vis_row[j]:
            m |= (1 << j)
    return m


def r3(j):
    """NaN → None（整帧不画）；否则保留 3 位小数。"""
    return None if not np.isfinite(j).all() else [round(float(x), 3) for x in j]


def main():
    a = sys.argv[1:]
    def opt(name, default):
        return a[a.index(name) + 1] if name in a else default
    sel_path = opt("--sel", os.path.join(OUT, "selection.json"))
    rep_path = opt("--rep", os.path.join(OUT, "build_report.json"))
    data_dir = opt("--data", D)
    out_html = opt("--out", os.path.join(OUT, "3D火柴人.html"))

    sel = json.load(open(sel_path, encoding="utf-8"))
    rep = json.load(open(rep_path, encoding="utf-8"))
    data, order = {}, []
    for sk, item in sel.items():
        z = np.load(os.path.join(data_dir, "seg_%s.npz" % sk))
        fi = z["frame_idx"].astype(int)
        tsec = z["t_sec"].astype(float)
        J = z["joints3d"]            # (2,T,44,3)
        V = z["visible"]             # (2,T,44) bool
        k = float(z["k"][0])
        trusted = bool(z["k_trusted"][0])
        plan = item["plan"]

        # 可选字段（039 会填：ball_xyz (T,3)，racket_* (2,T,3)/(T,3)/(2,T)/(T)）
        bx = z["ball_xyz"].astype(float) if "ball_xyz" in z.files else None
        def _p0(name):
            if name not in z.files:
                return None
            arr = z[name].astype(float)
            return arr[0] if arr.ndim == 3 else arr
        rph, rnn, rpg = _p0("racket_p_head"), _p0("racket_normal"), _p0("racket_p_grip")
        rc = z["racket_conf"].astype(float) if "racket_conf" in z.files else None
        if rc is not None and rc.ndim == 2:
            rc = rc[0]

        fkp_path = os.path.join(OUT, "hmr", "v%d_p0_kp.npz" % item["video"])
        kp0, sc0, fr0, idx0 = None, None, None, {}
        if os.path.isfile(fkp_path):
            zk = np.load(fkp_path, allow_pickle=True)
            kp0, sc0 = zk["kpts"], zk["scores"]
            fr0 = zk["frames"].astype(int)
            idx0 = {int(f): i for i, f in enumerate(fr0)}

        frames = []
        for t in range(len(fi)):
            f = int(fi[t])
            p0 = J[0, t, :25]
            row = {"f": f, "t": float(tsec[t]), "img": "%d.jpg" % f,
                   "p": [j2l(x) for x in p0], "m": mask_of(V[0, t]),
                   "e3": ang(p0[2], p0[3], p0[4]) if np.isfinite(p0[[2, 3, 4]]).all() else None,
                   "e2": None}
            i0 = idx0.get(f)
            if i0 is not None:
                sc = sc0[i0]
                if np.isfinite(sc).all() and min(sc[[6, 8, 10]]) > 0.3:
                    kk = kp0[i0]
                    u, w = kk[6] - kk[8], kk[10] - kk[8]
                    row["e2"] = round(float(np.degrees(np.arccos(np.clip(
                        np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-9), -1, 1)))), 0)
            if np.isfinite(J[1, t, 0, 0]):
                p1 = J[1, t, :25]
                row["p2"] = [j2l(x) for x in p1]
                row["m2"] = mask_of(V[1, t])

            # ---- 球/拍（可选字段：npz 里有就原样带进页面数据，没有就不带）----
            # 坐标系与 joints3d 一致（台面 z=0）。NaN 的帧不带键 → 页面那帧不画。
            if bx is not None and np.isfinite(bx[t]).all():
                row["ball"] = r3(bx[t])
            if rph is not None and np.isfinite(rph[t]).all() and np.isfinite(rnn[t]).any():
                rk = {"p_head": r3(rph[t]), "normal": r3(rnn[t])}
                if rk["p_head"] is None or rk["normal"] is None:
                    rk = None
                else:
                    rk["conf"] = float(rc[t]) if rc is not None and np.isfinite(rc[t]) else 1.0
                    if rpg is not None and np.isfinite(rpg[t]).all():
                        rk["p_grip"] = r3(rpg[t])
                if rk:
                    row["racket"] = rk
            frames.append(row)

        seg = plan.get("seg")
        note = []
        if trusted:
            note.append("尺度 k=%.3f 可信（这一场双脚看得见）。" % k)
        else:
            note.append("<b>人的大小只是估的，别当真实身高</b>（画面里腿脚多半看不见，是模型猜的，尺度没法校准）。")
        if plan["mode"] == "segment":
            s, e = seg
            note.append("这段是从第 %.1f 秒到第 %.1f 秒（帧 %d–%d，共 %d 帧），因为只有这一段镜头基本没动（012 的镜头分段，20px 口径）；其它时间镜头在漂。"
                        % (s / item["fps"], e / item["fps"], s, e, len(fi)))
            for ex in plan.get("extras", []):
                a, b = ex["seg"]
                note.append("书签 %s 附近另加了一小段（帧 %d–%d），那里镜头可能在动，仅供参考。"
                            % ("、".join(str(x) for x in ex["marks"]), a, b))
        else:
            note.append("这一场镜头一直在动，只能看单帧。")
        if not rep[sk]["p1_present"]:
            note.append("这一场只有一个人的轨迹，页面里没有橙色。")
        note.append("人若看着偏矮/脚不贴地，是尺度没校准，不是播放器的问题。")

        data[sk] = {
            "name": "%s（v%d）" % (NAME.get(sk, sk), item["video"]),
            "video": item["video"], "fps": float(item["fps"]), "dir": sk,
            "cam": rep[sk]["cam"], "k": k, "k_trusted": trusted,
            "mode": plan["mode"], "bookmarks": item["bookmarks_011"],
            "note": " ".join(note),
            "frames": frames,
        }
        order.append(sk)
        print("%s: %d 帧" % (sk, len(frames)))

    tpl = open(os.path.join(HERE, "_view38_template.html"), encoding="utf-8").read()
    html = tpl.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":"))) \
              .replace("__ORDER__", json.dumps(order))
    open(out_html, "w", encoding="utf-8").write(html)
    js = os.path.join(HERE, "..", "analysis", "review35_autosave.js")
    if os.path.isfile(js):
        shutil.copyfile(js, os.path.join(os.path.dirname(os.path.abspath(out_html)), "review35_autosave.js"))
        print("review35_autosave.js 已拷到页面同目录（只拷贝，不改原文件；server PAGES 等 036 放手）")
    else:
        print("!! 没找到 review35_autosave.js，页面引用会 404（等 036 放手后接）")
    print("写出", out_html, "%.1f MB" % (os.path.getsize(out_html) / 1e6))


if __name__ == "__main__":
    main()
