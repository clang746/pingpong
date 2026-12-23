# -*- coding: utf-8 -*-
"""任务-038 第 0/1 步：开工检查 + 每个场次挑一段连续帧。

照 012 返工版 camera_segments2 的口径（ORB 逐帧、BFMatcher crossCheck、
estimateAffinePartial2D RANSAC 阈值2、内点>=50、20 px@1920）重算每个场次的逐帧偏移，
找最长连续可信段；011 那 4 帧不在段里就在附近取 ±1 秒附加小段。

只读：_wb_011、_wb_012、真库（mode=ro）。产物：
  E:\\pingpong_data\\_wb_038\\selection.json   每场次的段与书签（后面步骤都用它）
  E:\\pingpong_data\\_wb_038\\inputs_check.md  第 0 步那张 8 行表
  E:\\pingpong_data\\_wb_038\\tmp\\orb_<vid>.npz  逐帧偏移缓存
"""
import json
import math
import os
import sqlite3
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
WB11 = r"E:\pingpong_data\_wb_011"
WB12 = r"E:\pingpong_data\_wb_012"
OUT = r"E:\pingpong_data\_wb_038"
TMP = os.path.join(OUT, "tmp")
DB = r"E:\pingpong_data\platform\pingpong.db"
TH20 = 20.0
INLIER_MIN = 50
CAP_S = 30.0
MIN_S = 2.0
EXTRA_S = 1.0
os.makedirs(TMP, exist_ok=True)
cfg = json.load(open(os.path.join(HERE, "view38_cfg.json"), encoding="utf-8"))


def orb_offsets(video, calib_frame, n):
    """逐帧相对标定帧的 ORB 平移（px@1920）与内点数；有缓存读缓存。"""
    ca = os.path.join(TMP, "orb_%d.npz" % video)
    if os.path.isfile(ca):
        z = np.load(ca)
        return z["off"], z["inl"]
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row
    r = con.execute("SELECT stored_path, width, height FROM videos WHERE id=?", (video,)).fetchone()
    con.close()
    unit = 1920.0 / int(r["width"])

    orb = cv2.ORB_create(3000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    cap = cv2.VideoCapture(r["stored_path"])
    grays = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        grays.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    cap.release()
    n = min(n, len(grays))
    kp_ref, kd_ref = orb.detectAndCompute(grays[calib_frame], None)
    off = np.full(n, np.nan)
    inl = np.zeros(n, int)
    off[calib_frame], inl[calib_frame] = 0.0, 9999
    for j in range(n):
        if j == calib_frame:
            continue
        k2, d2 = orb.detectAndCompute(grays[j], None)
        if d2 is None or len(k2) < 20 or kd_ref is None:
            continue
        m = bf.match(kd_ref, d2)
        if len(m) < 20:
            continue
        pa = np.float32([kp_ref[x.queryIdx].pt for x in m]).reshape(-1, 1, 2)
        pb = np.float32([k2[x.trainIdx].pt for x in m]).reshape(-1, 1, 2)
        M, mi = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC,
                                            ransacReprojThreshold=2.0, maxIters=2000)
        if M is not None:
            off[j] = math.hypot(M[0, 2], M[1, 2]) * unit
            inl[j] = int(mi.sum()) if mi is not None else 0
    np.savez_compressed(ca, off=off, inl=inl)
    return off, inl


def longest_run(mask):
    """最长一段 True 的 [起,止]（含端点）；没有 True 就 None。"""
    best = None
    s = None
    for i, x in enumerate(list(mask) + [False]):
        if x and s is None:
            s = i
        elif not x and s is not None:
            if best is None or i - s > best[1] - best[0] + 1:
                best = (s, i - 1)
            s = None
    return best


def main():
    pnp = json.load(open(os.path.join(WB11, "session_pnp.json"), encoding="utf-8"))
    segs = json.load(open(os.path.join(WB12, "camera_segments.json"), encoding="utf-8"))
    d3 = json.load(open(os.path.join(WB11, "对照", "_3d_data.json"), encoding="utf-8"))
    ruler = {r["session"]: r for r in json.load(open(os.path.join(WB12, "scale_table_ruler.json"), encoding="utf-8"))}
    fixk = {r["session"]: float(r.get("k", 1.0)) for r in json.load(open(os.path.join(WB11, "scale_fix.json"), encoding="utf-8"))}
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row

    sel = {}
    rows = ["| 场次 | 视频号 | k（套用） | k 可信 | 011 的 4 帧 | 最长 20px 段（帧） | 秒数 | 4 帧在段里？ | 方案 |",
            "|---|---|---|---|---|---|---|---|---|"]
    for sk, p in pnp.items():
        vid = p["video"]
        v = con.execute("SELECT fps, width, height FROM videos WHERE id=?", (vid,)).fetchone()
        fps = float(v["fps"] or 30.0)
        n = segs[sk]["frames"] if sk in segs else None
        if n is None:
            cap = cv2.VideoCapture(v["stored_path"] if "stored_path" in v.keys() else "")
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
        calib = segs[sk]["calib_frame"]
        off, inl = orb_offsets(vid, calib, n)
        mask = np.isfinite(off) & (inl >= INLIER_MIN) & (off <= TH20)
        run = longest_run(mask)
        rk = ruler.get(sk, {})
        marks = [f["f"] for f in d3[sk]["frames"]]
        disp_k = fixk.get(sk, 1.0)
        trusted = bool(rk.get("foot_method_applicable", False))

        if run is None or (run[1] - run[0] + 1) / fps < MIN_S:
            plan = {"mode": "bookmarks_only", "reason": "最长 20px 段不足 2 秒，镜头一直在动"}
            run_s = run_e = None
            run_sec = round((run[1] - run[0] + 1) / fps, 2) if run else 0.0
        else:
            s0, e0 = run
            capn = int(round(CAP_S * fps))
            e0 = min(e0, s0 + capn - 1)
            run_s, run_e = s0, e0
            run_sec = round((e0 - s0 + 1) / fps, 2)
            inside = [f for f in marks if run_s <= f <= run_e]
            plan = {"mode": "segment", "seg": [int(run_s), int(run_e)], "seg_sec": run_sec,
                    "bookmarks_inside": inside}
            extras = []
            for f in marks:
                if run_s <= f <= run_e:
                    continue
                a = max(0, int(round(f - EXTRA_S * fps)))
                b = min(n - 1, int(round(f + EXTRA_S * fps)))
                if extras and a <= extras[-1][1] + 2:
                    extras[-1][1] = max(extras[-1][1], b)
                    extras[-1][2].append(int(f))
                else:
                    extras.append([int(a), int(b), [int(f)]])
            plan["extras"] = [{"seg": [a, b], "sec": round((b - a + 1) / fps, 2), "marks": m}
                              for a, b, m in extras]

        sel[sk] = {
            "video": vid, "fps": fps, "n_frames": int(n), "calib_frame": int(calib),
            "focal": float(p.get("focal") or 0), "size": p.get("size"),
            "k_applied": disp_k, "k_trusted": trusted,
            "k_foot": rk.get("k_foot"), "feet_visible_ratio": rk.get("feet_visible_ratio"),
            "bookmarks_011": marks, "longest20_run": None if run is None else [int(run[0]), int(run[1])],
            "plan": plan,
        }
        mark_txt = " ".join(str(f) for f in marks)
        inside_txt = "全部" if plan.get("mode") == "segment" and len(plan["bookmarks_inside"]) == len(marks) \
            else ("%d/%d" % (len(plan.get("bookmarks_inside", [])), len(marks)) if plan.get("mode") == "segment" else "—")
        rows.append("| %s | v%d | %.3f | %s | %s | %s | %s | %s | %s |" % (
            sk, vid, disp_k, "可信" if trusted else "不可信",
            mark_txt,
            "—" if run_s is None else "%d–%d" % (run_s, run_e),
            "—" if run_s is None else "%.1f" % run_sec,
            inside_txt,
            "连续段%s" % ("" if plan.get("mode") != "segment" else " + %d 个附加小段" % len(plan.get("extras", [])))
            if plan.get("mode") == "segment" else "只留书签"))

    con.close()
    json.dump(sel, open(os.path.join(OUT, "selection.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    open(os.path.join(OUT, "inputs_check.md"), "w", encoding="utf-8").write(
        "# 任务-038 第 0 步：8 个场次输入核对\n\n" + "\n".join(rows) +
        "\n\n- k（套用）来自 011 的 scale_fix.json（脚踩地法）；k 可信只有 front_side"
        "（scale_table_ruler：双脚可见 100%），其余场次页面会写「人的大小只是估的」。\n"
        "- 最长 20px 段按 012 返工版口径重算（ORB 逐帧、内点>=50、px@1920），缓存 tmp/orb_<vid>.npz。\n")
    print("\n".join(rows))
    print("\n写出 selection.json / inputs_check.md")


if __name__ == "__main__":
    main()
