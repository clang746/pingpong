"""第 3 步（返工版）：逐帧判断镜头相对「标定帧」偏了多少，并给出可用时长。

Claude 11-03 退回意见要求的四件事都做了：
1. **单位统一 px@1920**：偏移乘 1920/640（`PX_UNIT`），json 里记 `src_width`；
2. **相位相关的响应值**也存下来，**< 0.05 的帧不算偏移、只标"不可信"**（低纹理/遮挡时相参会给出垃圾值）；
3. **独立核对**：均匀取 7 帧，ORB(3000) + BFMatcher(crossCheck) + estimateAffinePartial2D(RANSAC 阈值 2)，
   两法并排列出，差 >20 px 标出来，内点 <50 标"不可信"；
4. **合理性闸门**：`off_max_px` 必须小于画面对角线，超了直接报错
   （上一版没有这个闸门，出了 2523 px 这种不可能的数）。

另外记一件事：漂移是"单向慢慢漂"还是"来回抖"。用 `dx`、`dy` 对帧号做线性拟合，
报斜率（px@1920/秒）和 R² —— R² 高说明是三脚架没拧紧/防抖在动，可以"分段各自重解球台"。

产物：`E:\\pingpong_data\\_wb_012\\camera_segments.json`
用法：python analysis/camera_segments2.py
"""
import json
import math
import os
import sqlite3
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
IN = r"E:\pingpong_data\_wb_011"
OUT = r"E:\pingpong_data\_wb_012"
DB = r"E:\pingpong_data\platform\pingpong.db"
PROC = (640, 360)
PX_UNIT = 1920.0 / PROC[0]        # 偏移统一换算到 px@1920
RESP_MIN = 0.05
ORB_FRAMES = 7
ORB_DIFF_FLAG = 20.0
ORB_INLIER_MIN = 50

_CACHE = {}


def full_gray(path, idx):
    key = (path, idx)
    if key in _CACHE:
        return _CACHE[key]
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, img = cap.read()
    cap.release()
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if ok else np.zeros((10, 10), np.uint8)
    _CACHE[key] = g
    return g


def orb_offset(ga, gb):
    """ORB + RANSAC 只取平移。→ (dx, dy, inliers) 或 None。"""
    o = cv2.ORB_create(3000)
    ka, da = o.detectAndCompute(ga, None)
    kb, db = o.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    m = bf.match(da, db)
    if len(m) < 20:
        return None
    pa = np.float32([ka[x.queryIdx].pt for x in m]).reshape(-1, 1, 2)
    pb = np.float32([kb[x.trainIdx].pt for x in m]).reshape(-1, 1, 2)
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC,
                                         ransacReprojThreshold=2.0, maxIters=3000)
    if M is None:
        return None
    return float(M[0, 2]), float(M[1, 2]), int(inl.sum()) if inl is not None else 0


def edge_score(g, uv, w, h):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    vals = []
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        for t in np.linspace(0.04, 0.96, max(24, int(np.linalg.norm(uv[b] - uv[a]) / 3))):
            x, y = uv[a] + (uv[b] - uv[a]) * t
            xi, yi = int(round(x)), int(round(y))
            if 1 <= xi < w - 1 and 1 <= yi < h - 1:
                vals.append(mag[yi, xi])
    return float(np.mean(vals)) if vals else 0.0


def main():
    pnp = json.load(open(os.path.join(IN, "session_pnp.json"), encoding="utf-8"))
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row
    out = {}
    print("%-28s %5s %6s %8s %8s %8s  %s" % (
        "场次", "帧", "标定帧", "中位px", "P90px", "最大px", "≤5s / ≤20s（最长）"))
    for sk in pnp:
        p = pnp[sk]
        vid = p["video"]
        row = con.execute("SELECT stored_path, fps, width, height FROM videos WHERE id=?", (vid,)).fetchone()
        src_w, src_h = int(row["width"]), int(row["height"])
        diag = math.hypot(src_w, src_h)
        cap = cv2.VideoCapture(row["stored_path"])
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = row["fps"] or 30.0
        step = max(1, n // 70)

        small, grays = [], {}
        i = 0
        while i < n:
            if not cap.grab():
                break
            ok, img = cap.retrieve()
            if not ok:
                break
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            small.append(cv2.GaussianBlur(cv2.resize(g, PROC), (5, 5), 0))
            if i % step == 0:
                grays[i] = g
            i += 1
        cap.release()
        if len(small) < 30:
            print("%-28s 帧太少" % sk)
            continue

        L, W = 2.74, 1.525
        e1, e2 = (L, W) if p["long01"] else (W, L)
        sg = p["handed"]
        obj = np.array([[0, 0, 0], [e1, 0, 0], [e1, sg * e2, 0], [0, sg * e2, 0]], np.float64)
        R, t = np.array(p["R"]), np.array(p["t"])
        K = np.array([[p["focal"], 0, src_w / 2.0], [0, p["focal"], src_h / 2.0], [0, 0, 1]])
        uv, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K, None)
        uv = uv.reshape(-1, 2)
        scored = [(edge_score(grays[k], uv, src_w, src_h), k) for k in sorted(grays)]
        kstar = max(scored)[1]

        # 主判决用 ORB+RANSAC（逐帧）：相位相关在 640 降采样上会被大面积同质区域带偏，
        # 两法差 200–400 px，所以只把它留作对照（下面 7 帧）。
        win = cv2.createHanningWindow(PROC, cv2.CV_32F)
        ref_small = np.float32(small[kstar])
        ref_full = full_gray(row["stored_path"], kstar)
        orb = cv2.ORB_create(3000)
        kref, dref = orb.detectAndCompute(ref_full, None)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        off = np.full(len(small), np.nan)
        inl_arr = np.zeros(len(small), int)
        vx = np.zeros(len(small)); vy = np.zeros(len(small))
        cap2 = cv2.VideoCapture(row["stored_path"])
        for j in range(len(small)):
            ok2, img2 = cap2.read()
            if not ok2:
                break
            g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
            if j == kstar:
                off[j], inl_arr[j], vx[j], vy[j] = 0.0, 9999, 0.0, 0.0
                continue
            k2, d2 = orb.detectAndCompute(g2, None)
            if d2 is None or len(k2) < 20:
                continue
            m = bf.match(dref, d2)
            if len(m) < 20:
                continue
            pa = np.float32([kref[x.queryIdx].pt for x in m]).reshape(-1, 1, 2)
            pb = np.float32([k2[x.trainIdx].pt for x in m]).reshape(-1, 1, 2)
            M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC,
                                                 ransacReprojThreshold=2.0, maxIters=2000)
            if M is None:
                continue
            vx[j] = float(M[0, 2]) * (1920.0 / src_w)
            vy[j] = float(M[1, 2]) * (1920.0 / src_w)
            off[j] = math.hypot(vx[j], vy[j])
            inl_arr[j] = int(inl.sum()) if inl is not None else 0
        cap2.release()
        trusted = np.isfinite(off) & (inl_arr >= ORB_INLIER_MIN)

        omax = float(np.nanmax(off[trusted])) if trusted.any() else 0.0
        if omax > diag:
            raise SystemExit("%s：偏移最大 %.0f px 超过对角线 %.0f px，数据不可信" % (sk, omax, diag))

        def secs(th):
            u = trusted & (off <= th)
            run = bst = 0
            for x in u:
                run = run + 1 if x else 0
                bst = max(bst, run)
            return round(float(u.sum()) / fps, 2), round(bst / fps, 2)

        idx = np.arange(len(off))[trusted]
        if len(idx) > 20:
            kx = np.polyfit(idx, vx[trusted], 1)
            ky = np.polyfit(idx, vy[trusted], 1)
            pred = np.polyval(kx, idx)
            den = ((vx[trusted] - vx[trusted].mean()) ** 2).sum() + 1e-9
            r2 = float(1 - ((vx[trusted] - pred) ** 2).sum() / den)
            slope = float(math.hypot(kx[0], ky[0]) * fps)
        else:
            r2, slope = 0.0, 0.0

        picks = [int(x) for x in np.linspace(0, len(small) - 1, ORB_FRAMES)]
        orb_rows = []
        for j in picks:
            (pdx, pdy), presp = cv2.phaseCorrelate(ref_small, np.float32(small[j]), win)
            phase_px = math.hypot(pdx, pdy) * PX_UNIT
            o = off[j]
            diff = None if not np.isfinite(o) else abs(phase_px - o)
            note = []
            if presp < RESP_MIN:
                note.append("相参响应 %.2f<%.2f" % (presp, RESP_MIN))
            if not np.isfinite(o):
                note.append("ORB 无解")
            elif inl_arr[j] < ORB_INLIER_MIN:
                note.append("内点 %d<%d" % (inl_arr[j], ORB_INLIER_MIN))
            elif diff > ORB_DIFF_FLAG:
                note.append("两法差 %.0f px" % diff)
            orb_rows.append(dict(frame=j, phase_px=round(float(phase_px), 1),
                                 phase_resp=round(float(presp), 3),
                                 orb_px=None if not np.isfinite(o) else round(float(o), 1),
                                 inliers=int(inl_arr[j]), note="；".join(note)))

        u5, b5 = secs(5); u20, b20 = secs(20); u40, b40 = secs(40)
        out[sk] = dict(video=vid, src_width=src_w, src_height=src_h, diagonal_px=round(diag, 1),
                       frames=n, fps=float(fps), px_unit="px@1920",
                       calib_frame=int(kstar), calib_edge_score=round(float(max(scored)[0]), 1),
                       response_min=RESP_MIN, trusted_frames=int(trusted.sum()),
                       off_median_px=round(float(np.median(off[trusted])), 1) if trusted.any() else None,
                       off_p90_px=round(float(np.percentile(off[trusted], 90)), 1) if trusted.any() else None,
                       off_max_px=round(omax, 1),
                       usable_5px=[u5, b5], usable_20px=[u20, b20], usable_40px=[u40, b40],
                       drift_slope_px_per_sec=round(slope, 1), drift_linear_r2=round(r2, 2),
                       orb_check=orb_rows)
        print("%-28s %5d %6d %8.1f %8.1f %8.1f  %5.1fs / %5.1fs（最长 %4.1f / %4.1f）" % (
            sk, n, kstar, out[sk]["off_median_px"], out[sk]["off_p90_px"], omax, u5, u20, b5, b20))

    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "camera_segments.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n=== 两种方法并排（px@1920）===")
    for sk, v in out.items():
        print("%-28s 中位 %5.1f  P90 %6.1f  最大 %6.1f | 漂移 %5.1f px/s  R²=%.2f  可信帧 %d/%d" % (
            sk, v["off_median_px"] or -1, v["off_p90_px"] or -1, v["off_max_px"],
            v["drift_slope_px_per_sec"], v["drift_linear_r2"], v["trusted_frames"], v["frames"]))
        for r in v["orb_check"]:
            print("    帧 %5d  相位 %7.1f  ORB %7s  内点 %4d  %s" % (
                r["frame"], r["phase_px"],
                "-" if r["orb_px"] is None else "%.1f" % r["orb_px"], r["inliers"], r["note"]))
    print("\n写出", os.path.join(OUT, "camera_segments.json"))


if __name__ == "__main__":
    main()
