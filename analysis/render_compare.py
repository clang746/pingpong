"""任务-011：出 2D / 3D 骨架对照图（人工判哪边更对）。

对每个场次挑「2D 肘角与 3D 肘角差得最多」的若干帧：
- 绿：平台 RTMPose 的 2D 骨架（Halpe26）
- 红：4D-Humans 的 3D 骨架，用球台 PnP 的 K/R/t 投回画面（BODY_25）
- 左上角写两个肘角的数值

输出：E:\\pingpong_data\\_wb_011\\对照\\<场次>_<帧号>.jpg 和 一张总览拼图
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
import table_pose3d as TP_ignore  # noqa: F401  只为确保路径可用

D = r"E:\pingpong_data\_wb_011"
OUT = os.path.join(D, "对照")
TOPN = 3           # 每个场次挑几帧

# Halpe26 的连线（只画上身和腿的主干）
H26 = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
       (11, 13), (13, 15), (12, 14), (14, 16), (18, 5), (18, 6), (17, 18), (18, 19)]
# BODY_25 的连线
B25 = [(2, 3), (3, 4), (5, 6), (6, 7), (2, 5), (1, 2), (1, 5), (1, 8), (8, 9), (8, 12),
       (9, 10), (10, 11), (12, 13), (13, 14), (0, 1)]


def ang(a, b, c):
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) /
                                             (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1))))


def img_save(path, img, q=82):
    """cv2.imwrite 在 Windows 上遇到中文路径会静默失败，走 imencode。"""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        with open(path, "wb") as f:
            f.write(buf.tobytes())
    return ok


def main():
    os.makedirs(OUT, exist_ok=True)
    pnp = json.load(open(os.path.join(D, "session_pnp.json"), encoding="utf-8"))
    made = []
    for sk, p in pnp.items():
        vid = p["video"]
        f3 = os.path.join(D, "clips", "%d_3d.npz" % vid)
        fk = os.path.join(D, "clips", "%d_kp.npz" % vid)
        mp4 = os.path.join(D, "clips", "%d.mp4" % vid)
        if not (os.path.exists(f3) and os.path.exists(fk) and os.path.exists(mp4)):
            continue
        d3 = np.load(f3)
        J = d3["joints3d"].astype(np.float64)
        R = np.array(p["R"], float)
        t = np.array(p["t"], float)
        K = np.array([[p["focal"], 0, p["size"][0] / 2.0],
                      [0, p["focal"], p["size"][1] / 2.0], [0, 0, 1.0]])
        X = ((J.reshape(-1, 3) - t) @ R).reshape(J.shape)

        kp = np.load(fk)
        kpts, scores, frames = kp["kpts"], kp["scores"], kp["frames"].astype(int)

        e2 = np.array([ang(kpts[i, 6], kpts[i, 8], kpts[i, 10]) if min(scores[i, [6, 8, 10]]) > 0.3
                       else np.nan for i in range(len(kpts))])
        e3 = np.array([ang(X[i, 2], X[i, 3], X[i, 4]) for i in range(len(X))])
        diff = np.abs(e2 - e3)
        diff = np.where(np.isnan(diff), -1, diff)
        pick = np.argsort(-diff)[:TOPN]

        cap = cv2.VideoCapture(mp4)
        for i in pick:
            if diff[i] < 5:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, img = cap.read()
            if not ok:
                continue
            for a, b in H26:
                if scores[i, a] > 0.25 and scores[i, b] > 0.25:
                    cv2.line(img, tuple(kpts[i, a].astype(int)), tuple(kpts[i, b].astype(int)),
                             (80, 220, 80), 2, cv2.LINE_AA)
            Xc = X[i] @ R.T + t
            uv = (K @ Xc.T).T
            uv = uv[:, :2] / uv[:, 2:3]
            for a, b in B25:
                cv2.line(img, tuple(uv[a].astype(int)), tuple(uv[b].astype(int)),
                         (60, 60, 240), 2, cv2.LINE_AA)
            for q in uv:
                if np.isfinite(q).all():
                    cv2.circle(img, tuple(q.astype(int)), 2, (60, 60, 240), -1)
            cv2.rectangle(img, (0, 0), (img.shape[1], 64), (0, 0, 0), -1)
            cv2.putText(img, "2D %s  |  %s  frame %d" % (sk, "%.0f deg" % e2[i], frames[i]),
                        (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 220, 80), 2)
            cv2.putText(img, "3D %.0f deg   diff %.0f   green=RTMPose  red=4D-Humans" %
                        (e3[i], diff[i]), (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 60, 240), 2)
            name = "%s_%05d.jpg" % (sk, frames[i])
            img_save(os.path.join(OUT, name), img)
            made.append((name, sk, int(frames[i]), round(float(e2[i]), 1),
                         round(float(e3[i]), 1), round(float(diff[i]), 1)))
        cap.release()

    # 缩略拼图
    files = sorted(glob.glob(os.path.join(OUT, "*.jpg")))
    if files:
        th = []
        for f in files:
            im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            th.append(cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1]))))
        if th:
            hh = max(x.shape[0] for x in th)
            cols = 3
            rows = []
            for r0 in range(0, len(th), cols):
                chunk = th[r0:r0 + cols]
                while len(chunk) < cols:
                    chunk.append(np.zeros_like(th[0]))
                rows.append(np.hstack(chunk))
            img_save(os.path.join(OUT, "_总览.jpg"), np.vstack(rows), 80)
    print("出图 %d 张（%s）" % (len(made), OUT))
    for m in made:
        print("  %-40s 2D %5.1f  3D %5.1f  差 %5.1f" % (m[0], m[3], m[4], m[5]))


if __name__ == "__main__":
    main()
