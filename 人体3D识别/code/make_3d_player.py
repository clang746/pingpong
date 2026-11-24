"""第 5 步：把一段视频的每一帧 3D 骨架做成**能播放、能拖动**的 3D 动图。

用哪个场次：`matches__007`（视频 #71）——镜头 95% 静止、k=1.090、身高 1.46 m 都合格。

数据来源（上一轮跑好的，只读）：`_wb_011\\clips\\71_{3d,kp}.npz` 和 `71.mp4`
坐标处理：相机系乘 k → 球台系（台面 z=0）→ 归一化（长边沿 x、落到 [0,2.74]×[0,1.525]）→ 抬到地面 z=0
产物：`<DATA_ROOT>/_wb_012\\3D动图.html` + 同目录 `player\\` 下的原图缩略图
"""
import json
import os

import cv2
import numpy as np
from paths import DATA_ROOT

D = DATA_ROOT + "/_wb_011"
OUT = DATA_ROOT + "/_wb_012"
TPL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_player_template.html")
SESSION = "matches__007_c93429"
TL, TW = 2.74, 1.525
THUMB_EVERY = 2          # 每 2 帧存一张原图，奇数帧沿用上一张
THUMB_W = 640


def save_jpg(path, img, q=80):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("编码失败")
    buf.tofile(path)


def make_normalizer(p):
    """PnP 解出的矩形 → [0,TL]×[0,TW]，只旋转+平移、不镜像。"""
    e1, e2 = (TL, TW) if p["long01"] else (TW, TL)
    sg = p["handed"]
    obj = np.array([[0, 0], [e1, 0], [e1, sg * e2], [0, sg * e2]], float)
    edges = np.roll(obj, -1, axis=0) - obj
    i = int(np.argmax(np.linalg.norm(edges, axis=1)))
    th = np.arctan2(edges[i, 1], edges[i, 0])
    c = obj.mean(0)
    ca, sa = np.cos(-th), np.sin(-th)

    def norm(P):
        P = np.asarray(P, float)
        x, y = P[:, 0] - c[0], P[:, 1] - c[1]
        return np.stack([x * ca - y * sa + TL / 2, x * sa + y * ca + TW / 2], axis=1)
    return norm


def ang(a, b, c):
    u, w = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(
        np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-9), -1, 1))))


def main():
    pnp2 = {r["session"]: r for r in json.load(open(os.path.join(OUT, "pnp2.json"), encoding="utf-8"))}
    p = pnp2[SESSION]
    vid = p["video"]
    R, t, k = np.array(p["R"]), np.array(p["t"]), p["k"]
    norm = make_normalizer(p)
    # 归一化也要作用到相机位置（画相机标记用）
    C = -R.T @ t
    C = norm(C[None, :2])[0].tolist() + [float(C[2] + 0.76)]

    d3 = np.load(os.path.join(D, "clips", "%d_3d.npz" % vid))
    J = d3["joints3d"].astype(np.float64)
    kp = np.load(os.path.join(D, "clips", "%d_kp.npz" % vid))
    kpts, scores, frames, fps = kp["kpts"], kp["scores"], kp["frames"].astype(int), float(kp["fps"])

    X = ((J.reshape(-1, 3) * k - t) @ R).reshape(J.shape)
    okf = np.isfinite(X[:, 0, 0])
    xy = norm(X[:, :, :2].reshape(-1, 2)).reshape(X.shape[0], X.shape[1], 2)
    X = np.concatenate([xy, X[:, :, 2:]], axis=2) + np.array([0, 0, 0.76])

    pdir = os.path.join(OUT, "player")
    os.makedirs(pdir, exist_ok=True)
    for f in os.listdir(pdir):
        if f.endswith(".jpg"):
            os.remove(os.path.join(pdir, f))

    cap = cv2.VideoCapture(os.path.join(D, "clips", "%d.mp4" % vid))
    out_frames, last_img = [], None
    for i in range(len(X)):
        if not okf[i]:
            continue
        img_name = last_img
        if i % THUMB_EVERY == 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            got, img = cap.read()
            if got:
                h, w = img.shape[:2]
                img = cv2.resize(img, (THUMB_W, int(THUMB_W * h / w)))
                img_name = "%05d.jpg" % i
                save_jpg(os.path.join(pdir, img_name), img)
                last_img = img_name
        e2 = None
        if min(scores[i, [6, 8, 10]]) > 0.3:
            e2 = round(ang(kpts[i, 6], kpts[i, 8], kpts[i, 10]), 0)
        out_frames.append({
            "i": i, "f": int(frames[i]), "t": round(i / fps, 2), "img": img_name,
            "p": np.round(X[i], 3).tolist(),
            "e2": e2, "e3": round(ang(X[i, 2], X[i, 3], X[i, 4]), 0),
        })
    cap.release()

    data = {SESSION: {"video": vid, "cam": [round(v, 3) for v in C], "k": p["k"],
                      "frames": out_frames}}
    tpl = open(TPL, encoding="utf-8").read()
    html = tpl.replace("__DATA__", json.dumps(data, ensure_ascii=False)) \
              .replace("__FPS__", "%.3f" % fps)
    html = html.replace('src="frames/" + fr.img', 'src="player/" + fr.img')
    html = html.replace("'frames/' + fr.img", "'player/' + fr.img")
    out_html = os.path.join(OUT, "3D动图.html")
    open(out_html, "w", encoding="utf-8").write(html)

    print("场次 %s（视频 #%d）" % (SESSION, vid))
    print("帧 %d（原片 %d 帧），fps %.2f，k=%.3f" % (len(out_frames), len(X), fps, k))
    print("缩略图 %d 张，共 %.1f MB" % (
        len([f for f in os.listdir(pdir) if f.endswith('.jpg')]),
        sum(os.path.getsize(os.path.join(pdir, f)) for f in os.listdir(pdir)) / 1e6))
    print("HTML %.1f MB → %s" % (os.path.getsize(out_html) / 1e6, out_html))


if __name__ == "__main__":
    main()
