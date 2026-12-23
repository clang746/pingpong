"""生成可 360° 拖动的 3D 骨架查看页（纯 canvas，无外部依赖）。

输入：E:\\pingpong_data\\_wb_011\\clips\\<vid>_3d.npz / <vid>_kp.npz / <vid>_p2_3d.npz、
      _wb_011\\session_pnp.json（焦距/R/t）、clips\\<vid>.mp4（抽原图用）
输出：_wb_011\\对照\\3D查看.html  +  _wb_011\\对照\\frames\\*.jpg

坐标系：球台系 x 沿长边 0–2.74、y 沿短边 0–1.525、z 向上，地面 z=0，台面 z=0.76。
"""
import json
import os

import cv2
import numpy as np

D = r"E:\pingpong_data\_wb_011"
OUT = os.path.join(D, "对照")
FR = os.path.join(OUT, "frames")
# 尺度校准系数（Claude 11-03 指定的做法：相机坐标系里乘 k，画面位置和关节角都不变）
# 由 analysis/_scale_fix.py 算出，见 scale_fix.json。没有这个文件就全用 1.0。
_ks = {}
_p = os.path.join(D, "scale_fix.json")
if os.path.exists(_p):
    for _r in json.load(open(_p, encoding="utf-8")):
        _ks[_r["session"]] = float(_r.get("k", 1.0))
TL, TW = 2.74, 1.525
HERE = os.path.dirname(os.path.abspath(__file__))



def make_normalizer(p):
    """把 PnP 解出的球台矩形归一化到 [0,L]x[0,W]（长边沿 x），只用旋转+平移，不镜像。"""
    e1, e2 = (TL, TW) if p["long01"] else (TW, TL)
    sgn = p["handed"]
    obj = np.array([[0, 0], [e1, 0], [e1, sgn * e2], [0, sgn * e2]], float)
    edges = np.roll(obj, -1, axis=0) - obj
    i = int(np.argmax(np.linalg.norm(edges, axis=1)))
    th = np.arctan2(edges[i, 1], edges[i, 0])
    c = obj.mean(0)
    ca, sa = np.cos(-th), np.sin(-th)

    def norm(P):
        P = np.asarray(P, float)
        x = P[:, 0] - c[0]
        y = P[:, 1] - c[1]
        return np.stack([x * ca - y * sa + TL / 2, x * sa + y * ca + TW / 2], axis=1)
    return norm


def ang(a, b, c):
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) /
                                             (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1))))


def save_jpg(path, img, q=84):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        open(path, "wb").write(buf.tobytes())
    return ok


def build_frames():
    os.makedirs(FR, exist_ok=True)
    pnp = json.load(open(os.path.join(D, "session_pnp.json"), encoding="utf-8"))
    data = {}
    for sk, p in pnp.items():
        vid = p["video"]
        f3 = os.path.join(D, "clips", "%d_3d.npz" % vid)
        fk = os.path.join(D, "clips", "%d_kp.npz" % vid)
        mp4 = os.path.join(D, "clips", "%d.mp4" % vid)
        if not (os.path.exists(f3) and os.path.exists(fk) and os.path.exists(mp4)):
            continue
        J = np.load(f3)["joints3d"].astype(float)
        R = np.array(p["R"]); t = np.array(p["t"])
        K_SCALE = _ks.get(sk, 1.0)
        X = ((J.reshape(-1, 3) * K_SCALE - t) @ R).reshape(J.shape)
        nrm = make_normalizer(p)
        xy = nrm(X[:, :, :2].reshape(-1, 2)).reshape(X.shape[0], X.shape[1], 2)
        X = np.concatenate([xy, X[:, :, 2:]], axis=2) + np.array([0, 0, 0.76])
        C = -R.T @ t + np.array([0, 0, 0.76])

        P2 = None
        f2 = os.path.join(D, "clips", "%d_p2_3d.npz" % vid)
        if os.path.exists(f2):
            J2 = np.load(f2)["joints3d"].astype(float)
            if len(J2) == len(J):
                P2 = ((J2.reshape(-1, 3) * K_SCALE - t) @ R).reshape(J2.shape)
                xy2 = nrm(P2[:, :, :2].reshape(-1, 2)).reshape(P2.shape[0], P2.shape[1], 2)
                P2 = np.concatenate([xy2, P2[:, :, 2:]], axis=2) + np.array([0, 0, 0.76])

        kp = np.load(fk)
        kpt, sc, fr = kp["kpts"], kp["scores"], kp["frames"].astype(int)
        e2 = np.array([ang(kpt[i, 6], kpt[i, 8], kpt[i, 10]) if min(sc[i, [6, 8, 10]]) > .3 else np.nan
                       for i in range(len(kpt))])
        e3 = np.array([ang(X[i, 2], X[i, 3], X[i, 4]) for i in range(len(X))])
        diff = np.abs(e2 - e3)
        diff = np.where(np.isnan(diff), -1, diff)

        if P2 is not None:
            both = np.where(np.isfinite(P2[:, 0, 0]))[0]
            pick = list(both[np.argsort(-diff[both])[:3]]) + ([int(both[len(both) // 2])] if len(both) else [])
        else:
            pick = list(np.argsort(-diff)[:3])
            if len(kpt) > 60:
                pick.append(len(kpt) // 2)
        pick = sorted(set(int(i) for i in pick))

        cap = cv2.VideoCapture(mp4)
        frames = []
        for i in pick:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            name = "%d_%05d.jpg" % (vid, int(fr[i]))
            if ok:
                h, w = img.shape[:2]
                if w > 1100:
                    img = cv2.resize(img, (1100, int(1100 * h / w)))
                save_jpg(os.path.join(FR, name), img)
            d = {"i": i, "f": int(fr[i]), "t": round(float(i) / 30.0, 2), "img": name if ok else None,
                 "p": np.round(X[i], 3).tolist(),
                 "e2": None if np.isnan(e2[i]) else round(float(e2[i]), 0),
                 "e3": round(float(e3[i]), 0)}
            if P2 is not None and np.isfinite(P2[i, 0, 0]):
                d["p2"] = np.round(P2[i], 3).tolist()
            frames.append(d)
        cap.release()
        data[sk] = {"video": vid, "cam": [round(float(v), 3) for v in C],
                    "k": round(float(K_SCALE), 3), "frames": frames}
        print("%-28s %d 帧%s" % (sk, len(frames), "（两人）" if P2 is not None else ""))


    json.dump(data, open(os.path.join(OUT, "_3d_data.json"), "w", encoding="utf-8"), ensure_ascii=False)
    html = open(os.path.join(HERE, "_viewer_template.html"), encoding="utf-8").read()
    html = html.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    out = os.path.join(OUT, "3D查看.html")
    open(out, "w", encoding="utf-8").write(html)
    print("写出", out, round(os.path.getsize(out) / 1024, 1), "KB；原图", len(os.listdir(FR)), "张")


if __name__ == "__main__":
    build_frames()
