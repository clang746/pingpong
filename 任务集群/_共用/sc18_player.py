"""任务-018 第 4 步之二：用这次定下来的 k 重做 3D 动图。

从 `analysis/make_3d_player.py` 拷出来改的（原文件一字未动）：
  - k 不再用 pnp2.json 里那个（007 的 1.090 已作废），改成 `_wb_018\\sc18_scale.json` 里
    这次定下来的 k 和来源（真脚 / 靠膝推 / 只靠上身推），左上角写明；
  - 场次仍是 `matches__007`（视频 #71），数据只读 `_wb_011\\clips\\71_{3d,kp}.npz` 和 `71.mp4`；
  - 产物：`<DATA_ROOT>/_wb_018\\3D动图.html` + 同目录 `player\\` 下的原图缩略图。

用法：python analysis/sc18_player.py
"""
import json
import os
import sys

import cv2
import numpy as np

import sc18_common as C
from paths import DATA_ROOT

OUT = C.ROOT
D = C.CLIPS
TPL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_player_template.html")
SESSION = "matches__007_c93429"
TL, TW = C.TL, C.TW
THUMB_EVERY = 2          # 每 2 帧存一张原图，奇数帧沿用上一张
THUMB_W = 640


def save_jpg(path, img, q=80):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("编码失败")
    buf.tofile(path)      # cv2.imwrite 存不了中文路径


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
    pnp2 = C.load_pnp2()
    p = pnp2[SESSION]
    scale = json.load(open(os.path.join(OUT, "sc18_scale.json"), encoding="utf-8"))
    row = [r for r in scale["chosen"] if r["场次"] == SESSION][0]
    k = float(row["k"])
    ksrc = row["k来源"]
    kn = row["帧数"]
    kheight = row["身高_m"]

    vid = p["video"]
    R, t = np.array(p["R"], float), np.array(p["t"], float)
    norm = make_normalizer(p)
    Cc = -R.T @ t
    Cam = norm(Cc[None, :2])[0].tolist() + [float(Cc[2] + 0.76)]

    cl = C.load_clip(vid)
    J, kpts, scores, frames, fps = cl["J"], cl["kpts"], cl["scores"], cl["frames"], cl["fps"]

    X = ((J.reshape(-1, 3) * k - t) @ R).reshape(J.shape)
    okf = np.isfinite(X[:, 0, 0])
    xy = norm(X[:, :, :2].reshape(-1, 2)).reshape(X.shape[0], X.shape[1], 2)
    X = np.concatenate([xy, X[:, :, 2:]], axis=2) + np.array([0, 0, 0.76])

    pdir = os.path.join(OUT, "player")
    os.makedirs(pdir, exist_ok=True)
    for f in os.listdir(pdir):
        if f.endswith(".jpg"):
            os.remove(os.path.join(pdir, f))

    cap = cv2.VideoCapture(os.path.join(D, "%d.mp4" % vid))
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

    data = {SESSION: {"video": vid, "cam": [round(v, 3) for v in Cam], "k": round(k, 3),
                      "ksrc": ksrc, "kframes": kn, "kheight": kheight,
                      "frames": out_frames}}
    tpl = open(TPL, encoding="utf-8").read()
    line = ('  <div class="k">球台 2.74 × 1.525 m，台面高 <span class="v">0.76</span>，'
            '地面 <span class="v">z=0</span></div>')
    if line not in tpl:
        raise SystemExit("模板里找不到要替换的那一行，先看一眼 _player_template.html")
    tpl = tpl.replace(line, line + (
        '\n  <div class="k">尺度 <span class="v">k=%.3f</span>'
        '（来源：<span class="v">%s</span>，%s 帧；鼻跟×1.07 = %.2f m）</div>'
        % (k, ksrc, kn, kheight)))
    # 帧号原来写成「帧 753 / 共 503」（753 是原片帧号），改成看得懂的写法
    old_fno = ("  document.getElementById('fno').textContent = '帧 ' + cur()[fi].f + "
               "' / 共 ' + cur().length;")
    new_fno = ("  document.getElementById('fno').textContent = '第 ' + (fi + 1) + ' / ' + "
               "cur().length + ' 帧（原片 #' + cur()[fi].f + '）';")
    if old_fno in tpl:
        tpl = tpl.replace(old_fno, new_fno)
    html = tpl.replace("__DATA__", json.dumps(data, ensure_ascii=False)) \
              .replace("__FPS__", "%.3f" % fps)
    html = html.replace('src="frames/" + fr.img', 'src="player/" + fr.img')
    html = html.replace("'frames/' + fr.img", "'player/' + fr.img")
    out_html = os.path.join(OUT, "3D动图.html")
    open(out_html, "w", encoding="utf-8").write(html)

    print("场次 %s（视频 #%d）" % (SESSION, vid))
    print("帧 %d（原片 %d 帧），fps %.2f，k=%.3f（来源：%s，%s 帧）" % (
        len(out_frames), len(X), fps, k, ksrc, kn))
    print("缩略图 %d 张，共 %.1f MB" % (
        len([f for f in os.listdir(pdir) if f.endswith(".jpg")]),
        sum(os.path.getsize(os.path.join(pdir, f)) for f in os.listdir(pdir)) / 1e6))
    print("HTML %.1f MB → %s" % (os.path.getsize(out_html) / 1e6, out_html))
    print("检查：HTML 里还有没有作废的 1.090 ——",
          "有！" if "1.090" in html else "没有")


if __name__ == "__main__":
    main()
