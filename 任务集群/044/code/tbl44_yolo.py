# -*- coding: utf-8 -*-
"""任务-044 路线 D：用 Open Images V7 预训练 YOLO 直接检测"乒乓球台"。

为什么试这条
------------
前面纯几何（白线证据）在全局搜索里分不清"台面白线"和"地板/桌沿的亮线"。
但 OIV7 数据集**本身就有 `Table tennis table` 这个类**，YOLOv8s 在这个类上
是真训过的 —— 这是唯一能提供"语义级"定位、又不需要我们自己标注的路子。

用法：拿 bbox 当**粗定位**（要求 ±10% 台长就够），再交给白线精配准。
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import tbl44_geom as G     # noqa: E402
import tbl44_index as IDX  # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
W_PT = os.path.join(OUT, "weights", "yolov8s-oiv7-finetuned.pt")

TABLE_KEYS = ("table tennis table", "ping-pong table", "table_tennis_table")


def pick_table_class(names):
    for k, v in names.items():
        s = str(v).lower().replace("_", " ")
        for t in TABLE_KEYS:
            if t in s:
                return k, v
    return None, None


def first_frame(sk, idx, max_w=1280):
    d = os.path.join(OUT, "data", G.dir_of(sk))
    fs = sorted(glob.glob(os.path.join(d, "f*.jpg")))
    if not fs:
        return None, None
    im = G.imread_safe(fs[0])
    if im is None:
        return None, None
    if im.shape[1] > max_w:
        s = max_w / im.shape[1]
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return im, fs[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--json", default="yolo.json")
    a = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(W_PT)
    cid, cname = pick_table_class(m.names)
    print("类别 id=%s name=%r   (共 %d 类)" % (cid, cname, len(m.names)))
    if cid is None:
        cand = [(k, v) for k, v in m.names.items()
                if "table" in str(v).lower() or "tennis" in str(v).lower()]
        print("没找到乒乓球台类，相关类别：", cand[:20])
        return
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    sks = [a.session] if a.session else sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    print("%-26s %6s %8s  %s" % ("场次", "置信", "台长px", "bbox"))
    for sk in sks:
        im, p = first_frame(sk, idx)
        if im is None:
            continue
        r = m.predict(im, imgsz=a.imgsz, conf=a.conf, verbose=False, classes=[int(cid)],
                      device=0 if __import__("torch").cuda.is_available() else "cpu")[0]
        H, W = im.shape[:2]
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        Lpx = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        bx = None
        if r.boxes is not None and len(r.boxes):
            cf = r.boxes.conf.cpu().numpy()
            xy = r.boxes.xyxy.cpu().numpy()
            j = int(np.argmax(cf))
            bx = (xy[j], float(cf[j]))
        if bx is None:
            print("%-26s %6s %8.0f  %s" % (sk, "-", Lpx, "未检出"))
            rows.append(dict(sk=sk, ok=False, L=Lpx))
            continue
        (x0, y0, x1, y1), cf = bx
        bw, bh = x1 - x0, y1 - y0
        print("%-26s %6.2f %8.0f  [%4.0f,%4.0f,%4.0f,%4.0f] %.0fx%.0f (画面 %.0f%%)"
              % (sk, cf, Lpx, x0, y0, x1, y1, bw, bh, bw * bh / (W * H) * 100))
        rows.append(dict(sk=sk, ok=True, conf=cf, L=Lpx,
                         bbox=[float(x0), float(y0), float(x1), float(y1)],
                         img_W=W, img_H=H, quad_truth=qt.tolist(),
                         frame=p))
        # 画图
        im2 = im.copy()
        cv2.rectangle(im2, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 255), 2)
        cv2.polylines(im2, [qt.astype(np.int32)], True, (0, 0, 255), 2)
        cv2.putText(im2, "%.2f" % cf, (int(x0) + 3, int(y0) + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        os.makedirs(os.path.join(OUT, "diag", "yolo"), exist_ok=True)
        G.imwrite_safe(os.path.join(OUT, "diag", "yolo", G.dir_of(sk) + ".jpg"), im2, 92)
    json.dump(rows, open(os.path.join(OUT, "diag", a.json), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    n = sum(1 for r in rows if r.get("ok"))
    print("\n检出 %d / %d" % (n, len(rows)))


if __name__ == "__main__":
    main()
