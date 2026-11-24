# -*- coding: utf-8 -*-
"""从「球台可见片段」重新抽清晰帧，替换人物特写帧。

配合 tbl44_scan.py 的扫描结果：对指定场次，在台面可见的帧段内采点，
按清晰度选 top-16 写入 data/<场次>/，并更新 sharp_filter.json。

用法：python analysis/tbl44_rescan.py [场次 ...]
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
LATTE = os.path.normpath(os.path.join(HERE, "..", "_repos", "LATTE-MV", "TableTracker"))
sys.path.insert(0, LATTE)
sys.path.insert(0, HERE)

OUT = DATA_ROOT + "/_wb_044"
STEP = 30
MIN_AREA = 0.05
N_KEEP = 16
MAXW = 1280


def sharpness(im):
    g = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def main():
    os.chdir(LATTE)
    from ultralytics import YOLO
    from process import get_corners, extend_mask

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    yolo = YOLO("models_yolo/yolov8n-seg-finetuned1.pt").to(device)

    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    sfp = os.path.join(OUT, "diag", "sharp_filter.json")
    sharp = json.load(open(sfp, encoding="utf-8"))
    sfm = {r["sk"]: r for r in sharp}

    sessions = sys.argv[1:] or ["students__012_360902", "students__013_318c14",
                                "students__014_5339ba", "students__017_376c93"]
    for sk in sessions:
        vp = (idx.get(sk) or {}).get("video_path")
        if not vp or not os.path.exists(vp):
            print("%-26s 无视频" % sk)
            continue
        cap = cv2.VideoCapture(vp)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cand, cand_loose = [], []
        fi = 0
        while fi < n:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, im = cap.read()
            fi += STEP
            if not ok or im is None:
                continue
            r = yolo(im, verbose=False, conf=0.2)[0]
            cls = r.boxes.cls
            ti = torch.where(cls == 0)[0]
            ok_vis = ok_loose = False
            for i in ti:
                m = r.masks.data[i].squeeze().cpu().detach().numpy()
                a = (m > 0.5).sum() / (m.shape[0] * m.shape[1])
                if not (0.05 <= a <= 0.60):
                    continue
                fy = im.shape[0] / m.shape[0]
                fx = im.shape[1] / m.shape[1]
                mm = extend_mask(m, 0, int(m.sum() / 4500))
                mm = cv2.resize(mm, None, fx=fx, fy=fy, interpolation=cv2.INTER_LINEAR)
                q = get_corners(mm).astype(float)
                if np.any(q <= 0):
                    continue
                ok_loose = True
                cy = q[:, 1].mean() / im.shape[0]
                if not (0.35 <= cy <= 0.95):
                    continue                      # 天花板/顶部误检
                cr = [np.cross(q[(j + 1) % 4] - q[j],
                               q[(j + 2) % 4] - q[(j + 1) % 4]) for j in range(4)]
                if min(cr) * max(cr) <= 0:
                    continue                      # 非凸
                ok_vis = True
                break
            if ok_vis:
                cand.append((fi - STEP, im.copy()))
            elif ok_loose:
                cand_loose.append((fi - STEP, im.copy()))
        cap.release()
        if len(cand) < 8 and cand_loose:          # 严格过滤全灭 → 回退宽松口径
            print("  严格过滤仅 %d 帧，回退宽松口径 %d 帧" % (len(cand), len(cand_loose)))
            cand = cand_loose
        print("%-26s 可见采样帧 %d" % (sk, len(cand)))

        scored = []
        for fno, im in cand:
            h, w = im.shape[:2]
            if w > MAXW:
                s = MAXW / w
                im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            scored.append((fno, im, sharpness(im)))
        scored.sort(key=lambda x: -x[2])
        top = sorted(scored[:N_KEEP], key=lambda x: x[0])
        if not top:
            print("  ⚠ 无可用帧，保留原帧不动")
            continue
        d = os.path.join(OUT, "data", sk)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        keep = []
        for fno, im, s in top:
            fp = os.path.join(d, "f%06d.jpg" % fno)
            cv2.imwrite(fp, im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            keep.append(dict(path=fp.replace("\\", "/"), sharp=round(s, 1)))
        top_s = max(k["sharp"] for k in keep)
        row = dict(sk=sk, dir=d, n_total=len(keep), n_keep=len(keep), n_drop=0,
                   threshold=round(0.45 * top_s, 1), top=round(top_s, 1),
                   med_sharp=None,
                   best=max(keep, key=lambda k: k["sharp"]),
                   keep=keep, drop=[], note="rescan 球台可见段重抽")
        if sk in sfm:
            sfm[sk].update(row)
        else:
            sharp.append(row)
        print("  → 重抽 %d 帧（清晰度 %.0f–%.0f）" % (len(keep), top_s, min(k["sharp"] for k in keep)))

    json.dump(sharp, open(sfp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("sharp_filter.json 已更新")


if __name__ == "__main__":
    main()
