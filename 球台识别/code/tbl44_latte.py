# -*- coding: utf-8 -*-
"""LATTE-MV TableTracker 适配器：用老师指定仓库的现成权重出四角候选。

仓库：_repos/LATTE-MV/TableTracker（MIT，权重随仓库自带）：
  · models_yolo/yolov8n-seg-finetuned1.pt  球台/球台底座分割
  · models_corners/best_model.pth          UNet 六点热图（4角+2网交点）
做法：对每场 16 张清晰帧逐帧跑「分割→掩膜粗角→UNet 精化（以掩膜角为先验）」，
跨帧取中位数 → diag/latte.json。LATTE 的坐标精度是粗粒度（UNet 输入 256x128），
作为精化管线的一个新候选喂进去，与千问/人标/036 同台投票。

用法：python analysis/tbl44_latte.py [场次 ...]   # 缺省 = 全部有帧场次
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
sys.path.insert(0, HERE)
import tbl44_geom as G  # noqa: E402


def get_detections_all(img, model, conf=0.10):
    """LATTE get_detections 改版：返回**全部**台面检出（掩膜极值角 + 面积），
    不做挑选——哪张是打球台交给精化管线的白线残差投票裁决。
    掩膜后处理照抄原实现。"""
    import torch
    from process import extend_mask, get_corners
    r = model(img, verbose=False, conf=conf)[0]
    orig = r.orig_img
    cls = r.boxes.cls
    quads = []
    ti = torch.where(cls == 0)[0]
    for i in ti:
        m = r.masks.data[i].squeeze().cpu().detach().numpy()
        area = int((m > 0.5).sum())
        fy = orig.shape[0] / m.shape[0]
        fx = orig.shape[1] / m.shape[1]
        mm = extend_mask(m, 0, int(m.sum() / 4500))
        mm = cv2.resize(mm, None, fx=fx, fy=fy, interpolation=cv2.INTER_LINEAR)
        q = get_corners(mm)
        if np.all(q > 0):
            quads.append(dict(quad=q.astype(float).tolist(), area=area,
                              conf=float(r.boxes.conf[i])))
    return quads


def main():
    os.chdir(LATTE)                       # 他们的权重用相对路径
    import refine_corners as RC
    from refine_corners import refine_corners, load_model as load_unet
    from ultralytics import YOLO

    # 先验距离 50px 对我们的图太紧（UNet 质心常偏 60–120px），放宽到 150px
    def assign_150(centroids, prior_points):
        import numpy as np
        if prior_points is None:
            raise ValueError("prior required")
        assigned = {}
        rest = centroids.tolist()
        for label, prior in prior_points.items():
            if not rest:
                assigned[label] = [np.nan, np.nan]
                continue
            d = [np.linalg.norm(np.array(prior) - np.array(c)) for c in rest]
            i = int(np.argmin(d))
            assigned[label] = rest[i] if d[i] < 150 else [np.nan, np.nan]
            if d[i] < 150:
                del rest[i]
        return assigned
    RC.assign_points_to_table = assign_150

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    unet = load_unet("models_corners/best_model.pth", device)
    yolo = YOLO("models_yolo/yolov8n-seg-finetuned1.pt").to(device)
    print("权重就绪", flush=True)

    sf = {r["sk"]: r for r in json.load(
        open(os.path.join(OUT, "diag", "sharp_filter.json"), encoding="utf-8"))}
    sessions = sys.argv[1:] or sorted(sf.keys())

    out = []
    for sk in sessions:
        keep = sf.get(sk, {}).get("keep", [])
        if not keep:
            continue
        quads = []                          # 全部 (帧,台) 候选
        for k in keep:
            im = cv2.imread(k["path"])
            if im is None:
                continue
            try:
                dets = get_detections_all(im, yolo)
            except Exception:
                continue
            for d in dets:
                q = np.asarray(d["quad"], float)
                if np.any(q <= 0) or not np.all(np.isfinite(q)):
                    continue
                quads.append(q.tolist())
                # UNet 精化（以掩膜角为先验，宽阈值）→ 第二候选
                tl, tr, bl, br = q
                if np.linalg.norm(tr - tl) < 30 or np.linalg.norm(bl - br) < 30:
                    continue
                prior = {"top_left": tl, "top_right": tr,
                         "bottom_left": bl, "bottom_right": br,
                         "top_mid": (tl + tr) / 2, "bottom_mid": (bl + br) / 2}
                x1, x2, y1, y2 = [int(v) for v in
                                  [min(q[:, 0]) - 40, max(q[:, 0]) + 40,
                                   min(q[:, 1]) - 40, max(q[:, 1]) + 40]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(im.shape[1], x2), min(im.shape[0], y2)
                if x2 - x1 < 60 or y2 - y1 < 40:
                    continue
                crop_box = [x1, x2, y1, y2]
                try:
                    r6 = refine_corners(unet, device, im, crop_box, prior)
                except Exception:
                    continue
                uq = r6[:4]
                if np.any(uq <= 0) or not np.all(np.isfinite(uq)):
                    continue
                quads.append(uq.tolist())
        # 去重：IoU>0.85 视为同一台，保留代表（前出现的）
        uniq = []
        for q in quads:
            qq = np.asarray(q, float)
            dup = False
            for u in uniq:
                uu = np.asarray(u["quad"], float)
                if G.quad_iou(uu, qq) > 0.85:
                    dup = True
                    break
            if not dup:
                uniq.append(dict(quad=q, n=1))
            else:
                u["n"] += 1
        uniq.sort(key=lambda u: -u["n"])
        uniq = uniq[:12]
        out.append(dict(sk=sk, n_raw=len(quads),
                        cands=[u["quad"] for u in uniq],
                        votes=[u["n"] for u in uniq]))
        print("%-26s 原始候选 %3d → 去重 %2d  票数 %s"
              % (sk, len(quads), len(uniq), [u["n"] for u in uniq]), flush=True)

    # 合并写回：保留其他场次的既有候选（单场重跑不覆盖全场）
    lp = os.path.join(OUT, "diag", "latte.json")
    try:
        prev = {r["sk"]: r for r in json.load(open(lp, encoding="utf-8"))}
    except Exception:
        prev = {}
    for r in out:
        prev[r["sk"]] = r
    json.dump(list(prev.values()), open(lp, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("→ diag/latte.json（共 %d 场）" % len(prev))


if __name__ == "__main__":
    main()
