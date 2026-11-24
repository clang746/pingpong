# -*- coding: utf-8 -*-
"""任务-050：把 Roboflow 下载的多场馆球台数据转成训练格式（服务器）。

三种来源、两种处理：
1. COCO 带多边形（instance seg 类）→ 多边形栅格化成台面掩膜（TableLeft+TableRight 合并）；
2. png-mask-semantic（0/1 二值 png）→ 直接用；
3. 只有 bbox（school 项目 1201 张）→ **SAM2 伪标签**（box prompt → 最大连通块 →
   凸填充），当弱监督（训练权重 0.5）。

输出（/gemini/data-1/tbl50_rf_prep/<集名>/）：
  imgs/*.jpg、masks/*.png、meta.json（来源/许可/张数/训练权重/重复倍率）
只处理公开数据；我们的画面不在这里面（也不会上传）。

用法（服务器，拿 gpu 锁；bbox 伪标签要 GPU）：
  source /gemini/code/zoo/tbl36/env.sh
  flock -x /gemini/code/zoo/gpu_big.lock /gemini/code/envs/tbl36/bin/python \
      /gemini/code/zoo/tbl50/tbl50_rf_prep.py
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

RF = "/gemini/data-1/tbl50_rf"
OUT = "/gemini/data-1/tbl50_rf_prep"
SAM_CKPT = "/gemini/code/zoo/sam28/weights/sam2.1_hiera_large.pt"
SAM_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
TABLE_KEYS = ("tableleft", "tableright", "table-tennis-table", "table-tennis-seg", "table")


def norm_name(s):
    return s.lower().replace("_", "-")


def is_table_cat(name):
    n = norm_name(name)
    if n in ("net", "ball", "player1", "player2"):
        return False
    return "table" in n


def save_set(setname, items, meta):
    """items: [(img_bgr, mask01, src_name)] → imgs/ + masks/ + meta.json"""
    d = os.path.join(OUT, setname)
    os.makedirs(os.path.join(d, "imgs"), exist_ok=True)
    os.makedirs(os.path.join(d, "masks"), exist_ok=True)
    n = 0
    for img, mk, name in items:
        if mk.sum() < 400:
            continue
        cv2.imwrite(os.path.join(d, "imgs", name + ".jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(os.path.join(d, "masks", name + ".png"), (mk > 0).astype(np.uint8) * 255)
        n += 1
    meta["n"] = n
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), ensure_ascii=False, indent=1)
    print("%-46s %4d 张  weight=%.2f repeat=%d" % (setname, n, meta["weight"], meta["repeat"]),
          flush=True)


def polys_to_mask(seg, H, W):
    mk = np.zeros((H, W), np.uint8)
    if isinstance(seg, list):
        for p in seg:
            if isinstance(p, list) and len(p) >= 6:
                pts = np.asarray(p, np.float64).reshape(-1, 2).round().astype(np.int32)
                cv2.fillPoly(mk, [pts], 1)
    return mk


def coco_poly_set(setname, d, weight, repeat):
    """COCO json 里带 segmentation 的 → 掩膜。"""
    items = []
    for split in ("train", "valid", "test"):
        p = os.path.join(d, split, "_annotations.coco.json")
        if not os.path.exists(p):
            p = glob.glob(os.path.join(d, split, "*.coco.json"))
            p = p[0] if p else None
            if not p:
                continue
        j = json.load(open(p))
        cats = {c["id"]: c["name"] for c in j["categories"]}
        imgs = {i["id"]: i for i in j["images"]}
        per = {}
        for a in j.get("annotations", []):
            if not is_table_cat(cats.get(a["category_id"], "")):
                continue
            if not a.get("segmentation"):
                continue
            per.setdefault(a["image_id"], []).append(a["segmentation"])
        for iid, segs in per.items():
            im = imgs[iid]
            fp = os.path.join(d, split, im["file_name"])
            if not os.path.exists(fp):
                continue
            img = cv2.imread(fp)
            if img is None:
                continue
            H, W = img.shape[:2]
            mk = np.zeros((H, W), np.uint8)
            for s in segs:
                mk |= polys_to_mask(s, H, W)
            items.append((img, mk, "%s_%d" % (split, iid)))
    save_set(setname, items, dict(source=setname, weight=weight, repeat=repeat,
                                  license="见 manifest", note="COCO 多边形"))


def png_mask_set(setname, d, weight, repeat):
    """png-mask-semantic：<img>.rf.xxx_mask.png 与图片同名（去 _mask 后缀）。"""
    items = []
    for mp in glob.glob(os.path.join(d, "**", "*_mask.png"), recursive=True):
        stem = os.path.basename(mp)[:-len("_mask.png")]
        ip = None
        for cand in glob.glob(os.path.join(d, "**", stem + ".*"), recursive=True):
            if cand.lower().endswith((".jpg", ".jpeg", ".png")) and not cand.endswith("_mask.png"):
                ip = cand
                break
        if ip is None:
            continue
        img = cv2.imread(ip)
        mk = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
        if img is None or mk is None:
            continue
        if mk.ndim == 3:
            mk = mk[:, :, 0]
        mk = (mk > 0).astype(np.uint8)
        if mk.shape[:2] != img.shape[:2]:
            mk = cv2.resize(mk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        items.append((img, mk, stem))
    save_set(setname, items, dict(source=setname, weight=weight, repeat=repeat,
                                  license="见 manifest", note="png-mask-semantic"))


def bbox_sam_set(setname, d, weight, repeat):
    """只有 bbox → SAM2 box prompt 伪标签：最大连通块 + 凸填充。"""
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    sam2 = build_sam2(SAM_CFG, SAM_CKPT, device="cuda")
    pred = SAM2ImagePredictor(sam2)
    items = []
    for split in ("train", "valid", "test"):
        p = os.path.join(d, split, "_annotations.coco.json")
        if not os.path.exists(p):
            continue
        j = json.load(open(p))
        cats = {c["id"]: c["name"] for c in j["categories"]}
        imgs = {i["id"]: i for i in j["images"]}
        per = {}
        for a in j.get("annotations", []):
            if is_table_cat(cats.get(a["category_id"], "")):
                per.setdefault(a["image_id"], []).append(a["bbox"])
        for k, (iid, boxes) in enumerate(per.items()):
            im = imgs[iid]
            fp = os.path.join(d, split, im["file_name"])
            img = cv2.imread(fp) if os.path.exists(fp) else None
            if img is None:
                continue
            H, W = img.shape[:2]
            mk_all = np.zeros((H, W), np.uint8)
            pred.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            for b in boxes:
                x0, y0, w, h = b
                ms, sc, _ = pred.predict(box=np.array([x0, y0, x0 + w, y0 + h]),
                                         multimask_output=True)
                best = None
                for m in ms:
                    m = (m > 0.5).astype(np.uint8)
                    n, lab = cv2.connectedComponents(m, connectivity=8)
                    if n <= 1:
                        continue
                    areas = [(int((lab == i).sum()), i) for i in range(1, n)]
                    areas.sort(reverse=True)
                    big = (lab == areas[0][1]).astype(np.uint8)
                    cnts, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
                    fill = cv2.contourArea(hull) / max(float(areas[0][0]), 1.0)
                    if best is None or fill > best[0]:
                        best = (fill, big)
                if best is not None and best[0] > 1.05:      # 凸填充率过低的不要（腿/杂块）
                    mk_all |= best[1]
            if mk_all.sum() > 400:
                items.append((img, mk_all, "%s_%d" % (split, iid)))
            if k % 100 == 0:
                print("   SAM2 %s %d/%d" % (setname, k, len(per)), flush=True)
    save_set(setname, items, dict(source=setname, weight=weight, repeat=repeat,
                                  license="见 manifest", note="bbox+SAM2 伪标签"))


def main():
    os.makedirs(OUT, exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else None
    jobs = [
        ("multimedia88", os.path.join(RF, "multimedia-technology-for-sports__table-tennis-table-bplgp__v1"), 1.0, 8, "poly"),
        ("ray87", os.path.join(RF, "ray-y6jau__tabel-tennis-table__v2"), 1.0, 8, "poly"),
        ("sportai88", os.path.join(RF, "sport-ai-djhle__table-tennis-table-gsyrb__v3"), 1.0, 8, "poly"),
        ("cutlabel40", os.path.join(RF, "tabletenniscutlabledemo__instance-segementation__v2"), 1.0, 8, "poly"),
        ("ytt160", os.path.join(RF, "yolo-table-tennis__tt-seg-img0291__v3"), 1.0, 8, "poly"),
        ("cutseg38", os.path.join(RF, "tabletenniscutlabledemo__segment-table-tennis-table__v2"), 1.0, 8, "png"),
        ("minhos100", os.path.join(RF, "minhos-workspace-kahmz__table-tennis-table-keypoints__v1"), 1.0, 8, "png"),
        ("school1201", os.path.join(RF, "school-pqycw__table-tennis-8hqds__v3"), 0.5, 4, "bboxsam"),
    ]
    for name, d, w, rp, kind in jobs:
        if only and only not in name:
            continue
        print("== " + name, flush=True)
        if kind == "poly":
            coco_poly_set(name, d, w, rp)
        elif kind == "png":
            png_mask_set(name, d, w, rp)
        else:
            bbox_sam_set(name, d, w, rp)
    print("RF_PREP_OK", flush=True)


if __name__ == "__main__":
    main()
