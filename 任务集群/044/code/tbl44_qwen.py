# -*- coding: utf-8 -*-
"""任务-044 路线 J：Qwen3-VL 直接定位球台四角。

为什么试这条（前面 9 条路线的病根）：
  · COCO/MaskRCNN 的 `dining table` 是"餐桌"先验，框必然含桌腿；
  · SAM2 分割质量最好，但它**自己认不出哪块是台面**，必须有人给 prompt；
  · 自训检测器样本量撑不起（12 段素材，验证 260 px）。

Qwen3-VL 是视觉语言模型，给一句话就能指物体，正好补"认出来"这一环。
它支持 Qwen3-VL 的绝对像素坐标 grounding：输出 <|box_start|>(x1,y1),(x2,y2)<|box_end|>。

三种问法都试（不同问法的输出可靠性差别很大，必须实测）：
  ask=box    只要外接框            → 给 SAM2 当 prompt
  ask=corners 直接要台面四角（顺/逆时针）
  ask=points  要四个角的点坐标

用法：
  python analysis/tbl44_qwen.py --model <权重目录> --img <图> [--ask box|corners|points]
  python analysis/tbl44_qwen.py --model ... --all      # 跑全部中值背景
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import cv2
import numpy as np
import torch
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G      # noqa: E402
import tbl44_index as IDX   # noqa: E402

OUT = DATA_ROOT + "/_wb_044"

PROMPTS = {
    "box": (
        "Locate the top playing surface of the table tennis table (the flat colored "
        "surface with white border lines, NOT the legs and NOT the frame). "
        "Output its bounding box as JSON: {\"bbox_2d\": [x1, y1, x2, y2], "
        "\"label\": \"table tennis table top\"}."
    ),
    "corners": (
        "The top playing surface of the table tennis table (the flat surface with "
        "white border lines; exclude the legs, the net posts and the frame) is a "
        "quadrilateral in this image. Output its four corners in clockwise order as "
        "four JSON objects, each {\"point_2d\": [x, y], \"label\": \"corner\"}."
    ),
    "points": (
        "The table tennis table's top playing surface is a quadrilateral in this image. "
        "List the pixel coordinates of its four corners, one per line, in the format "
        "\"x,y\". Do not add any other text."
    ),
}

BOX_RE = re.compile(r"<\|box_start\|>\s*\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?"
                    r"\s*,\s*\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?")
# Qwen3-VL 走 grounding 时**默认输出 JSON**：{"bbox_2d": [x1,y1,x2,y2], "label": "..."}
# 而且这个 bbox_2d 是 **0–1000 归一化**空间，不是绝对像素
# （实测 y2=755 而图高只有 540，直接证明）。
BBOX_JSON_RE = re.compile(
    r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,'
    r'\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]')
# 点也可以用 point_2d：{"point_2d": [x, y], "label": "..."}
PT_JSON_RE = re.compile(r'"point_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]')
PT_RE = re.compile(r"\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?")


def load_model(path, dtype=torch.bfloat16):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    # ★ 不能写死 device_map={"":0}：本机 6 GB 卡在别的任务占了约 2 GB 后，
    #   4.3 GB 的权重搬上 GPU 会直接段错误（连 OOM 报错都没有）。
    #   改成 auto + max_memory，放不下的层自动落到 CPU，稳。
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, dtype=dtype, device_map="auto",
        max_memory={0: "3GiB", "cpu": "10GiB"}, trust_remote_code=True)
    model.eval()
    print("模型加载 %.1fs，GPU 显存 %.1f GB"
          % (time.time() - t0, torch.cuda.memory_allocated() / 1e9), flush=True)
    return proc, model


def ask(proc, model, bgr, prompt, max_new=256):
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    # qwen_vl_utils 只吃路径 / URL / PIL，直接给 numpy 会 AttributeError
    rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": rgb},
        {"type": "text", "text": prompt},
    ]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    imgs, vids = process_vision_info(msgs)
    inputs = proc(text=[text], images=imgs, videos=vids, padding=True,
                  return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    n_in = inputs["input_ids"].shape[1]
    return proc.batch_decode(gen[:, n_in:], skip_special_tokens=True)[0].strip()


def _to_px(v, W, H, norm=None):
    """把模型给的坐标转成像素。norm=None 时自己判断。

    判断规则（按可靠性排序）：
      1) 来自 bbox_2d/point_2d JSON → Qwen 约定 0–1000，按归一化；
      2) 有坐标超过图边 → 一定是归一化；
      3) 否则当作像素（只可能是模型自己算的绝对坐标）。
    """
    v = np.asarray(v, float)
    if norm is None:
        norm = True if _to_px.force_norm else False
        if (v[0::2].max() > W * 1.001) or (v[1::2].max() > H * 1.001):
            norm = True
    if norm:
        v = v.copy()
        v[0::2] = v[0::2] / 1000.0 * W
        v[1::2] = v[1::2] / 1000.0 * H
    return v


_to_px.force_norm = False


def parse_box(txt, W=None, H=None):
    """→ [x1,y1,x2,y2] 像素。优先 bbox_2d JSON，其次 <|box_start|>。"""
    m = BBOX_JSON_RE.findall(txt)
    if m:
        v = [float(x) for x in m[0]]
        _to_px.force_norm = True          # bbox_2d 一律按 0–1000
        try:
            v = _to_px(v, W or 1000, H or 1000)
        finally:
            _to_px.force_norm = False
        return [min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3])]
    m = BOX_RE.findall(txt)
    if not m:
        return None
    v = [float(x) for x in m[0]]
    v = _to_px(v, W or 1920, H or 1080)
    return [min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3])]


def parse_points(txt, n=4, W=None, H=None):
    """从自由文本里抠出 n 个点。优先 point_2d JSON，其次 <|box_start|>，最后裸坐标。"""
    pts = []
    pm = PT_JSON_RE.findall(txt)
    if pm:
        _to_px.force_norm = True
        try:
            for m in pm:
                v = _to_px([float(m[0]), float(m[1])], W or 1000, H or 1000)
                pts.append((v[0], v[1]))
        finally:
            _to_px.force_norm = False
    if len(pts) < n:
        for m in BOX_RE.findall(txt):
            v = [float(x) for x in m]
            pts.append((v[0], v[1]))
    if len(pts) < n:
        for m in PT_RE.findall(txt):
            pts.append((float(m[0]), float(m[1])))
    if len(pts) < n:
        return None
    q = np.array(pts[:n], float)
    if W and H and (q[:, 0].max() > W or q[:, 1].max() > H):
        q = np.stack([q[:, 0] / 1000.0 * W, q[:, 1] / 1000.0 * H], axis=1)
    return q


def quad_score(q, W, H):
    """四角是否像个台面投影（纯几何自检，不依赖人标）。"""
    q = np.asarray(q, float)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        return None
    # 必须在画面附近
    if q[:, 0].min() < -0.15 * W or q[:, 0].max() > 1.15 * W:
        return None
    if q[:, 1].min() < -0.15 * H or q[:, 1].max() > 1.15 * H:
        return None
    L = np.array([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)])
    if L.min() < 0.05 * max(W, H):
        return None
    # 对边比（透视下不该差太离谱）
    r = max(L[0], L[2]) / max(min(L[0], L[2]), 1e-6)
    r2 = max(L[1], L[3]) / max(min(L[1], L[3]), 1e-6)
    if r > 6 or r2 > 6:
        return None
    # 面积
    area = abs(cv2.contourArea(q.astype(np.float32))) / (W * H)
    if not (0.004 < area < 0.9):
        return None
    return dict(area=area, sides=L.tolist(), par=max(r, r2))


def draw(im, q, color=(0, 255, 255), th=2):
    if q is None:
        return im
    cv2.polylines(im, [np.asarray(q, np.int32)], True, color, th)
    for i, p in enumerate(np.asarray(q, np.int32)):
        cv2.circle(im, tuple(p), 3, (0, 0, 255), -1)
        cv2.putText(im, str(i), tuple(p + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    return im


def run_one(proc, model, img_path, asks=("box", "corners", "points"), save=None):
    bgr = G.imread_safe(img_path)
    if bgr is None:
        return None
    H, W = bgr.shape[:2]
    rec = dict(img=img_path, W=W, H=H, results={})
    for a in asks:
        t0 = time.time()
        try:
            txt = ask(proc, model, bgr, PROMPTS[a])
        except Exception as e:
            rec["results"][a] = dict(ok=False, err=str(e)[:160], txt="")
            continue
        dt = time.time() - t0
        r = dict(ok=False, txt=txt, t=round(dt, 1))
        if a == "box":
            b = parse_box(txt, W, H)
            if b is not None:
                r.update(ok=True, box=b)
        else:
            q = parse_points(txt, 4, W, H)
            if q is not None:
                q = IDX.canon(q)
                sc = quad_score(q, W, H)
                if sc is not None:
                    r.update(ok=True, quad=q.tolist(), **sc)
        rec["results"][a] = r
        print("  %-8s %5.1fs %s  %s" % (a, dt, "OK " if r["ok"] else "FAIL",
                                        txt.replace("\n", " ")[:110]), flush=True)
    if save:
        im = bgr.copy()
        for a, col in (("box", (0, 200, 255)), ("corners", (0, 255, 0)), ("points", (255, 0, 255))):
            r = rec["results"].get(a) or {}
            if a == "box" and r.get("ok"):
                b = [int(v) for v in r["box"]]
                cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), col, 2)
            elif r.get("ok") and r.get("quad"):
                draw(im, r["quad"], col, 2)
        G.imwrite_safe(save, im, 94)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--img", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--session", default=None, nargs="*")
    ap.add_argument("--ask", default="box,corners,points")
    ap.add_argument("--save_dir", default=os.path.join(OUT, "diag", "qwen"))
    a = ap.parse_args()
    os.makedirs(a.save_dir, exist_ok=True)
    asks = tuple(a.ask.split(","))
    proc, model = load_model(a.model)

    if a.img:
        run_one(proc, model, a.img, asks,
                save=os.path.join(a.save_dir, os.path.basename(a.img)))
        return

    if not a.all and not a.session:
        print("要 --img / --session / --all")
        return
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    rows = []
    t00 = time.time()
    sks = a.session if a.session else sorted(k for k, v in idx.items() if v.get("corners"))
    for sk in sks:
        p = os.path.join(OUT, "data", G.dir_of(sk), "_medbg.jpg")
        if not os.path.exists(p):
            print("%-26s 无中值背景" % sk)
            continue
        print("\n%s" % sk, flush=True)
        rec = run_one(proc, model, p, asks, save=os.path.join(a.save_dir, G.dir_of(sk) + ".jpg"))
        if rec is None:
            continue
        rec["sk"] = sk
        # 与人标比（仅参考，人标已确认在 fixed 场次可信）
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) *
                       np.array([rec["W"] / v["W"], rec["H"] / v["H"]]))
        Lpx = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        for k, r in rec["results"].items():
            if r.get("ok") and r.get("quad"):
                em = G.corner_err_px(qt, np.asarray(r["quad"], float))[0]
                r["err_px"] = float(em)
                r["err_rel"] = float(em / max(Lpx, 1))
        rows.append(rec)
    json.dump(rows, open(os.path.join(OUT, "diag", "qwen.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n总耗时 %.1f 分钟 → diag/qwen.json" % ((time.time() - t00) / 60))
    # 汇总
    for k in asks:
        ok = [r for r in rows if r["results"].get(k, {}).get("ok")]
        rel = [r["results"][k]["err_rel"] for r in ok if "err_rel" in r["results"][k]]
        print("%-8s 成功 %2d/%2d  相对人标误差中位 %s"
              % (k, len(ok), len(rows),
                 "%.2f%%" % (np.median(rel) * 100) if rel else "-"))


if __name__ == "__main__":
    main()
