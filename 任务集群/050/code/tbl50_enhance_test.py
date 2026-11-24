# -*- coding: utf-8 -*-
"""任务-050 第七轮 第 0 步：验证「白线增强」能不能把不可检测的边救回来。

背景（第六轮结论）
------------------
我们 20 个场次里有 17 场，边缘残差顽固停在 3.7–4.0px，怎么平移缩放都不动；
同时 `hit`（有效边检出率）只有 0.4–0.6。也就是说**一半以上的采样点压根没检到白线**，
那个 3.7px 是噪声底，不是模型误差。所以下一步不该继续调模型，而是先把白线变成"可检测"。

这一步先不训练，只做可量化的对照实验：同一批帧、同一个四角，换三种输入图像，
看边缘检测的 hit 和残差怎么变。

三种输入
--------
1. raw    ：原图灰度（现在的做法）
2. clahe  ：LAB 的 L 通道做 CLAHE（局部对比度）
3. wline  ：白线响应图 —— 白线 = 亮(V高) 且 不彩(S低)，把它单独提出来，
            地板/墙/衣服这些"亮但有色"或"无色但暗"的东西被压掉

判据
----
hit 上去、残差下来 = 增强有效，值得重训；
三种都差不多 = 问题不在对比度，得另找原因（比如分辨率/运动模糊）。

用法：
  python tbl50_enhance_test.py --quads /gemini/data-1/tbl50_kp/quads_kp.json --n 8
"""
import argparse
import json
import os

import cv2
import numpy as np

import tbl44_geom as G

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"


def to_gray_raw(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def to_gray_clahe(bgr, clip=3.0, tile=8):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    return clahe.apply(l)


def to_gray_wline(bgr, v_lo=110, v_hi=240, s_hi=110, blur=3):
    """白线响应：亮度高且饱和度低 → 白/灰；再轻微模糊压噪。

    输出 0–255。地板反光/白墙也会亮，但配合网络的空间上下文能区分；
    这里先只保证"白线不再是灰阶里的弱信号"。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    vf = np.clip((v.astype(np.float32) - v_lo) / max(v_hi - v_lo, 1), 0, 1)
    sf = np.clip(1.0 - s.astype(np.float32) / max(s_hi, 1), 0, 1)
    r = (vf * sf * 255.0).astype(np.uint8)
    if blur:
        r = cv2.GaussianBlur(r, (blur, blur), 0)
    return r


MODES = {
    "raw": to_gray_raw,
    "clahe": to_gray_clahe,
    "wline": to_gray_wline,
}


def measure(gray, quad):
    d, w, diag = G.edge_residuals(gray, quad, search=8.0, step=0.5, n_per_edge=28,
                                  min_contrast=6.0)
    if len(d) == 0:
        return None
    m = w > 0
    if m.sum() < 8:
        return dict(hit=float(m.mean()), med=99.0, n=int(m.sum()))
    dd = np.abs(d[m])
    return dict(hit=float(m.mean()), med=float(np.median(dd)),
                p90=float(np.percentile(dd, 90)), n=int(m.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quads", default="/gemini/data-1/tbl50_kp/quads_kp.json")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_kp/enhance_test.json")
    a = ap.parse_args()
    idx = json.load(open(INDEX, encoding="utf-8"))
    rows = json.load(open(a.quads, encoding="utf-8"))
    out = []
    print("%-26s %-6s | %-18s | %-18s | %-18s" % ("场次", "机位",
                                                  "raw hit/med", "clahe hit/med", "wline hit/med"))
    print("-" * 100)
    for r in rows:
        if not r.get("ok"):
            continue
        sk = r["sk"]
        vp = os.path.join(VIDEOS, "v%s.mp4" % idx[sk].get("ref_video_id"))
        if not os.path.exists(vp):
            continue
        cap = cv2.VideoCapture(vp)
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        s_f = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / float(r.get("W") or 960)
        q_vid = np.asarray(r["quad"], float) * s_f
        picks = np.linspace(int(nfr * 0.08), int(nfr * 0.92), a.n).astype(int)
        acc = {k: [] for k in MODES}
        for t in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, fr = cap.read()
            if not ok:
                continue
            for k, fn in MODES.items():
                g = fn(fr)
                m = measure(g, q_vid)
                if m is not None:
                    acc[k].append(m)
        cap.release()
        if not any(acc.values()):
            continue
        rec = dict(sk=sk, kind=r.get("kind"))
        cells = []
        for k in MODES:
            if not acc[k]:
                rec[k] = None
                cells.append("    -    ")
                continue
            hit = float(np.mean([m["hit"] for m in acc[k]]))
            med = float(np.median([m["med"] for m in acc[k]]))
            rec[k] = dict(hit=hit, med=med,
                          p90=float(np.median([m.get("p90", 99) for m in acc[k]])),
                          n=int(np.sum([m["n"] for m in acc[k]])))
            cells.append("%5.2f / %5.2f" % (hit, med))
        out.append(rec)
        print("%-26s %-6s | %-18s | %-18s | %-18s"
              % (sk[:24], r.get("kind"), cells[0], cells[1], cells[2]), flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    for k in MODES:
        v = [r[k] for r in out if r.get(k)]
        if not v:
            continue
        hits = np.mean([x["hit"] for x in v])
        meds = np.median([x["med"] for x in v])
        good = sum(1 for x in v if x["hit"] >= 0.7)
        print("%-6s 平均 hit %.2f（hit≥0.7 的场次 %d/%d）  残差中位 %.2f px"
              % (k, hits, good, len(v), meds))
    print("ENHANCE_TEST_OK → %s" % a.out)


if __name__ == "__main__":
    main()
