# -*- coding: utf-8 -*-
"""任务-050 第六轮：为「角点热图模型」准备**干净的四角标签**。

为什么换到角点
--------------
前五轮一直在纠结「掩膜」：我们的场次里台面常被球员挡住、白线很弱，掩膜到底该包含
被挡的部分还是只含可见部分，没有唯一答案——训练目标和验收口径因此互相打架。
但下游（044 精配准）真正需要的只是**四个角**。所以直接回归四角，绕开这个定义不清的中间量。

标签来源（只用几何/人工标注，**不从模型掩膜里提**）
---------------------------------------------------
1. **OpenTT 12 场**：`opentt_calib.json` 的标定四角（几何解出来的，err_px 0.95–8.19px）。
   每场固定机位 → 一个四角，配 4.4k 帧。
2. **我们场馆自标注 7 场**（`tbl50_self/set3`）：044 白线级位姿投影出的完整台面四角。
3. **Roboflow 8 个数据集**：人工标注的多边形/掩膜 → 提四角（形状合理性过滤）。

输出 `/gemini/data-1/tbl50_kp/groups.json`：
  [{name, kind, dir, frames:[文件名], quad:[[x,y]*4], weight, repeat, src}]
  四角统一换算到 **960 宽**的图像空间（训练/推理都在这个空间）。

用法：
  /gemini/code/envs/tbl36/bin/python tbl50_kp_prep.py
"""
import glob
import json
import os

import cv2
import numpy as np

OUT = "/gemini/data-1/tbl50_kp"
OPENTT = "/gemini/data-1/tbl50_data"
CALIB = "/gemini/code/zoo/rv49/out/opentt_calib.json"
SELF = "/gemini/data-1/tbl50_self/set3"
RF = "/gemini/data-1/tbl50_rf_prep"
W_TARGET = 960
EPS_LIST = (0.010, 0.014, 0.020, 0.028, 0.038, 0.050, 0.065, 0.085)


def quad_from_mask(mk):
    """掩膜 → 四角（凸包 + approxPolyDP 搜四边形），形状不合理返回 None。"""
    if mk is None or mk.size == 0:
        return None
    if mk.ndim == 3:
        mk = mk[:, :, 0]
    m = (mk > 127).astype(np.uint8)
    if m.sum() < 200:
        return None
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    if peri < 40:
        return None
    best = None
    for eps in EPS_LIST:
        ap = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2)
        if len(ap) != 4 or not cv2.isContourConvex(ap.astype(np.int32)):
            continue
        m2 = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(m2, ap.astype(np.int32), 1)
        inter = float((m2 & m).sum())
        iou = inter / max(float((m2 | m).sum()), 1.0)
        if best is None or iou > best[0]:
            best = (iou, ap.astype(float))
    if best is None or best[0] < 0.80:
        return None
    return canon(best[1])


def canon(q):
    """四角规范化：逆时针 + 从最长边起点开始（训练/推理必须同序）。"""
    q = np.asarray(q, float).reshape(4, 2)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    sides = np.array([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)])
    i0 = int(np.argmax(sides))
    return np.roll(q, -i0, axis=0)


def plausible(q, W, H, check_ar=True):
    """四角合理性：凸、面积占比、（可选的）长宽比。

    长宽比只在「从掩膜提四角」时才查：透视很斜的时候，台面在图像里的长宽比
    能到 4~5（远端短边被压得很短），拿 1.8 那个物理比例去卡会把正常场次误杀
    ——OpenTT 12 场被卡掉 7 场就是这么来的。几何标定出来的四角不需要这一项。
    """
    q = np.asarray(q, float)
    area = abs(cv2.contourArea(q.astype(np.float32))) / float(W * H)
    if not (0.004 < area < 0.75):
        return False, "面积占比 %.3f" % area
    sides = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    L = (sides[0] + sides[2]) / 2.0
    Wd = (sides[1] + sides[3]) / 2.0
    if Wd < 8 or L < 8:
        return False, "边太短"
    ar = L / Wd
    if check_ar and not (1.2 < ar < 6.0):
        return False, "长宽比 %.2f" % ar
    if not cv2.isContourConvex(q.astype(np.int32)):
        return False, "非凸"
    return True, ""


def add_group(groups, name, kind, d, frames, quad, W0, H0, weight, repeat, src,
              check_ar=True):
    q = np.asarray(quad, float) * (W_TARGET / float(W0))
    ok, why = plausible(q, W_TARGET, H0 * W_TARGET / float(W0), check_ar=check_ar)
    if not ok:
        print("  × %-16s 四角不合理：%s" % (name, why), flush=True)
        return
    groups.append(dict(name=name, kind=kind, dir=d, frames=frames,
                       quad=canon(q).tolist(), n=len(frames),
                       weight=float(weight), repeat=int(repeat), src=src))
    print("  ✓ %-16s %-6s %5d 帧  weight %.2f  repeat %d"
          % (name, kind, len(frames), weight, repeat), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    groups = []
    calib = json.load(open(CALIB, encoding="utf-8"))

    # ---------- 1) OpenTT：标定四角 ----------
    print("== OpenTT（几何标定四角）", flush=True)
    for g in sorted(calib):
        d = os.path.join(OPENTT, g)
        if not os.path.isdir(d):
            continue
        npz_p = os.path.join(d, "masks.npz")
        if os.path.exists(npz_p):
            ids = np.load(npz_p)["ids"]
            frames = ["f%07d.jpg" % int(i) for i in ids
                      if os.path.exists(os.path.join(d, "f%07d.jpg" % int(i)))]
        else:
            frames = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(d, "f*.jpg")))]
        if not frames:
            print("  × %-16s 没帧" % g, flush=True)
            continue
        im = cv2.imread(os.path.join(d, frames[0]))
        if im is None:
            continue
        H0, W0 = im.shape[:2]
        # ⚠ 坐标系坑：OpenTT 的标定四角是在**原始视频分辨率 1920x1080** 上解出来的，
        # 但 tbl50_data 里的帧已经缩到 960x540。直接用会让四角全部越界（实测 y 到 658）。
        # 判据：四角超出 960 就按 1920 折算；已经落在 960 内的场次保持不动。
        q_raw = np.asarray(calib[g]["corners"], float)
        if q_raw[:, 0].max() > W_TARGET * 1.02:
            q_raw = q_raw * (W_TARGET / 1920.0)
            scaled = "（1920→960 折算）"
        else:
            scaled = ""
        add_group(groups, g, "fixed", d, frames, q_raw, W_TARGET, H0,
                  weight=1.0, repeat=1,
                  src="opentt_calib err%.2f%s" % (calib[g]["err_px"], scaled),
                  check_ar=False)

    # ---------- 2) 我们场馆自标注（位姿投影） ----------
    print("== 我们场馆自标注（044 位姿投影）", flush=True)
    if os.path.isdir(SELF):
        by_sk = {}
        for p in sorted(glob.glob(os.path.join(SELF, "imgs", "*.jpg"))):
            sk = os.path.basename(p).rsplit("_", 1)[0]
            by_sk.setdefault(sk, []).append(os.path.basename(p))
        for sk, fps in sorted(by_sk.items()):
            quads = []
            for fn in fps:
                mp = os.path.join(SELF, "masks", fn[:-4] + ".png")
                mk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                q = quad_from_mask(mk)
                if q is not None:
                    quads.append(q)
            if len(quads) < 5:
                print("  × %-16s 有效四角太少(%d)" % (sk, len(quads)), flush=True)
                continue
            q = np.median(np.array(quads), axis=0)
            im = cv2.imread(os.path.join(SELF, "imgs", fps[0]))
            H0, W0 = im.shape[:2]
            add_group(groups, sk, "self", SELF, fps, q, W0, H0,
                      weight=1.0, repeat=12, src="self-label(pose)", check_ar=False)

    # ---------- 3) Roboflow：人工标注多边形/掩膜 ----------
    print("== Roboflow（人工标注）", flush=True)
    for d in sorted(glob.glob(os.path.join(RF, "*"))):
        if not os.path.isdir(d):
            continue
        mp = os.path.join(d, "meta.json")
        mt = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
        name = os.path.basename(d)
        if not mt.get("weight"):
            continue
        # 每张图各自一个四角 → 逐张当独立组（多场馆视角就在这里）
        ok_n = 0
        for p in sorted(glob.glob(os.path.join(d, "imgs", "*.jpg"))):
            fn = os.path.basename(p)
            mkp = os.path.join(d, "masks", fn[:-4] + ".png")
            mk = cv2.imread(mkp, cv2.IMREAD_GRAYSCALE) if os.path.exists(mkp) else None
            q = quad_from_mask(mk)
            if q is None:
                continue
            im = cv2.imread(p)
            if im is None:
                continue
            H0, W0 = im.shape[:2]
            qq = q * (W_TARGET / float(W0))
            ok, _ = plausible(qq, W_TARGET, H0 * W_TARGET / float(W0))
            if not ok:
                continue
            groups.append(dict(name="%s/%s" % (name, fn[:-4]), kind="rf", dir=d,
                               frames=[fn], quad=canon(qq).tolist(), n=1,
                               weight=float(mt.get("weight", 0.5)),
                               repeat=int(mt.get("repeat", 1)), src="roboflow"))
            ok_n += 1
        print("  ✓ %-16s %3d 张（图各自四角）" % (name, ok_n), flush=True)

    pj = os.path.join(OUT, "groups.json")
    json.dump(groups, open(pj, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_frame = sum(g["n"] * g["repeat"] for g in groups)
    print()
    print("KP_PREP_OK 组 %d，等效样本 %d → %s" % (len(groups), n_frame, pj))


if __name__ == "__main__":
    main()
