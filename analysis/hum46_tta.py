# -*- coding: utf-8 -*-
"""任务-046：手部输入的 TTA（同帧 5 框推理取共识）+ 逐帧分歧度。

两个模式：

1) crops：在 043 的「居中框」基础上，同一帧生成 5 个框的裁剪：
       v0 原框（= 第 1 步的居中裁法，2.2 × 手包围盒长边、中心 = RTMW 21 点重心、出界反射补）
       v1 框放大 1.15      v2 框缩小 0.85
       v3 中心右移框宽的 8%  v4 中心下移框宽的 8%
   **不做左右翻转**：HaMeR 处理左手本来就是先镜像成右手再推，翻转等于没换。
   命名 `<段>_f%04d_v%d_k%d.jpg`：_f 与 _k 的位置与 043 完全一致（服务器跑批脚本不用改），
   变体号插在中间，靠 `names` 字段回溯。

2) merge：把 5 次推理结果按帧取共识——每帧 5 个 21 点各过 `Mano().ik()` 求整手朝向 R0，
   取到其他 4 个转角之和最小的那个（medoid），把它那一次的 21 点存成共识结果；
   另存逐帧分歧度 spread（5 个朝向到 medoid 的转角中位，度）。

用法：
  python analysis/hum46_tta.py crops --out E:/pingpong_data/_wb_046/crops_tta
  python analysis/hum46_tta.py merge --hamer-dir E:/pingpong_data/_wb_046/hamer_tta_raw \
      --out E:/pingpong_data/_wb_046/hamer_tta --spread E:/pingpong_data/_wb_046/hamer_tta
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")     # hum40_hand（只读 import）
import hum40_hand as H                                  # noqa: E402

NPZ_DIR = r"E:\pingpong_data\_wb_040\npz"
RTMW_DIR = r"E:\pingpong_data\_wb_040\h43"

# (scale, dx, dy)：dx/dy 是「框宽」的倍数，加在中心上
VARIANTS = [(1.00, 0.00, 0.00), (1.15, 0.00, 0.00), (0.85, 0.00, 0.00),
            (1.00, 0.08, 0.00), (1.00, 0.00, 0.08)]


def crop_pad(img, cx, cy, side):
    """以 (cx,cy) 为中心、边长 side 的正方形裁剪，出界用边缘像素反射补齐。"""
    import cv2
    h, w = img.shape[:2]
    half = side / 2.0
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x1 - w), max(0, y1 - h)
    if pl or pt or pr or pb:
        img = cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pl, y0 + pt, x1 + pl, y1 + pt
    return img[y0:y1, x0:x1]


def do_crops(a):
    import cv2
    import hum40_hamer as HM          # source_video（只读 import）
    names = a.segs or sorted(os.path.basename(p)[:-4]
                             for p in glob.glob(os.path.join(NPZ_DIR, "H_hum40_*.npz")))
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name in names:
        d = np.load(os.path.join(NPZ_DIR, name + ".npz"), allow_pickle=True)
        st = json.loads(str(d["settings"]))
        hh, ww = int(st["height"]), int(st["width"])
        focal = float(st.get("focal") or (0.5 * hh / np.tan(np.radians(30))))
        Xc = np.asarray(d["joints_cam"], np.float64)
        uv = H.project_cam(Xc, focal, (hh, ww))
        frames = np.asarray(d["frames"])
        fa = np.linalg.norm(uv[:, H.ELBOWS, :] - uv[:, H.WRISTS, :], axis=-1)
        hand_px = fa * 0.7
        rp = os.path.join(RTMW_DIR, "rtmw_%s.npz" % name)
        pts = conf = None
        if os.path.exists(rp):
            r = np.load(rp, allow_pickle=True)
            pts, conf = np.asarray(r["pts"], float), np.asarray(r["conf"], float)
        video = HM.source_video(int(st.get("video_id")))
        cap = cv2.VideoCapture(video)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        seg_dir = os.path.join(a.out, name)
        os.makedirs(seg_dir, exist_ok=True)
        n = 0
        for t, af in enumerate(frames):
            af = int(af)
            if af < 0 or af >= nf:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, af)
            ok, frame = cap.read()
            if not ok:
                continue
            for k in range(2):
                cx = cy = None
                side = None
                if pts is not None and t < len(pts):
                    p = pts[t, k]
                    c = conf[t, k]
                    m = np.isfinite(p).all(axis=-1) & (c > a.conf)
                    if m.sum() >= 6:
                        P = p[m]
                        cx, cy = float(P[:, 0].mean()), float(P[:, 1].mean())
                        span = float(max(np.ptp(P[:, 0]), np.ptp(P[:, 1])))
                        side = span * a.side_factor
                if cx is None:                       # 兜底：骨架腕 + 前臂尺度（与 043 一致）
                    cx, cy = float(uv[t, H.WRISTS[k], 0]), float(uv[t, H.WRISTS[k], 1])
                    side = float(hand_px[t, k]) * 2.0
                side = float(np.clip(side, a.min_side, a.max_side))
                for v, (sc, dx, dy) in enumerate(VARIANTS):
                    sv = float(np.clip(side * sc, a.min_side, a.max_side))
                    cvx = cx + dx * sv
                    cvy = cy + dy * sv
                    crop = crop_pad(frame, cvx, cvy, sv)
                    if crop.size == 0:
                        continue
                    fn = "%s_f%04d_v%d_k%d.jpg" % (name, t, v, k)
                    cv2.imwrite(os.path.join(seg_dir, fn), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    rows.append({"seg": name, "f": fn, "i": int(t), "k": int(k), "v": int(v),
                                 "abs": af, "cx": round(cvx, 1), "cy": round(cvy, 1),
                                 "side": round(sv, 1)})
                    n += 1
        cap.release()
        print("  %-28s %d 帧 → %d 张（5 变体）" % (name, len(frames), n), flush=True)
    json.dump(rows, open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8"))
    print("TTA_CROPS_OK 共 %d 张，输出 %s" % (len(rows), a.out))


def _ang(A, B):
    c = np.clip((np.trace(A.T @ B) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def do_merge(a):
    import hand43_mano as HM
    mano = HM.Mano()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.spread, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(a.hamer_dir, "hamer_*.npz"))):
        seg = os.path.basename(p)[len("hamer_"):-4]
        d = np.load(p, allow_pickle=True)
        J = np.asarray(d["joints"], float)
        names = [str(x) for x in d["names"]]
        meta = list(d["meta"])
        # 按 (i,k) 收集 5 个变体
        groups = {}
        for j, nm, m in zip(J, names, meta):
            v = int(re.search(r"_v(\d+)_k\d+$", nm).group(1))
            groups.setdefault((int(m["i"]), int(m["k"])), {})[v] = j
        T = max(i for i, _ in groups) + 1 if groups else 0
        spread = np.full((T, 2), np.nan)
        out_J, out_meta, out_names = [], [], []
        n_multi = 0
        for (i, k), vs in sorted(groups.items()):
            items = sorted(vs.items())
            rots, keep = [], []
            for v, j in items:
                if not np.isfinite(j).all():
                    continue
                try:
                    Rs, _ = mano.ik(j)
                    rots.append(Rs[0])
                    keep.append((v, j))
                except Exception:
                    continue
            if not keep:
                continue
            if len(keep) == 1:
                v, j = keep[0]
                out_J.append(j)
                n_multi += 0
            else:
                R = np.stack([r for r in rots])
                cost = [sum(_ang(R[x], R[y]) for y in range(len(R))) for x in range(len(R))]
                b = int(np.argmin(cost))
                v, j = keep[b]
                out_J.append(j)
                spread[i, k] = float(np.median([_ang(R[b], R[y]) for y in range(len(R)) if y != b]))
                n_multi += 1
            out_meta.append({"i": int(i), "k": int(k)})
            out_names.append("%s_f%04d_v%d_k%d" % (seg, i, v, k))
        np.savez_compressed(os.path.join(a.out, "hamer_%s.npz" % seg),
                            joints=np.asarray(out_J, np.float32) if out_J else np.zeros((0, 21, 3), np.float32),
                            meta=np.asarray(out_meta, object) if out_meta else np.zeros((0,)),
                            names=np.asarray(out_names, object) if out_names else np.zeros((0,)))
        np.save(os.path.join(a.spread, "spread_%s.npy" % seg), spread)
        med = np.nanmedian(spread) if np.isfinite(spread).any() else float("nan")
        print("  %-28s 帧 %-4d 共识 %-4d 分歧度中位 %5.1f°" % (seg, T, n_multi, med), flush=True)
    print("TTA_MERGE_OK → %s" % a.out)


def do_v0only(a):
    """从 5 变体的推理结果里只取 v0（= 043 居中框，逐字节同一张图）→ 第 1 步的 hamer_center。

    已验证：TTA 的 v0 裁剪与 hum40_hand43_recrop.py 的居中裁剪逐字节相同（194/194 张 md5 一致），
    而 HaMeR 是逐图独立推理，所以 v0 的推理结果与单独跑一遍完全相同。
    """
    os.makedirs(a.out, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(a.hamer_dir, "hamer_*.npz"))):
        seg = os.path.basename(p)[len("hamer_"):-4]
        d = np.load(p, allow_pickle=True)
        J = np.asarray(d["joints"], float)
        names = [str(x) for x in d["names"]]
        meta = list(d["meta"])
        sel = [n for n, nm in enumerate(names) if re.search(r"_v0_k\d+$", nm)]
        np.savez_compressed(os.path.join(a.out, "hamer_%s.npz" % seg),
                            joints=np.asarray([J[n] for n in sel], np.float32),
                            meta=np.asarray([{"i": int(meta[n]["i"]), "k": int(meta[n]["k"])}
                                             for n in sel], object),
                            names=np.asarray([names[n] for n in sel], object))
        print("  %-28s v0 %d 张" % (seg, len(sel)), flush=True)
    print("V0_ONLY_OK → %s" % a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("crops")
    c.add_argument("--out", required=True)
    c.add_argument("--segs", nargs="*", default=None)
    c.add_argument("--side-factor", type=float, default=2.2)
    c.add_argument("--min-side", type=float, default=48.0)
    c.add_argument("--max-side", type=float, default=420.0)
    c.add_argument("--conf", type=float, default=0.3)
    m = sub.add_parser("merge")
    m.add_argument("--hamer-dir", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--spread", required=True)
    v = sub.add_parser("v0only")
    v.add_argument("--hamer-dir", required=True)
    v.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "crops":
        do_crops(a)
    elif a.mode == "merge":
        do_merge(a)
    else:
        do_v0only(a)


if __name__ == "__main__":
    main()
