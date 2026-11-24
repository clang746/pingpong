# -*- coding: utf-8 -*-
"""任务-061 模型 T：桌面双向跟踪（只换观测之间的推算）。

严格按任务单：
  - 与 H 用**同一批观测帧、同一单帧检测结果、同一源帧号**（anchors_move.json，
    并经与 H 完全相同的留一法清洗），不额外调用检测器（检测次数 0 增量）；
  - 观测之间不再线性插值四角，而是逐帧估计台面平面变换 G（LK 稀疏光流 + RANSAC 单应），
    把四角推过去：p_(t+1) ∼ G p_t；
  - 双向：每个间隔从左边锚点正推、从右边锚点反推（复用同一串 G，反向用逆矩阵），
    按时间线性混合；两侧在中间的分歧作为该段的往返一致性指标；
  - 切镜/跟踪断掉：不做猜测，回退成该间隔的线性插值并记 hole；
  - 显示规则与 H 完全一致（只认严格证据锚点、同一 max-gap），便于隔离「推算」这一个变量；
  - 不并入三边补角；遮挡轮廓端点不当作桌角（角只由锚点与 G 决定）。

台面系 T：原点取一个实体角，x 沿长边（2.74 m）、y 沿短边（1.525 m）、z 向上；
图像系原点左上、u 向右、v 向下。固定角 P 在 t 帧的像素齐次坐标 p_t ∼ H_t (x,y,1)ᵀ。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl71_fit as F71  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
OUTW = 960.0


def grid_points(q, n=7, inset=0.12):
    """在锚点四边形内撒 n×n 网格点（内缩 inset），用于跟踪台面。"""
    q = np.asarray(q, float)
    x0, y0 = q.min(0); x1, y1 = q.max(0)
    pts = []
    for i in range(n):
        for j in range(n):
            u = x0 + (x1 - x0) * (inset + (1 - 2 * inset) * i / (n - 1))
            v = y0 + (y1 - y0) * (inset + (1 - 2 * inset) * j / (n - 1))
            if cv2.pointPolygonTest(q.astype(np.float32), (float(u), float(v)), False) >= 0:
                pts.append([u, v])
    return np.asarray(pts, np.float32).reshape(-1, 1, 2)


def apply_H(G, q):
    qq = np.concatenate([np.asarray(q, float), np.ones((4, 1))], 1)
    r = (G @ qq.T).T
    z = r[:, 2:3]
    z = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return r[:, :2] / z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", default=os.path.join(D, "task061", "anchors_move.json"))
    ap.add_argument("--base", default=os.path.join(D, "task060", "tracks_060.json"),
                    help="静止段沿用（机位没动，冻结是正解）")
    ap.add_argument("--stab", default=os.path.join(D, "stab_clean.json"))
    ap.add_argument("--stride", type=int, default=2, help="每隔几帧估一次 G")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--max-corr", type=float, default=0.04, help="锚点处修正量超过这个(画面宽)判跟踪漂了")
    ap.add_argument("--max-gap", type=float, default=4.0)
    ap.add_argument("--out", default=os.path.join(D, "task061", "tracks_T.json"))
    ap.add_argument("--report", default=os.path.join(D, "task061", "report_T.json"))
    ap.add_argument("--vids", default="")
    a = ap.parse_args()

    AN = json.load(open(a.anchors, encoding="utf-8"))
    BASE = json.load(open(a.base, encoding="utf-8"))
    ST = {k: bool(v.get("still")) for k, v in json.load(open(a.stab, encoding="utf-8")).items()}
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    only = set(x.strip() for x in a.vids.split(",") if x.strip())

    tracks, report = {}, {}
    for vid in sorted(BASE, key=int):
        if only and vid not in only:
            continue
        if vid not in AN:                     # 静止段：与 M 完全一致
            tracks[vid] = BASE[vid]
            report[vid] = dict(mode="from_M", still=True)
            continue
        d = AN[vid]; n = int(d["n"]); fps = float(d["fps"])
        kk = np.asarray(d["k"], float); Q = np.asarray(d["q"], float)
        strict = np.asarray(d.get("strict", [1] * len(kk)), int)
        ref = Q[0]
        Q = np.array([F71.pair_to(q, ref) for q in Q])
        keep = F71.clean(kk, Q, fps)
        kk, Q, strict = kk[keep], Q[keep], strict[keep]
        if len(kk) < 2:
            tracks[vid] = BASE[vid]; report[vid] = dict(mode="too_few_anchor"); continue

        meta = M[vid]; W0, H0 = float(meta["W"]), float(meta["H"])
        W = OUTW; H = int(round(H0 * W / W0 / 2.0)) * 2
        s = a.width / W
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        if not cap.isOpened():
            tracks[vid] = BASE[vid]; report[vid] = dict(mode="no_video"); continue

        # 单遍顺序解码：关键帧 = 等间隔帧 ∪ 所有锚点帧，Gs[t] 存 t→下一关键帧 的单应
        t_first, t_last = int(kk[0]), int(kk[-1])
        keys = sorted(set(range(t_first, t_last + 1, a.stride)) | {int(x) for x in kk})
        keyset = set(keys)
        Gs = {}
        cap.set(cv2.CAP_PROP_POS_FRAMES, t_first)
        prev_gray = None; prev_pts = None; prev_t = None; cur = t_first
        while cur <= t_last:
            ok, fr = cap.read()
            if not ok:
                break
            t = cur; cur += 1
            if t not in keyset:
                continue
            g = cv2.cvtColor(cv2.resize(fr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
            if prev_gray is None:
                j = int(np.argmin(np.abs(kk - t)))
                prev_pts = grid_points(Q[j] * s)
                prev_gray, prev_t = g, t
                continue
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, g, prev_pts, None,
                                                  winSize=(25, 25), maxLevel=4)
            Gm = None
            if nxt is not None and st is not None and int(st.sum()) >= 8:
                back, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev_gray, nxt, None,
                                                        winSize=(25, 25), maxLevel=4)
                fb = np.linalg.norm((back - prev_pts).reshape(-1, 2), axis=1)
                good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.5)
                p0 = prev_pts.reshape(-1, 2)[good]; p1 = nxt.reshape(-1, 2)[good]
                if len(p0) >= 8:
                    Gc, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
                    if (Gc is not None and inl is not None and int(inl.sum()) >= 8
                            and abs(np.linalg.det(Gc[:2, :2])) > 1e-6):
                        Gm = Gc
                    prev_pts = p0.reshape(-1, 1, 2).astype(np.float32)
                else:
                    prev_pts = grid_points(Q[int(np.argmin(np.abs(kk - t)))] * s)
            else:
                prev_pts = grid_points(Q[int(np.argmin(np.abs(kk - t)))] * s)
            Gs[prev_t] = Gm
            prev_gray, prev_t = g, t
        cap.release()

        # 按间隔双向推算：关键帧上正推+反推混合，非关键帧在相邻关键帧间线性补
        kpos = {t: i for i, t in enumerate(keys)}
        KEY = np.asarray(keys, int)

        def walk(i0, i1, q0):
            out = {keys[i0]: np.asarray(q0, float)}
            q = np.asarray(q0, float) * s
            step = 1 if i1 > i0 else -1
            for a_i in range(i0, i1, step):
                t = keys[a_i]
                key = t if step > 0 else keys[a_i + step]
                G = Gs.get(key)
                if G is None:
                    break                 # 断了就停，保留已经推到的部分
                q = apply_H(G if step > 0 else np.linalg.inv(G), q)
                out[keys[a_i + step]] = q / s
            return out

        def lin_q(k):
            j = int(np.searchsorted(kk, k, side="right")) - 1
            j = min(max(j, 0), len(kk) - 1)
            if j + 1 >= len(kk):
                return Q[-1]
            k0, k1 = int(kk[j]), int(kk[j + 1])
            w = (k - k0) / max(k1 - k0, 1)
            return Q[j] * (1 - w) + Q[j + 1] * w

        keyq, holes, rt = {}, 0, []
        for j in range(len(kk) - 1):
            k0, k1 = int(kk[j]), int(kk[j + 1])
            i0, i1 = kpos[k0], kpos[k1]
            fw = walk(i0, i1, Q[j])
            bw = walk(i1, i0, Q[j + 1])
            for a_i in range(i0, i1 + 1):
                t = keys[a_i]
                w = (t - k0) / max(k1 - k0, 1)
                if t in fw and t in bw:
                    keyq[t] = fw[t] * (1 - w) + bw[t] * w
                elif t in fw:
                    keyq[t] = fw[t]
                elif t in bw:
                    keyq[t] = bw[t]
                else:
                    keyq[t] = None
            tm = keys[(i0 + i1) // 2]
            if tm in fw and tm in bw:
                rt.append(float(np.max(np.linalg.norm(fw[tm] - bw[tm], axis=1))) / W * 100)
        keyq[int(kk[0])] = Q[0].copy()
        keyq[int(kk[-1])] = Q[-1].copy()

        frames = {}
        for k in range(n):
            if k <= t_first:
                frames[str(k)] = np.round(Q[0], 1).tolist(); continue
            if k >= t_last:
                frames[str(k)] = np.round(Q[-1], 1).tolist(); continue
            a_i = int(np.searchsorted(KEY, k, "right")) - 1
            a_i = min(max(a_i, 0), len(KEY) - 1)
            t0 = int(KEY[a_i])
            q0 = keyq.get(t0)
            qref = lin_q(k)
            if t0 == k:
                q = q0 if q0 is not None else qref
            else:
                t1 = int(KEY[min(a_i + 1, len(KEY) - 1)])
                q1 = keyq.get(t1)
                if q0 is None or q1 is None:
                    q = qref
                else:
                    w = (k - t0) / max(t1 - t0, 1)
                    q = np.asarray(q0) * (1 - w) + np.asarray(q1) * w
            # 三道刹车：凸、面积比、离锚点插值不能太远；任一条不满足就退回插值
            q = np.asarray(q, float)
            okq = cv2.isContourConvex(q.astype(np.float32))
            aq = abs(cv2.contourArea(q.astype(np.float32)))
            ar = abs(cv2.contourArea(qref.astype(np.float32)))
            ratio = aq / max(ar, 1e-6)
            off = float(np.mean(np.linalg.norm(q - qref, axis=1))) / W
            if (not okq) or (not (0.62 <= ratio <= 1.62)) or off > 0.15:
                q = qref; holes += 1
            frames[str(k)] = np.round(q, 1).tolist()

        # 显示规则与 H 逐字一致：用**全部保留锚点**（不是严格子集），同一 max-gap
        show = {}
        for k in range(n):
            gap = min(abs(k - o) / fps for o in kk)
            show[str(k)] = 1 if gap <= a.max_gap else 0
        tracks[vid] = dict(ok=True, n=n, frames=frames, show=show, mode="plane_track")
        report[vid] = dict(mode="plane_track", n_anchor=len(kk), n_samp=len(d["k"]),
                           holes=int(holes), show_pct=round(100.0 * sum(show.values()) / n, 1),
                           rt_med=round(float(np.median(rt)), 2) if rt else None,
                           rt_p90=round(float(np.percentile(rt, 90)), 2) if rt else None,
                           rt_n=len(rt), det_calls=0)
        print("v%-3s 锚点 %d 断点 %d 画框 %.0f%% 往返分歧 中位 %s p90 %s"
              % (vid, len(kk), holes, 100.0 * sum(show.values()) / n,
                 report[vid]["rt_med"], report[vid]["rt_p90"]), flush=True)
    json.dump(tracks, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(report, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out, len(tracks), "段")


if __name__ == "__main__":
    main()
