# -*- coding: utf-8 -*-
"""任务-014 第 7、8 步：动镜头场次先找「人点的那一帧」（锚帧），再从锚帧逐帧跟住四角。

第 7 步（--anchor）
  人是在 25 帧中位数合成的背景帧上点的四角。镜头在动时这张图是糊的，
  不对应任何一个真实时刻。所以要找出哪一帧和它最像，把四角搬过去当跟踪起点。
  做法：每 0.5 秒取一帧，缩到长边 960，和背景帧做 SIFT 匹配（Lowe 0.75），
        RANSAC 单应（阈值 4 px），内点最多的一帧当锚帧。
  掩膜：背景帧只留「球台四边形外扩 25%」那块；视频帧挖掉人
        （人框来自 <work_dir>\\<基名>_persons.npz，键 kp_<id>/sc_<id>/fr_<id>，
         分数 >0.3 的关节取外接框，再外扩 15%）。

第 8 步（--track）
  球台是平面，同一平面在两帧之间满足一个单应。不和上一帧配、而是和「关键帧」配，
  误差就不会一帧一帧地累积：
    - 从锚帧往前、往后两个方向走，每隔 round(fps/10) 帧处理一帧（约 10 帧/秒）；
    - 组员标注拍前后各 1 秒逐帧处理（labels.t_sec, deleted_at IS NULL）；
    - 内点 <40 或四角相对关键帧移动超过 1/4 画面宽 → 把上一个好帧升为新关键帧；
    - 内点 <15 → 标「断」；
    - 漂移自检：每 20 个关键帧，拿该帧直接和锚帧配一次，比较链乘与直接配的差。

输出：
  _wb_014\\锚帧\\<场次>_<帧号>.jpg
  _wb_014\\anchor.json
  _wb_014\\track\\<场次>__<vid>.npz
    键：frames, corners(N,4,2 原图像素), inliers, verdict, aspect_dev, pnp_err,
        n_out, keyframe
  _wb_014\\track_summary.json

用法：
  python analysis/tbl2_track.py --anchor
  python analysis/tbl2_track.py --anchor --session matches__004_17961f
  python analysis/tbl2_track.py --track
  python analysis/tbl2_track.py --track --session matches__007_c93429
"""
import argparse
import glob
import json
import os
import sqlite3
import sys
import time

import cv2
import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_io import open_video  # noqa: E402
from tbl2_check import check    # noqa: E402
from pnp_long_edge import ring  # noqa: E402
import table_detect as TD       # noqa: E402

DB = os.environ.get("PINGPONG_DB", DATA_ROOT + "/platform\pingpong.db")
BG = os.path.join(os.path.dirname(DB), "table_bg")
OUT = DATA_ROOT + "/_wb_014"
LONG = 960                 # 匹配统一缩到长边 960
ANCHOR_JSON = os.path.join(OUT, "anchor.json")

# 任务单写死的 8 个动镜头场次（参考视频 id）
MOTION = [("school_team__closeup", 29), ("students__011_d51e49", 90),
          ("matches__004_17961f", 68), ("students__010_95227e", 89),
          ("students__005_c18390", 84), ("students__013_318c14", 92),
          ("students__001_d2287b", 80), ("students__009_aa5f3f", 88)]
CONTROL = ("matches__007_c93429", 7)     # 对照组：固定机位，只跑开头 30 秒


def imread_u(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), 1)


def video_row(vid):
    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    r = con.execute("SELECT session_key, stored_path, work_dir, fps, n_frames,"
                    " width, height FROM videos WHERE id=?", (vid,)).fetchone()
    con.close()
    if not r:
        raise SystemExit("库里没有视频 %d" % vid)
    return dict(session_key=r[0], path=r[1], work_dir=r[2], fps=r[3] or 30.0,
                n_frames=r[4], W=r[5], H=r[6])


def calib_of(sk):
    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    r = con.execute("SELECT corners, ref_video_id FROM table_calib WHERE session_key=?",
                    (sk,)).fetchone()
    con.close()
    if not r:
        raise SystemExit("库里没有 %s 的四角" % sk)
    return np.asarray(json.loads(r[0]), float).reshape(4, 2), r[1]


def labels_of(vid):
    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    rows = con.execute("SELECT t_sec FROM labels WHERE video_id=? AND deleted_at IS NULL"
                       " ORDER BY t_sec", (vid,)).fetchall()
    con.close()
    return [float(r[0]) for r in rows]


# ---------------------------------------------------------------- 人框
def load_persons(work_dir):
    if not work_dir or not os.path.isdir(work_dir):
        return None
    fs = glob.glob(os.path.join(work_dir, "*_persons.npz"))
    if not fs:
        return None
    z = np.load(fs[0], allow_pickle=True)
    tracks = []
    for k in z.files:
        if not k.startswith("kp_"):
            continue
        tid = k[3:]
        try:
            tracks.append(dict(kp=z["kp_" + tid], sc=z["sc_" + tid], fr=z["fr_" + tid]))
        except KeyError:
            continue
    return tracks


def person_boxes(tracks, frame, shape, thr=0.3, grow=0.15):
    """该帧上所有人（分数 >0.3 的关节外接框，外扩 15%）。→ [(x0,y0,x1,y1)]"""
    if not tracks:
        return []
    h, w = shape[:2]
    out = []
    for t in tracks:
        fr = t["fr"]
        i = int(np.argmin(np.abs(fr - frame)))
        if abs(int(fr[i]) - frame) > 8:        # 离得太远，这一帧没人
            continue
        kp, sc = t["kp"][i], t["sc"][i]
        m = sc > thr
        if m.sum() < 4:
            continue
        p = kp[m]
        x0, y0 = p.min(axis=0)
        x1, y1 = p.max(axis=0)
        bw, bh = x1 - x0, y1 - y0
        x0 = max(0, int(x0 - grow * bw))
        y0 = max(0, int(y0 - grow * bh))
        x1 = min(w - 1, int(x1 + grow * bw))
        y1 = min(h - 1, int(y1 + grow * bh))
        if x1 > x0 and y1 > y0:
            out.append((x0, y0, x1, y1))
    return out


def quad_mask(shape, corners, expand=0.25):
    """球台四边形外扩 25% 的内部。→ uint8 掩膜"""
    h, w = shape[:2]
    c = np.asarray(corners, float)
    ctr = c.mean(axis=0)
    c = ctr + (c - ctr) * (1 + expand)
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, c.astype(np.int32), 255)
    return m


def keep_mask(shape, boxes, dilate=0):
    """整张 255，挖掉人框。"""
    h, w = shape[:2]
    m = np.full((h, w), 255, np.uint8)
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(m, (x0, y0), (x1, y1), 0, -1)
    if dilate and boxes:
        m = cv2.erode(m, np.ones((dilate, dilate), np.uint8))
    return m


# ---------------------------------------------------------------- SIFT
_SIFT = None


def sift():
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=3000)
    return _SIFT


def feats(gray, mask=None):
    kp, des = sift().detectAndCompute(gray, mask)
    if des is None or len(kp) < 8:
        return np.zeros((0, 2), np.float32), None
    return np.float32([k.pt for k in kp]), des


def match_H(pa, da, pb, db, ratio=0.75, ransac=4.0):
    """A→B 的单应。→ (H, 内点数, 匹配数)"""
    if da is None or db is None or len(pa) < 8 or len(pb) < 8:
        return None, 0, 0
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < 8:
        return None, 0, len(good)
    src = np.float32([pa[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([pb[m.trainIdx] for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac)
    if H is None:
        return None, 0, len(good)
    return H, int(mask.sum()), len(good)


def apply_H(H, pts):
    p = np.asarray(pts, float).reshape(-1, 1, 2).astype(np.float32)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def n_outside(q, W, H, margin=2):
    q = np.asarray(q, float)
    return int(((q[:, 0] < margin) | (q[:, 0] > W - 1 - margin) |
                (q[:, 1] < margin) | (q[:, 1] > H - 1 - margin)).sum())


def draw_frame(img, q, txt=""):
    vis = img.copy()
    if q is not None:
        q = np.asarray(q, float)
        if np.isfinite(q).all():          # 断帧的角点是 NaN，跳过不画
            pts = q.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], True, (0, 0, 255), 3)
            for i, (x, y) in enumerate(q):
                cv2.drawMarker(vis, (int(x), int(y)), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
                cv2.putText(vis, str(i), (int(x) + 5, int(y) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        elif txt:
            txt = txt + "（角点无效，没画框）"
    if txt:
        cv2.putText(vis, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(vis, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return vis


# ---------------------------------------------------------------- 第 7 步
# 标定页的「F 换真实帧」来回切的是这 5 张（table_ui.html 里的 ALT_AT）。
# 镜头动得厉害的场次背景帧糊成一片，四角多半是点在这 5 张中的一张上，
# 而库里没记是哪张 —— 所以锚帧搜索必须把它们一起当候选。
ALT_AT = [0.10, 0.28, 0.46, 0.64, 0.82]


def edge_score(img, q, band=4):
    """四角四条边贴不贴图像里的台边：沿边采样，取法向 ±band 内梯度幅值的均值。
    同一段视频里各帧互相比较用（不用跨视频比）。"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3),
                        cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    h, w = mag.shape
    q = np.asarray(q, float)
    vals = []
    for i in range(4):
        p, r = q[i], q[(i + 1) % 4]
        n = max(12, int(np.linalg.norm(r - p) / 12))
        d = (r - p) / max(float(np.linalg.norm(r - p)), 1e-6)
        nv = np.array([-d[1], d[0]])
        for t in np.linspace(0.05, 0.95, n):
            b = p + (r - p) * t
            best = 0.0
            for k in range(-band, band + 1):
                xi, yi = int(round(b[0] + nv[0] * k)), int(round(b[1] + nv[1] * k))
                if 0 <= xi < w and 0 <= yi < h:
                    best = max(best, float(mag[yi, xi]))
            vals.append(best)
    return float(np.mean(vals)) if vals else 0.0


def shift_search(img, q, rad=12, step=3):
    """四角整体平移多少最贴边。→ (dx, dy, 最好分数)。用来判断这张帧是不是点角的那张。"""
    best = (0, 0, edge_score(img, q))
    for dx in range(-rad, rad + 1, step):
        for dy in range(-rad, rad + 1, step):
            s = edge_score(img, np.asarray(q) + [dx, dy])
            if s > best[2]:
                best = (dx, dy, s)
    return best


def grab(cap, f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
    ok, fr = cap.read()
    return fr if ok else None


def find_anchor(sk, vid, bg_vid=None, save=True, verbose=True, do_sift=True):
    """找「人点四角的那一帧」。

    两条路都走，再择优：
      A. 任务单写的：拿背景帧和每 0.5 秒一帧做 SIFT + RANSAC，内点最多的一帧当锚帧
         （背景帧清楚时有效，比如 school_team__closeup）；
      B. 备选：背景帧 + 标定页那 5 张备用真实帧（10/28/46/64/82%），
         比「四角贴不贴台边」（edge_score），最贴的那张就是人点角的那张
         （背景帧糊掉的 7 个场次只能靠这条）。
    A 的内点 ≥15 且它的边贴合度不低于 B 的 80% 时用 A，否则用 B。
    """
    info = video_row(vid)
    corners, ref_vid = calib_of(sk)
    bg_vid = bg_vid or ref_vid
    bgp = os.path.join(BG, "%d.jpg" % bg_vid)
    bg = imread_u(bgp)
    cap = open_video(info["path"])
    if not cap.isOpened():
        return dict(session_key=sk, vid=vid, ok=False, why="打不开视频")
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or int(info["n_frames"] or 0)
    t0 = time.time()
    res = dict(session_key=sk, vid=vid, bg_vid=bg_vid, n_frames=nf,
               bg_corners=corners.tolist())

    # ---- A. 背景帧 SIFT ----
    a_best = dict(inliers=-1)
    if do_sift and bg is not None:
        bh, bw = bg.shape[:2]
        sb = LONG / float(max(bw, bh))
        bg_s = cv2.resize(bg, (int(round(bw * sb)), int(round(bh * sb))),
                          interpolation=cv2.INTER_AREA)
        cs = corners * sb
        mask_bg = quad_mask(bg_s.shape, cs, 0.25)
        pb, db = feats(cv2.cvtColor(bg_s, cv2.COLOR_BGR2GRAY), mask_bg)
        tracks = load_persons(info["work_dir"])
        step = max(1, int(round(info["fps"] / 2.0)))
        for f in range(0, max(1, nf - 1), step):
            fr = grab(cap, f)
            if fr is None:
                continue
            h, w = fr.shape[:2]
            sf = LONG / float(max(w, h))
            fs = cv2.resize(fr, (int(round(w * sf)), int(round(h * sf))),
                            interpolation=cv2.INTER_AREA)
            boxes = [(int(x0 * sf), int(y0 * sf), int(x2 * sf), int(y2 * sf))
                     for x0, y0, x2, y2 in person_boxes(tracks, f, fr.shape)]
            m = keep_mask(fs.shape, boxes, dilate=9) if boxes else None
            pf, df = feats(cv2.cvtColor(fs, cv2.COLOR_BGR2GRAY), m)
            H, inl, nm = match_H(pb, db, pf, df, ratio=0.75)
            if H is None:
                continue
            q = apply_H(H, cs) / sf
            if inl > a_best["inliers"]:
                a_best = dict(inliers=int(inl), n_match=int(nm), frame=int(f),
                              corners=q.tolist(), n_kp=[len(pb), len(pf)])
        if a_best["inliers"] >= 0 and "corners" in a_best:
            fr = grab(cap, a_best["frame"])
            if fr is not None:
                a_best["edge"] = edge_score(fr, a_best["corners"])
    res["sift"] = {k: v for k, v in a_best.items() if k != "corners"}

    # ---- B. 背景帧 + 5 张备用帧，比「四角贴不贴台边」 ----
    cands = []
    if bg is not None:
        cands.append(dict(kind="bg", frac=0.0, frame=0, img=bg, q=corners))
    for a in ALT_AT:
        f = int(round((nf - 1) * a))
        fr = grab(cap, f)
        if fr is None:
            continue
        q = corners * np.array([fr.shape[1] / max(bg.shape[1], 1) if bg is not None else 1.0,
                                fr.shape[0] / max(bg.shape[0], 1) if bg is not None else 1.0])
        cands.append(dict(kind="alt", frac=a, frame=f, img=fr, q=q))
    for c in cands:
        c["edge"] = edge_score(c["img"], c["q"])
        # 白边分：四条边压在白线上的比例（球台必有 2cm 白线）
        c["white"] = TD._white_border_score(c["img"], c["q"])
        # 边外反差：边外一窄条和台面内部的 Lab 差，取最小那条（专治框住了人/地板）
        c["contrast"] = TD.edge_contrast(c["img"], c["q"])[0]
    if cands:
        emax = max(c["edge"] for c in cands) or 1.0
        cmax = max(c["contrast"] for c in cands) or 1.0
        for c in cands:
            c["score"] = (0.5 * c["edge"] / emax + 0.3 * min(c["white"], 1.0)
                          + 0.2 * c["contrast"] / cmax)
        cands.sort(key=lambda c: -c["score"])
    b_best = cands[0] if cands else None

    # ---- 择优 ----
    use_sift = False
    if a_best.get("inliers", -1) >= 15:
        use_sift = b_best is None or a_best.get("edge", 0) >= 0.8 * b_best["edge"]

    if use_sift:
        chosen = dict(kind="sift", frame=a_best["frame"], q=np.asarray(a_best["corners"]),
                      edge=a_best.get("edge", 0), white=0.0, contrast=0.0, score=0.0,
                      img=grab(cap, a_best["frame"]))
        res["method"] = "sift"
        res["inliers"] = a_best["inliers"]
    elif b_best is not None:
        chosen = dict(kind="alt" if b_best["kind"] == "alt" else "bg",
                      frame=b_best["frame"], q=b_best["q"], edge=b_best["edge"],
                      white=b_best["white"], contrast=b_best["contrast"],
                      score=b_best["score"], img=b_best["img"])
        res["method"] = b_best["kind"]
        res["inliers"] = a_best.get("inliers", -1)
    else:
        cap.release()
        return dict(session_key=sk, vid=vid, ok=False, why="没有可用候选帧")
    cap.release()

    q = np.asarray(chosen["q"], float)
    W, H = chosen["img"].shape[1], chosen["img"].shape[0]
    c = check(q, W, H)
    dx, dy, sc_best = shift_search(chosen["img"], q)
    res.update(ok=True, frame=int(chosen["frame"]), corners=q.tolist(), W=W, H=H,
               verdict=c["verdict"], dev=c["dev"], err=c["err"], a=c["a"],
               edge=float(chosen["edge"]), edge_best=float(sc_best),
               white=float(chosen["white"]), contrast=float(chosen["contrast"]),
               score=float(chosen["score"]), shift=[int(dx), int(dy)],
               margin=float(chosen["score"] / max(cands[1]["score"], 1e-6))
               if len(cands) > 1 else None,
               candidates=[dict(kind=x["kind"], frac=x["frac"], frame=x["frame"],
                                edge=round(x["edge"], 1), white=round(x["white"], 2),
                                contrast=round(x["contrast"], 1),
                                score=round(x["score"], 3)) for x in cands],
               sec=round(time.time() - t0, 1))
    if save:
        os.makedirs(os.path.join(OUT, "锚帧"), exist_ok=True)
        vis = draw_frame(chosen["img"], q, "%s vid%d frame %d  %s  %s" % (
            sk, vid, chosen["frame"], res["method"], c["verdict"]))
        p = os.path.join(OUT, "锚帧", "%s__%d_%d.jpg" % (sk, vid, chosen["frame"]))
        cv2.imencode(".jpg", vis)[1].tofile(p)
        res["img"] = p
    if verbose:
        print("%-22s vid %-3d 方式 %-4s 帧 %-5d 内点 %-4s 边 %.0f 白边 %.2f 反差 %.0f "
              "合成分 %.2f(次优 %.2f) 平移(%+d,%+d)  %s  %.1fs" % (
                  sk, vid, res["method"], res["frame"], res["inliers"],
                  res["edge"], res["white"], res["contrast"], res["score"],
                  cands[1]["score"] if len(cands) > 1 else -1, dx, dy,
                  c["verdict"], res["sec"]))
    return res


# ---------------------------------------------------------------- 第 8 步
def track_video(sk, vid, anchor, max_frames=None, use_person_mask=False, verbose=True):
    """从锚帧出发，往前、往后逐帧跟住四角。→ dict（并写 npz）"""
    info = video_row(vid)
    corners, _ = calib_of(sk)
    fps = float(info["fps"])
    t_start = time.time()
    cap = open_video(info["path"])
    if not cap.isOpened():
        return dict(session_key=sk, vid=vid, ok=False, why="打不开视频")
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or int(info["n_frames"] or 0)
    if max_frames:
        nf = min(nf, int(max_frames))
    a0 = int(anchor["frame"])
    tracks = load_persons(info["work_dir"]) if use_person_mask else None

    # 统一在「长边 960」的空间里算，最后除回原图像素
    cap.set(cv2.CAP_PROP_POS_FRAMES, a0)
    ok, fr0 = cap.read()
    if not ok:
        cap.release()
        return dict(session_key=sk, vid=vid, ok=False, why="读不出锚帧")
    H0, W0 = fr0.shape[:2]
    s = LONG / float(max(W0, H0))
    q_anchor_s = np.asarray(anchor["corners"], float) * s

    def scan(f0, f1, want):
        """顺序解码 f0..f1，只对 want 里的帧产出 —— 比逐帧 seek 快十几倍
        （实测 seek+read 120 ms/帧，顺序读 6.7 ms/帧）。"""
        cap2 = open_video(info["path"])
        cap2.set(cv2.CAP_PROP_POS_FRAMES, f0)
        f = f0
        while f <= f1:
            ok2, fr = cap2.read()
            if not ok2:
                break
            if f in want:
                yield f, fr
            f += 1
        cap2.release()

    def feat_of(f, fr):
        """帧号 + 图 → 长边 960 空间里的 SIFT。--mask 时挖掉人。"""
        h, w = fr.shape[:2]
        fs = cv2.resize(fr, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        m = None
        if use_person_mask:
            boxes = [(int(x * s), int(y * s), int(x2 * s), int(y2 * s))
                     for x0, y0, x2, y2 in person_boxes(tracks, f, fr.shape)]
            if boxes:
                m = keep_mask(fs.shape, boxes, dilate=9)
        return feats(cv2.cvtColor(fs, cv2.COLOR_BGR2GRAY), m)

    # 锚帧特征 + 链的起点
    pf0, df0 = feat_of(a0, fr0)
    cap.release()
    state = dict(p_anchor=pf0, d_anchor=df0, p_kf=pf0, d_kf=df0,
                 H_a2kf=np.eye(3, dtype=np.float64))

    # 要处理的帧：10 帧/秒的网格 + 标注拍前后各 1 秒（逐帧）
    step = max(1, int(round(fps / 10.0)))
    grid = set(range(0, nf, step))
    grid.add(a0)
    labels = labels_of(vid)
    lab_frames = set()
    for t in labels:
        f0 = int(round((t - 1.0) * fps))
        f1 = int(round((t + 1.0) * fps))
        for f in range(max(0, f0), min(nf - 1, f1) + 1):
            lab_frames.add(f)
    todo = sorted(grid | lab_frames)

    res = dict(frame=[], corners=[], inliers=[], verdict=[], dev=[], err=[],
               n_out=[], kf=[], lab=[])
    drift = []
    last_good = None
    kf_count = 0

    def process(f, p, d):
        nonlocal last_good, kf_count
        H, inl, nm = match_H(state["p_kf"], state["d_kf"], p, d)
        if H is None:
            res["frame"].append(int(f)); res["corners"].append([np.nan] * 8)
            res["inliers"].append(0); res["verdict"].append("断")
            res["dev"].append(np.nan); res["err"].append(np.nan)
            res["n_out"].append(-1); res["kf"].append(kf_count)
            res["lab"].append(int(f in lab_frames))
            last_good = None
            return
        Ha2c = H @ state["H_a2kf"]
        q_s = apply_H(Ha2c, q_anchor_s)
        q = q_s / s
        c = check(q, W0, H0)
        moved = float(np.max(np.linalg.norm(q_s - apply_H(state["H_a2kf"], q_anchor_s), axis=1)))
        no = n_outside(q, W0, H0)
        v = "断" if inl < 15 else c["verdict"]
        res["frame"].append(int(f)); res["corners"].append(q.ravel().tolist())
        res["inliers"].append(int(inl)); res["verdict"].append(v)
        res["dev"].append(c["dev"] if c["dev"] is not None else np.nan)
        res["err"].append(c["err"] if c["err"] is not None else np.nan)
        res["n_out"].append(no); res["kf"].append(kf_count)
        res["lab"].append(int(f in lab_frames))

        if inl >= 15:
            last_good = dict(f=f, p=p, d=d, Ha2c=Ha2c)
        # 漂移自检：每 20 个关键帧直接和锚帧配一次（链没离开锚帧时不算，恒 0 无意义）
        if kf_count and kf_count % 20 == 0 and f != a0:
            Hd, inld, _ = match_H(state["p_anchor"], state["d_anchor"], p, d)
            if Hd is not None and inld >= 40:
                qd = apply_H(Hd, q_anchor_s) / s
                drift.append(float(np.median(np.linalg.norm(qd - q, axis=1))))
        # 关键帧升级
        if (inl < 40 or moved > 0.25 * W0 * s) and last_good is not None and last_good["f"] != f:
            state["p_kf"], state["d_kf"] = last_good["p"], last_good["d"]
            state["H_a2kf"] = last_good["Ha2c"]
            kf_count += 1
        elif inl < 15:
            # 断了：把当前帧（如果配得上一点）当新关键帧，重新起链
            state["p_kf"], state["d_kf"] = p, d
            state["H_a2kf"] = Ha2c
            kf_count += 1

    # 往前
    fwd = set(f for f in todo if f >= a0)
    for f, fr in scan(a0, nf - 1, fwd):
        p, d = feat_of(f, fr)
        process(f, p, d)
    # 往回：顺序解码、把特征暂存下来，再逆序处理（链的方向必须是从锚帧往回）
    state.update(p_kf=pf0, d_kf=df0, H_a2kf=np.eye(3, dtype=np.float64))
    kf_count = 0
    bwd = set(f for f in todo if f < a0)
    if bwd:
        buf = []
        for f, fr in scan(0, a0 - 1, bwd):
            buf.append((f,) + feat_of(f, fr))
        for f, p, d in reversed(buf):
            process(f, p, d)

    order = np.argsort(res["frame"])
    arr = {k: (np.asarray(v)[order] if k != "corners" else np.asarray(v, float)[order])
           for k, v in res.items()}
    os.makedirs(os.path.join(OUT, "track"), exist_ok=True)
    p_out = os.path.join(OUT, "track", "%s__%d.npz" % (sk, vid))
    np.savez_compressed(
        p_out, frames=arr["frame"].astype(np.int32),
        corners=arr["corners"].reshape(-1, 4, 2).astype(np.float32),
        inliers=arr["inliers"].astype(np.int32),
        verdict=arr["verdict"].astype("U4"),
        aspect_dev=arr["dev"].astype(np.float32),
        pnp_err=arr["err"].astype(np.float32),
        n_out=arr["n_out"].astype(np.int32),
        keyframe=arr["kf"].astype(np.int32))

    v = arr["verdict"]
    okv = v == "过"
    summary = dict(session_key=sk, vid=vid, anchor_frame=a0,
                   anchor_inliers=int(anchor["inliers"]), n=len(v),
                   n_pass=int(okv.sum()), n_fail=int((v == "不过").sum()),
                   n_break=int((v == "断").sum()), n_unknown=int((v == "说不准").sum()),
                   n_out_frames=int((arr["n_out"] > 0).sum()),
                   pass_ratio=float(okv.mean()) if len(v) else 0.0,
                   pass_ratio_inframe=float(okv[arr["n_out"] == 0].mean())
                   if (arr["n_out"] == 0).any() else 0.0,
                   n_inframe=int((arr["n_out"] == 0).sum()),
                   lab_n=int(arr["lab"].sum()),
                   lab_pass=float(okv[arr["lab"] == 1].mean()) if (arr["lab"] == 1).any() else None,
                   drift_median=float(np.median(drift)) if drift else None,
                   drift_p95=float(np.percentile(drift, 95)) if drift else None,
                   drift_n=len(drift), npz=p_out,
                   sec=None)
    if verbose:
        print("%-24s vid %-3d %4d 帧 过 %.0f%% 不过 %d 断 %d 出画 %d 漂移中位 %s  用时 %.1f 分" % (
            sk, vid, summary["n"], 100 * summary["pass_ratio"], summary["n_fail"],
            summary["n_break"], summary["n_out_frames"],
            "—" if summary["drift_median"] is None else "%.1f" % summary["drift_median"],
            (time.time() - t_start) / 60.0))
    return summary


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", action="store_true")
    ap.add_argument("--track", action="store_true")
    ap.add_argument("--session", default="")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--mask", action="store_true", help="跟踪时挖掉人（兜底方案）")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    if a.anchor:
        rows = []
        todo = MOTION
        if a.session:
            todo = [m for m in MOTION if m[0] == a.session]
        for sk, vid in todo:
            r = find_anchor(sk, vid)
            rows.append(r)
            json.dump(rows, open(ANCHOR_JSON, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
        # closeup 的另一条视频 30：用视频 29 的背景帧找锚帧
        if not a.session or a.session == "school_team__closeup":
            r = find_anchor("school_team__closeup", 30, bg_vid=29)
            rows.append(r)
            json.dump(rows, open(ANCHOR_JSON, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
            print("视频 30:", "找到锚帧" if r.get("ok") else r.get("why"))
        return

    if a.track:
        anchors = json.load(open(ANCHOR_JSON, encoding="utf-8"))
        out = os.path.join(OUT, "track_summary.json")
        if a.control:
            anchors = [find_anchor(CONTROL[0], CONTROL[1])]
            out = os.path.join(OUT, "control_summary.json")
        rows = []
        for an in anchors:
            if not an.get("ok"):
                rows.append(dict(session_key=an["session_key"], vid=an["vid"], ok=False,
                                 why=an.get("why")))
                continue
            if a.session and an["session_key"] != a.session:
                continue
            t0 = time.time()
            # 对照组只跑开头 30 秒（30fps → 900 帧）
            mx = int(round(30 * 30)) if a.control else None
            r = track_video(an["session_key"], an["vid"], an, max_frames=mx,
                            use_person_mask=a.mask)
            if isinstance(r, dict):
                r["sec"] = round(time.time() - t0, 1)
            rows.append(r)
            json.dump(rows, open(out, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
        return

    print("选一个：--anchor / --track")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
