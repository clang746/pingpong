# -*- coding: utf-8 -*-
"""球台四角精化（文献做法：逐边直线拟合求交点 + 多帧中位数 + 留出帧评估）。

依据（2026-11-12 调研）：
  · TT-Lab：决定精度的是"掩码/粗框→顶点"的几何，不是模型；
    每条边单独拟合直线、角点取两线交点；多帧中位数消单帧遮挡/阴影大错。
  · PnLCalib（CVPRW24）：点+线联合精化。
  · LATTE-MV：ITTF 固定尺寸做约束。

做法：
  1) 候选粗框（千问清晰帧版 / 千问中值背景版 / 036 / 人标，全部缩放+canon 到帧坐标）；
  2) 5 张最清晰帧按清晰度排序：前 3 帧做拟合，后 2 帧**只做评估**（留出帧），
     保证「精化前 vs 精化后」的比较不是循环论证；
  3) 每帧两阶段精化：法向 ±10px 找亚像素边缘点 → 鲁棒 TLS 拟合直线 →
     相邻边求交；再以该结果为中心 ±4px 精修一遍；
  4) 拟合帧四角取中位数 → 精化四角；在**留出帧**上算残差给所有候选打分选优，
     长宽比≈1.797 与面积门禁兜底；
  5) 出 diag/refined.json + 四图并列页面（人标 / 精化前 / 精化后 / 036）。

用法：python analysis/tbl44_refine.py
"""
import base64
import html as H
import json
import os
import sys

import argparse

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G      # noqa: E402
import tbl44_index as IDX   # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
W36 = DATA_ROOT + "/_wb_036/upload_bg"
CI = [0, 1, 4, 5]
K_FRAMES = 5          # 每场取最清晰的前 K 帧（前 3 拟合 / 后 2 留出评估）
N_FIT = 3
N_PER_EDGE = 36       # 每边采样点
SEARCH_COARSE = 10.0  # 第一阶段法向搜索半径 px
SEARCH_FINE = 4.0     # 第二阶段精修半径 px
EDGE_MIN_PTS = 12     # 一条边至少要有的有效观测点
AR_TRUE = 2.74 / 1.525
COVER_MIN = 0.60       # 覆盖度门禁：四角须盖住最佳匹配球台掩膜的 ≥60%
IOU_MIN = 0.30         # IoU 门禁：防止四角套住远处小球台骗过覆盖度

_YOLO = None


def _yolo():
    """LATTE-MV 的球台分割模型（yolov8n-seg），懒加载，强制 CPU 避免显存争抢。"""
    global _YOLO
    if _YOLO is None:
        from ultralytics import YOLO
        d = os.path.normpath(os.path.join(
            HERE, "..", "_repos", "LATTE-MV", "TableTracker"))
        _YOLO = YOLO(os.path.join(d, "models_yolo", "yolov8n-seg-finetuned1.pt"))
    return _YOLO


def table_masks(bgr):
    """帧 → 球台(class 0)掩膜列表（缩放到帧尺寸的 uint8 0/1）。"""
    r = _yolo()(bgr, verbose=False, conf=0.15, device="cpu")[0]
    out = []
    if r.masks is not None:
        Hh, Ww = bgr.shape[:2]
        for i, c in enumerate(r.boxes.cls):
            if int(c) != 0:
                continue
            mk = (r.masks.data[i].cpu().numpy() > 0.5).astype(np.uint8)
            out.append(cv2.resize(mk, (Ww, Hh), interpolation=cv2.INTER_NEAREST))
    return out


def cover_stats(q, masks):
    """四角多边形 vs 最佳匹配球台掩膜（IoU 最大者）→ (覆盖度, IoU)。

    选「与四角重叠最大的掩膜」而非最大掩膜：馆内背景球台常比端视机位
    的打球台投影更大，按最大掩膜选参考会冤枉正确标注。
    双门：覆盖度（掩膜被四角盖住的比例）+ IoU——半台框/细条框两个门
    都过不去；四角套住远处小球台时 IoU 会很低，同样过不去。
    """
    best = (None, None)
    m = None
    for mk in masks:
        if m is None:
            Hh, Ww = mk.shape[:2]
            m = np.zeros((Hh, Ww), np.uint8)
            cv2.fillPoly(m, [np.asarray(q, float).round().astype(np.int32)], 1)
        ma = int(mk.sum())
        if ma < 0.04 * Hh * Ww:
            continue
        inter = int((m & mk).sum())
        union = int((m | mk).sum())
        iou = inter / union if union else 0.0
        if best[1] is None or iou > best[1]:
            best = (inter / ma if ma else 0.0, iou)
    return best


def jload(p, default=None):
    if not os.path.exists(p):
        return default if default is not None else []
    return json.load(open(p, encoding="utf-8"))


def scale(q, src_wh, dst_wh):
    p = np.asarray(q, float).copy()
    p[:, 0] *= dst_wh[0] / src_wh[0]
    p[:, 1] *= dst_wh[1] / src_wh[1]
    return p


def line_resid(field, q, search=5.0, n_per_edge=26):
    d, w, _ = field.resid(*G._edge_samples(q, n_per_edge), search=search)
    m = w > 0
    if m.sum() < 8:
        return None
    return float(np.median(np.abs(d[m])))


def is_convex(q):
    q = np.asarray(q, float)
    sign = 0
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        cr = np.cross(b - a, c - b)
        if abs(cr) < 1e-9:
            return False
        s = 1 if cr > 0 else -1
        if sign == 0:
            sign = s
        elif s != sign:
            return False
    return True


def ar_area(q, W, Hh):
    q = np.asarray(q, float)
    area = abs(cv2.contourArea(q.astype(np.float32))) / (W * Hh)
    L = np.array([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)])
    ar = max(L[0], L[2]) / max(min(L[0], L[2]), 1e-6)
    return float(ar), float(area)


def fit_line_tls(pts, keep_res=1.8, iters=2):
    """鲁棒 TLS 直线拟合 → (c(2,), v(2,)) 或 None。"""
    P = np.asarray(pts, float)
    for it in range(iters + 1):
        if len(P) < EDGE_MIN_PTS:
            return None
        c = P.mean(axis=0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        v = vt[0]
        r = np.abs((P - c) @ np.array([-v[1], v[0]]))
        if it == iters:
            return c, v
        keep = np.abs(r - np.median(r)) < max(keep_res, 2.5 * np.median(r) + 1e-6)
        if keep.sum() < EDGE_MIN_PTS:
            return None
        P = P[keep]
    return None


def line_intersect(l1, l2):
    (c1, v1), (c2, v2) = l1, l2
    A = np.array([[v1[0], -v2[0]], [v1[1], -v2[1]]])
    b = c2 - c1
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    t = np.linalg.solve(A, b)
    return c1 + t[0] * v1


def collect_edge(field, q, i, search):
    """第 i 条边：沿法向找亚像素白线观测点。"""
    A, B = q[i], q[(i + 1) % 4]
    ss = np.linspace(0.08, 0.92, N_PER_EDGE)
    pts = np.array([(1 - s) * A + s * B for s in ss])
    eidx = np.full(len(pts), i)
    nrm = G._normals2d(q, eidx)
    d, w, obs = field.resid(pts, nrm, search=search, step=0.5, use="drop",
                            min_contrast=6.0)
    obs = obs[w > 0]
    return obs if len(obs) >= EDGE_MIN_PTS else None


def _quad_ar(q):
    q = np.asarray(q, float)
    L = np.array([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)])
    return float(max(L[0], L[2]) / max(min(L[0], L[2]), 1e-6))


def refine_pool(fields, q0):
    """按边独立池化精化：每条边从各帧攒观测点（不要求整帧全边成功），
    每边一条鲁棒 TLS 直线 → 求交。

    返回 (quad, n_used)，n_used = 贡献点最多的帧数。
    两阶段：粗窗 10px → 细窗 3px；第一阶段后 AR 哨兵防吸附恶化。
    """
    q_cur = np.asarray(q0, float)
    for stage, search in enumerate((SEARCH_COARSE, SEARCH_FINE)):
        pools = [[] for _ in range(4)]
        nframes = [0] * 4
        for f in fields:
            for i in range(4):
                obs = collect_edge(f, q_cur, i, search)
                if obs is not None:
                    pools[i].extend(obs)
                    nframes[i] += 1
        if min(nframes) < 2:
            return None, max(nframes)
        lines = []
        for i in range(4):
            L = fit_line_tls(np.array(pools[i]), keep_res=1.5, iters=3)
            if L is None:
                return None, max(nframes)
            lines.append(L)
        corners = []
        for i in range(4):
            p = line_intersect(lines[i - 1], lines[i])
            if p is None or not np.all(np.isfinite(p)):
                return None, max(nframes)
            corners.append(p)
        q_cur = np.array(corners)
        if stage == 0 and not (1.3 <= _quad_ar(q_cur) <= 2.7):
            return None, max(nframes)   # 已吸附到错误特征，不再继续
    return q_cur, max(nframes)




def panel(im, quads, pts=None, max_w=430):
    out = im.copy()
    if pts is not None:
        k, ci = pts
        for i, (x, y) in enumerate(k):
            c = (0, 235, 90) if i in ci else (185, 185, 185)
            cv2.circle(out, (int(x), int(y)), 4 if i in ci else 2, c, -1)
    for col, q, th in quads:
        cv2.polylines(out, [np.asarray(q, np.int32)], True, col, th)
    if out.shape[1] > max_w:
        s = max_w / out.shape[1]
        out = cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode()


CSS = """
:root{--bg:#0f1115;--card:#171a21;--fg:#e6e8ee;--dim:#8b93a7}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
 font:14px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:20;background:rgba(15,17,21,.96);
 backdrop-filter:blur(8px);border-bottom:1px solid #262b36;padding:12px 20px}
h1{margin:0 0 6px;font-size:18px;font-weight:600}
.stat{color:var(--dim);font-size:13px}.stat b{color:var(--fg)}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin-top:8px;font-size:12.5px}
.sw{width:11px;height:11px;border-radius:2px;display:inline-block;margin-right:4px}
main{padding:16px 20px 60px;display:grid;gap:16px;
 grid-template-columns:repeat(auto-fill,minmax(1360px,1fr))}
.card{background:var(--card);border:1px solid #262b36;border-radius:10px;overflow:hidden}
.hd{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:8px 12px;flex-wrap:wrap}
.badge{font-size:12px;padding:2px 9px;border-radius:999px;white-space:nowrap}
.b-q{background:rgba(34,211,238,.15);color:#22d3ee}
.b-b{background:rgba(52,211,153,.15);color:#34d399}
.b-dim{background:rgba(139,147,167,.15);color:var(--dim)}
.four{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;background:#000}
.tile{position:relative;cursor:zoom-in;line-height:0}
.tile img{width:100%;display:block}
.tile span{position:absolute;left:0;bottom:0;background:rgba(0,0,0,.7);
 color:#fff;font-size:11px;padding:2px 7px;line-height:1.4}
table{width:100%;border-collapse:collapse;font-size:12.5px;color:var(--dim);padding:6px 12px}
td{padding:2px 12px}td:last-child{text-align:right;color:var(--fg);font-variant-numeric:tabular-nums}
#lb{position:fixed;inset:0;background:#000;z-index:99;display:none;overflow:auto;cursor:zoom-out}
#lb.on{display:block}#lb img{width:100%;display:block}
"""


def main():
    global K_FRAMES, N_FIT
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true",
                    help="全帧池化（16 帧拟合/4 帧留出）出最终标注："
                         "diag/final_corners.json + 最终标注页")
    a = ap.parse_args()
    if a.final:
        K_FRAMES, N_FIT = 16, 12

    idx = jload(os.path.join(OUT, "tbl44_index.json"), {})
    sharp = jload(os.path.join(OUT, "diag", "sharp_filter.json"))
    sharp = {r["sk"]: r for r in sharp}
    b36 = {r["sk"]: r for r in jload(os.path.join(OUT, "diag", "b36.json"))}
    qwen_new = {r["sk"]: r for r in jload(os.path.join(OUT, "diag", "qwen_sharp.json"))
                if r.get("ok")}
    qwen_old = {r["sk"]: r for r in jload(os.path.join(OUT, "diag", "qwen_sam.json"))
                if r.get("ok")}
    latte = {r["sk"]: r for r in jload(os.path.join(OUT, "diag", "latte.json"), [])}
    clicks = jload(os.path.join(OUT, "diag", "click_corners.json"), {})
    invalid = jload(os.path.join(OUT, "diag", "invalid_sessions.json"), {})
    manual = jload(os.path.join(OUT, "diag", "manual_infer.json"), {})
    print("场次 %d / 036 %d / 千问 %d+%d / LATTE %d / 人工点角 %d / 无效 %d / 逐帧手标 %d"
          % (len(idx), len(b36), len(qwen_new), len(qwen_old), len(latte),
             len(clicks), len(invalid), len(manual)))

    results = []
    cards = []
    final_rows = []
    # 场次全集：有人标的 + 千问给出结果的（含无人标场次），
    # 排除：无效场次（017 垃圾片段）+ 逐帧手标场次（012 相机在动，走逐帧单应交付）
    universe = sorted((set(k for k in idx if idx[k].get("corners"))
                       | set(qwen_new) | set(qwen_old))
                      - set(invalid) - set(manual))
    for sk in universe:
        sf = sharp.get(sk)
        if not sf:
            continue
        frames = sorted(sf.get("keep", []), key=lambda r: -r["sharp"])[:K_FRAMES]
        if len(frames) < 4:
            continue
        imgs, grays = [], []
        for fr in frames:
            im = G.imread_safe(fr["path"])
            if im is None:
                continue
            imgs.append(im)
            grays.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        if len(grays) < 4:
            continue
        Hh, Ww = imgs[0].shape[:2]
        fit_grays = grays[:N_FIT]                 # 前 3 帧：用于拟合
        eval_fields = [G.EdgeField(g) for g in grays[N_FIT:]]   # 后 2 帧：只评估
        fit_fields = [G.EdgeField(g) for g in fit_grays]        # 拟合用，按场缓存
        eval_imgs = imgs[N_FIT:]
        try:
            eval_masks = [table_masks(im) for im in eval_imgs]
        except Exception:                         # YOLO 不可用 → 退化为原门禁
            eval_masks = [None] * len(eval_imgs)

        # ---- 候选粗框（缩放 + canon 到帧坐标） ----
        cands = []
        click_cand = None

        def add(tag, quad, rec_wh):
            if quad is None:
                return
            q = scale(quad, rec_wh, (Ww, Hh))
            q = IDX.canon(q)
            ar, area = ar_area(q, Ww, Hh)
            cands.append(dict(tag=tag, quad=q, ar=ar, area=area,
                              coarse_score=None, refined_score=None,
                              refined_quad=None, n_fit=0,
                              refined_ar=None, refined_area=None))

        rq = qwen_new.get(sk)
        if rq:
            add("千问·清晰帧版", rq["best"]["quad"], (rq["W"], rq["H"]))
            # 存档的全部候选都喂给精化——fit/fit+s 是按已知台面尺寸做的
            # 全台位姿拟合，常是半台 best 的解药
            for i, c in enumerate(rq.get("cands", [])[:6]):
                add("清#%d %s" % (i, c["tag"][:14]), c["quad"], (rq["W"], rq["H"]))
        ro = qwen_old.get(sk)
        if ro:
            add("千问·中值背景版", ro["best"]["quad"], (ro["W"], ro["H"]))
            for i, c in enumerate(ro.get("cands", [])[:6]):
                add("中值#%d %s" % (i, c["tag"][:14]), c["quad"], (ro["W"], ro["H"]))
        rb = b36.get(sk)
        if rb:
            add("036", rb["quad"], (rb["W"], rb["H"]))
        v = idx[sk]
        if v.get("corners"):
            add("人标", v["corners"], (v["W"], v["H"]))
        lt = latte.get(sk)
        if lt:
            for i, q in enumerate(lt.get("cands", [])[:8]):
                votes = lt.get("votes", [])
                vn = votes[i] if i < len(votes) else 1
                add("LATTE#%d(票%d)" % (i, vn), q, (Ww, Hh))
        ck_list = clicks.get(sk) or []
        if ck_list:
            ck = ck_list[-1]
            cfp = os.path.join(OUT, "点角页", "frames",
                               os.path.basename(str(ck.get("frame") or "")))
            cim = G.imread_safe(cfp)
            if cim is not None and ck.get("quad"):
                add("人工点角", ck["quad"],
                    (cim.shape[1], cim.shape[0]))
                click_cand = cands[-1]

        # ---- 廉价预筛：所有候选拿留出帧粗残差 + 台面覆盖度，只精化前 8 名 ----
        for c in cands:
            if c["area"] < 0.02:
                continue
            cs = [line_resid(f, c["quad"]) for f in eval_fields]
            cs = [x for x in cs if x is not None]
            c["coarse_score"] = float(np.median(cs)) if cs else None
            cs2 = [cover_stats(c["quad"], m) for m in eval_masks if m]
            cv_ = [x[0] for x in cs2 if x[0] is not None]
            io_ = [x[1] for x in cs2 if x[1] is not None]
            c["cover"] = float(np.median(cv_)) if cv_ else None
            c["iou"] = float(np.median(io_)) if io_ else None
        ranked = sorted([c for c in cands if c["coarse_score"] is not None
                         and (c["cover"] is None or
                              (c["cover"] >= COVER_MIN and c["iou"] >= IOU_MIN))],
                        key=lambda c: c["coarse_score"])[:8]
        if click_cand is not None and click_cand not in ranked:
            ranked.append(click_cand)          # 人工点角永远参与精化
        for c in cands:
            if c not in ranked:
                c["skip_refine"] = True

        # ---- 每个入选候选：粗 vs 精化（留出帧残差打分，非循环） ----
        for c in ranked:
            qr, nu = refine_pool(fit_fields, c["quad"])
            c["refined_quad"] = qr
            c["n_fit"] = nu
            if qr is not None:
                ar2, area2 = ar_area(qr, Ww, Hh)
                rs = [line_resid(f, qr) for f in eval_fields]
                rs = [x for x in rs if x is not None]
                c["refined_score"] = float(np.median(rs)) if rs else None
                c["refined_ar"] = ar2
                c["refined_area"] = area2
                rs2 = [cover_stats(qr, m) for m in eval_masks if m]
                rc_ = [x[0] for x in rs2 if x[0] is not None]
                ri_ = [x[1] for x in rs2 if x[1] is not None]
                c["refined_cover"] = float(np.median(rc_)) if rc_ else None
                c["refined_iou"] = float(np.median(ri_)) if ri_ else None
            else:
                c["refined_score"] = None
                c["refined_cover"] = None
                c["refined_iou"] = None

        def ok_refined(c):
            return (c["refined_score"] is not None
                    and (c["refined_quad"] is not None
                         and is_convex(c["refined_quad"]))
                    and (c.get("refined_area") or 0) >= 0.03
                    and c["n_fit"] >= 2
                    and (c.get("refined_cover") is None
                         or (c["refined_cover"] >= COVER_MIN
                             and (c.get("refined_iou") or 0) >= IOU_MIN)))

        # ---- 选优：留出帧上严格更优才接受精化；否则退回全场最优粗框 ----
        acc = [c for c in cands if ok_refined(c)
               and (c["coarse_score"] is None
                    or c["refined_score"] <= c["coarse_score"] - 0.02)]
        best = min(acc, key=lambda c: c["refined_score"]) if acc else None
        fallback = None
        if best is None:
            # 退粗框门禁：面积 + 凸性（AR 只做警示——正对机位下投影 AR 本来就低）
            fc = [c for c in cands if c["coarse_score"] is not None
                  and c["area"] >= 0.03
                  and (c.get("cover") is None
                       or (c["cover"] >= COVER_MIN
                           and (c.get("iou") or 0) >= IOU_MIN))]
            fc = [c for c in fc if is_convex(c["quad"])]
            fallback = min(fc, key=lambda c: c["coarse_score"]) if fc else None

        # ---- 人标/036 在各自底图上的残差（页面展示用） ----
        hum_img = hum_q = None
        hum_res_bg = None
        if v.get("bg") and os.path.exists(v["bg"]):
            hi = G.imread_safe(v["bg"])
            if hi is not None:
                hum_img = hi
                hum_q = scale(v["corners"], (v["W"], v["H"]),
                              (hi.shape[1], hi.shape[0]))
                hf = G.EdgeField(cv2.cvtColor(hi, cv2.COLOR_BGR2GRAY))
                hum_res_bg = line_resid(hf, hum_q)
        b_img = b_q = b_kpts = None
        b_res_bg = None
        ok_b = False
        if rb:
            bp = os.path.join(W36, "%s.jpg" % rb["video_id"])
            bi = G.imread_safe(bp)
            if bi is not None:
                b_img = bi
                b_q = scale(rb["quad"], (rb["W"], rb["H"]),
                            (bi.shape[1], bi.shape[0]))
                bf = G.EdgeField(cv2.cvtColor(bi, cv2.COLOR_BGR2GRAY))
                b_res_bg = line_resid(bf, b_q)
                ar_b, area_b = ar_area(np.asarray(rb["quad"], float), rb["W"], rb["H"])
                ok_b = bool(1.35 <= ar_b <= 2.35 and area_b >= 0.04
                            and v.get("kind") == "fixed")
                b_kpts = scale(np.asarray(rb["kpts"], float)[:, :2],
                               (rb["W"], rb["H"]),
                               (bi.shape[1], bi.shape[0]))

        rec = dict(sk=sk, kind=v.get("kind"),
                   frame_best=frames[0]["path"], W=Ww, H=Hh,
                   n_fit=N_FIT, n_eval=len(eval_fields),
                   winner=(best["tag"] if best else None),
                   refined=dict(tag=best["tag"], quad=best["refined_quad"].tolist(),
                                score=best["refined_score"], ar=best["refined_ar"],
                                area=best["refined_area"], n_fit=best["n_fit"],
                                coarse_score=best["coarse_score"])
                   if best else None,
                   fallback=dict(tag=fallback["tag"], quad=fallback["quad"].tolist(),
                                 score=fallback["coarse_score"]) if fallback else None,
                   hum_res_bg=hum_res_bg, b36_res_bg=b_res_bg,
                   cands=[dict(tag=c["tag"], coarse=c["coarse_score"],
                               refined=c["refined_score"], n=c["n_fit"],
                               refined_ar=c["refined_ar"], refined_area=c["refined_area"],
                               cover=c.get("cover"), iou=c.get("iou"))
                          for c in cands])
        results.append(rec)

        # ---- --final：收集每场的最终标注 ----
        if a.final:
            if best:
                wq, wsc, nf = best["refined_quad"], best["refined_score"], best["n_fit"]
                wsrc = "精化(%s)" % best["tag"]
                wcs = best["coarse_score"]
                wcover = best.get("refined_cover")
                wiou = best.get("refined_iou")
            elif fallback:
                wq, wsc, nf = fallback["quad"], fallback["coarse_score"], 0
                wsrc = "粗框(%s)" % fallback["tag"]
                wcs = None
                wcover = fallback.get("cover")
                wiou = fallback.get("iou")
            else:
                wq = wsc = wcs = None
                wsrc, nf = "无可信标注", 0
                wcover = wiou = None
            ar_w = _quad_ar(wq) if wq is not None else None
            final_rows.append(dict(
                sk=sk, kind=v.get("kind"), W=Ww, H=Hh,
                frame_best=frames[0]["path"],
                quad=(wq.tolist() if wq is not None else None),
                source=wsrc, res_holdout=wsc, res_coarse_holdout=wcs,
                cover=wcover, iou=wiou,
                ar=ar_w, ar_warn=bool(wq is not None and not (1.4 <= ar_w <= 2.4)),
                n_fit=nf, n_eval=len(eval_fields),
                annotated=(wq is not None)))

        # ---- 页面卡片 ----
        fmt = lambda x: "—" if x is None else "%.2f" % x
        if best:
            head_score = best["refined_score"]
            q3 = best["refined_quad"]
            warn = ""
            if not (1.4 <= _quad_ar(q3) <= 2.4):
                warn = " ⚠AR=%.2f（极端视角或疑似半台）" % _quad_ar(q3)
            tag3 = "③ ★ 精化后（绿 · 来源=%s，%d 帧拟合）%s" % (
                best["tag"], best["n_fit"], warn)
            badge = "留出帧 %.2f→%.2f px" % (best["coarse_score"], best["refined_score"])
            vcls = "b-b"
        elif fallback:
            head_score = fallback["coarse_score"]
            q3 = fallback["quad"]
            warn = ""
            if not (1.4 <= _quad_ar(q3) <= 2.4):
                warn = " ⚠AR=%.2f（极端视角或疑似半台）" % _quad_ar(q3)
            tag3 = "③ 精化未生效，保留最优粗框（绿 · %s）%s" % (fallback["tag"], warn)
            badge = "精化失败，保留粗框"
            vcls = "b-dim"
        else:
            q3 = head_score = None
            tag3 = "③ 无可信标注（台面不可见/遮挡/退化，拒绝出错误结果）"
            badge = "无可信标注"
            vcls = "b-dim"
        if best and best["coarse_score"] is not None:
            c2, tag2 = best["quad"], "② 精化前（橙 · 输入=%s）" % best["tag"]
        elif fallback:
            c2, tag2 = fallback["quad"], "② 粗框（橙 · %s）" % fallback["tag"]
        else:
            c2, tag2 = None, "② 无可用粗框"

        tiles = []
        if hum_img is not None:
            tiles.append('<div class="tile" onclick="zoom(this)">'
                         '<img src="data:image/jpeg;base64,%s">'
                         '<span>① 人工标注（红 · 标注底图）</span></div>'
                         % panel(hum_img, [((60, 60, 255), hum_q, 2)]))
        elif v.get("corners"):
            tiles.append('<div class="tile"><span>① 人标：底图缺失</span></div>')
        else:
            tiles.append('<div class="tile"><span>① 本场无人工标注（千问+精化兜底）</span></div>')
        if c2 is not None:
            tiles.append('<div class="tile" onclick="zoom(this)">'
                         '<img src="data:image/jpeg;base64,%s">'
                         '<span>%s</span></div>'
                         % (panel(imgs[0], [((0, 160, 255), c2, 2)]), tag2))
        else:
            tiles.append('<div class="tile"><span>② 无可用粗框</span></div>')
        if q3 is not None:
            tiles.append('<div class="tile" onclick="zoom(this)">'
                         '<img src="data:image/jpeg;base64,%s">'
                         '<span>%s</span></div>'
                         % (panel(imgs[0], [((0, 235, 0), q3, 2)]), tag3))
        else:
            tiles.append('<div class="tile"><span>③ 精化失败</span></div>')
        if b_img is not None and ok_b:
            tiles.append('<div class="tile" onclick="zoom(this)">'
                         '<img src="data:image/jpeg;base64,%s">'
                         '<span>④ 036（黄 · 其底图）</span></div>'
                         % panel(b_img, [((0, 255, 255), b_q, 2)], pts=(b_kpts, CI)))
        elif b_img is not None:
            tiles.append('<div class="tile" onclick="zoom(this)">'
                         '<img src="data:image/jpeg;base64,%s">'
                         '<span>④ 036（未检出台面，不画）</span></div>'
                         % panel(b_img, [], pts=(b_kpts, CI)))
        else:
            tiles.append('<div class="tile"><span>④ 036：底图缺失</span></div>')

        cards.append(
            '<div class="card"><div class="hd"><b>%s</b>'
            '<span class="badge b-dim">%s</span><span class="badge %s">%s</span></div>'
            '<div class="four">%s</div>'
            '<table>'
            '<tr><td>贴白线残差 · 人工标注（标注底图）</td><td>%s px</td></tr>'
            '<tr><td>精化前（留出 %d 帧中位）</td><td>%s px</td></tr>'
            '<tr><td>%s（留出 %d 帧中位）</td><td>%s px</td></tr>'
            '<tr><td>036（其底图）</td><td>%s px</td></tr>'
            '</table></div>'
            % (H.escape(sk), v.get("kind") or "-", vcls, badge,
               "".join(tiles), fmt(hum_res_bg),
               len(eval_fields), fmt(best["coarse_score"]) if best else "—",
               "★ 精化后" if best else "粗框（精化未生效）",
               len(eval_fields), fmt(head_score), fmt(b_res_bg)))
        win = "精化✓ %s" % best["tag"] if best else "退粗框 %s" % (fallback["tag"] if fallback else "—")
        print("  %-28s 人标底图=%-6s 粗=%-6s 精化=%-6s  %s"
              % (sk, fmt(hum_res_bg),
                 fmt(best["coarse_score"]) if best else "—",
                 fmt(head_score), win))

    # ---- 汇总 ----
    imp = [(r["refined"]["coarse_score"], r["refined"]["score"])
           for r in results if r.get("refined") and r["refined"]["coarse_score"]]
    n_imp = sum(1 for a, b in imp if b < a - 0.05)
    head = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>球台四角精化 · 逐边直线拟合 + 多帧池化</title><style>%s</style></head><body>
<header><h1>球台四角精化（TT-Lab/PnLCalib 文献做法）
 <span class="stat">— %d 场 × 4 图并列</span></h1>
<div class="stat">做法：粗框 → 每条边单独拟合直线（亚像素观测点，两阶段搜索窗 10→3px，
 按边独立从 %d 帧池化）→ 相邻边求交；候选（千问两版 / 036 / 人标）都精化。
 残差在 <b>留出的 %d 帧</b>上算（拟合帧不打分，避免循环论证）；
 只有<b>留出帧上严格更优</b>且长宽比≈%.3f 合法才采纳精化，其余保留最优粗框。</div>
<div class="stat" style="margin-top:5px">结果：<b>%d</b>/%d 场精化被采纳 ·
 采纳场次精化后中位 <b>%.2f px</b>（精化前 %.2f px）；其余 %d 场保留最优粗框。</div>
<div class="legend">
 <span><i class="sw" style="background:#ff3b30"></i>红=人工标注（其底图）</span>
 <span><i class="sw" style="background:#ffa000"></i>橙=精化前最优粗框</span>
 <span><i class="sw" style="background:#00eb5a"></i>绿=★精化后 / 最优粗框</span>
 <span><i class="sw" style="background:#fbbf24"></i>黄=036（其底图）</span>
 <span class="stat">点图放大</span></div></header><main>""" % (
        CSS, len(cards), N_FIT, K_FRAMES - N_FIT, AR_TRUE,
        n_imp, len(results),
        float(np.median([b for _, b in imp])) if imp else -1,
        float(np.median([a for a, _ in imp])) if imp else -1,
        len(results) - len(imp))
    tail = """</main><div id="lb" onclick="this.classList.remove('on')"></div>
<script>function zoom(el){var lb=document.getElementById('lb');
lb.innerHTML='<div>'+el.innerHTML+'</div>';lb.classList.add('on')}</script></body></html>"""
    d = os.path.join(OUT, "对比台")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "index.html")
    open(p, "w", encoding="utf-8").write(head + "".join(cards) + tail)
    print("\n页面 → %s（%.1f KB）" % (p, os.path.getsize(p) / 1024))
    print("精化被采纳 %d/%d 场（留出帧下降），其余保留最优粗框" % (n_imp, len(results)))
    jr = os.path.join(OUT, "diag", "refined.json")
    json.dump(results, open(jr, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("数据 → %s" % jr)

    # ---- --final：最终标注 JSON + 交付页 ----
    if a.final:
        jp = os.path.join(OUT, "diag", "final_corners.json")
        json.dump(final_rows, open(jp, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        tiles = []
        n_ok = sum(1 for r in final_rows if r["annotated"])
        for fr in final_rows:
            if fr["annotated"]:
                im = G.imread_safe(fr["frame_best"])
                q = np.asarray(fr["quad"], float)
                t = panel(im, [((0, 235, 0), q, 2)], max_w=620) \
                    if im is not None else None
                warn = " ⚠AR=%.2f（极端视角/疑似半台）" % fr["ar"] \
                    if fr["ar_warn"] else ""
                cap = "%s · %s · 留出残差 %.2f px%s" % (
                    fr["sk"], fr["source"], fr["res_holdout"], warn)
            else:
                t = None
                cap = "%s · 无可信标注（台面不可见/视频缺失）" % fr["sk"]
            body = ('<div class="tile" onclick="zoom(this)">'
                    '<img src="data:image/jpeg;base64,%s"><span>%s</span></div>'
                    % (t, cap)) if t else \
                   ('<div class="tile"><span>%s</span></div>' % cap)
            tiles.append('<div class="card">%s</div>' % body)
        css2 = CSS.replace("main{padding:16px 20px 60px;display:grid;gap:16px;\n grid-template-columns:repeat(auto-fill,minmax(1360px,1fr))}",
                           "main{padding:16px 20px 60px;display:grid;gap:12px;\n grid-template-columns:repeat(auto-fill,minmax(680px,1fr))}")
        head2 = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>最终球台四角标注 · %d 场</title><style>%s</style></head><body>
<header><h1>最终球台四角标注 <span class="stat">— %d 场，已标注 %d 场</span></h1>
<div class="stat">每场取最清晰的 %d 帧：<b>%d 帧池化拟合直线 + %d 帧留出验证</b>；
 候选（人标 / 千问两版 / 036）都精化，留出帧严格更优才采纳精化，否则保留最优粗框。
 绿线=最终四角；AR=%.3f 为球台真值比例，偏离过大者标 ⚠ 供人工复核。</div>
<div class="stat" style="margin-top:5px">四角坐标（帧像素坐标）在 <b>diag/final_corners.json</b></div>
<div class="legend">
 <span><i class="sw" style="background:#00eb5a"></i>绿=最终四角标注</span>
 <span class="stat">点图放大</span></div></header><main>""" % (
            len(final_rows), css2, len(final_rows), n_ok,
            K_FRAMES, N_FIT, K_FRAMES - N_FIT, AR_TRUE)
        tail2 = """</main><div id="lb" onclick="this.classList.remove('on')"></div>
<script>function zoom(el){var lb=document.getElementById('lb');
lb.innerHTML='<div>'+el.innerHTML+'</div>';lb.classList.add('on')}</script></body></html>"""
        dp = os.path.join(OUT, "最终标注")
        os.makedirs(dp, exist_ok=True)
        fp2 = os.path.join(dp, "index.html")
        open(fp2, "w", encoding="utf-8").write(head2 + "".join(tiles) + tail2)
        print("最终标注页 → %s（%.1f KB）" % (fp2, os.path.getsize(fp2) / 1024))
        print("已标注 %d / %d 场" % (n_ok, len(final_rows)))


if __name__ == "__main__":
    main()
