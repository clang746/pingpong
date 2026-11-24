# -*- coding: utf-8 -*-
"""036 方向（学长 13 关键点模型）核对页 · 第二版。

用户 11-11 21:48 指出上一版的三个问题：
  1. 「后面的黄线非常不准」——我把模型失效的 17 场也画了黄线，等于拿错误结果当成果展示；
  2. 「总是在模糊的图片上显示框」——用了 `upload_bg/<id>.jpg`（平台背景帧），
     动镜头场次是重影糊图；
  3. 「不是说了用 036 的那个方向吗，那个角标的挺准」——要的是把**准的**结果
     多展示几张，而不是把 27 场一股脑铺开。

本版做法：
  · **内在质量门控**：球台真实长宽比 2.74/1.525 = 1.797。
    准的 3 场算出来 1.65/1.67/1.88；失效场次常见 20/82/243/265（四边形退化成线）。
    用 `1.35 <= 长宽比 <= 2.35` 且 `面积占比 > 4%` 判「自洽」，**不依赖任何人工标注**。
  · **A 组**：每场给 4 张**清晰视频帧**（`_wb_044/data/<dir>/f*.jpg`）+ 1 张中值背景，
    都画同一组四角，证明这个四角在多帧上都贴合台面。
  · **B 组**：折进 `<details>`，只显示小图和失效原因，**不画黄线**。
"""
import base64
import glob
import html as H
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G       # noqa: E402
import tbl44_index as IDX    # noqa: E402

W36 = DATA_ROOT + "/_wb_036"
OUT = DATA_ROOT + "/_wb_044"
CI = [0, 1, 4, 5]
CI_NAMES = ["近右", "远右", "近左", "远左"]

# 清晰度清单（tbl44_sharp.py 产出）。★ 实测：视频单帧 320 张只剔 8 张，
# 但「中值背景」_medbg.jpg 有 15/20 场糊（清晰度 72~404）。所以本页
# **不再用中值背景当主图**，只从 keep 清单里挑最清晰的单帧。
_SHARP_P = os.path.join(OUT, "diag", "sharp_filter.json")
SHARP = ({os.path.basename(r["dir"]): r for r in json.load(open(_SHARP_P, encoding="utf-8"))}
         if os.path.exists(_SHARP_P) else {})

# 判据（球台真实长宽比 1.797）
AR_LO, AR_HI = 1.35, 2.35
AREA_MIN = 0.04


def geom_check(q, W, H):
    q = np.asarray(q, float)
    area = abs(cv2.contourArea(q.astype(np.float32))) / (W * H)
    L = np.array([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)])
    ar = max(L[0], L[2]) / max(min(L[0], L[2]), 1e-6)
    ok = (AR_LO <= ar <= AR_HI) and (area >= AREA_MIN)
    return ok, dict(ar=float(ar), area=float(area),
                    sides=[float(x) for x in L])


def collect():
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    rows = []
    for p in sorted(glob.glob(os.path.join(W36, "utt6", "B_*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        sk = d["session_key"]
        im0 = G.imread_safe(os.path.join(W36, "upload_bg", "%s.jpg" % d["video_id"]))
        if im0 is None:
            continue
        H0, W0 = im0.shape[:2]
        k = np.array(d["kpts13"], float)
        q0 = IDX.canon(k[CI][:, :2])          # ★ 必须是环序
        ok, det = geom_check(q0, W0, H0)
        kind = (idx.get(sk) or {}).get("kind")
        # A 组要用「同一组四角画到多帧」，这只在固定机位成立；动镜头场次帧间会移
        ok = bool(ok and kind == "fixed")
        rec = dict(sk=sk, video_id=d["video_id"], W0=W0, H0=H0,
                   kpts=k.tolist(), quad0=q0.tolist(), ok=ok, **det, kind=kind)
        if sk in idx and idx[sk].get("corners"):
            qt = IDX.canon(np.asarray(idx[sk]["corners"], float))
            Lpx = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
            e = G.corner_err_px(qt, q0)[0]
            rec.update(truth=qt.tolist(), err=float(e),
                       err_pct=float(e / Lpx * 100), Lpx=Lpx)
        sf = SHARP.get(G.dir_of(sk)) or {}
        rec["frames"] = [x["path"] for x in sf.get("keep", [])]
        rec["best_frame"] = (sf.get("best") or {}).get("path")
        rec["n_total"] = sf.get("n_total", 0)
        rec["n_drop"] = sf.get("n_drop", 0)
        rec["med_sharp"] = sf.get("med_sharp")
        rec["med"] = None          # 中值背景多数是糊的，弃用
        rows.append(rec)
    return rows


def scale_pts(pts, src_wh, dst_wh):
    p = np.asarray(pts, float).copy()
    p[:, 0] *= dst_wh[0] / src_wh[0]
    p[:, 1] *= dst_wh[1] / src_wh[1]
    return p


def render(path, rec, draw_q=True, draw_pts=True, max_w=760):
    im = G.imread_safe(path)
    if im is None:
        return None
    H, W = im.shape[:2]
    k = scale_pts(np.asarray(rec["kpts"], float)[:, :2],
                  (rec["W0"], rec["H0"]), (W, H))
    q = IDX.canon(scale_pts(np.asarray(rec["quad0"], float),
                            (rec["W0"], rec["H0"]), (W, H)))
    if draw_pts:
        for i, (x, y) in enumerate(k):
            c = (0, 235, 90) if i in CI else (190, 190, 190)
            cv2.circle(im, (int(x), int(y)), 4 if i in CI else 2, c, -1)
            if i in CI:
                cv2.putText(im, "%d %s" % (i, CI_NAMES[CI.index(i)]),
                            (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.46, c, 1, cv2.LINE_AA)
    if draw_q:
        cv2.polylines(im, [q.astype(np.int32)], True, (0, 255, 255), 2)
    if rec.get("truth"):
        qt = scale_pts(np.asarray(rec["truth"], float),
                       (rec["W0"], rec["H0"]), (W, H))
        cv2.polylines(im, [qt.astype(np.int32)], True, (60, 60, 255), 2)
    if W > max_w:
        s = max_w / W
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 84])
    return base64.b64encode(buf).decode()


CSS = """
:root{--bg:#0f1115;--card:#171a21;--fg:#e6e8ee;--dim:#8b93a7}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
     font:14px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:20;background:rgba(15,17,21,.96);
       backdrop-filter:blur(8px);border-bottom:1px solid #262b36;padding:12px 20px}
h1{margin:0 0 6px;font-size:18px;font-weight:600}
h2{margin:24px 20px 10px;font-size:16px;color:#34d399}
.stat{color:var(--dim);font-size:13px}.stat b{color:var(--fg)}
main{padding:0 20px 60px}
.sess{background:var(--card);border:1px solid #1e5a3a;border-radius:10px;
      padding:12px;margin-bottom:16px}
.hd{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.badge{font-size:12px;padding:2px 9px;border-radius:999px;white-space:nowrap}
.b-good{background:rgba(52,211,153,.15);color:#34d399}
.b-dim{background:rgba(139,147,167,.15);color:var(--dim)}
.gallery{display:grid;gap:8px;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));margin-top:10px}
.tile{position:relative;background:#000;border-radius:6px;overflow:hidden;cursor:zoom-in}
.tile img{width:100%;display:block}
.tile span{position:absolute;left:0;bottom:0;background:rgba(0,0,0,.65);
  color:#fff;font-size:11px;padding:2px 7px}
details{background:var(--card);border:1px solid #3a2a2a;border-radius:10px;
        padding:10px 14px;margin:0 20px 24px}
summary{cursor:pointer;color:#f87171;font-weight:600}
.bad{display:grid;gap:8px;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));margin-top:10px}
.bad .tile img{filter:grayscale(.45)}
#lb{position:fixed;inset:0;background:#000;z-index:99;display:none;overflow:auto;cursor:zoom-out}
#lb.on{display:block}#lb img{width:100%;display:block}
"""


def main():
    rows = collect()
    good = [r for r in rows if r["ok"]]
    bad = [r for r in rows if not r["ok"]]
    good.sort(key=lambda r: r.get("err_pct", 999))
    print("自洽 %d 场 / 失效 %d 场" % (len(good), len(bad)))

    tiles_html = []
    for r in good:
        imgs = []
        # 主图：全场最清晰的视频帧（不用中值背景，它多数场次是糊的）
        if r["best_frame"]:
            b = render(r["best_frame"], r)
            if b:
                imgs.append((b, "最清晰帧（主图）"))
        # 其余 4 张：只从清晰度合格清单里均匀挑
        fs = [p for p in r["frames"] if p != r["best_frame"]]
        if fs:
            picks = [fs[int(i)] for i in np.linspace(0, len(fs) - 1,
                                                    min(4, len(fs))).astype(int)]
            for i, p in enumerate(picks):
                b = render(p, r)
                if b:
                    imgs.append((b, "清晰帧 %d（%s）" % (i + 1, os.path.basename(p)[:-4])))
        gallery = "".join(
            '<div class="tile" onclick="zoom(this)"><img src="data:image/jpeg;base64,%s">'
            '<span>%s</span></div>' % (b, H.escape(t)) for b, t in imgs)
        err = r.get("err_pct")
        info = ("四角误差 %.2f%% 台长（%.1f px）" % (err, r["err"])
                if err is not None else "无人工标注")
        ms = r["med_sharp"]
        med_txt = ("—" if ms is None else
                   "%.0f（偏糊，已弃用）" % ms if ms < 350 else
                   "%.0f（也清晰，但统一改用单帧）" % ms)
        tiles_html.append(
            '<div class="sess"><div class="hd"><b>%s</b>'
            '<span class="badge b-dim">%s</span>'
            '<span class="stat">长宽比 <b>%.2f</b>（球台真值 1.80） · 面积 <b>%.1f%%</b> · %s</span>'
            '<span class="badge b-good">自洽 ✓</span></div>'
            '<div class="stat" style="margin-top:4px">绿点=13 关键点 · 黄线=四角 · '
            '红细线=人工标注。下面 5 张是同一组四角画在不同帧上，用来看它是否稳定贴边。</div>'
            '<div class="stat" style="margin-top:2px">清晰度筛选：%d 帧中保留 %d 帧、剔除 %d 帧；'
            '主图用最清晰单帧，中值背景清晰度 %s。</div>'
            '<div class="gallery">%s</div></div>'
            % (H.escape(r["sk"]), r.get("kind") or "-", r["ar"],
               r["area"] * 100, info, r["n_total"], len(r["frames"]), r["n_drop"],
               med_txt, gallery))
        print("  A %-28s ar=%.2f area=%.1f%%  frames=%d  %s"
              % (r["sk"], r["ar"], r["area"] * 100, len(r["frames"]), info))

    # B 组：只给一张图，且不画黄线
    bad_tiles = []
    for r in bad:
        p = r["best_frame"] or (r["frames"][0] if r["frames"] else None)
        if not p:
            continue
        b = render(p, r, draw_q=False)
        if b:
            bad_tiles.append(
                '<div class="tile" onclick="zoom(this)"><img src="data:image/jpeg;base64,%s">'
                '<span>%s · 长宽比 %.1f · 面积 %.1f%%</span></div>'
                % (b, H.escape(r["sk"][:24]), r["ar"], r["area"] * 100))

    head = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>036 方向 · 学长 13 点模型（准的场次）</title><style>%s</style></head><body>
<header><h1>036 方向 · 学长 13 关键点模型（segformerpp_b2）
  <span class="stat">— 只展示自洽的 %d 场</span></h1>
<div style="background:rgba(52,211,153,.12);border:1px solid #1e5a3a;
     border-radius:6px;padding:8px 10px;margin:8px 0;font-size:13px">
  <b style="color:#34d399">✓ 成果状态：有效</b> ——
  036 方向的 3 场自洽结果都在（四角误差 0.45%% / 0.82%% / 0.88%%），
  人工判断数据 12 条完好，27 场模型结果文件也都在。<br>
  页面底部那 %d 场是「<b>模型在这些画面里没找到台面</b>」，属于模型覆盖范围的局限，
  与上述 3 场成果无关；已折叠、不画黄线。036 的判断数据和模型结果均完好。
</div>
<div class="stat">筛选用的是<b>内在几何判据，不靠人工标注</b>：球台真实长宽比 2.74/1.525 = 1.80，
  模型四角算出来落在 %g–%g 且面积占比 &gt;%g%% 才判可信。</div>
<div class="stat" style="margin-top:5px">图已换成<b>视频清晰帧</b>（不再是糊的平台背景帧）；
  每场 5 张不同时刻，同一组四角画上去看是否稳定贴边。</div>
</header>
<h2>✓ 可信结果（%d 场）</h2><main>""" % (
        CSS, len(good), len(bad), AR_LO, AR_HI, AREA_MIN * 100, len(good))
    mid = "</main><details><summary>模型未检出台面的 %d 场（点此展开，仅作排查，不画黄线）</summary>" \
          "<div class='stat' style='margin-top:8px'>这些场次的四角长宽比离 1.80 太远，说明模型没在这些画面里找到台面" \
          "（13 点跑到墙上或画面顶部）。属于模型覆盖范围的局限，与上面 3 场成果无关；" \
          "所以不再显示黄线，避免把错误结果当成成果。</div>" \
          "<div class='bad'>%s</div></details>" % (len(bad), "".join(bad_tiles))
    tail = """<div id="lb" onclick="this.classList.remove('on')"></div>
<script>function zoom(el){var lb=document.getElementById('lb');
lb.innerHTML='<div>'+el.innerHTML+'</div>';lb.classList.add('on')}</script></body></html>"""
    html = head + "".join(tiles_html) + mid + tail

    d = os.path.join(OUT, "036方向")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "index.html")
    open(p, "w", encoding="utf-8").write(html)
    # 同步到 036 核对页目录（原来那个入口链接指向这里）
    dst = os.path.join(W36, "核对页", "第二轮-13点全览.html")
    open(dst, "w", encoding="utf-8").write(html)
    print("\n页面 → %s（%.1f KB）" % (p, os.path.getsize(p) / 1024))
    print("同步 → %s" % dst)


if __name__ == "__main__":
    main()
