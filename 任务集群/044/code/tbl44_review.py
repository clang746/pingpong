# -*- coding: utf-8 -*-
"""任务-044「核对台」生成器：多场次 × 多帧 → 可交互对比页面。

为什么单独做一个页面
--------------------
前面的结果页只有"人标 vs 自动"两条线，而人标本身是坏的（有的偏内 15%、有的偏外），
光看那个对比会把正确结果误判成错的。核对台把**四条线同时画出来**并且可以单独开关：
    · 人标（红）
    · SAM2 掩膜轮廓（绿，半透明填充）—— 判断"台面是哪块"的客观参照
    · 掩膜配准（黄）—— 让标准球台四边贴掩膜边界的解
    · 白线精配准（青）—— 在黄的基础上再压一遍白线
再加**三帧一致性**：固定机位下三帧四角应该几乎重合，散得多就说明这一场不稳。

用法：
    python analysis/tbl44_review.py                 # 全场次 × 3 帧
    python analysis/tbl44_review.py --n_frames 5    # 每场 5 帧
"""
import argparse
import base64
import glob
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import tbl44_geom as G          # noqa: E402
import tbl44_index as IDX      # noqa: E402
import tbl44_pipeline as PL    # noqa: E402
import tbl44_sam as S          # noqa: E402
import tbl44_sam2 as S2        # noqa: E402
import tbl44_sampose as SP     # noqa: E402
import tbl44_maskfit as MF     # noqa: E402
import tbl44_maskline as ML    # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
RPT = os.path.join(OUT, "核对台")


def b64_jpg(im, q=82):
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def contour_pts(mk, n=120):
    """掩膜轮廓 → 简化多边形点（给 SVG 画）。"""
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    ap = cv2.approxPolyDP(hull, 0.008 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    if len(ap) > n:
        step = int(np.ceil(len(ap) / n))
        ap = ap[::step]
    return ap.astype(int).tolist()


def fit_mask(mk, gray, grays, W, H):
    """单个掩膜 → 候选四角（多边形初值 + 掩膜配准 + 尺度扫描 + 白线精配准）。"""
    out = []
    r = S2.quad_poly(mk)
    mk2 = ML.strip_legs(mk, k_frac=0.012)
    pts = MF.mask_edge_points(mk2, n=300)
    if r is not None:
        iou0, q0 = r
        out.append(("poly", q0, iou0, None))
    if pts is None:
        return out
    seeds = [q for _, q, _, _ in out]
    if not seeds:
        cnts, _ = cv2.findContours(mk2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return out
        seeds = [IDX.canon(cv2.boxPoints(cv2.minAreaRect(
            max(cnts, key=cv2.contourArea))))]
    b = SP.quad_to_pose(seeds[0], W, H)
    if b is not None:
        _, pose0, f0 = b
        pose, f, info = MF.fit_pose_to_mask(pts, f0, W, H, pose0, fix_f=True)
        qf = G.quad_from_pose(pose, f, W, H)
        out.append(("fit", qf, ML.quad_fill(qf, mk2), f))
        sw = SP.scale_sweep(pose, f, mk2, W, H)
        if sw is not None:
            iou_s, qs, _, sc_s = sw
            out.append(("fit+s%.2f" % sc_s, qs, iou_s, f))
    # 白线精配准作为一条候选
    for nm, q, iou, f in list(out):
        if q is None or not grays:
            continue
        try:
            qp, _, _, fp = PL.refine_from_quad(grays, q, None, multi=True)
        except Exception:
            qp = None
        if qp is not None:
            out.append((nm + "+polish", qp, ML.quad_fill(qp, mk2),
                        (fp if fp else f)))
    return out


def fuse_masks(mks):
    """多帧掩膜取中值：固定机位下台面不动、人和球在动，中值能把遮挡吃掉。"""
    if len(mks) == 1:
        return mks[0]
    st = np.stack([m.astype(np.float32) for m in mks])
    med = np.median(st, axis=0)
    mk = (med > 0.5).astype(np.uint8)
    mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lb, stt, _ = cv2.connectedComponentsWithStats(mk, 8)
    if n <= 1:
        return mks[0]
    i = int(np.argmax(stt[1:, cv2.CC_STAT_AREA])) + 1
    return (lb == i).astype(np.uint8)


def frames_masks(m, bgr_list, bbox):
    """每帧跑一遍 SAM2，返回 [(prompt_tag, [该 prompt 的每帧掩膜])]。"""
    per = {}
    for bgr in bgr_list:
        ms = S.masks_from_sam(m, bgr, bbox)
        for mk, tag in ms:
            per.setdefault(tag, []).append(mk)
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_frames", type=int, default=3)
    ap.add_argument("--session", default=None, nargs="*")
    ap.add_argument("--max_w", type=int, default=960)
    a = ap.parse_args()
    from ultralytics import SAM
    m = SAM(os.path.join(OUT, "weights", "sam2.1_b.pt"))
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    bb = {r["sk"]: r for r in json.load(open(os.path.join(OUT, "diag", "bbox.json"),
                                            encoding="utf-8")) if r.get("ok")}
    sks = (a.session if a.session else sorted(k for k, v in idx.items() if v.get("corners")))
    os.makedirs(RPT, exist_ok=True)
    cards = []
    print("%-26s %-20s %6s %7s %8s %7s" % ("场次", "方式", "IoU", "帧σ", "相机离地", "用时s"))
    import time
    for sk in sks:
        if sk not in bb:
            continue
        d = os.path.join(OUT, "data", G.dir_of(sk))
        fs = sorted(glob.glob(os.path.join(d, "f*.jpg")))
        if not fs:
            continue
        # ★ 主帧必须用「自己合成的中值背景」：人标是在平台背景帧坐标系下标的，
        #   固定机位下帧与帧几何一致，所以中值背景与人标同坐标系；而"最清晰帧"
        #   在动镜头场次会整体平移，画上去就偏（这就是之前误判"人标坏了"的原因）。
        medp = os.path.join(d, "_medbg.jpg")
        ims = []
        if os.path.exists(medp):
            im = G.imread_safe(medp)
            if im is not None:
                if im.shape[1] > a.max_w:
                    s = a.max_w / im.shape[1]
                    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                ims = [im]
        if not ims:
            pick = [fs[i] for i in np.linspace(0, len(fs) - 1,
                                               min(a.n_frames, len(fs))).astype(int)]
            for p in pick:
                im = G.imread_safe(p)
                if im is None:
                    continue
                if im.shape[1] > a.max_w:
                    s = a.max_w / im.shape[1]
                    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                ims.append(im)
        if not ims:
            continue
        H, W = ims[0].shape[:2]
        grays = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in ims]
        b = [x * (W / bb[sk]["W"]) for x in bb[sk]["bbox"]]
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        L = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        t0 = time.time()
        per = frames_masks(m, ims, b)
        if not per:
            print("%-26s 失败" % sk)
            continue
        # 每个 prompt 跨帧取中值 → 得到若干"干净掩膜"，各自配准，选 IoU 最好的
        cands = []
        for tag, lst in per.items():
            mkm = fuse_masks(lst)
            for c in fit_mask(mkm, grays[0], grays, W, H):
                nm, q, iou, fb = c
                if q is None:
                    continue
                cands.append(dict(tag=tag + "/" + nm, quad=q, iou=float(iou),
                                  f=fb, mask=mkm))
        if not cands:
            print("%-26s 失败" % sk)
            continue
        # 选择：IoU 为主，polish 版本加一点权重（它是白线自洽的）
        for c in cands:
            c["sc"] = c["iou"] + (0.04 if c["tag"].endswith("+polish") else 0.0)
        rep = max(cands, key=lambda z: z["sc"])
        # 拆成"黄=掩膜配准"和"青=白线精配准"两条线，便于对比
        if rep["tag"].endswith("+polish"):
            _base_tag = rep["tag"][:-7]
            _base = [c for c in cands if c["tag"] == _base_tag]
            q_fit, q_pol = (_base[0]["quad"] if _base else rep["quad"]), rep["quad"]
        else:
            q_fit, q_pol = rep["quad"], None
            _p = [c for c in cands if c["tag"] == rep["tag"] + "+polish"]
            if _p:
                q_pol = _p[0]["quad"]
        dt = time.time() - t0
        # 稳定性：各帧单独配出的掩膜（同 prompt）与融合掩膜的 IoU 离散度
        lst = per[rep["tag"].split("/")[0]]
        if len(lst) > 1:
            ious = [ML.quad_fill(rep["quad"], x) for x in lst]
            dev = float(np.std(ious))
            iou_min = float(np.min(ious))
        else:
            dev, iou_min = 0.0, rep["iou"]
        # 相机离地（用配准位姿反解）
        camh = -1.0
        try:
            cp = G.pose_candidates(rep["quad"], rep["f"], W, H, G.L_TABLE, G.W_TABLE, top_n=1)
            if cp:
                R, _ = cv2.Rodrigues(np.asarray(cp[0]["rvec"], float))
                C = -R.T @ np.asarray(cp[0]["tvec"], float)
                camh = float(C[2] + 0.76)
        except Exception:
            pass
        print("%-26s %-20s %6.3f %7.3f %8.2f %7.1f"
              % (sk, rep["tag"][:20], rep["iou"], dev, camh, dt))
        # 画图
        vis = ims[len(ims) // 2].copy()
        hexs = {
            "truth": "%.1f,%.1f ",
        }
        cards.append(dict(
            sk=sk, W=W, H=H, L=L, iou=rep["iou"], tag=rep["tag"],
            frame_consist=dev, mask_iou_min=iou_min,
            cam_h=camh, dt=dt, n_frame=len(ims),
            img=b64_jpg(vis),
            truth=qt.tolist(), quad=q_fit.tolist(),
            quad_polish=(None if q_pol is None else q_pol.tolist()),
            contour=contour_pts(rep["mask"]),
            f=rep["f"],
        ))
    json.dump([{k: v for k, v in c.items() if k != "img"} for c in cards],
              open(os.path.join(OUT, "diag", "review.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    html = build_html(cards)
    p = os.path.join(RPT, "index.html")
    open(p, "w", encoding="utf-8").write(html)
    # 共用自动保存脚本必须放在页面同目录（核对台 iframe 里走相对路径）
    js = os.path.join(HERE, "review35_autosave.js")
    if os.path.exists(js):
        import shutil
        shutil.copy(js, os.path.join(RPT, "review35_autosave.js"))
    print("\n→ %s  (%.1f MB, %d 张)" % (p, len(html) / 1e6, len(cards)))


HEAD_HTML = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>球台识别核对台</title>
<script charset="utf-8" src="review35_autosave.js?hub41=p044&hub41_key=pp044_judge"></script>
<style>
:root{--bg:#0f1115;--card:#171a21;--fg:#e6e8ee;--dim:#8b93a7;
      --truth:#ff3b30;--mask:#34d399;--fit:#fbbf24;--polish:#22d3ee;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
     font:14px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:20;background:rgba(15,17,21,.95);
       backdrop-filter:blur(8px);border-bottom:1px solid #262b36;padding:12px 20px}
h1{margin:0 0 8px;font-size:17px;font-weight:600}
.stat{color:var(--dim);font-size:13px}
.stat b{color:var(--fg)}
.ctrl{display:flex;gap:16px;flex-wrap:wrap;margin-top:10px;font-size:13px}
.ctrl label{display:flex;align-items:center;gap:5px;cursor:pointer;user-select:none}
.sw{width:11px;height:11px;border-radius:2px;display:inline-block}
main{padding:16px 20px 60px;display:grid;gap:16px;
     grid-template-columns:repeat(auto-fill,minmax(430px,1fr))}
.card{background:var(--card);border:1px solid #262b36;border-radius:10px;overflow:hidden}
.card.warn{border-color:#4a3a1a}
.wrap{position:relative;cursor:zoom-in;background:#000;line-height:0}
.wrap img{width:100%;display:block}
.wrap svg{position:absolute;inset:0;width:100%;height:100%}
.ln{fill:none;vector-effect:non-scaling-stroke}
.maskfill{fill:rgba(52,211,153,.16);stroke:none}
.maskedge{stroke:var(--mask);stroke-width:1.5;stroke-dasharray:5 4;opacity:.9}
.truth{stroke:var(--truth);stroke-width:2}
.fit{stroke:var(--fit);stroke-width:2}
.polish{stroke:var(--polish);stroke-width:2}
.meta{padding:10px 12px}
.hd{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px}
.badge{font-size:12px;padding:2px 8px;border-radius:999px;white-space:nowrap}
.b-ok{background:rgba(52,211,153,.15);color:var(--mask)}
.b-warn{background:rgba(251,191,36,.15);color:var(--fit)}
table{width:100%;border-collapse:collapse;font-size:12.5px;color:var(--dim)}
td{padding:2px 0} td:last-child{text-align:right;color:var(--fg);font-variant-numeric:tabular-nums}
.judge{display:flex;gap:6px;margin-top:9px;padding-top:9px;border-top:1px solid #262b36;align-items:center}
.jbtn{background:#20242e;border:1px solid #2f3644;color:#c8cede;border-radius:6px;
      padding:3px 11px;font-size:12.5px;cursor:pointer;font-family:inherit}
.jbtn:hover{border-color:#3f4a5e}
.jbtn.on{background:#1d4ed8;border-color:#2563eb;color:#fff}
.jbtn.on[data-v="不对"]{background:#b91c1c;border-color:#dc2626}
.jbtn.on[data-v="看不清"]{background:#a16207;border-color:#ca8a04}
.jnote{flex:1;min-width:60px;background:#0f1115;border:1px solid #2f3644;color:var(--fg);
       border-radius:6px;padding:3px 8px;font-size:12.5px;font-family:inherit}
body.hide-truth .truth{display:none}
body.hide-mask .maskfill,body.hide-mask .maskedge{display:none}
body.hide-fit .fit{display:none}
body.hide-polish .polish{display:none}
body.only-ok .card.warn{display:none}
#lb{position:fixed;inset:0;background:#000;z-index:99;display:none;overflow:auto;cursor:zoom-out}
#lb.on{display:block}
#lb img{width:100%;display:block}
#lb .wrap{position:relative}
</style></head><body>
<header>
  <h1>球台识别核对台 <span class="stat" style="font-weight:400">— 已判 <b id="jcnt">0</b> / @N@</span></h1>
  <div class="stat">与掩膜 IoU 中位 <b>@MED@</b> · IoU≥0.85 合格 <b>@OK@</b> 个
    &nbsp;|&nbsp; 绿=SAM2 掩膜轮廓（台面参照） 红=人工标注 黄=掩膜配准 青=白线精配准</div>
  <div class="ctrl">
    <label><input type="checkbox" checked onchange="tg('hide-truth',!this.checked)"><span class="sw" style="background:#ff3b30"></span>人工标注</label>
    <label><input type="checkbox" checked onchange="tg('hide-mask',!this.checked)"><span class="sw" style="background:#34d399"></span>SAM2 掩膜</label>
    <label><input type="checkbox" checked onchange="tg('hide-fit',!this.checked)"><span class="sw" style="background:#fbbf24"></span>掩膜配准</label>
    <label><input type="checkbox" onchange="tg('hide-polish',!this.checked)"><span class="sw" style="background:#22d3ee"></span>白线精配准</label>
    <label><input type="checkbox" onchange="tg('only-ok',this.checked)">只看合格（IoU≥0.85）</label>
    <label><input type="checkbox" onchange="tg('only-todo',this.checked)">只看未判</label>
    <span class="stat">点图片放大，再点关闭；判断自动存盘</span>
  </div>
</header>
<main>"""

TAIL_HTML = """</main>
<div id="lb" onclick="this.classList.remove('on')"></div>
<script>
var KEY='pp044_judge';
function jall(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}
function jsave(id,sel,note){
  var a=jall(); a[id]=a[id]||{};
  if(sel!==undefined) a[id].sel=sel;
  if(note!==undefined) a[id].note=note;
  localStorage.setItem(KEY, JSON.stringify(a));   /* 共用脚本会拦下并 POST 存盘 */
  jpaint();
}
function jpaint(){
  var a=jall(), n=0;
  document.querySelectorAll('.judge').forEach(function(d){
    var id=d.getAttribute('data-id'), o=a[id]||{}, cur=o.sel||'';
    if(cur) n++;
    d.querySelectorAll('.jbtn').forEach(function(b){
      b.classList.toggle('on', b.getAttribute('data-v')===cur);
    });
    var t=d.querySelector('.jnote');
    if(t && t.value!==(o.note||'')) t.value=o.note||'';
    var card=d.closest('.card');
    if(card){ card.classList.toggle('judged-no', cur==='不对'); card.classList.toggle('judged-yes', cur==='对'); }
  });
  var e=document.getElementById('jcnt'); if(e) e.textContent=n;
}
function tg(cls,on){document.body.classList.toggle(cls,!!on)}
function zoom(el){
  var lb=document.getElementById('lb');
  lb.innerHTML='<div class="wrap">'+el.innerHTML+'</div>';
  lb.classList.add('on');
}
document.addEventListener('DOMContentLoaded', function(){
  document.querySelectorAll('.judge').forEach(function(d){
    d.addEventListener('click', function(e){
      var b=e.target.closest ? e.target.closest('.jbtn') : null;
      if(!b) return;
      var id=d.getAttribute('data-id'), cur=(jall()[id]||{}).sel||'';
      jsave(id, cur===b.getAttribute('data-v') ? '' : b.getAttribute('data-v'));
    });
  });
  document.querySelectorAll('.jnote').forEach(function(t){
    t.addEventListener('change', function(){
      jsave(t.closest('.judge').getAttribute('data-id'), undefined, t.value);
    });
  });
  jpaint();
});
</script></body></html>"""


def build_html(cards):
    import html as H
    ok = sum(1 for c in cards if c["iou"] >= 0.85)
    med = float(np.median([c["iou"] for c in cards])) if cards else 0.0
    rows = []
    for c in sorted(cards, key=lambda z: -z["iou"]):
        pts = lambda q: " ".join("%.1f,%.1f" % (p[0], p[1]) for p in q)
        pol = ""
        if c["quad_polish"] is not None:
            pol = ('<polygon class="ln polish" points="%s"/>' % pts(c["quad_polish"]))
        good = c["iou"] >= 0.85
        cls = "good" if good else "warn"
        bcls = "b-ok" if good else "b-warn"
        sk = H.escape(c["sk"])
        rows.append(
            '<div class="card %s" data-iou="%.3f">'
            '<div class="wrap" onclick="zoom(this)">'
            '<img src="data:image/jpeg;base64,%s">'
            '<svg viewBox="0 0 %d %d" preserveAspectRatio="none">'
            '<polygon class="ln maskfill" points="%s"/>'
            '<polygon class="ln maskedge" points="%s"/>'
            '<polygon class="ln truth" points="%s"/>'
            '<polygon class="ln fit" points="%s"/>%s</svg></div>'
            '<div class="meta">'
            '<div class="hd"><b>%s</b><span class="badge %s">IoU %.3f</span></div>'
            '<table>'
            '<tr><td>方式</td><td>%s</td></tr>'
            '<tr><td>帧间稳定性</td><td>&#963; %.3f &#26368;&#24046; %.3f %d&#24103;</td></tr>'
            '<tr><td>相机离地</td><td>%.2f m</td></tr>'
            '<tr><td>台长</td><td>%.0f px</td></tr>'
            '</table>'
            '<div class="judge" data-id="%s">'
            '<button class="jbtn" data-v="&#23545;">&#23545;</button>'
            '<button class="jbtn" data-v="&#19981;&#23545;">&#19981;&#23545;</button>'
            '<button class="jbtn" data-v="&#30475;&#19981;&#28165;">&#30475;&#19981;&#28165;</button>'
            '<input class="jnote" placeholder="&#22791;&#27880;">'
            '</div></div></div>'
            % (cls, c["iou"], c["img"], c["W"], c["H"],
               pts(c["contour"]), pts(c["contour"]), pts(c["truth"]), pts(c["quad"]), pol,
               sk, bcls, c["iou"], H.escape(c["tag"]),
               c["frame_consist"], c["mask_iou_min"], c["n_frame"], c["cam_h"], c["L"], sk))
    head = (HEAD_HTML.replace("@N@", str(len(cards)))
            .replace("@MED@", "%.3f" % med).replace("@OK@", str(ok)))
    body = head + "".join(rows) + TAIL_HTML
    # 「只看未判」用 CSS 做不到（要 JS），换成 JS 过滤
    body = body.replace("body.only-ok .card.warn{display:none}",
                        "body.only-ok .card.warn{display:none}\n"
                        "body.only-todo .card.judged-yes,body.only-todo .card.judged-no{display:none}")
    return body


if __name__ == "__main__":
    main()
