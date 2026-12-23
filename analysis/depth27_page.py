#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成本机查看页（只给用户看，不上传；AI 不打开里面的图）。

    python analysis/depth27_page.py                 # 服务器上跑，生成到 out/查看页
    python analysis/depth27_page.py --per-clip 8

## 每行长什么样

每段视频取 8 帧（优先"手臂朝镜头"的帧），每帧一行四张小图：
  1. 原画面；
  2. `dav2_l` 深度图（色条按实际配色标注，近红远蓝或近蓝远红，图例写在标题里）；
  3. `vda_l` 深度图（降配：input_size 392）；
  4. 平台骨架画在原画面上，**每个关节按深度着色**（同一套色条），
     腕/肘/肩旁边标 4D-Humans 的前后顺序（"腕在肘前/后"）。

每行三个按钮「深度看着对 / 不对 / 说不准」+ 备注框，内容存 localStorage，一键导出 json。

页首放三张总表：第 5、6、7 步的数字（从结果 csv 读），再加闪烁曲线图。

## 规矩

- 图都是我们视频的画面，**这个网页只在本机打开，不上传**；
- 生成脚本自己**不打开**图：写完只做程序检查（html 能解析、引用的图片都在、行数对）。
"""
import argparse
import csv
import html
import io
import json
import os
import sys
from html.parser import HTMLParser

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import depth27_run as R       # noqa: E402
import depth27_paths as P     # noqa: E402

HALPE_LIMBS = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
               (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
               (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
               (0, 5), (0, 6)]
BODY25 = dict(rsh=2, rel=3, rwr=4, lsh=5, lel=6, lwr=7)


def load_clips():
    p = os.path.join(P.out_dir(), "clips.csv")
    rows = []
    if os.path.isfile(p):
        with io.open(p, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    return rows


def load_csv(name):
    p = os.path.join(P.out_dir(), name)
    if not os.path.isfile(p):
        return None
    with io.open(p, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table_html(rows, cols=None, title=""):
    if not rows:
        return "<p class=miss>（%s：还没生成）</p>" % html.escape(title)
    cols = cols or list(rows[0])
    h = ["<table><tr>" + "".join("<th>%s</th>" % html.escape(c) for c in cols) + "</tr>"]
    for r in rows:
        h.append("<tr>" + "".join("<td>%s</td>" % html.escape(str(r.get(c, "")))
                                  for c in cols) + "</tr>")
    h.append("</table>")
    return "\n".join(h)


def model_inverted(name):
    """从表平面检查汇总看方向是不是反的（过半不对才翻，保证近=红）。

    dir_ok 形如 '22/22'：方向正确条数 / 总条数。
    2026-11-06 勘误：旧写法用 startswith('1/') 判断，永远匹配不上
    '22/22'，会把所有模型误判成「反了」，深度图整体翻成近=蓝。
    """
    for f in os.listdir(P.out_dir()) if os.path.isdir(P.out_dir()) else []:
        if f.startswith("表平面检查_汇总") and f.endswith("_%s.csv" % name):
            rows = load_csv(f)
            if not rows:
                return False
            good = total = 0
            for r in rows:
                try:
                    a, b = (int(x) for x in str(r.get("dir_ok", "")).split("/"))
                except (ValueError, AttributeError):
                    continue
                good += a
                total += b
            return total > 0 and good < total / 2.0
    return False


def pick_frames(vid, c, per_clip):
    """优先"手臂朝镜头"的帧（前臂与光轴余弦大），尽量在时间上分散。"""
    frames_all = []
    cos = {}
    p3 = os.path.join(P.wb11(), "clips", "%d_3d.npz" % vid)
    pk = os.path.join(P.wb11(), "clips", "%d_kp.npz" % vid)
    if os.path.isfile(p3) and os.path.isfile(pk):
        d3 = np.load(p3, allow_pickle=True)
        kp = np.load(pk, allow_pickle=True)
        j3 = d3["joints3d"]
        fr = np.asarray(kp["frames"]).astype(int)
        n = min(len(fr), len(j3))
        ws, we = int(c["win_start"]), int(c["win_end"])
        for i in range(n):
            if not (ws <= fr[i] <= we):
                continue
            best = 0.0
            for sh, el, wr in ((5, 6, 7), (2, 3, 4)):
                d = j3[i][wr] - j3[i][el]
                nv = float(np.linalg.norm(d))
                if nv > 1e-6:
                    best = max(best, abs(float(d[2])) / nv)
            cos[int(fr[i])] = best
            frames_all.append(int(fr[i]))
    if not frames_all:
        ws, we = int(c["win_start"]), int(c["win_end"])
        span = max(1, we - ws)
        return [ws + int(span * (k + 0.5) / per_clip) for k in range(per_clip)]

    order = sorted(frames_all, key=lambda f: -cos.get(f, 0))
    picked = []
    for f in order:
        if all(abs(f - g) >= 12 for g in picked):
            picked.append(f)
        if len(picked) == per_clip:
            break
    if len(picked) < per_clip:
        for f in frames_all[::max(1, len(frames_all) // per_clip)]:
            if f not in picked:
                picked.append(f)
            if len(picked) == per_clip:
                break
    return sorted(picked)


def colorize(depth, invert):
    d = np.asarray(depth, np.float32)
    if invert:
        d = -d
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    x = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    return cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_JET)


def draw_skeleton(rgb, kpts, jd, jd_invert, j3row):
    im = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    lo, hi = np.nanpercentile(jd, 5), np.nanpercentile(jd, 95)
    def col(v):
        x = float(np.clip(((v if not jd_invert else -v) - (lo if not jd_invert else -hi))
                          / max(abs(hi - lo), 1e-6), 0, 1))
        b, g, r = cv2.applyColorMap(np.uint8([[int(x * 255)]]), cv2.COLORMAP_JET)[0, 0]
        return int(b), int(g), int(r)
    for a, b in HALPE_LIMBS:
        if np.isfinite(kpts[a]).all() and np.isfinite(kpts[b]).all():
            cv2.line(im, tuple(np.int32(kpts[a])), tuple(np.int32(kpts[b])),
                     (200, 200, 200), 1, cv2.LINE_AA)
    for j in range(len(kpts)):
        if not np.isfinite(jd[j]) or not np.isfinite(kpts[j]).all():
            continue
        cv2.circle(im, tuple(np.int32(kpts[j])), 4, col(jd[j]), -1, cv2.LINE_AA)
    # 4D-Humans 前后顺序
    def rel(i3a, i3b):
        return "前" if j3row[i3a][2] < j3row[i3b][2] else "后"
    txt = []
    for side, (wr, el, sh) in (("L", (7, 6, 5)), ("R", (4, 3, 2))):
        txt.append("%s 腕在肘%s" % ("左" if side == "L" else "右", rel(wr, el)))
        txt.append("%s 肘在肩%s" % ("左" if side == "L" else "右", rel(el, sh)))
    for k, s in enumerate(txt):
        cv2.putText(im, s, (8, 22 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(im, s, (8, 22 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 1, cv2.LINE_AA)
    return im


class Check(HTMLParser):
    def __init__(self):
        super().__init__()
        self.imgs, self.rows = [], 0
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "img":
            self.imgs.append(a.get("src", ""))
        if tag == "div" and "row" in (a.get("class") or "").split():
            self.rows += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-clip", type=int, default=8)
    ap.add_argument("--dav2", default="dav2_l")
    ap.add_argument("--vda", default="vda_l")
    ap.add_argument("--dav2-size", type=int, default=518)
    ap.add_argument("--vda-size", type=int, default=392)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    out = a.out or os.path.join(P.out_dir(), "查看页")
    imgdir = os.path.join(out, "图")
    os.makedirs(imgdir, exist_ok=True)
    curves_out = os.path.join(out, "闪烁图")
    os.makedirs(curves_out, exist_ok=True)

    clips = load_clips()
    if not clips:
        print("[错] 没有 clips.csv")
        return 2

    import shutil
    src_curves = os.path.join(P.out_dir(), "闪烁")
    if os.path.isdir(src_curves):
        for f in os.listdir(src_curves):
            if f.endswith(".png"):
                shutil.copyfile(os.path.join(src_curves, f), os.path.join(curves_out, f))

    inv_dav2 = model_inverted(a.dav2)
    inv_vda = model_inverted(a.vda)
    print("方向翻转: %s=%s %s=%s" % (a.dav2, inv_dav2, a.vda, inv_vda))
    # 2026-11-06 勘误：图例必须按实际翻转状态写，不能写死「近红远蓝」。
    legend_d = "近蓝远红" if inv_dav2 else "近红远蓝"
    legend_v = "近蓝远红" if inv_vda else "近红远蓝"
    if inv_dav2 == inv_vda:
        legend_top = "近=蓝，远=红" if inv_dav2 else "近=红，远=蓝"
    else:
        legend_top = "%s：%s；%s：%s" % (a.dav2, legend_d, a.vda, legend_v)
    print("色条: %s" % legend_top)

    body = []
    total_rows = 0
    m_dav2, _, kind_d, _ = R.build_model(a.dav2, "cuda")
    m_vda, _, _, _ = R.build_model(a.vda, "cuda")
    for c in clips:
        vid = int(c["id"])
        vp = P.video_path(vid, c["path"])
        if not vp:
            print("[跳] v%d 视频不在" % vid)
            continue
        p3 = os.path.join(P.wb11(), "clips", "%d_3d.npz" % vid)
        pk = os.path.join(P.wb11(), "clips", "%d_kp.npz" % vid)
        j3 = np.load(p3, allow_pickle=True)["joints3d"] if os.path.isfile(p3) else None
        kpd = np.load(pk, allow_pickle=True) if os.path.isfile(pk) else None
        kp_map = {}
        if kpd is not None:
            fr = np.asarray(kpd["frames"]).astype(int)
            for i, f in enumerate(fr):
                kp_map[int(f)] = (kpd["kpts"][i], kpd["scores"][i], i)

        pick = pick_frames(vid, c, a.per_clip)
        frames, fps, (h, w), got = R.read_frames(vp, pick)
        print("v%d 选 %d 帧 %s" % (vid, len(got), got))

        # 深度
        dd = [np.asarray(m_dav2.infer_image(f.astype(np.float32) / 255.0,
                                            a.dav2_size), np.float32) for f in frames]
        arr = np.stack(frames)
        dv, _ = m_vda.infer_video_depth(arr, fps, input_size=a.vda_size,
                                        device="cuda", fp32=False)
        dv = np.asarray(dv, np.float32)

        body.append("<h2>v%d · %s</h2>" % (vid, html.escape(c["session"])))
        for k, fid in enumerate(got):
            rowid = "v%d_f%d" % (vid, fid)
            # 骨架图
            skel = None
            jd = None
            if fid in kp_map:
                k2, s2, i3 = kp_map[fid]
                jd = R.sample_joints(dd[k], k2, s2)
                if j3 is not None and i3 < len(j3):
                    skel = draw_skeleton(frames[k], k2.astype(np.float32), jd,
                                         inv_dav2, j3[i3])
            # 原图 + 两张深度图
            orig = cv2.cvtColor(frames[k], cv2.COLOR_RGB2BGR)
            dimg_d = colorize(dd[k], inv_dav2)
            dimg_v = colorize(dv[k], inv_vda)
            for tag, im in (("orig", orig), ("dav2", dimg_d), ("vda", dimg_v),
                            ("skel", skel)):
                if im is None:
                    continue
                im2 = cv2.resize(im, (420, int(round(420 * h / w))),
                                 interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(imgdir, "%s_%s.jpg" % (rowid, tag)), im2,
                            [cv2.IMWRITE_JPEG_QUALITY, 82])
            t = fid / float(fps)
            figs = [
                ("原画面", "%s_orig.jpg" % rowid),
                ("%s 深度（%s）" % (a.dav2, legend_d), "%s_dav2.jpg" % rowid),
                ("%s 深度（%s，%d）" % (a.vda, legend_v, a.vda_size), "%s_vda.jpg" % rowid),
                ("骨架按深度着色 + 4D-Humans 前后", "%s_skel.jpg" % rowid if skel is not None else ""),
            ]
            parts = []
            for cap, fn in figs:
                if fn:
                    parts.append("<figure><img src=\"图/%s\"><figcaption>%s</figcaption></figure>"
                                 % (fn, html.escape(cap)))
                else:
                    parts.append("<figure><div class=miss>这帧没有骨架数据</div></figure>")
            body.append(
                "<div class=row id=%s><div class=hd>v%d 帧 %d · %.2f s</div>"
                "<div class=pics>%s</div>"
                "<div class=judge data-id=%s>"
                "<button data-v=对>深度看着对</button><button data-v=不对>不对</button>"
                "<button data-v=说不准>说不准</button>"
                "<input placeholder=\"备注：哪张图的哪块不对\"></div></div>"
                % (rowid, vid, fid, t, "".join(parts), rowid))
            total_rows += 1

    # 页首三张表
    t5 = ""
    for f in sorted(os.listdir(P.out_dir())):
        if f.startswith("表平面检查_汇总") and f.endswith(".csv"):
            t5 += "<h3>%s</h3>" % html.escape(f) + table_html(load_csv(f), None, f)
    t6 = ""
    for f in sorted(os.listdir(P.out_dir())):
        if f.startswith("闪烁检查") and f.endswith(".csv"):
            t6 += "<h3>%s</h3>" % html.escape(f) + table_html(load_csv(f), None, f)
    t7 = ""
    for f in sorted(os.listdir(P.out_dir())):
        if f.startswith("关节一致性_汇总") and f.endswith(".csv"):
            t7 += "<h3>%s</h3>" % html.escape(f) + table_html(load_csv(f), None, f)
    curve_imgs = "".join("<figure><img src=\"闪烁图/%s\"><figcaption>%s</figcaption></figure>"
                         % (html.escape(f), html.escape(f))
                         for f in sorted(os.listdir(curves_out)) if f.endswith(".png"))

    page = """<!doctype html><html lang=zh-CN>
<script charset="utf-8" src="review35_autosave.js"></script><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>深度模型检查（本机查看）</title>
<style>
body{margin:0;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;background:#f4f1ea;color:#2a2419}
.top{position:sticky;top:0;background:#2a2419;color:#fff;padding:10px 16px;z-index:9;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.top button{background:#f0c040;border:0;border-radius:4px;padding:6px 12px;font-weight:600;cursor:pointer}
.wrap{max-width:1200px;margin:0 auto;padding:16px}
h2{margin:30px 0 8px;border-bottom:2px solid #2a2419}
h3{margin:16px 0 4px;font-size:15px;color:#6b5300}
table{border-collapse:collapse;font-size:12.5px;background:#fffdf7}
th,td{border:1px solid #ddd2b8;padding:3px 7px}
.row{background:#fffdf7;border:1px solid #ddd2b8;border-radius:6px;padding:10px 12px;margin:14px 0}
.hd{font-weight:600;margin-bottom:6px}
.pics{display:flex;gap:10px;flex-wrap:wrap}
figure{margin:0;width:420px}figure img{width:100%;display:block;border-radius:4px}
figcaption{font-size:12.5px;color:#7a6b52}
.miss{background:#eee6d2;padding:20px;border-radius:4px;color:#6b5300;font-size:13px}
.judge{margin-top:8px;display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.judge button{border:1px solid #b9a77c;background:#fff;border-radius:4px;padding:4px 10px;cursor:pointer}
.judge button.on{background:#2b5797;color:#fff;border-color:#2b5797}
.judge input{flex:1;min-width:220px;padding:5px 8px;border:1px solid #b9a77c;border-radius:4px}
</style>
<div class=top><b>深度模型检查（本机查看）</b><span id=cnt></span>
<button id=exp>导出我的判断</button><span style="font-size:13px">（填的内容自动存在这个浏览器里；这个网页只在你电脑上，不上传）</span></div>
<div class=wrap>
<p>一共 __TOTAL__ 行。每行四张图：原画面、__DAV2__ 深度、__VDA__ 深度、骨架按深度着色（腕/肘/肩旁标了 4D-Humans 的前后顺序）。<b>色条：__LEGEND__</b>（图例按本页图片的实际配色生成）；深度是相对的，只能看谁更近/谁更远，不能当米数。请按"深度看着对不对"点按钮或写备注。</p>
<h2>总表（第 5、6、7 步的数字）</h2>
<h3>检查一：球台平面</h3>__T5__
<h3>检查二：背景闪烁</h3>__T6__
__CURVES__
<h3>检查三：关节前后一致性</h3>__T7__
__BODY__
</div>
<script>
var KEY='pp_depth27_judge';
function load(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}
function save(d){try{localStorage.setItem(KEY,JSON.stringify(d))}catch(e){}}
var D=load();
function paint(){var n=0;document.querySelectorAll('.judge').forEach(function(j){var id=j.dataset.id,v=D[id]||{};
 j.querySelectorAll('button').forEach(function(b){b.classList.toggle('on',(v.tags||[]).indexOf(b.dataset.v)>=0)});
 var inp=j.querySelector('input');if(document.activeElement!==inp)inp.value=v.note||'';
 if((v.tags&&v.tags.length)||v.note)n++;});document.getElementById('cnt').textContent='已判断 '+n+' / __TOTAL__';}
document.querySelectorAll('.judge').forEach(function(j){var id=j.dataset.id;
 j.querySelectorAll('button').forEach(function(b){b.onclick=function(){var v=D[id]||{tags:[],note:''};v.tags=v.tags||[];
  var i=v.tags.indexOf(b.dataset.v);if(i>=0)v.tags.splice(i,1);else v.tags.push(b.dataset.v);D[id]=v;save(D);paint();}});
 j.querySelector('input').oninput=function(){var v=D[id]||{tags:[],note:''};v.note=this.value;D[id]=v;save(D);paint();};});
document.getElementById('exp').onclick=function(){
 var out={导出时间:new Date().toISOString(),条目:[]};
 document.querySelectorAll('.row').forEach(function(s){var id=s.id,v=D[id]||{};
  out.条目.push({id:id,视频:s.querySelector('.hd').textContent,判断:(v.tags||[]).join('、'),备注:v.note||''});});
 var b=new Blob([JSON.stringify(out,null,1)],{type:'application/json'});var a=document.createElement('a');
 a.href=URL.createObjectURL(b);a.download='depth27判断.json';a.click();};
paint();
</script></html>"""
    page = (page.replace("__TOTAL__", str(total_rows))
                .replace("__DAV2__", html.escape(a.dav2))
                .replace("__VDA__", html.escape(a.vda))
                .replace("__LEGEND__", html.escape(legend_top))
                .replace("__T5__", t5).replace("__T6__", t6).replace("__T7__", t7)
                .replace("__CURVES__", "<div class=pics>%s</div>" % curve_imgs if curve_imgs else "")
                .replace("__BODY__", "\n".join(body)))
    ipath = os.path.join(out, "index.html")
    with io.open(ipath, "w", encoding="utf-8") as f:
        f.write(page)

    # 程序自检（不打开图）
    ck = Check()
    with io.open(ipath, encoding="utf-8") as f:
        ck.feed(f.read())
    missing = [s for s in ck.imgs if not os.path.isfile(os.path.join(out, s))]
    expect_rows = len(clips) * a.per_clip
    print("写好 %s" % ipath)
    print("  行数 %d（应为 %d）  图片引用 %d 个  缺图 %d"
          % (ck.rows, expect_rows, len(ck.imgs), len(missing)))
    if missing:
        print("  [差] 缺图:", missing[:5])
    return 0


if __name__ == "__main__":
    sys.exit(main())
