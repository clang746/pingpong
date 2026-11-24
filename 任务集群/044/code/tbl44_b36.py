# -*- coding: utf-8 -*-
"""任务-044 复查 036 第二轮（学长 13 关键点模型 segformerpp_b2）。

用户 2026-11-11：「你把 036 那个方向继续做下去，我感觉那个方向已经挺准的了，
多跑几个图片让我看看效果，还是放在核对台 036 第二轮」

**只读 036 的结果，不改它的任何文件**（036 有自己的工作树和分支，规矩见 CLAUDE.md）。
产物写到 044 自己的工作区。

★ 两个已确认的关键事实（都是本脚本踩出来的）：
  1. `kpts13` 的坐标**已经是原图坐标系**，不需要按 1920x1080 缩放。
     json 里那句 `"map": "x*(W/1920), y*(H/1080)"` 是误导 —— 缩了之后误差
     从 15% 变 28%（联调测试）、14% 变 40%（ball_trajectory__side）。
  2. `corners` 里 4 个点的顺序是 **[近右, 远右, 近左, 远左]**，是**交叉序不是环序**。
     直接拿去算角点误差会得到 132 px 的假结果（联调测试），
     先 `IDX.canon()` 重排成环序后是 **3.9 px**。
     036 当时判断「只过 2/12」很可能就是这个排序问题造成的低估。

用法：
  python analysis/tbl44_b36.py            # 出图 + json
  python analysis/tbl44_b36.py --page     # 再生成核对台页面
"""
import argparse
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


def q_from_kpts(k, order=None):
    """13 点 → 台面四角（**必须 canon 重排成环序**）。"""
    q = np.asarray(k, float)[CI][:, :2]
    if order == "raw":
        return q
    return IDX.canon(q)


def load_one(p):
    d = json.load(open(p, encoding="utf-8"))
    sk = d["session_key"]
    bp = os.path.join(W36, "upload_bg", "%s.jpg" % d["video_id"])
    img = G.imread_safe(bp)
    if img is None:
        return None
    return d, sk, img


def collect():
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    rows = []
    for p in sorted(glob.glob(os.path.join(W36, "utt6", "B_*.json"))):
        r = load_one(p)
        if r is None:
            continue
        d, sk, img = r
        H, W = img.shape[:2]
        k = np.array(d["kpts13"], float)
        q = q_from_kpts(k)
        qraw = q_from_kpts(k, order="raw")
        rec = dict(sk=sk, video_id=d["video_id"], W=W, H=H, n_frames=d.get("n_frames"),
                   kpts=k.tolist(), quad=q.tolist(), quad_raw=qraw.tolist(),
                   kind=(idx.get(sk) or {}).get("kind"))
        if sk in idx and idx[sk].get("corners"):
            v0 = idx[sk]
            qt = IDX.canon(np.asarray(v0["corners"], float))
            L = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
            e = G.corner_err_px(qt, q)[0]
            er = G.corner_err_px(qt, qraw)[0]
            rec.update(truth=qt.tolist(), err=float(e), err_pct=float(e / L * 100),
                       err_raw=float(er), err_raw_pct=float(er / L * 100), Lpx=L)
        rows.append(rec)
    # 排序：有真值的按误差升序，没真值的排最后
    rows.sort(key=lambda r: (r.get("err_pct", 999), r["sk"]))
    return rows


def draw(rec, max_w=900, q=True):
    img = G.imread_safe(os.path.join(W36, "upload_bg", "%s.jpg" % rec["video_id"]))
    if img is None:
        return None
    H, W = img.shape[:2]
    k = np.asarray(rec["kpts"], float)
    for i, (x, y, v) in enumerate(k):
        c = (0, 235, 90) if i in CI else (170, 170, 170)
        cv2.circle(img, (int(x), int(y)), 5 if i in CI else 2, c, -1)
        if i in CI:
            cv2.putText(img, "%d %s" % (i, CI_NAMES[CI.index(i)]),
                        (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, c, 1, cv2.LINE_AA)
    if q:
        cv2.polylines(img, [np.asarray(rec["quad"]).astype(np.int32)], True, (0, 255, 255), 2)
    if rec.get("truth"):
        cv2.polylines(img, [np.asarray(rec["truth"]).astype(np.int32)], True, (60, 60, 255), 2)
    if W > max_w:
        s = max_w / W
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


CSS = """
:root{--bg:#0f1115;--card:#171a21;--fg:#e6e8ee;--dim:#8b93a7}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
     font:14px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:20;background:rgba(15,17,21,.96);
       backdrop-filter:blur(8px);border-bottom:1px solid #262b36;padding:12px 20px}
h1{margin:0 0 6px;font-size:17px;font-weight:600}
.stat{color:var(--dim);font-size:13px}.stat b{color:var(--fg)}
.ctrl{display:flex;gap:16px;flex-wrap:wrap;margin-top:9px;font-size:13px}
.ctrl label{display:flex;align-items:center;gap:5px;cursor:pointer;user-select:none}
.sw{width:11px;height:11px;border-radius:2px;display:inline-block}
main{padding:16px 20px 60px;display:grid;gap:16px;
     grid-template-columns:repeat(auto-fill,minmax(440px,1fr))}
.card{background:var(--card);border:1px solid #262b36;border-radius:10px;overflow:hidden}
.card.good{border-color:#1e5a3a}
.card.bad{border-color:#4a2a2a}
.wrap{position:relative;cursor:zoom-in;background:#000;line-height:0}
.wrap img{width:100%;display:block}
.meta{padding:10px 12px}
.hd{display:flex;justify-content:space-between;gap:8px;margin-bottom:6px;align-items:center}
.badge{font-size:12px;padding:2px 8px;border-radius:999px;white-space:nowrap}
.b-good{background:rgba(52,211,153,.15);color:#34d399}
.b-bad{background:rgba(248,113,113,.15);color:#f87171}
.b-dim{background:rgba(139,147,167,.15);color:var(--dim)}
table{width:100%;border-collapse:collapse;font-size:12.5px;color:var(--dim)}
td{padding:2px 0}td:last-child{text-align:right;color:var(--fg);
  font-variant-numeric:tabular-nums}
body.hide-q .fitline{display:none}
body.hide-truth .truth{display:none}
#lb{position:fixed;inset:0;background:#000;z-index:99;display:none;overflow:auto;cursor:zoom-out}
#lb.on{display:block}#lb img{width:100%;display:block}
"""


def build_page(rows):
    tiles = []
    for r in rows:
        im = draw(r)
        if im is None:
            continue
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 84])
        b64 = base64.b64encode(buf).decode()
        tiles.append((r, b64))

    # 汇总
    have = [r for r in rows if r.get("err_pct") is not None]
    lt1 = sum(1 for r in have if r["err_pct"] < 1)
    lt3 = sum(1 for r in have if r["err_pct"] < 3)
    fx = [r for r in have if r.get("kind") == "fixed"]
    fx3 = sum(1 for r in fx if r["err_pct"] < 3)

    cards = []
    for r, b64 in tiles:
        e = r.get("err_pct")
        cls = "good" if (e is not None and e < 1) else ("bad" if e is not None else "")
        bcls = "b-good" if (e is not None and e < 1) else ("b-bad" if e is not None else "b-dim")
        badge = ("%.2f%% 台长（%.1f px）" % (e, r["err"])) if e is not None else "无人工标注"
        raw = ("%.1f px（未修排序）" % r["err_raw"]) if r.get("err_raw") else "—"
        cards.append(
            '<div class="card %s">'
            '<div class="wrap" onclick="zoom(this)">'
            '<img src="data:image/jpeg;base64,%s"></div>'
            '<div class="meta"><div class="hd"><b>%s</b>'
            '<span class="badge b-dim">%s</span>'
            '<span class="badge %s">%s</span></div>'
            '<table>'
            '<tr><td>13 点可见 / 帧数</td><td>%d/13 · %s 帧</td></tr>'
            '<tr><td>台面长边</td><td>%s px</td></tr>'
            '<tr><td>四角误差（修排序后）</td><td>%s</td></tr>'
            '<tr><td>四角误差（原始顺序）</td><td>%s</td></tr>'
            '</table></div></div>'
            % (cls, b64, H.escape(r["sk"]), r.get("kind") or "-", bcls, badge,
               13, r.get("n_frames"), "%.0f" % r["Lpx"] if r.get("Lpx") else "—",
               badge, raw))

    head = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>036 第二轮 · 学长 13 点模型全览</title><style>%s</style></head><body>
<header>
  <h1>036 第二轮 · 学长 13 关键点模型（segformerpp_b2）全览
    <span class="stat">— %d 场</span></h1>
  <div class="stat">绿点=模型输出的 13 个关键点（0/1/4/5 是台面四角）&nbsp;·&nbsp;
    黄线=四角连线 &nbsp;·&nbsp; 红细线=人工标注</div>
  <div class="stat" style="margin-top:6px">
    有真值 <b>%d</b> 场：<b>&lt;1%%</b> 台长 <b>%d</b> 场 &nbsp;·&nbsp;
    <b>&lt;3%%</b> <b>%d</b> 场 &nbsp;|&nbsp;
    固定机位 %d 场里 &lt;3%% 有 <b>%d</b> 场</div>
  <div class="ctrl">
    <label><input type="checkbox" checked onchange="tg('hide-q',!this.checked)">
      <span class="sw" style="background:#fbbf24"></span>模型四角</label>
    <label><input type="checkbox" checked onchange="tg('hide-truth',!this.checked)">
      <span class="sw" style="background:#ff3b30"></span>人工标注</label>
    <span class="stat">点图片放大，再点关闭</span>
  </div>
</header><main>""" % (CSS, len(rows), len(have), lt1, lt3, len(fx), fx3)
    tail = """</main><div id="lb" onclick="this.classList.remove('on')"></div>
<script>
function tg(c,on){document.body.classList.toggle(c,!!on)}
function zoom(el){var lb=document.getElementById('lb');
  lb.innerHTML='<div>'+el.innerHTML+'</div>';lb.classList.add('on')}
</script></body></html>"""
    return head + "".join(cards) + tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", action="store_true")
    a = ap.parse_args()
    rows = collect()
    os.makedirs(os.path.join(OUT, "diag"), exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, "diag", "b36.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    have = [r for r in rows if r.get("err_pct") is not None]
    print("采集 %d 场（有真值 %d）" % (len(rows), len(have)))
    for r in rows[:12]:
        e = r.get("err_pct")
        print("  %-28s %-6s %s" % (r["sk"], r.get("kind") or "-",
                                   "—" if e is None else "%.2f%%  (修前 %.1f%%)"
                                   % (e, r["err_raw_pct"])))
    if have:
        print("\n<1%%: %d 场   <3%%: %d 场   中位 %.2f%%"
              % (sum(1 for r in have if r["err_pct"] < 1),
                 sum(1 for r in have if r["err_pct"] < 3),
                 float(np.median([r["err_pct"] for r in have]))))
    if a.page:
        d = os.path.join(OUT, "036方向")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "index.html")
        open(p, "w", encoding="utf-8").write(build_page(rows))
        print("页面 → %s（%.1f KB）" % (p, os.path.getsize(p) / 1024))


if __name__ == "__main__":
    main()
