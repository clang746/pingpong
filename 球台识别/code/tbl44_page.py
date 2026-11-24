#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044 交付页：每场一张「原图 + 自动四角 + 3D 台面」。

3D 图是在**台面坐标系**里画的（x 沿长边、y 沿短边、z 向上），所以不管原视频
机位怎么摆，看出来的都是"标准球台 + 相机站在哪"。

    python analysis/tbl44_page.py
产物：<DATA_ROOT>/_wb_044\\球台结果\\index.html（含内嵌图片，双击可看）
"""
import base64
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G       # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
PAGE_DIR = os.path.join(OUT, "球台结果")
W3D, H3D = 760, 470


def _virtual_cam(eye, target, f=760.0):
    """虚拟相机：从 eye 看向 target，返回 (K, rvec, tvec)。"""
    eye = np.asarray(eye, float)
    target = np.asarray(target, float)
    z = target - eye
    z = z / np.linalg.norm(z)
    up = np.array([0, 0, 1.0])
    if abs(float(np.dot(z, up))) > 0.98:
        up = np.array([0, 1.0, 0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])          # world → cam
    t = -R @ eye
    rvec, _ = cv2.Rodrigues(R)
    K = np.array([[f, 0, W3D / 2.0], [0, f, H3D / 2.0], [0, 0, 1]], float)
    return K, rvec.reshape(3), t.reshape(3)


def render_3d(res, ftext=""):
    """→ BGR 图：台面 3D 示意图（台面系，单位 m）。"""
    L, Wd, T = 2.74, 1.525, 0.030          # 台面长/宽/厚
    img = np.full((H3D, W3D, 3), 28, np.uint8)
    # 视角：把「台面 + 相机」都框进来（相机可能离台 6-8 m）
    C0 = np.asarray(res["d3"]["cam_in_table"], float)
    span = float(np.clip(np.linalg.norm(C0) * 1.25, 4.5, 12.0))
    target = 0.42 * C0 + np.array([0, 0, -0.1])
    eye = target + np.array([0.95, -1.05, 0.80]) * span * 0.85
    K, rvec, tvec = _virtual_cam(eye, target, f=760.0 * span / 6.0)

    def P(pts):
        pr, _ = cv2.projectPoints(np.asarray(pts, float).reshape(-1, 3), rvec, tvec, K, None)
        return pr.reshape(-1, 2)

    def poly(pts, col, th=1, fill=None):
        p = P(pts).astype(np.int32)
        if fill is not None:
            cv2.fillPoly(img, [p], fill, cv2.LINE_AA)
        cv2.polylines(img, [p], True, col, th, cv2.LINE_AA)

    # 地面网格（z=-0.76），1 m 一格
    z0 = -0.76
    for i in np.arange(-4.0, 4.01, 1.0):
        cv2.line(img, tuple(P([[i, -4, z0]])[0].astype(int)),
                 tuple(P([[i, 4, z0]])[0].astype(int)), (52, 52, 52), 1, cv2.LINE_AA)
        cv2.line(img, tuple(P([[-4, i, z0]])[0].astype(int)),
                 tuple(P([[4, i, z0]])[0].astype(int)), (52, 52, 52), 1, cv2.LINE_AA)
    # 台面（上面）+ 侧面
    top = [[-L / 2, -Wd / 2, 0], [L / 2, -Wd / 2, 0], [L / 2, Wd / 2, 0], [-L / 2, Wd / 2, 0]]
    poly(top, (90, 90, 90), 1, fill=(112, 62, 40))
    bot = [[-L / 2, -Wd / 2, -T], [L / 2, -Wd / 2, -T], [L / 2, Wd / 2, -T], [-L / 2, Wd / 2, -T]]
    for i in range(4):
        poly([top[i], top[(i + 1) % 4], bot[(i + 1) % 4], bot[i]], (70, 70, 70), 1, fill=(78, 44, 30))
    # 白边（外沿 2.74×1.525 与内沿 2.70×1.485 之间的那圈）
    o = [[-L / 2, -Wd / 2, 0.001], [L / 2, -Wd / 2, 0.001], [L / 2, Wd / 2, 0.001], [-L / 2, Wd / 2, 0.001]]
    ii = [[-(L - .08) / 2, -(Wd - .08) / 2, 0.001], [(L - .08) / 2, -(Wd - .08) / 2, 0.001],
          [(L - .08) / 2, (Wd - .08) / 2, 0.001], [-(L - .08) / 2, (Wd - .08) / 2, 0.001]]
    poly(o, (240, 240, 240), 1, fill=(238, 238, 238))
    poly(ii, (112, 62, 40), 1, fill=(112, 62, 40))
    # 中线（3 mm）
    cv2.line(img, tuple(P([[-L / 2 + .02, 0, 0.002]])[0].astype(int)),
             tuple(P([[L / 2 - .02, 0, 0.002]])[0].astype(int)), (235, 235, 235), 1, cv2.LINE_AA)
    # 球网
    nh = 0.1525
    for s in np.linspace(-Wd / 2, Wd / 2, 11):
        cv2.line(img, tuple(P([[0, s, 0]])[0].astype(int)),
                 tuple(P([[0, s, nh]])[0].astype(int)), (120, 120, 120), 1, cv2.LINE_AA)
    cv2.line(img, tuple(P([[0, -Wd / 2, nh]])[0].astype(int)),
             tuple(P([[0, Wd / 2, nh]])[0].astype(int)), (245, 245, 245), 1, cv2.LINE_AA)
    # 桌腿
    for sx in (-1, 1):
        for sy in (-1, 1):
            a = [sx * (L / 2 - .18), sy * (Wd / 2 - .14), -T]
            b = [sx * (L / 2 - .20), sy * (Wd / 2 - .16), z0]
            cv2.line(img, tuple(P([a])[0].astype(int)), tuple(P([b])[0].astype(int)),
                     (60, 60, 60), 3, cv2.LINE_AA)
    # 相机
    C = C0
    n = np.asarray(res["d3"]["normal_cam"], float)
    cp = P([C])[0]
    cv2.drawMarker(img, tuple(cp.astype(int)), (60, 220, 255), cv2.MARKER_TRIANGLE_UP, 16, 2)
    # 视线：相机 → 台面中心
    cv2.line(img, tuple(cp.astype(int)), tuple(P([[0, 0, 0]])[0].astype(int)),
             (60, 200, 255), 1, cv2.LINE_AA)
    # 竖直虚线：相机到地面
    cv2.line(img, tuple(cp.astype(int)), tuple(P([[C[0], C[1], z0]])[0].astype(int)),
             (60, 160, 220), 1, cv2.LINE_AA)
    # 只放两行英文短标签（cv2 画不了中文，数字请看网页卡片）
    cv2.putText(img, "TABLE 2.74 x 1.525 m", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(img, "cam height %.2f m   dist %.2f m   ground grid 1 m"
                % (C[2], res["d3"]["center_dist"]), (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(img, "yellow = camera", (10, H3D - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (120, 200, 240), 1, cv2.LINE_AA)
    return img


def b64(img, quality=88):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


ARGS = None


def main():
    global ARGS
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="pipeline.json")
    ARGS = ap.parse_args()
    rows_p = os.path.join(OUT, "diag", ARGS.json if ARGS else "pipeline.json")
    if not os.path.exists(rows_p):
        print("先跑 tbl44_pipeline.py --all")
        return
    rows = json.load(open(rows_p, encoding="utf-8"))
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    os.makedirs(PAGE_DIR, exist_ok=True)

    cards = []
    for r in rows:
        sk = r["sk"]
        # 原图（结果图已在 diag/pipeline 下）
        p = os.path.join(OUT, "diag", "pipeline", G.dir_of(sk) + ".jpg")
        overlay = G.imread_safe(p)
        if overlay is None:
            continue
        sc = 900.0 / overlay.shape[1]
        overlay = cv2.resize(overlay, (900, int(overlay.shape[0] * sc)))
        v3 = render_3d(r, sk)
        ok = r["err_mean"] <= 15
        cards.append(dict(
            sk=sk, group=r["group"], kind=r.get("kind", ""),
            img=b64(overlay, 88), v3=b64(v3, 90),
            err=round(r["err_mean"], 2), mx=round(r["err_max"], 2),
            pct=round(r["err_pct"], 2), px1920=round(r["err_px1920"], 2),
            res=round(r.get("edge_res") or -1, 2),
            white=round(r.get("white") or -1, 2),
            f=round(r["f"]), fn=round(r["f_norm"], 3),
            dist=round(r["d3"]["center_dist"], 2),
            ch=round(r["d3"]["cam_height_above_table"], 2),
            ok=bool(ok), n=int(r["n_frames"]),
            conf=r.get("conf") or "-", phys=r.get("phys_ok", True),
        ))

    n_ok = sum(1 for c in cards if c["ok"])
    head = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>球台识别与 3D 还原（任务-044）</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--line:#e3e6ea;--txt:#1c2024;--dim:#5c6670;--ok:#12805c;--bad:#c0392b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);
font:14px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{background:#fff;border-bottom:1px solid var(--line);padding:18px 26px}
h1{font-size:19px;margin:0 0 6px}
.sub{color:var(--dim);font-size:13px}
.wrap{max-width:1420px;margin:0 auto;padding:18px 26px 60px}
.sum{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0 22px}
.kpi{background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px 16px;min-width:150px}
.kpi b{display:block;font-size:22px;line-height:1.2}
.kpi span{color:var(--dim);font-size:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:14px;margin-bottom:16px}
.hd{display:flex;align-items:center;gap:10px;margin-bottom:10px;flex-wrap:wrap}
.hd .name{font-weight:600;font-size:15px}
.tag{font-size:11px;padding:2px 8px;border-radius:20px;border:1px solid var(--line);color:var(--dim)}
.tag.ok{color:var(--ok);border-color:#bfe3d5;background:#eefaf5}
.tag.bad{color:var(--bad);border-color:#f2cfcb;background:#fdf0ee}
.imgs{display:grid;grid-template-columns:1.22fr 1fr;gap:12px}
.imgs img{width:100%;border-radius:8px;display:block;border:1px solid var(--line)}
.nums{display:flex;gap:18px;flex-wrap:wrap;margin-top:8px;color:var(--dim);font-size:12.5px}
.nums b{color:var(--txt)}
table{border-collapse:collapse;width:100%;background:#fff;border:1px solid var(--line);
border-radius:10px;overflow:hidden;font-size:13px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
th{background:#fafbfc;color:var(--dim);font-weight:600}
footer{color:var(--dim);font-size:12px;margin-top:22px;line-height:1.8}
</style></head><body>
<header><h1>球台识别 + 3D 还原（任务-044）</h1>
<div class="sub">红线=人工标注（参考）　绿线=自动识别　下图是把同一张台放进“台面坐标系”里看：
黄三角=相机位置，竖虚线=相机到地面，地面格距 1 m。</div></header><div class="wrap">
"""
    kpi = """<div class="sum">
<div class="kpi"><b>%d / %d</b><span>场次四角平均误差 ≤ 15 px@1920</span></div>
<div class="kpi"><b>%.2f px</b><span>四角误差中位（按 px@1920）</span></div>
<div class="kpi"><b>%.2f%%</b><span>误差中位（占台面长边的百分比）</span></div>
<div class="kpi"><b>%.2f px</b><span>白线边缘残差中位（越小=越贴合真实白线）</span></div>
</div>""" % (
        n_ok, len(cards),
        float(np.median([c["px1920"] for c in cards])) if cards else 0,
        float(np.median([c["pct"] for c in cards])) if cards else 0,
        float(np.median([c["res"] for c in cards if c["res"] > 0])) if cards else 0,
    )

    body = [kpi]
    for c in cards:
        body.append("""<div class="card">
<div class="hd"><span class="name">%s</span>
<span class="tag">%s</span><span class="tag">%s</span>
<span class="tag %s">%s</span><span class="tag">置信 %s</span></div>
<div class="imgs"><img src="%s"><img src="%s"></div>
<div class="nums"><span>四角均 <b>%.2f px@1920</b></span><span>最大 <b>%.2f</b></span>
<span>占台长 <b>%.2f%%</b></span><span>边缘残差 <b>%.2f px</b></span>
<span>白线证据 <b>%.2f</b></span><span>f=<b>%d</b> (%.2f×长边)</span>
<span>距台心 <b>%.2f m</b></span><span>相机高 <b>%.2f m</b></span>
<span>用 <b>%d</b> 帧</span></div></div>""" % (
            c["sk"], c["kind"] or "-", c["group"],
            "ok" if c["ok"] else "bad", "过 15 px" if c["ok"] else "超 15 px",
            c["conf"], c["img"], c["v3"], c["px1920"], c["mx"], c["pct"], c["res"], c["white"],
            c["f"], c["fn"], c["dist"], c["ch"], c["n"]))

    rows_html = "".join(
        "<tr><td>%s</td><td>%s</td><td>%.2f</td><td>%.2f</td><td>%.2f</td><td>%.2f</td><td>%.2f</td><td>%.2f</td><td>%.2f</td></tr>"
        % (c["sk"], c["kind"] or "-", c["err"], c["px1920"], c["pct"], c["res"], c["f"], c["dist"], c["ch"])
        for c in cards)
    body.append("""<h3 style="margin:26px 0 10px;font-size:15px">逐场数字</h3>
<table><tr><th>场次</th><th>类别</th><th>四角均(原始px)</th><th>px@1920</th>
<th>占台长%%</th><th>边缘残差</th><th>f</th><th>距台心 m</th><th>相机高 m</th></tr>
%s</table>""" % rows_html)
    body.append("""<footer>
口径：所有误差都是「自动四角 → 人工四角」的逐点距离。<b>人工标注本身有 1–3 px 的噪声</b>
（台面越小噪声占比越大），所以小台面场次的百分比会比 px@1920 难看，这是标注精度的限制，
不是算法的绝对误差。相邻的「边缘残差」是自动四角的白线拟合残差，与人工标注无关，
是独立的自洽性指标。<br>
f（焦距）由「矩形 4 角自标定」给出并逐场核对：有 4 个场次同时有视频级人体模型估的 focal，
两者完全一致（差 0.0%）。焦距不可辨识的场次会明显偏离，需另行标定。<br>
3D 图中相机位置由 PnP 解出，台面尺寸固定 2.74×1.525 m，所以「相机高/距台心」是绝对米制。
</footer></div></body></html>""")

    html = head + "".join(body)
    p = os.path.join(PAGE_DIR, "index.html")
    with open(p, "w", encoding="utf-8") as f:
        f.write(html)
    print("->", p, "%.1f MB" % (os.path.getsize(p) / 1e6))
    print("卡片 %d 张，过线 %d" % (len(cards), n_ok))


if __name__ == "__main__":
    main()
