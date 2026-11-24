# -*- coding: utf-8 -*-
"""任务-038 第 6 步：只用程序自测（不看任何图、不截图）。

1) html 能解析、图片引用全在且都能解码（JPEG 结束标记）、没有外网地址；
2) 8 个场次的 npz 能读、帧数与 selection.json 一致；
3) 无头浏览器：换场次、播放、书签、单帧前后，只取页面文字和控制台报错；
4) 判断按钮 → localStorage（浏览器侧）；有小程序时的落盘测试等 036 接上后再做。
"""
import json
import os
import re
import struct
import sys
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = DATA_ROOT + "/_wb_038"
HTML = os.path.join(OUT, "3D火柴人.html")
ok_all = True


def check(name, ok, detail=""):
    global ok_all
    print(("✓" if ok else "✗"), name, detail)
    if not ok:
        ok_all = False


def is_jpeg_complete(b):
    return len(b) > 3 and b[0:2] == b"\xff\xd8" and b.rstrip(b"\x00")[-2:] == b"\xff\xd9"


def main():
    html = open(HTML, encoding="utf-8").read()
    check("html 有 <!doctype", html.lstrip().lower().startswith("<!doctype html"))
    ext = re.findall(r'(?:src|href)\s*=\s*["\'](http[^"\']+)', html)
    check("没有外网地址", not ext, str(ext[:3]))
    check("有 review35_autosave.js 引用", 'src="review35_autosave.js"' in html)
    check("localStorage 键 pp038_3d", "pp038_3d" in html)
    check("数据已注入", "__DATA__" not in html and "__ORDER__" not in html)

    m = re.search(r"const ORDER = (\[.*?\]);", html, re.S)
    order = json.loads(m.group(1))
    check("8 个场次", len(order) == 8, str(len(order)))
    data = json.loads(re.search(r"const DATA = (\{.*?\});\nconst BONES", html, re.S).group(1))

    sel = json.load(open(os.path.join(OUT, "selection.json"), encoding="utf-8"))
    for sk in order:
        d = data[sk]
        z = json.loads(json.dumps(d))  # deepcopy via json（NaN 已用 999 处理）
        nfr = len(d["frames"])
        want = len(sel[sk]["plan"].get("seg", [0, 0])) and None
        seg_ok = True
        if sel[sk]["plan"]["mode"] == "segment":
            s, e = sel[sk]["plan"]["seg"]
            got = {f["f"] for f in d["frames"]}
            want = set(range(s, e + 1)) | {f for ex in sel[sk]["plan"].get("extras", [])
                                           for f in range(ex["seg"][0], ex["seg"][1] + 1)}
            seg_ok = got == want
        check(f"场次 {sk} 帧集合与选段一致", seg_ok, f"{nfr} 帧")

    # 图片引用全在、都能解码
    import cv2
    total, bad = 0, []
    refs = sorted(set(re.findall(r'frames/([^"\']+)/(\d+)\.jpg', html)))
    for sk, f in refs:
        p = os.path.join(OUT, "frames", sk, f + ".jpg")
        total += 1
        if not os.path.isfile(p):
            bad.append((sk, f, "不在"))
            continue
        b = open(p, "rb").read()
        if not is_jpeg_complete(b):
            bad.append((sk, f, "半截"))
            continue
        im = cv2.imread(p.replace("\\", "/"))
        if im is None:
            bad.append((sk, f, "解不开"))
    check(f"图片引用 {total} 张全在且完整", not bad, str(bad[:3]))
    tot_mb = sum(os.path.getsize(os.path.join(OUT, "frames", sk, f + ".jpg"))
                 for sk, f in refs) / 1e6
    check(f"图片总量 {tot_mb:.1f} MB <= 400", tot_mb <= 400)

    # npz 能读、数量对
    import numpy as np
    for sk in order:
        z = np.load(os.path.join(OUT, "data", "seg_%s.npz" % sk))
        assert z["joints3d"].shape[1] == len(z["frame_idx"]) == z["visible"].shape[1]
        assert z["joints3d"].shape[0] in (1, 2) and z["visible"].shape[0] == z["joints3d"].shape[0]
    check("seg npz 统一格式（frame/t/joints/visible/k/k_trusted/source）",
          all(k in z.files for k in ("frame_idx", "t_sec", "fps", "joints3d", "visible", "k", "k_trusted", "source")))
    check("坐标自检：front_side 脚底 z 应在 -0.76 附近",
          abs(float(np.nanmedian(z["joints3d"][0, :, 21, 2])) + 0.76) < 0.2
          if "front_side" in order else True)

    # 无头浏览器（只取文字和控制台，不截图）
    headless_check(html)

    # 球/拍可选字段：造假 npz 生成测试页验证（不覆盖正式页）
    fake_obj_check()

    print("\n===", "全部通过" if ok_all else "有失败项", "===")
    sys.exit(0 if ok_all else 1)


def headless_check(html):
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        check("无头浏览器（playwright 不可用，跳过）", True)
        return
    # 页面资源（frames/、review35_autosave.js）都在正式目录——直接用正式目录打开，
    # 临时目录拷贝会导致帧图 404（本测试只读文字和控制台，不看图）
    tmpd = OUT
    errs, texts = [], []

    with sync_playwright() as pw:
        b = pw.chromium.launch()
        pg = b.new_page()
        pg.on("console", lambda m: errs.append(m.text) if m.type in ("error",) else None)
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto("file:///" + tmpd.replace("\\", "/") + "/3D火柴人.html", wait_until="load")

        def frno():
            return pg.text_content("#fno")
        t0 = frno()
        pg.click("#btnNext")
        t1 = frno()
        pg.click("#btnPrev"); pg.click("#btnPrev")
        t2 = frno()
        check("单帧前后走动", t1 != t0 and t2 == t0, f"{t0} → {t1} → {t2}（段首连按两次后退停在下限，回得到原帧即对）")
        pg.click("#scrub")  # 拖动条
        pg.fill("#scrub", "5")
        pg.dispatch_event("#scrub", "input")
        check("进度条跳帧", frno() != t2, frno())
        pg.select_option("#ses", index=2)
        check("换场次后帧号刷新", "共" in frno(), frno())
        n2 = pg.text_content("#fno")
        pg.click("#btnPlay")
        pg.wait_for_timeout(900)
        pg.click("#btnPlay")
        check("播放走帧", pg.text_content("#fno") != n2, f"{n2} → {pg.text_content('#fno')}")
        # 书签
        bm = pg.query_selector_all("#bookmarks button")
        bm_clickable = [x for x in bm if x.is_enabled()]
        if bm_clickable:
            bm_clickable[0].click()
            check("书签跳转", "帧" in pg.text_content("#fno"), pg.text_content("#fno"))
        check("控制台无报错", not errs, "; ".join(errs[:4]))
        texts.append(pg.text_content("body"))
        b.close()
    joined = " ".join(texts)
    for kw in ("俯视", "播放", "书签", "球台"):
        check(f"页面文字含「{kw}」", kw in joined)


def fake_obj_check():
    """退回意见第 1 条：球/拍是可选字段。

    造假 npz（front_side 前 60 帧 + 抛物线球 + 右手腕旁的假拍，conf 一半低于 0.3），
    生成独立测试页（_wb_038\\tmp\\test38\\，不覆盖正式页），无头浏览器只读文字和控制台：
    - 面板 #objstat 要显示「球 ✓」「拍 ✓」；
    - 控制台零报错；
    - 正式页（没有这些字段）#objstat 要显示「无球数据 · 无拍数据」，同样零报错。
    """
    import subprocess
    import shutil
    import numpy as np
    tdir = os.path.join(OUT, "tmp", "test38")
    shutil.rmtree(tdir, ignore_errors=True)
    os.makedirs(os.path.join(tdir, "data"), exist_ok=True)
    real = os.path.join(OUT, "data", "seg_ball_trajectory__front_side.npz")
    z = np.load(real)
    T = 60
    fi = z["frame_idx"][:T].astype(int)
    ball = np.stack([np.linspace(1.0, 1.7, T),
                     np.full(T, 0.76),
                     0.15 + 0.12 * np.sin(np.linspace(0, 6.0, T))], axis=1)
    wrist = z["joints3d"][0, :T, 4, :].astype(float)          # P0 右手腕（Body25 布局）
    ph = wrist + [0.05, 0.0, 0.05]
    nn = np.tile([0.2, 0.2, 0.95], (T, 1)); nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    conf = np.where(np.arange(T) < T // 2, 0.9, 0.2).astype(float)
    np.savez(os.path.join(tdir, "data", "seg_TEST038.npz"),
             frame_idx=fi, t_sec=z["t_sec"][:T], fps=z["fps"],
             joints3d=z["joints3d"][:, :T], visible=z["visible"][:, :T],
             k=z["k"], k_trusted=z["k_trusted"], source=z["source"],
             ball_xyz=ball, racket_p_head=ph, racket_normal=nn, racket_conf=conf)
    sel = json.load(open(os.path.join(OUT, "selection.json"), encoding="utf-8"))
    fake_sel = {"TEST038": dict(sel["ball_trajectory__front_side"])}
    json.dump(fake_sel, open(os.path.join(tdir, "sel.json"), "w", encoding="utf-8"), ensure_ascii=False)
    rep = json.load(open(os.path.join(OUT, "build_report.json"), encoding="utf-8"))
    fake_rep = {"TEST038": dict(rep["ball_trajectory__front_side"])}
    json.dump(fake_rep, open(os.path.join(tdir, "rep.json"), "w", encoding="utf-8"), ensure_ascii=False)
    frdir = os.path.join(tdir, "frames", "TEST038")
    os.makedirs(frdir, exist_ok=True)
    src = os.path.join(OUT, "frames", "ball_trajectory__front_side")
    for f in fi:
        p = os.path.join(src, "%d.jpg" % f)
        if os.path.isfile(p):
            shutil.copyfile(p, os.path.join(frdir, "%d.jpg" % f))
    r = subprocess.run([sys.executable, os.path.join(HERE, "view38_page.py"),
                        "--sel", os.path.join(tdir, "sel.json"),
                        "--rep", os.path.join(tdir, "rep.json"),
                        "--data", os.path.join(tdir, "data"),
                        "--out", os.path.join(tdir, "测试页-假球拍.html")],
                       capture_output=True, text=True, encoding="utf-8")
    check("假球拍测试页生成", r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()[-1] if r.stdout or r.stderr else "")
    if r.returncode != 0:
        return

    from playwright.sync_api import sync_playwright
    errs = []
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        pg = b.new_page()
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto("file:///" + os.path.join(tdir, "测试页-假球拍.html").replace("\\", "/"), wait_until="load")
        stat = pg.text_content("#objstat") or ""
        check("测试页画了球", "球 ✓" in stat, stat.strip())
        check("测试页画了拍", "拍 ✓" in stat, "")
        pg.click("#btnNext"); pg.wait_for_timeout(120)
        pg.fill("#j_note", "自测")
        check("测试页控制台零报错", not errs, "; ".join(errs[:3]))
        # 正式数据（无这些字段）：不画、不报错
        errs.clear()
        pg.goto("file:///" + HTML.replace("\\", "/"), wait_until="load")
        stat2 = pg.text_content("#objstat") or ""
        check("正式页不画球拍", "无球数据" in stat2 and "无拍数据" in stat2, stat2.strip())
        check("正式页控制台零报错", not errs, "; ".join(errs[:3]))
        b.close()


if __name__ == "__main__":
    main()
