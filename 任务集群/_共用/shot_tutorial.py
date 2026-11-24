# -*- coding: utf-8 -*-
"""重截教程用的界面总览图，并画上编号方框。

用户要求：下面的功能介绍要和图上的方框**配套**，不要分成两套。
所以编号就用界面自己的 0/1/2/3，再往下续 4、5；周边区域用字母 A–D。

用法：
    python analysis/shot_tutorial.py            # 出图 assets/desktop_annotated.png
"""
import hashlib
import json
import os
import sqlite3
import sys
import time

from playwright.sync_api import sync_playwright
from paths import DATA_ROOT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "pingpong-label-tutorial", "assets", "desktop_annotated.png")
DB = DATA_ROOT + "/platform\pingpong.db"
BASE = "http://127.0.0.1:8620"
DSF = 2
VIDEO = "1"
AT = 6.0          # 这一段 6 秒时画面里有 3 个人
FONT = r"C:\Windows\Fonts\arialbd.ttf"


def make_token():
    con = sqlite3.connect(DB)
    uid = con.execute("SELECT id FROM users WHERE username='admin'").fetchone()[0]
    tok = "SHOT_%d" % int(time.time() * 1000)
    h = hashlib.sha256(tok.encode()).hexdigest()
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    exp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() + 3600))
    with con:
        con.execute("INSERT INTO sessions(user_id,token_hash,created_at,expires_at)"
                    " VALUES(?,?,?,?)", (uid, h, now, exp))
    con.close()
    return tok


def drop_token(tok):
    con = sqlite3.connect(DB)
    with con:
        con.execute("DELETE FROM sessions WHERE token_hash=?",
                    (hashlib.sha256(tok.encode()).hexdigest(),))
    con.close()


RECTS_JS = r"""
() => {
  const R = (el) => { if(!el) return null; const b = el.getBoundingClientRect();
    return [b.x, b.y, b.width, b.height]; };
  const q = (s) => document.querySelector(s);
  const box = (s) => { const e = q(s); return e ? e.closest('.box') : null; };
  return {
    'A': R(q('.picks')),
    'B': R(q('#v')),
    'C': R(q('.vbtn')),
    'D': R(q('#mylabelcount')),
    '0': R(q('#tbox')),
    '1': R(box('#techs')),
    '2': R(box('#okY')),
    '3': R(q('#dfbox')),
    '4': R(box('#nonpose')),
    '5': R(q('#savemsg') && q('#savemsg').previousElementSibling),
    'tl': R(q('#tl')),
    'docH': document.documentElement.scrollHeight,
    'nItems': document.querySelectorAll('#vlist .item').length,
  };
}
"""


def capture():
    tok = make_token()
    try:
        with sync_playwright() as p:
            br = p.chromium.launch(channel="msedge")
            pg = br.new_page(viewport={"width": 1180, "height": 1000},
                             device_scale_factor=DSF)
            pg.add_init_script("localStorage.setItem('pp_token', %s)" % json.dumps(tok))
            pg.goto(BASE + "/label", wait_until="networkidle")
            pg.wait_for_timeout(1200)
            # **不点「未标注」卡片**：点了会把一长串视频名铺开（里面混着抓来的英文标题），
            # 图看着乱。这里要的是"这两张卡在哪"，列表本身在说明里讲。
            pg.evaluate("pick(%s)" % json.dumps(VIDEO))
            pg.wait_for_timeout(2500)
            # 停在击球那一刻
            pg.evaluate("""(t)=>{const v=document.querySelector('#v');
                v.pause(); v.currentTime=t; v.dispatchEvent(new Event('seeked'));}""", AT)
            pg.wait_for_timeout(1200)
            # 选一下技术 + 判「不规范」，把「3. 主要姿态缺陷」那一栏展开
            pg.evaluate("""()=>{const b=[...document.querySelectorAll('#techs button')]
                .find(x=>x.textContent.trim()==='正手弧圈'); if(b) b.click();}""")
            pg.click("#okN")
            pg.wait_for_timeout(700)
            rects = pg.evaluate(RECTS_JS)
            pg.screenshot(path=os.path.join(ROOT, "analysis", "_shot_raw.png"),
                          full_page=True)
            br.close()
    finally:
        drop_token(tok)
    return rects


def annotate(rects):
    from PIL import Image, ImageDraw, ImageFont

    src = os.path.join(ROOT, "analysis", "_shot_raw.png")
    im = Image.open(src).convert("RGB")
    d = ImageDraw.Draw(im)
    s = DSF
    blue = (43, 87, 151)
    font = ImageFont.truetype(FONT, int(15 * s))

    for tag, r in rects.items():
        if tag in ("tl", "docH", "nItems") or not r:
            continue
        x, y, w, h = [v * s for v in r]
        pad = 3 * s
        d.rounded_rectangle([x - pad, y - pad, x + w + pad, y + h + pad],
                            radius=int(7 * s), outline=blue, width=int(1.6 * s))

    # 徽标最后画，压住边框
    for tag, r in rects.items():
        if tag in ("tl", "docH", "nItems") or not r:
            continue
        x, y, w, h = [v * s for v in r]
        cx, cy = x - 3 * s, y - 3 * s
        cy = min(cy, y + 14 * s) if tag in ('4', '5') else cy
        rad = 12 * s
        d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(255, 255, 255),
                  outline=blue, width=int(1.6 * s))
        bb = d.textbbox((0, 0), tag, font=font)
        d.text((cx - (bb[2] - bb[0]) / 2 - bb[0], cy - (bb[3] - bb[1]) / 2 - bb[1]),
               tag, font=font, fill=blue)

    # 缩回 1x：1180 宽
    im = im.resize((im.width // s, im.height // s), Image.LANCZOS)
    im.save(OUT, optimize=True)
    print("出图:", OUT, im.size, "%.0f KB" % (os.path.getsize(OUT) / 1024))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    r = capture()
    print(json.dumps(r, ensure_ascii=False))
    annotate(r)
