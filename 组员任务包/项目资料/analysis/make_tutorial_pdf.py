# -*- coding: utf-8 -*-
"""把教程 html 打成 PDF —— 群里发这个，微信能直接点开预览，不用解压。

    python analysis/make_tutorial_pdf.py

排版口径：A4 纵向、12mm 页边距、图片和每条编号说明都不许跨页断掉。
"""
import os
import sys

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "pingpong-label-tutorial", "pingpong-label-tutorial.html")
OUT = os.path.join(ROOT, "pingpong-label-tutorial", "pingpong-label-tutorial.pdf")

PRINT_CSS = """
body { background: #fff !important; background-image: none !important; }
.wrap { max-width: none; padding: 0; }
h1 { font-size: 21px; margin-bottom: 2px; }
h2 { font-size: 15px; margin: 11px 0 5px; page-break-after: avoid; }
p.sub { font-size: 12px; margin-bottom: 10px; }
p, .blk { font-size: 12px; line-height: 1.55; margin: 9px 0; }
figure, table, .tip, .blk { page-break-inside: avoid; }
figure { margin: 6px 0 8px; }
/* 图必须能和第 1 页的标题一起放下，否则整张图会被推到第 2 页、第 1 页空一半 */
figure img { max-width: 100%; max-height: 174mm; width: auto; }
footer { page-break-before: avoid; }
figcaption { page-break-before: avoid; font-size: 11px; }
table { font-size: 11px; }
table td, table th { padding: 4px 8px; }
.tip { padding: 8px 12px; margin: 8px 0; font-size: 12px; }
"""

FOOTER = """
<div style="width:100%;font:9px system-ui,'Microsoft YaHei';color:#9aa3af;
     padding:0 12mm;display:flex;justify-content:space-between">
  <span>乒乓球标注 · 完整说明</span>
  <span class="pageNumber"></span>
</div>
"""


def main():
    with sync_playwright() as p:
        br = p.chromium.launch(channel="msedge")
        pg = br.new_page(viewport={"width": 900, "height": 1200})
        pg.goto("file:///" + SRC.replace("\\", "/"), wait_until="load")
        # 等图真的加载完，否则 pdf 里会留白框
        pg.wait_for_function("()=>{const i=document.querySelector('figure img');"
                             "return i && i.complete && i.naturalWidth>0;}", timeout=15000)
        pg.emulate_media(media="print")
        pg.add_style_tag(content=PRINT_CSS)
        pg.pdf(path=OUT, format="A4", print_background=True,
               margin={"top": "12mm", "bottom": "14mm", "left": "12mm", "right": "12mm"},
               display_header_footer=True, header_template="<div></div>",
               footer_template=FOOTER)
        br.close()
    print("%s  %.0f KB" % (OUT, os.path.getsize(OUT) / 1024))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
