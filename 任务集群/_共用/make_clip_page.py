"""把指定视频各截 8 秒，做成一个可在浏览器里看的核对页面。

用法：python analysis/make_clip_page.py 14 15 11 --out 名称 --start 中间
用户 2026-11-02：遇到有疑问的视频就放到浏览器里给他看。
"""
import argparse, os, sqlite3, subprocess, html, glob
from paths import DATA_ROOT

DB = DATA_ROOT + "/platform/pingpong.db"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+", type=int)
    ap.add_argument("--out", default="核对")
    ap.add_argument("--secs", type=float, default=10.0)
    ap.add_argument("--at", default="middle", choices=["middle", "start"])
    ap.add_argument("--dir", default=DATA_ROOT + "/_wb_011/垃圾样本")
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row

    cards = []
    for vid in a.ids:
        v = con.execute("SELECT id,session_key,stored_path FROM videos WHERE id=?", (vid,)).fetchone()
        if not v or not os.path.exists(v["stored_path"] or ""):
            cards.append('<div class="card"><h3>#%d 找不到文件</h3></div>' % vid)
            continue
        name = "clip_%d.mp4" % vid
        out = os.path.join(a.dir, name)
        ss = "0" if a.at == "start" else "00:00:05"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", ss, "-i", v["stored_path"],
                        "-t", str(a.secs), "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
                        "-vf", "scale=960:-2", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        "-an", out], check=False)
        size = round(os.path.getsize(out) / 1e6, 1) if os.path.exists(out) else 0
        cards.append('<div class="card"><h3>视频 #%d · %s</h3>'
                     '<div class="meta">%s ｜ %s 秒 ｜ %.1f MB</div>'
                     '<video src="%s" controls preload="metadata" loop></video></div>'
                     % (vid, html.escape(v["session_key"] or ""), "从中间开始" if a.at == "middle" else "从头开始",
                        a.secs, size, name))

    page = ["<html><head><meta charset='utf-8'><title>%s</title>" % html.escape(a.out),
            "<style>body{font-family:system-ui,'Microsoft YaHei';background:#111;color:#eee;margin:16px}",
            ".card{display:inline-block;width:46%;margin:1%;vertical-align:top;background:#1c1c1c;",
            "padding:10px;border-radius:8px}video{width:100%;border-radius:6px}",
            "h3{margin:4px 0;font-size:16px}.meta{font-size:13px;color:#aaa;margin-bottom:6px}</style></head><body>",
            "<h2>%s</h2><p>看人是不是在打球、画面是不是正的。</p>" % html.escape(a.out)]
    page.extend(cards)
    page.append("</body></html>")
    p = os.path.join(a.dir, "%s.html" % a.out)
    open(p, "w", encoding="utf-8").write("\n".join(page))
    print("写出", p)
    for vid in a.ids:
        print("  #%d -> clip_%d.mp4" % (vid, vid))


if __name__ == "__main__":
    main()
