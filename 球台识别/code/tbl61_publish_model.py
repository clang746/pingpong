# -*- coding: utf-8 -*-
"""把服务器渲染好的某模型视频集拉回本机、建模型版本目录、写 release.json、
在页面顶部把该模型的按钮从「未生成」切成可用。

用法（在本机跑，需要 ssh ks2 可用）：
  python tbl61_publish_model.py --id 061I_20261123 --remote page_I \
      --label "061 I 档 · 加密采样+逐帧证据" --tag I
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from paths import DATA_ROOT

BASE = "D:/pingpong_data/_wb_044/最终标注/050视频"
HTML = os.path.join(BASE, "050终版视频.html")
REMOTE = "/gemini/data-1/tbl50_human/task061"


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, check=True, capture_output=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="模型目录名，如 061I_20261123")
    ap.add_argument("--remote", required=True, help="服务器上放 mp4 的子目录名")
    ap.add_argument("--label", required=True)
    ap.add_argument("--tag", required=True, help="顶部按钮的字母，如 I")
    a = ap.parse_args()
    dst = os.path.join(BASE, "模型版本", a.id)
    os.makedirs(dst, exist_ok=True)
    # 本机 scp 拉服务器目录（ssh 直传大二进制会被工具截断，scp 可以）
    r = subprocess.run(["scp", "ks2:%s/%s/*.mp4" % (REMOTE, a.remote), dst + "/"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-400:], r.stderr[-400:])
        sys.exit("scp 失败")
    vids = sorted([x for x in os.listdir(dst) if x.endswith(".mp4")],
                  key=lambda s: int("".join(c for c in s if c.isdigit()) or 0))
    if not vids:
        sys.exit("没拉到视频")
    man = {}
    for v in vids:
        p = os.path.join(dst, v)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        # 帧数用 ffprobe（没有就留空）
        n = None
        try:
            r = sh('ffprobe -v error -select_streams v:0 -count_frames -show_entries '
                   'stream=nb_read_frames -of csv=p=0 "%s"' % p)
            n = int(r.stdout.decode().strip() or 0)
        except Exception:
            pass
        man[v] = dict(sha256=h.hexdigest(), frames=n)
    rel = dict(id=a.id, label=a.label, base=False,
               dir="模型版本/" + a.id, videos=man,
               note="任务-061 新模型；源轨迹/脚本见交接/任务单与结果/任务-061-结果.md")
    json.dump(rel, open(os.path.join(dst, "release.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("视频 %d 个，release.json 已写" % len(vids))
    # 页面：把该模型的 ready 改成 true
    s = open(HTML, encoding="utf-8").read()
    key = "{id:'%s'" % a.tag
    i = s.find(key)
    if i < 0:
        sys.exit("页面里没找到模型条目 %s" % key)
    seg = s[i:i + 400]
    if "ready:false" not in seg:
        print("页面已是 ready:true，无需改")
    else:
        s = s[:i] + seg.replace("ready:false", "ready:true", 1) + s[i + 400:]
        open(HTML, "w", encoding="utf-8").write(s)
        print("页面按钮 %s 已启用" % a.tag)


if __name__ == "__main__":
    main()
