# -*- coding: utf-8 -*-
"""任务-050 第十轮 第 0 步：把组员在 /edge 页画的线，导出成服务器上能直接用的真值包。

为什么这么做（负责人意见 11-17 + 用户 11-17）
--------------------------------------------
1. 前八轮的"真值"是 044 位姿，而 044 靠白线；14 个场次白线对比度只有 3–5 灰度级，
   等于拿一把有系统偏差的尺子当答案。组员的线是人眼看台面轮廓画的，
   在白线清楚的两场与自动结果差 0.3%/0.5% 台长 → 可以当真值。
2. 「一个 session_key = 一个机位」不成立（同场次不同视频差 3–28% 台长，
   同一段视频里机位也会动）。所以真值必须**按帧、按视频**带出去，
   任何跨视频的比法都是错的。

输出（给服务器用）：
  /gemini/data-1/tbl50_human/labels.json   每帧的边线 + 视频/场次 + 图片路径
  /gemini/data-1/tbl50_human/frames/*.jpg  960×540 原图（用户 11-17：自己的服务器不算外传）

用法：
  python analysis/tbl50_human_export.py            # 本机导出到本地暂存
  python analysis/tbl50_human_export.py --push     # 顺便 scp 到 ks2
"""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
from paths import DATA_ROOT

D = os.environ.get("PINGPONG_DATA", DATA_ROOT)
EDGE = os.path.join(D, "_wb_048")
STAGE = os.environ.get("TBL50_STAGE", DATA_ROOT + "/_wb_050\human")
REMOTE = "/gemini/data-1/tbl50_human"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--min-lines", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(os.path.join(STAGE, "frames"), exist_ok=True)
    c = sqlite3.connect("file:%s?mode=ro" % os.path.join(EDGE, "edge_labels.db").replace("\\", "/"),
                        uri=True)
    H = {}
    for fid, ls in c.execute("SELECT frame_id, lines FROM edge_line WHERE deleted_at IS NULL ORDER BY id"):
        H.setdefault(fid, []).extend(json.loads(ls))
    waste = {r[0] for r in c.execute("SELECT frame_id FROM edge_waste WHERE deleted_at IS NULL")}
    man = json.load(open(os.path.join(EDGE, "frames_manifest.json"), encoding="utf-8"))["frames"]
    out = []
    for f in man:
        fid = f["frame_id"]
        ls = H.get(fid, [])
        if fid in waste or len(ls) < a.min_lines:
            continue
        src = os.path.join(EDGE, f["img"].replace("/", os.sep))
        if not os.path.exists(src):
            print("缺图 %s" % fid)
            continue
        dst = os.path.join(STAGE, "frames", "%s.jpg" % fid)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        out.append(dict(frame_id=fid, session_key=f["session_key"], video_id=f["video_id"],
                        orig_name=f["orig_name"], frame_no=f["frame_no"], t_sec=f.get("t_sec"),
                        W=f["W"], H=f["H"], img="frames/%s.jpg" % fid,
                        lines=[[[float(p[0]), float(p[1])] for p in seg] for seg in ls]))
    json.dump(out, open(os.path.join(STAGE, "labels.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    ns = len({r["session_key"] for r in out})
    nv = len({r["video_id"] for r in out})
    print("导出 %d 帧 / %d 段视频 / %d 个场次 → %s" % (len(out), nv, ns, STAGE))
    if a.push:
        subprocess.run(["ssh", "ks2", "mkdir -p %s/frames" % REMOTE], check=True)
        subprocess.run(["tar", "-czf", os.path.join(STAGE, "human.tgz"), "-C", STAGE,
                        "labels.json", "frames"], check=True)
        subprocess.run(["ssh", "ks2", "cat > %s/human.tgz" % REMOTE,
                        ], stdin=open(os.path.join(STAGE, "human.tgz"), "rb"), check=True)
        subprocess.run(["ssh", "ks2", "cd %s && tar -xzf human.tgz && ls frames | wc -l" % REMOTE],
                       check=True)
        print("已推到 ks2:%s" % REMOTE)


if __name__ == "__main__":
    main()
