# -*- coding: utf-8 -*-
"""任务-058 · 核对页准备：建视频硬链 + index.json（按上线时间排序）。"""
import json
import os
import sqlite3
from paths import DATA_ROOT

ROOT = DATA_ROOT
W = os.path.join(ROOT, "_wb_058")
DATA = os.path.join(W, "page_data")
V = os.path.join(W, "v")
DB = "file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro"


def main():
    os.makedirs(V, exist_ok=True)
    c = sqlite3.connect(DB, uri=True)
    c.row_factory = sqlite3.Row
    meta = {}
    for r in c.execute("select id,stored_path,uploaded_at,duration,orig_name,session_key from videos"):
        meta[int(r["id"])] = dict(r)
    segs = json.load(open(os.path.join(ROOT, "_wb_058/segs058.json"), encoding="utf-8"))
    idx = []
    n_link = 0
    for s in segs:
        vid = int(s["video_id"])
        m = meta.get(vid, {})
        src = m.get("stored_path", "")
        dst = os.path.join(V, "v%d.mp4" % vid)
        ok = False
        if src and os.path.exists(src):
            if not os.path.exists(dst):
                try:
                    os.link(src, dst)          # 同分区硬链，零额外空间
                    n_link += 1
                    ok = True
                except Exception:
                    try:
                        import shutil
                        shutil.copy2(src, dst)
                        ok = True
                    except Exception as e:
                        print("  v%-4d 链接/复制失败 %s" % (vid, e))
            else:
                ok = True
        pd = os.path.join(DATA, "v%d.json" % vid)
        if not os.path.exists(pd):
            continue
        d = json.load(open(pd, encoding="utf-8"))
        idx.append(dict(video_id=vid, name=d["name"], uploaded_at=m.get("uploaded_at", ""),
                        duration=round(float(m.get("duration") or 0), 2),
                        frames=d["frames"], fps=d["fps"], start=d["start"],
                        n_labels=d.get("n_labels", 0), track_id=d.get("track_id", -1),
                        session_key=d.get("session_key", ""), video_ok=ok,
                        orig_name=m.get("orig_name", "")))
    idx.sort(key=lambda x: (x["uploaded_at"] or "", x["video_id"]))   # ← 按上线时间先后
    json.dump(dict(n=len(idx), order="uploaded_at 升序（早上线的在前）", items=idx),
              open(os.path.join(W, "index.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("index.json：%d 段（硬链新建 %d），按 uploaded_at 升序" % (len(idx), n_link))
    for x in idx[:3] + idx[-2:]:
        print("  v%-4d %s %6.1fs %5d帧 标注%d %s" %
              (x["video_id"], x["uploaded_at"], x["duration"], x["frames"], x["n_labels"],
               "视频ok" if x["video_ok"] else "缺视频"))


if __name__ == "__main__":
    main()
