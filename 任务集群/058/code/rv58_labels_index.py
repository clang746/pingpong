# -*- coding: utf-8 -*-
"""给 040+058 的 178 条生成「标注索引」：每段有几拍、几拍合格。

输出 `_wb_040/对比页/labels_index.json`
  { "105_0_938": {"n":24,"ok":20,"bad":4,"unk":0,"tech":{"正手弧圈":3,...}}, ... }
键 = clipKeyOf(item) = video_id_start_end（040 和 058 同一套）

判定：quality=='规范' → ok；'不规范' → bad；空/'拿不准' → unk。
段的源时间区间 = [start/src_fps, (end+1)/src_fps]，标注 t_sec 落在内即属于该段。
"""
import csv
import json
import os
from collections import Counter, defaultdict
from paths import DATA_ROOT

ROOT = DATA_ROOT
LAB = os.path.join(ROOT, "_labels_snapshot", "labels_20261118.csv")
TB = "/gemini/data-1/wb058/timebase_fast.json"     # 只在 ks2 有；本机用 fps058.json
FPS58 = os.path.join(ROOT, "_wb_058", "fps058.json")
OUT = os.path.join(ROOT, "_wb_040", "对比页", "labels_index.json")


def main():
    # 源 fps：058 的段用 fps058.json（由 timebase_fast 导出）；040 的段用 db 的 fps
    fps = {}
    if os.path.exists(FPS58):
        fps.update({int(k[1:]): v for k, v in json.load(open(FPS58, encoding="utf-8")).items()})
    import sqlite3
    c = sqlite3.connect("file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro", uri=True)
    for vid, f in c.execute("select id,fps from videos"):
        if f:
            fps.setdefault(int(vid), float(f))
    rows = [r for r in csv.DictReader(open(LAB, encoding="utf-8-sig"))
            if r.get("kind") in ("逐拍", "平台逐拍") and abs(float(r.get("t_sec") or 0)) > 1e-9]
    byvid = defaultdict(list)
    for r in rows:
        byvid[int(r["video_id"])].append(r)
    # 段表：058 的 72 条 + 040 的（从 items58.json / index040.json 取）
    segs = []
    for p in (os.path.join(ROOT, "_wb_058", "index.json"),
              os.path.join(ROOT, "_wb_058", "index040.json")):
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        it = d.get("items", d) if isinstance(d, dict) else d
        for x in it:
            _s0 = int(x["start"]); _s1 = int(x.get("end") or (_s0 + int(x.get("frames", 1)) - 1))
            # 键必须和页面 clipKeyOf(item) 一致：video_id_start_end（040 的 name 带版本前缀，不能用）
            key = "%d_%d_%d" % (int(x["video_id"]), _s0, _s1)   # 唯一键，040/058 都用它
            s0 = int(x["start"]); s1 = int(x.get("end") or (s0 + int(x.get("frames", 1)) - 1))
            segs.append((key, int(x["video_id"]), s0, s1, x.get("src_task", "")))
    # 去重
    seen = {}
    for k, v, s, e, t in segs:
        seen[k] = (v, s, e, t)
    out = {}
    for key, (vid, s0, s1, task) in seen.items():
        f = fps.get(vid, 30.0)
        t0, t1 = s0 / f, (s1 + 1) / f
        cnt = Counter()
        tech = Counter()
        for r in byvid.get(vid, []):
            t = float(r["t_sec"])
            if not (t0 - 1e-6 <= t <= t1 + 1e-6):
                continue
            q = (r.get("quality") or "").strip()
            if q == "规范":
                cnt["ok"] += 1
            elif q == "不规范":
                cnt["bad"] += 1
            else:
                cnt["unk"] += 1
            tech[(r.get("technique") or "").strip()] += 1
        n = cnt["ok"] + cnt["bad"] + cnt["unk"]
        out[key] = dict(n=n, ok=cnt["ok"], bad=cnt["bad"], unk=cnt["unk"],
                        tech=dict(tech.most_common(6)))
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    withl = [k for k, v in out.items() if v["n"] > 0]
    green = [k for k, v in out.items() if v["n"] > 0 and v["bad"] == 0]
    print("写 %s：%d 段" % (OUT, len(out)))
    print("  有标注 %d 段，其中全合格(绿) %d 段，有不合格(蓝) %d 段" %
          (len(withl), len(green), len(withl) - len(green)))
    print("  样例：", [(k, out[k]["n"], out[k]["ok"], out[k]["bad"]) for k in withl[:5]])


if __name__ == "__main__":
    main()
