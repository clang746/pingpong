# -*- coding: utf-8 -*-
"""核对:被串片标注占位的 10 处里,打分表到底有几处有值可补。"""
import csv, io, os, re, sys, collections
from paths import DATA_ROOT
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def rows(p):
    for enc in ("utf-8-sig", "gbk", "gb18030"):
        try:
            return list(csv.DictReader(io.open(p, encoding=enc)))
        except UnicodeDecodeError:
            continue
    return []


sheet = rows(DATA_ROOT + "/待打分\打分表.csv")
by = collections.defaultdict(dict)
for r in sheet:
    v = (r.get("视频文件名") or "").strip()
    sub = (r.get("所属子集") or "").strip()
    m = re.match(r"(\d+):(\d+)", (r.get("时间点(分:秒)") or "").strip())
    if v and m:
        by[(sub, v)][int(m.group(1)) * 60 + int(m.group(2))] = (
            r.get("动作类型") or "").strip()

# 被占位的 10 处(旧标注所在的时刻)
occupied = {("ball_trajectory__back__001_ae077c", s) for s in
            (0, 1, 5, 7, 12, 19, 35)}
occupied |= {("ball_trajectory__side__003_101b05", s) for s in (16, 19, 20)}

have, empty = [], []
for name, sec in sorted(occupied):
    tech = by.get(("backhand_push_block", name), {}).get(sec)
    (have if tech else empty).append((name, sec, tech))
print("被串片标注占位的 %d 处:" % len(occupied))
print("  打分表**有值可补**的 %d 处:" % len(have))
for n, s, t in have:
    print("     %-42s %3ds  %s" % (n, s, t))
print("  打分表**本来就没有行**的 %d 处(挪走后回到空白是对的):" % len(empty))
for n, s, _ in empty:
    print("     %-42s %3ds" % (n, s))

print("\n这两段视频在打分表里有行的时刻(证明不是我查漏了):")
for name in sorted({n for n, _ in occupied}):
    ts = sorted(by.get(("backhand_push_block", name), {}))
    print("   %-42s %s%s" % (name, ts[:24], " …" if len(ts) > 24 else ""))
