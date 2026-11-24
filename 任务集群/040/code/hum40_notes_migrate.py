#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 第 1 步：把 032 时期散在两处的旧批注搬到「只存本机」的新页面上。

两个来源：
  ① 标注平台库（**只读**打开 `file:...?mode=ro`，绝不 import backend/db.py、绝不写库、
     绝不碰平台进程）：`hum32_notes` 里 `deleted_at IS NULL` 的行；
  ② 用户当时导出的 `_wb_032\\3D判断.csv`（9 行）。

合并去重（同一个片段、同一个源帧、同一段文字 视为同一条），按时间排序，
写成 review35 小程序的判断文件格式（`判断_自动保存.json`，一条批注一个键），
这样新页面打开时共用脚本会自动把它读进 localStorage。

用法：
  python analysis/hum40_notes_migrate.py                 # 正式搬（写 _wb_040\\对比页）
  python analysis/hum40_notes_migrate.py --dry-run       # 只报数，不写文件
  python analysis/hum40_notes_migrate.py --self-test     # 用造的假数据测合并逻辑
"""
import argparse
import csv
import io
import json
import os
import sqlite3
import sys
from paths import DATA_ROOT

DB = DATA_ROOT + "/platform\pingpong.db"
CSV_032 = DATA_ROOT + "/_wb_032\3D判断.csv"
OUT_DIR = DATA_ROOT + "/_wb_040\对比页"
OUT = os.path.join(OUT_DIR, "判断_自动保存.json")

# 方案前缀 → 完整方法名（页面里 method 存全名；csv 只导出了 M2/M3）
METHOD_FULL = {
    "M2": "M2_gvhmr_rtmw_kp2d_platform_box",
    "M3": "M3_gvhmr_rtmw_kp2d_platform_box_ground",
    "M0": "M0_4dh_body25_to_coco17",
    "B": "B_hum40_foot_locked",
}


def norm_method(m):
    m = str(m or "").strip()
    if not m:
        return ""
    if m in METHOD_FULL:
        return METHOD_FULL[m]
    return m


def read_db(db_path=None):
    """只读打开平台库，取未删除的批注。绝不用读写模式。"""
    path = db_path or DB
    uri = "file:%s?mode=ro" % path.replace("\\", "/")
    con = sqlite3.connect(uri, uri=True, timeout=5)
    try:
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute(
            "SELECT id, created_at, method, video_id, clip_start, clip_end, src_frame,"
            " clip_frame, item_name, text FROM hum32_notes"
            " WHERE deleted_at IS NULL ORDER BY id")]
    finally:
        con.close()
    out = []
    for r in rows:
        out.append(dict(
            ts=r["created_at"] or "",
            text=(r["text"] or "").strip(),
            method=norm_method(r["method"]),
            video_id=r["video_id"],
            start=r["clip_start"], end=r["clip_end"],
            frame=r["src_frame"], clip_frame=r["clip_frame"],
            name=r["item_name"] or "",
            src="平台库 hum32_notes#%s" % r["id"],
        ))
    return out


def read_csv(path=None):
    """读 032 导出的 3D判断.csv。列：片段,方案,源帧,片段内帧,判断,备注,时间"""
    p = path or CSV_032
    if not os.path.isfile(p):
        return []
    out = []
    with io.open(p, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            seg = str(r.get("片段") or "").strip()          # "v21 115-205"
            vid, s0, s1 = None, None, None
            try:
                left, right = seg.split(" ", 1)
                vid = int(left.lstrip("vV"))
                a, b = right.split("-", 1)
                s0, s1 = int(a), int(b)
            except Exception:
                pass
            out.append(dict(
                ts=str(r.get("时间") or "").strip(),
                text=str(r.get("备注") or "").strip(),
                method=norm_method(r.get("方案")),
                video_id=vid, start=s0, end=s1,
                frame=int(r["源帧"]) if str(r.get("源帧") or "").strip().isdigit() else None,
                clip_frame=(int(r["片段内帧"]) if str(r.get("片段内帧") or "").strip().isdigit() else None),
                name="",
                src="3D判断.csv",
            ))
    return out


def key_of(n):
    """去重键：同片段 + 同源帧 + 同文字 = 同一条（method 只按前缀比，
    因为 csv 里只有 'M2'/'M3'，库里是全名）。"""
    return (n.get("video_id"), n.get("start"), n.get("end"), n.get("frame"),
            norm_method(n.get("method"))[:2], n.get("text"))


def merge(sources):
    """sources: [(名字, [notes...]), ...] → (合并后列表, 各来源条数, 重复数)

    **同一个来源内部一条都不许丢**：库里确实有两条同帧同文的批注（用户在
    v71 0–89 第 89 帧连点了两次「✓ 可用」），那是两条记录，不能合并。
    只在**跨来源**去重：后面的来源如果和前面已有的一条同键，才丢掉。
    """
    out, dup, counts = [], 0, []
    first_keys = None
    for si, (name, rows) in enumerate(sources):
        counts.append((name, len(rows)))
        if si == 0:
            first_keys = set()
            for n in rows:
                if not n.get("text"):
                    continue
                out.append(n)
                first_keys.add(key_of(n))
            continue
        for n in rows:
            if not n.get("text"):
                continue
            if key_of(n) in first_keys:
                dup += 1
                continue
            out.append(n)
    out.sort(key=lambda x: (str(x.get("ts") or ""), str(x.get("frame") or 0)))
    return out, counts, dup


def to_store(notes):
    """列表 → 判断文件格式（一条一个键，键名稳定）。"""
    store = {}
    for i, n in enumerate(notes, 1):
        nid = "n%04d" % i
        store[nid] = dict(
            id=nid, ts=n.get("ts") or "", text=n.get("text") or "",
            method=n.get("method") or "", video_id=n.get("video_id"),
            start=n.get("start"), end=n.get("end"),
            frame=n.get("frame"), clip_frame=n.get("clip_frame"),
            name=n.get("name") or "", it_idx=-1,   # 页面按定位找，不靠下标
            migrated_from=n.get("src") or "",
        )
    return store


def run(db_path=None, csv_path=None, out_path=None, dry_run=False):
    db_rows = read_db(db_path)
    csv_rows = read_csv(csv_path)
    merged, counts, dup = merge([("平台库", db_rows), ("3D判断.csv", csv_rows)])

    print("来源条数：")
    for name, n in counts:
        print("  %-14s %d 条" % (name, n))
    print("去重合并后：%d 条（重复 %d 条被合并）" % (len(merged), dup))
    if len(merged) < max([n for _, n in counts] or [0]):
        print("** 合并后比某个来源还少，不对，停下 **")
        return 2

    out = out_path or OUT
    store = to_store(merged)
    if dry_run:
        print("dry-run：不写文件。合并后键数 %d。" % len(store))
        return 0

    # 目标文件已有内容时只增不减（重跑不会把用户新写的批注冲掉）
    old = {}
    if os.path.isfile(out):
        try:
            with io.open(out, encoding="utf-8") as f:
                old = json.load(f)
            if not isinstance(old, dict):
                old = {}
        except Exception:
            old = {}
    added = 0
    for k, v in store.items():
        if k not in old:
            old[k] = v
            added += 1
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with io.open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(old, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, out)
    print("写出 %s：原有 %d 条，新增 %d 条，现共 %d 条"
          % (out, len(old) - added, added, len(old)))
    return 0


def self_test():
    """用假数据验合并/去重/只增不减，不碰真库真文件。"""
    ok = True
    fake_db = [
        dict(ts="2026-11-08 07:11:26", text="右脚离地很近但左脚飘", method="M3_x",
             video_id=21, start=115, end=205, frame=205, clip_frame=90, name="n1", src="db"),
        dict(ts="2026-11-08 08:39:32", text="✓ 可用", method="M2_x",
             video_id=66, start=0, end=274, frame=0, clip_frame=0, name="n2", src="db"),
    ]
    fake_csv = [
        dict(ts="2026-11-08 07:11:26", text="右脚离地很近但左脚飘", method="M3",
             video_id=21, start=115, end=205, frame=205, clip_frame=90, name="", src="csv"),
        dict(ts="2026-11-08 08:00:00", text="只有 csv 有的一条", method="M2",
             video_id=70, start=193, end=317, frame=100, clip_frame=100, name="", src="csv"),
    ]
    merged, counts, dup = merge([("库", fake_db), ("csv", fake_csv)])
    print("  1) 来源 %s → 合并 %d 条、重复 %d 条（应 3 条、1 条）"
          % (counts, len(merged), dup))
    ok &= (len(merged) == 3 and dup == 1)

    # 同一来源里两条一模一样的（用户连点两次）必须都留着
    same = fake_db + [dict(fake_db[1])]
    m2, _, d2 = merge([("库", same)])
    print("  1b) 同来源重复两条 → 保留 %d 条、丢 %d 条（应 3 条、0 条）" % (len(m2), d2))
    ok &= (len(m2) == 3 and d2 == 0)
    store = to_store(merged)
    print("  2) 键名 %s（应 n0001..n0003）" % list(store))
    ok &= list(store) == ["n0001", "n0002", "n0003"]
    print("  3) method 归一化 M2 → %s" % store["n0002"]["method"] if "n0002" in store else "")
    print("  4) 去重键对大小写/前后缀：%s"
          % (key_of(dict(video_id=1, start=0, end=9, frame=5, method="M3_abc", text="x"))
             == key_of(dict(video_id=1, start=0, end=9, frame=5, method="M3", text="x"))))
    ok &= key_of(dict(video_id=1, start=0, end=9, frame=5, method="M3_abc", text="x")) == \
          key_of(dict(video_id=1, start=0, end=9, frame=5, method="M3", text="x"))
    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="")
    ap.add_argument("--csv", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    return run(a.db or None, a.csv or None, a.out or None, a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
