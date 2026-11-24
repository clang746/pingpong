# -*- coding: utf-8 -*-
"""两条取标注的路对账:历史 CSV vs 平台库,差的每一条都要有名字。

## 为什么要有这个

2026-09-20 训练改成**只读平台库**(任务 13B)。换数据源最怕的不是数字变了,
是**有东西悄悄没了**:库里没有的标注,从此再也不会有人想起来。

所以这个脚本把两条路各跑一遍,按 (视频, 秒, 技术) 逐条对,把差异归到有名有姓的
几类里 —— 少一条都要说得出为什么。首次跑出来的结果(CSV 666 / 库 479):

    两边都有 474;整段视频没进库 133;CSV 里重复行 38;排除名单 10;
    迁移时被"先到先得"顶掉 9;库里已软删 2;只在库(平台新标的)5

其中 **133 条是真丢**:8 段视频当初被旧去重判成"副本",既没导进平台,
标注也没进训练,而那个去重判定后来被证明不可靠。

## 用法

    python analysis/reconcile_label_sources.py

只读,不改任何东西(库走只读连接)。
"""
import os
import re
import sys
import sqlite3
import collections

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retrain_with_labels as RL  # noqa: E402
import label_person as LP  # noqa: E402
from technique_taxonomy import CN2SLUG  # noqa: E402

# 库那条路跳过的原因,按 harvest_db 记下的"类别"归类(不去猜"原因"那句人话)。
# 记了人以后多出来的几类必须单独列,不能误报成"1.5s 内没有挥拍" ——
# 那会让人以为是检测漏了,其实是这个人的骨架还没算好、或者轨迹号失效了
SKIP_TEXT = {
    RL.SK_EXCLUDED: "库里被排除名单挡下(挂错视频)",
    RL.SK_NOMATCH: "库里配不上挥拍(标注时刻前后 1.5s 没有挥拍)",
    RL.SK_NODIR: "库里这段视频没有可用的分析目录",
    RL.SK_BADID: "库里骨架目录身份对不上",
    RL.SK_NOSKEL: "库里角度表缺失或切不出挥拍",
    LP.SKIP_PENDING: "库里记了人,这个人的骨架还没算完(算好后自动回来)",
    LP.SKIP_FAILED: "库里记了人,这个人的骨架重算失败(标注留着,不算判废)",
    LP.SKIP_STALE: "库里记了人,但轨迹号已失效、按位置也认不回(要人工核对)",
    RL.SK_NOMATCH_EXPLICIT: "库里记了人,%.1fs 内没有这个人的拍" % RL.EXPLICIT_TOL,
    RL.SK_DUPVIDEO: "库里重复视频副本(原视频那一拍已有标注,跳过)",
    RL.SK_SAMESTROKE: "库里同一拍有更近的标注(一拍只留一个样本)",
}


def stem(name):
    """去掉扩展名和结尾的 6 位哈希,两边的视频名才对得上。"""
    return re.sub(r"_[0-9a-f]{6}$", "", os.path.splitext(name or "")[0])


def key(video, sec, slug):
    return (stem(video), round(float(sec)), slug)


def main():
    RL.harvest_user()                      # 历史 CSV 那条路
    csv_man = list(RL.MANIFEST)
    RL.harvest_db()                        # 平台库那条路
    db_man, db_skips = list(RL.DB_MANIFEST), list(RL.DB_SKIPS)
    print("历史 CSV 那条路: %d 个样本" % len(csv_man))
    print("平台库那条路:   %d 个样本" % len(db_man))

    csv_idx = collections.defaultdict(list)
    db_idx = collections.defaultdict(list)
    for m in csv_man:
        csv_idx[key(m["video"], m["sec"], m["slug"])].append(m)
    for m in db_man:
        db_idx[key(m["video"], m["sec"], m["slug"])].append(m)

    csv_only, db_only, n_both = [], [], 0
    for k in set(csv_idx) | set(db_idx):
        a, b = csv_idx.get(k, []), db_idx.get(k, [])
        n_both += min(len(a), len(b))
        csv_only += a[len(b):]
        db_only += b[len(a):]
    print("\n两边都有 %d 条;只在 CSV %d 条;只在库 %d 条"
          % (n_both, len(csv_only), len(db_only)))

    con = sqlite3.connect("file:" + RL.DB_PATH.replace("\\", "/") + "?mode=ro",
                          uri=True)
    con.row_factory = sqlite3.Row
    live, dead = collections.defaultdict(list), collections.defaultdict(list)
    for r in con.execute(
            "SELECT l.id, l.t_sec, l.technique, l.deleted_at, v.orig_name"
            " FROM labels l JOIN videos v ON v.id=l.video_id"
            " WHERE l.technique IS NOT NULL AND l.technique<>''"):
        slug = CN2SLUG.get((r["technique"] or "").strip())
        if slug:
            k = key(r["orig_name"], r["t_sec"], slug)
            (dead if r["deleted_at"] else live)[k].append(dict(r))
    db_videos = {stem(r["orig_name"])
                 for r in con.execute("SELECT orig_name FROM videos")}
    con.close()

    skip_by_key = collections.defaultdict(list)
    for d in db_skips:
        slug = CN2SLUG.get((d["技术"] or "").strip())
        if slug:
            skip_by_key[key(d["视频"], d["时间"], slug)].append(d)

    why, detail = collections.Counter(), collections.defaultdict(list)
    for m in csv_only:
        k = key(m["video"], m["sec"], m["slug"])
        if k in skip_by_key:
            d = skip_by_key[k][0]
            w = SKIP_TEXT.get(d.get("类别"), "库里没进训练:%s" % d["原因"])
        elif k in dead:
            w = "库里这条已软删(%s)" % dead[k][0]["deleted_at"][:10]
        elif k in live:
            # 同一条标注在 CSV 里出现了两次(表里本来就有重复行)
            w = "CSV 表里重复的行(库里同一拍只留一条)"
        elif stem(m["video"]) not in db_videos:
            w = "这段视频**整段没进库**"
        else:
            w = "视频在库里,但这条标注不在(迁移时同一拍已有别的技术,被跳过)"
        why[w] += 1
        detail[w].append(m)

    print("\n== 只在 CSV 那条路里的 %d 条 ==" % len(csv_only))
    for w, n in why.most_common():
        print("  %4d 条: %s" % (n, w))
        seen = sorted({(x["video"], x["sec"], x["slug"]) for x in detail[w]})
        for v, sec, slug in seen[:5]:
            print("        %s %ss %s" % (v, sec, slug))
        if len(seen) > 5:
            print("        …… 另 %d 条" % (len(detail[w]) - 5))
        if "没进库" in w:
            vids = sorted({stem(x["video"]) for x in detail[w]})
            print("        涉及 %d 段视频: %s" % (len(vids), ", ".join(vids)))
            print("        **这几条是真丢** —— 要么把这些视频导进库,"
                  "要么明确记下不要了")

    print("\n== 只在库那条路里的 %d 条 ==" % len(db_only))
    print("  按出处:", dict(collections.Counter(m["kind"] for m in db_only)))
    for m in db_only[:12]:
        # 带上标的是谁:同一段多人视频里,两个人的标注都会"只在库"
        print("        标注#%s %s %ss %s (%s,%s)"
              % (m["label_id"], m["video"], m["sec"], m["slug"], m["kind"],
                 LP.who(m.get("track_id"))))
    if len(db_only) > 12:
        print("        …… 另 %d 条" % (len(db_only) - 12))


if __name__ == "__main__":
    main()
