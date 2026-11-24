# -*- coding: utf-8 -*-
"""找出"因为重名撞车挂错视频"的标注,写成可配置的排除名单。

判据(四条同时成立才算,单靠时刻会把巧合撞上的正常标注也圈进来 ——
第一版就圈错了 9 条,其中 5 条是 bpb 那段自己的"反手推挡"):

  ① 库里这条标注能对上**标注表**(标注批次\\标注表.csv)里的某一行:
     同一段视频名、时刻差 ≤0.6s、**技术名完全相同**;
  ② 那一行在抽样台账里属于子集 X(按 视频文件名 + 拍号 查);
  ③ 库里这段视频的**内容**(content_hash 对上的分析目录)不在子集 X 下;
  ④ 库里这段视频在子集 X 下确实另有一段同名的片子(真撞车,不是子集搬家)。
"""
import os, sys, csv, io, re, sqlite3, time, collections
from paths import DATA_ROOT
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
import paths as P
import video_identity as VI

TOL = 0.6
OUT = P.under("platform", "训练排除名单.csv")


def read_any(p):
    for enc in ("utf-8-sig", "gbk", "gb18030"):
        try:
            return list(csv.DictReader(io.open(p, encoding=enc)))
        except UnicodeDecodeError:
            continue
    return []


def base_stem(name):
    return re.sub(r"_[0-9a-f]{6}$", "", os.path.splitext(name)[0])


def parse_sec(s):
    m = re.match(r"(\d+):(\d+)", str(s).strip())
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


# 台账: (视频文件名, 拍号) -> (子集, 精确秒)
ledger = {}
for r in read_any(os.path.join(P.LABEL_BATCH, "_取样台账.csv")):
    v, s = r.get("视频文件名", "").strip(), r.get("子集", "").strip()
    no = r.get("拍号", "").strip().lstrip("0")
    try:
        t = float(r.get("时间点秒", ""))
    except (TypeError, ValueError):
        t = None
    if v and s and no:
        ledger[(v, no)] = (s, t)

# 标注表里填了技术的行
sheet = []
for r in read_any(os.path.join(P.LABEL_BATCH, "标注表.csv")):
    cn = r.get("动作类型", "").strip()
    v = r.get("视频文件名", "").strip()
    no = r.get("拍号", "").strip().lstrip("0")
    t = parse_sec(r.get("时间点(分:秒)", ""))
    if cn and v and t is not None and (v, no) in ledger:
        sub, exact = ledger[(v, no)]
        sheet.append({"视频": v, "拍号": no, "秒": t, "台账秒": exact,
                      "技术": cn, "子集": sub})
print("标注表里填了技术、且台账查得到子集的行: %d" % len(sheet))

# 盘上 "大小-哈希" -> {子集};以及 base_stem -> {子集}
byhash = collections.defaultdict(set)
bystem = collections.defaultdict(set)
RA = P.REFERENCE_ANALYSIS
for sub in sorted(os.listdir(RA)):
    d = os.path.join(RA, sub)
    if not os.path.isdir(d):
        continue
    for name in os.listdir(d):
        vd = os.path.join(d, name)
        if name.startswith("_") or not os.path.isdir(vd):
            continue
        bystem[base_stem(name)].add(sub)
        sc = VI.read_sidecar(vd)
        if sc:
            byhash["%s-%s" % (sc["源文件大小"], sc["前8MB哈希"])].add(sub)

DB = os.environ.get("PINGPONG_DB", DATA_ROOT + "/platform\pingpong.db")
con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
con.row_factory = sqlite3.Row
rows = con.execute(
    "SELECT l.id lid, l.video_id, l.t_sec, l.technique, v.orig_name, v.content_hash"
    " FROM labels l JOIN videos v ON v.id=l.video_id"
    " WHERE l.deleted_at IS NULL AND l.technique IS NOT NULL AND l.technique<>''"
    " ORDER BY l.video_id, l.t_sec").fetchall()

bad, seen = [], set()
for r in rows:
    stem = base_stem(r["orig_name"])
    here = byhash.get(r["content_hash"], set())
    if not here:
        here = {"(平台上传,盘上无同内容目录)"}
    for row in sheet:
        if base_stem(row["视频"]) != stem or row["技术"] != r["technique"]:
            continue
        if abs(row["秒"] - r["t_sec"]) > TOL:
            continue
        if row["子集"] in here:
            continue                      # 挂对了
        if row["子集"] not in bystem.get(stem, set()):
            continue                      # 那个子集下压根没有同名的片子 → 不是撞车
        if r["lid"] in seen:
            continue
        seen.add(r["lid"])
        bad.append((r, row, here))
        break

print("\n挂错视频的标注: %d 条" % len(bad))
for vid, n in sorted(collections.Counter(x[0]["video_id"] for x in bad).items()):
    print("   视频 #%s: %d 条" % (vid, n))
for r, row, here in bad:
    print("   标注#%-4s 视频#%-3s %-34s %6.2fs %-6s | 标注表 拍%s(台账 %.2fs)属 %s;"
          "库里这段的内容在 %s"
          % (r["lid"], r["video_id"], r["orig_name"], r["t_sec"], r["technique"],
             row["拍号"], row["台账秒"] or -1, row["子集"], "/".join(sorted(here))))

if "--write" in sys.argv:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with io.open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["标注id", "视频id", "视频", "时间秒", "技术", "原因", "依据", "记录时间"])
        for r, row, here in bad:
            w.writerow([r["lid"], r["video_id"], r["orig_name"], r["t_sec"],
                        r["technique"], "重名撞车挂错视频,暂不进训练",
                        "标注表 拍%s(台账 %.2fs)属 %s;库里这段的内容在 %s"
                        % (row["拍号"], row["台账秒"] or -1, row["子集"],
                           "/".join(sorted(here))),
                        time.strftime("%Y-%m-%d %H:%M:%S")])
    print("\n已写 %s" % OUT)
    print("(等 fd 那 16 段进库、这些标注按台账挂到正确视频上之后,"
          "把对应行删掉,它们会自然回到训练里)")
