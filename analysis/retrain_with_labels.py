#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把用户标注喂进技术识别器,重训并与旧模型对比。

数据 = 系统自动标注(参考库,英文slug) + 用户标注(matches/students 的
      _label_queue.csv,中文→slug 映射,按 视频+时间 回查特征)。
GroupKFold 按视频分组防作弊。

诚实处理:
    - 中文标注里含义明确的才映射;模糊的(如"下旋""反手上旋""勾手侧上"发球类)
      本轮先排除,列出来等你确认。
    - 用户标注多来自 matches(远景转播视角),与参考库(近景训练视角)混合训练——
      会报告这个域混合的影响。
    - min-strokes 可调:想看新类出现就调低,但低样本类别不可靠(会明确标注)。

用法:
    python retrain_with_labels.py [--min-strokes 15] [--save]
"""

import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

try:  # Windows GBK 控制台打不出 ✅/⚠️ 等符号,别让打印崩掉正事
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# backend 也要在路径里:取标注要用 db.session_group(同源视频的多机位
# 裁剪算一个场次)。**只 import,不连库** —— 连库在 harvest_db 里
# 用只读连接自己开。
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))
import paths as P  # noqa: E402
from stroke_features import (extract_strokes, extract_strokes_ex,  # noqa: E402
                            features_at_time, impute, FEATURE_NAMES)
from train_technique_classifier import harvest as harvest_auto  # noqa: E402
from video_dedup import (canonical_id, confirmed_duplicate,  # noqa: E402
                          duplicates_of, group_of_dir)
from excluded_videos import is_excluded  # noqa: E402
import video_identity as VI  # noqa: E402
# 一拍记的是哪个人、配哪副骨架(两个人都能标):口径全在 label_person 一份。
# 它会顺带 import db / self_pick,同样**只加载模块,不连库**
import label_person as LP  # noqa: E402
import label_override as LO  # noqa: E402  (任务-010:同一拍以最新为准)
# 记了人的新标注配拍容差:组员是停在这个人的击球时刻上标的,
# 1.5 秒会配到相邻那一拍(单人挥拍间隔约 1.07 秒)。和逐拍对照用同一个数
from stroke_technique import HUMAN_TOL_S as EXPLICIT_TOL  # noqa: E402

RA = P.under("reference_analysis")
# 中英对照来自全项目唯一权威分类表(technique_taxonomy.py),不再各脚本各留一份
from technique_taxonomy import (CN2SLUG, PENDING_CN, SLUG2CN,  # noqa: E402
                                group_of, NOT_A_STROKE)

AMBIGUOUS = set(NOT_A_STROKE) | {"反手上旋"}
# 注: "正手推挡" 不在分类表里(见 PENDING_CN),本轮**不映射到任何已有类**——
# 归属是打球的问题不是编程的问题,需用户裁决,乱映射会污染 37 拍的标签。


def read_any(p):
    for enc in ("utf-8-sig", "gbk", "gb18030", "utf-8"):
        try:
            return list(csv.DictReader(open(p, encoding=enc)))
        except (UnicodeDecodeError, LookupError):
            continue
    return []


def parse_sec(s):
    m = re.match(r"(\d+):(\d+)", str(s).strip())
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    try:
        return int(round(float(s)))
    except (ValueError, TypeError):
        return None


SCORING_SHEET = os.path.join(P.SCORING, "打分表.csv")
# 逐拍标注工具(webapp/label_server.py)的产出。它的"时间点秒"是小数秒,
# 比旧表的 分:秒 精确得多 —— 标注者在哪一刻暂停,就记在哪一刻。
LABEL_TOOL_CSV = os.path.join(P.LABEL_TOOL, "标注结果.csv")
# 标注批次表(标注批次\标注表.csv)。它原本只问规范性,2026-08-30 用户
# 连技术一起标了,已补上"动作类型"列 —— 不读它就等于丢掉这 47 条技术标注。
BATCH_SHEET = os.path.join(P.LABEL_BATCH, "标注表.csv")


# 标注批次的抽样台账:这批标注是从哪个子集的哪段视频、哪一拍抽出来的,
# 当初逐条记在这里。**标注表的子集只能从这里取。**
#
# 为什么不能按名字反查:分析目录的 id 只哈希文件名(batch_reference.ascii_safe),
# 同名不同片的两段视频会拿到同一个目录名(见 项目现状.md「视频身份:两段不同的
# 片子共用一个 id」)。老代码按字母序取第一个匹配上的子集,于是把 11 条
# forehand_drive 的标注配到了 backhand_push_block 那段的骨架上 ——
# 错样本进了正式模型,而且一声不吭。
LEDGER = os.path.join(P.LABEL_BATCH, "_取样台账.csv")

# 本轮 harvest 跳过的标注,逐条记原因(main 里全部打出来)。
# 子集查不到就**跳过,不猜**:少一条样本是小事,把标注配到另一段视频的
# 骨架上是往训练集里掺假数据,而且事后查不出来。
SKIPS = []

# 每条进了训练集的样本来自哪张表、哪个子集、哪段视频的第几秒。
# 出了事要能一条一条倒查回源表(那 11 条串片就是这么查出来的)。
MANIFEST = []


# 用到的分析目录里,哪些是"同名多份"的 —— 出声提醒,别让它悄悄过去
NOTES = []


def _same_name_dirs():
    """安全名 -> {子集: 内容指纹或 None},只扫目录名和旁证,不读视频。"""
    out = {}
    ra = RA
    if not os.path.isdir(ra):
        return out
    for sub in sorted(os.listdir(ra)):
        d = os.path.join(ra, sub)
        if not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            if name.startswith("_") or not os.path.isdir(os.path.join(d, name)):
                continue
            sc = VI.read_sidecar(os.path.join(d, name)) or {}
            out.setdefault(name, {})[sub] = (
                sc.get("指纹") if not sc.get("内容存疑") else None)
    return {k: v for k, v in out.items() if len(v) > 1}


def _ledger():
    """抽样台账 -> ({(视频,拍号): 子集}, {视频: {子集,...}})。"""
    by_stroke, by_video = {}, {}
    for r in read_any(LEDGER):
        v = r.get("视频文件名", "").strip()
        s = r.get("子集", "").strip()
        if not (v and s):
            continue
        no = r.get("拍号", "").strip().lstrip("0")
        if no:
            by_stroke[(v, no)] = s
        by_video.setdefault(v, set()).add(s)
    return by_stroke, by_video


def _subset_for(row, sub, ledger):
    """这行标注属于哪个子集 -> (子集, 查不到时的原因)。

    三条路都是**查记录**,没有一条是猜的:
      队列表 _label_queue.csv —— 它自己就躺在子集目录下;
      打分表 —— 有"所属子集"列;
      标注表 —— 按(视频文件名, 拍号)查抽样台账。
    都查不到就返回 None,调用方跳过并报出来。
    """
    if sub:
        return sub, None
    s = row.get("所属子集", "").strip()
    if s:
        return s, None
    by_stroke, by_video = ledger
    v = row.get("视频文件名", "").strip()
    no = row.get("拍号", "").strip().lstrip("0")
    if (v, no) in by_stroke:
        return by_stroke[(v, no)], None
    subs = by_video.get(v)
    if subs and len(subs) == 1:
        # 台账里这段视频只出现在一个子集下,不存在配错的余地
        return next(iter(subs)), None
    if subs:
        return None, "台账里这段视频跨 %s 多个子集,拍号 %s 又对不上" % (
            "/".join(sorted(subs)), no or "(空)")
    return None, "没有所属子集列,抽样台账里也查不到这段视频"


def _skip(src, row, cn, why):
    SKIPS.append({"来源": src, "视频": row.get("视频文件名", "").strip(),
                  "拍号": row.get("拍号", "").strip(),
                  "时间": row.get("时间点秒") or row.get("时间点(分:秒)", ""),
                  "技术": cn, "原因": why})


def harvest_user():
    """从用户标注表收技术标注 -> (X, y_slug, groups, 跳过统计)。

    来源: matches/students 的 _label_queue.csv + 待打分的打分表.csv +
    标注工具的标注结果.csv + 标注批次的标注表.csv。
    **子集一律按记录取**(队列自身 / 所属子集列 / 抽样台账),
    查不到的跳过并在 SKIPS 里逐条记原因 —— 绝不按文件名反查。
    """
    X_all, y_all, g_all = [], [], []
    skipped = {}
    dup_skipped = {}   # 重复素材的非代表副本: {副本名: (标注数, 代表名)}
    del SKIPS[:]
    del MANIFEST[:]
    del NOTES[:]
    ledger = _ledger()
    same_name = _same_name_dirs()   # 同一个名字底下有几份分析目录
    # 分组用内容规范ID(与自动数据同一套 ID,同一段素材必然同组)
    sources = [(sub, os.path.join(RA, sub, "_label_queue.csv"))
               for sub in ["matches", "students"]]
    sources.append((None, SCORING_SHEET))    # 子集从"所属子集"列读
    sources.append((None, LABEL_TOOL_CSV))   # 逐拍标注工具的产出
    sources.append((None, BATCH_SHEET))      # 标注批次表,子集查台账
    for sub, p in sources:
        if not os.path.exists(p):
            continue
        srcname = os.path.basename(p)
        # 按(子集,视频)聚合用户标注 {(subset, video): [(sec, slug, 来源表)]}
        byvid = {}
        for r in read_any(p):
            cn = r.get("动作类型", "").strip()
            if cn in AMBIGUOUS:
                continue
            if cn not in CN2SLUG:
                skipped[cn] = skipped.get(cn, 0) + 1
                continue
            v = r.get("视频文件名", "").strip()
            sec = r.get("时间点秒")
            try:
                sec = float(sec) if sec not in (None, "") else None
            except ValueError:
                sec = None
            if sec is None:
                sec = parse_sec(r.get("时间点(分:秒)", ""))
            if not v:
                _skip(srcname, r, cn, "这行没有视频文件名")
                continue
            if sec is None:
                _skip(srcname, r, cn, "这行没有能用的时间点")
                continue
            s, why = _subset_for(r, sub, ledger)
            if not s:
                _skip(srcname, r, cn, why)
                continue
            byvid.setdefault((s, v), []).append((sec, CN2SLUG[cn], srcname))
        # 逐视频回查特征
        for (s, v), labels in byvid.items():
            if is_excluded(v):
                continue      # 素材层面不可用,见 excluded_videos.py
            # **只丢"指纹证实是同一份字节"的副本**(丢了不损失信息)。
            # 判不了的一律留下:老版本拿没验证的重复判定删标注,
            # 光那 2 组被证伪的就白丢了 60 条(见 video_dedup.py 文件头)。
            if confirmed_duplicate(s, v):
                dup_skipped[v] = (len(labels), canonical_id(v))
                continue
            vd = os.path.join(RA, s, v)
            # escape:目录名里的 [ ] 会被 glob 当字符集,匹配不到角度表
            ac = glob.glob(os.path.join(glob.escape(vd), "*_angles.csv"))
            if not ac:
                for sec, slug, sn in labels:
                    _skip(sn, {"视频文件名": v}, SLUG2CN.get(slug, slug),
                          "子集 %s 下没有这段视频的角度表" % s)
                continue
            bc = os.path.join(vd, f"{v}_ball.csv")
            try:
                X, times, fps = extract_strokes(ac[0],
                                                bc if os.path.exists(bc) else None)
            except Exception as e:
                for sec, slug, sn in labels:
                    _skip(sn, {"视频文件名": v}, SLUG2CN.get(slug, slug),
                          "挥拍切分失败(%s): %s" % (s, e))
                continue
            if len(X) == 0:
                for sec, slug, sn in labels:
                    _skip(sn, {"视频文件名": v}, SLUG2CN.get(slug, slug),
                          "这段视频一拍都没切出来(%s)" % s)
                continue
            # 分组带上子集:同名不同片的两份不能算一组(video_dedup 三档规则)
            gid = group_of_dir(s, v)
            if v in same_name:
                where = same_name[v]
                tags = {t for t in where.values() if t}
                NOTES.append(
                    "%s 这个名字底下有 %d 份分析目录(%s);本轮 %d 条标注按记录"
                    "取的是 %s。%s" % (
                        v, len(where), "/".join(sorted(where)), len(labels), s,
                        "指纹确认是不同的片子,**取错子集就是配错视频**"
                        if len(tags) > 1 else
                        "指纹对不齐(有的目录源文件已不在),只能按记录认"))
            for sec, slug, sn in labels:
                # 找时间最近的一拍(±1.5s)
                di = np.argmin(np.abs(times - sec))
                if abs(times[di] - sec) <= 1.5:
                    X_all.append(X[di])
                    y_all.append(slug)
                    g_all.append(gid)
                    MANIFEST.append({"src": sn, "subset": s, "video": v,
                                     "sec": sec, "slug": slug,
                                     "matched": float(times[di]), "gid": gid})
                else:
                    _skip(sn, {"视频文件名": v}, SLUG2CN.get(slug, slug),
                          "%.2fs 前后 1.5s 内没有切出来的挥拍(最近一拍 %.2fs,%s)"
                          % (sec, times[di], s))
    if not X_all:
        return (np.empty((0, len(FEATURE_NAMES))), np.array([]), np.array([]),
                skipped, dup_skipped)
    return (np.vstack(X_all), np.array(y_all), np.array(g_all),
            skipped, dup_skipped)


# ------------------------------------------------------------ 从平台库取 --
#
# **库是用户标注的唯一数据源。** 盘上那四张 CSV 是历史产物:库里才有
# 软删(deleted_at)、以新替旧(superseded_by)、"标完了"的记录和出处旁表,
# 而 CSV 只有当时那一刻的快照。同一条标注被改过,CSV 里还是旧的。
DB_PATH = os.environ.get("PINGPONG_DB", P.under("platform", "pingpong.db"))

# 暂时不进训练的标注(标注id 一行一条)。**不写死在代码里**:
# 现在装的是 10 条"因重名撞车挂错视频"的,等那批视频按台账挂对之后
# 删掉对应行,它们自然回到训练里。生成器: analysis/find_crosslinked_labels.py
EXCLUDE_FILE = P.under("platform", "训练排除名单.csv")
DUP_FILE = P.under("platform", "训练重复视频.csv")

DB_MANIFEST = []    # 每条进样本的标注:label_id / 视频 / 出处 / 配到哪一拍
DB_SKIPS = []       # 没进样本的,逐条记原因
DB_CONFLICTS = []   # 同一拍两个不同技术(只留最近那条,另一个列出来给人定)
DB_COUNTS = {}      # 对账用:从"库里多少条"到"进了多少条",每一步减了多少


def _session_group(key):
    """同一段源视频裁出的多个机位算一个来源(口径只写在 db 里一份)。"""
    import db as _D
    return _D.session_group(key)


def _db_ro():
    """只读连库。

    **不走 backend/db.py**:那边一连上就会给库补列、装触发器(设计如此),
    而训练脚本没有任何理由改库 —— 只读连接是结构上的保证,不是靠自觉。
    """
    import sqlite3
    con = sqlite3.connect("file:" + DB_PATH.replace("\\", "/") + "?mode=ro",
                          uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    return con


# 场次与召回.csv 的表头。「累计分钟」2026-11-04 加在最后(任务-024 之后:素材按时长算)
REC_HEADER = ["时间", "标注来源", "分组口径", "技术", "分组数",
              "拍数", "该类召回", "总准确率", "瞎猜(最大类)", "累计分钟"]


def _ensure_minutes_col(path):
    """老表没有「累计分钟」列就补上:表头加一列,老行这一列留空。列和行都不删。"""
    if not os.path.exists(path):
        return
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if not rows or "累计分钟" in rows[0]:
        return
    width = len(rows[0]) + 1
    rows[0] = rows[0] + ["累计分钟"]
    rows[1:] = [r + [""] * (width - len(r)) for r in rows[1:]]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)
    os.replace(tmp, path)


def _tech_minutes():
    """每个技术的累计分钟:带这个技术生效标注的视频,时长相加(同一段视频只算一次)。

    和平台 db.coverage() 的 minutes 同一个口径(任务-024):技术名按分类表归并别名,
    不按场次合并视频。→ {技术中文名: 分钟(一位小数)};连不上库就返回空,不挡训练。
    """
    try:
        con = _db_ro()
        rows = con.execute(
            "SELECT l.technique t, v.id vid, v.duration dur FROM labels l"
            " JOIN videos v ON v.id=l.video_id"
            " WHERE l.deleted_at IS NULL AND l.technique IS NOT NULL"
            "   AND l.technique<>''").fetchall()
        con.close()
    except Exception:
        return {}
    per = {}
    for r in rows:
        cn = SLUG2CN.get(CN2SLUG.get(r["t"]), r["t"])
        per.setdefault(cn, {})[r["vid"]] = float(r["dur"] or 0)
    return {cn: round(sum(v.values()) / 60.0, 1) for cn, v in per.items()}


def _exclusions():
    """训练排除名单 -> {标注id: 原因}。文件不在就是空名单。"""
    out = {}
    for r in read_any(EXCLUDE_FILE):
        try:
            out[int(str(r.get("标注id")).strip())] = (r.get("原因") or "").strip()
        except (TypeError, ValueError):
            continue
    return out


# DB_SKIPS 每条的"类别":对账脚本(reconcile_label_sources)按它归类,
# 不去猜"原因"那句人话。记了人的三类直接用 label_person 的说法
SK_UNMAPPED = "分类表里没有"
SK_EXCLUDED = "排除名单"
SK_NODIR = "没有分析目录"
SK_BADID = "骨架身份对不上"
SK_NOSKEL = "角度表缺失/切不出挥拍"
SK_NOMATCH = "附近没有挥拍"
SK_NOMATCH_EXPLICIT = "新标注 %.1f 秒内没有这个人的拍" % EXPLICIT_TOL
SK_DUPVIDEO = "重复视频副本"          # 223 这种：整段是另一段视频的复制品（任务-007）
SK_SAMESTROKE = "同一拍已有更近的标注"  # 一拍被标了好几次，只留离拍最近的那条

# harvest_db 以前的配拍容差（1.5 秒）。**只用来统计"以前会怎样"**,
# 任务-008 起再也配不到 0.6 秒以外的拍：超了就按标注时刻自己切窗口。
OLD_MATCH_TOL = 1.5


def _dup_tol():
    """同一拍的判定容差，和库里标注去重用同一个数（db.DUP_TOL，默认 0.25 秒）。"""
    try:
        import db as _D
        return float(_D.DUP_TOL)
    except Exception:
        return 0.25


def _dup_videos():
    """重复视频副本 -> {副本id: (代表视频id, 证据)}。

    表由 `analysis/find_duplicate_videos.py` 从骨架数据里判出来（md5 相同 /
    隔帧逐值相同），不在这里写死编号。文件不在就是空表 —— 行为和以前一样。
    """
    out = {}
    if not os.path.exists(DUP_FILE):      # 没跑过检测脚本 = 没有副本，行为同以前
        return out
    for r in read_any(DUP_FILE):
        try:
            d = int(str(r.get("重复视频id")).strip())
            o = int(str(r.get("代表视频id")).strip())
        except (TypeError, ValueError):
            continue
        if d != o:
            out[d] = (o, (r.get("证据") or "").strip())
    return out


def _db_skip(r, why, cat):
    DB_SKIPS.append({"标注id": r["lid"], "视频": r["orig_name"],
                     "时间": r["t_sec"], "技术": r["technique"] or "",
                     "出处": r["kind"] or "?", "原因": why,
                     "类别": cat, "标的是谁": LP.who(r["track_id"])})


def harvest_db(tol=None, tol_explicit=EXPLICIT_TOL):
    """从平台库取用户标注 -> (X, y_slug, groups, 出处, 对账)。

    - 只取**生效**标注(deleted_at IS NULL):软删的、被新标注顶替的都不进。
    - 分组用 `session_key`(同一天同一机位同一场地),退到 video_id。
      **绝不按文件名** —— 同名不同片在这个项目里是实打实发生过的。
    - 每条样本带出处(整段 / 逐拍 / 平台逐拍 …),训完按出处分开报准确率。
    - 骨架目录跟库里的 content_hash **对一遍身份**,对不上就整段不用并报出来。
    - **按"视频 + 骨架"配拍**(两个人都能标,2026-10-22):没记人的(NULL)
      原样走原来那份单人骨架,容差 `tol`;记了 K 号的按 label_person.resolve_skeleton
      找 K 自己的骨架,容差 `tol_explicit`。K 的骨架没好就跳过并写明原因,
      **绝不退回自动挑的那个人的骨架**。两个人是同一个场次,分组 gid 不变。
    - **人标的拍不过球验证**(任务-008,用户 2026-10-29"这一拍确实是次挥拍"):
      0.6 秒内有原始拍就用那一拍的特征(哪怕球验证说没击球);0.6 秒内没有,
      就**按标注时刻现切窗口**(features_at_time)。**再也不会配到 0.6 秒以外的
      邻拍** —— 以前那条 1.5 秒的路会把隔壁那一拍的动作特征配给这条技术。
    """
    tol_match = float(tol if tol is not None else tol_explicit)
    del DB_MANIFEST[:]
    del DB_SKIPS[:]
    del DB_CONFLICTS[:]
    DB_COUNTS.clear()
    ex = _exclusions()
    con = _db_ro()
    # 库还没加"标的是谁"三列(老库、老备份)就当 NULL —— 和改之前完全一样
    rows = con.execute(
        "SELECT l.id lid, l.video_id, l.t_sec, l.technique, l.created_at, p.kind,"
        "       v.orig_name, v.work_dir, v.session_key, v.content_hash, "
        + LP.label_track_sql(con, "l") +
        "  FROM labels l"
        "  JOIN videos v ON v.id = l.video_id"
        "  LEFT JOIN label_provenance p ON p.label_id = l.id"
        " WHERE l.deleted_at IS NULL AND l.technique IS NOT NULL"
        "   AND l.technique <> ''"
        " ORDER BY l.video_id, l.t_sec").fetchall()
    rows = [dict(r) for r in rows]     # 下面要把副本上的标注改配到原视频,得能改字段
    for _r in rows:
        _r["id"] = _r["lid"]          # label_override 认的是 id/created_at
    jobs = LP.latest_me_jobs(con)      # 只读;表不在就当没任务
    DB_COUNTS["库里生效标注(有技术)"] = len(rows)

    # ---- 重复视频副本（任务-007）------------------------------------------
    # 223/224/226/227/228/229/230 是库里已有视频的复制品（骨架一样或隔帧），
    # 上面压着 126 条标注 —— 直接算等于同一份画面进训练集两遍，其中 9 条
    # 两边技术还对不上。配对表来自 find_duplicate_videos.py（从数据判，不写死）。
    dups = _dup_videos()
    n_dup_skip = n_dup_move = n_dup_latest = 0
    if dups:
        tol_dup = _dup_tol()
        vids = {r["id"]: r for r in con.execute(
            "SELECT id, orig_name, work_dir, session_key, content_hash FROM videos")}
        labels_by_vid = {}
        for r in rows:
            labels_by_vid.setdefault(r["video_id"], []).append(r)
        kept = []
        for r in rows:
            d = dups.get(r["video_id"])
            if not d:
                kept.append(r)
                continue
            orig, ev = d
            # 原视频那一拍已经有标注 -> **比谁更新**（任务-010，用户 2026-10-31:
            # "任何位置的标记以时间最靠后的为准"）。以前一律以原视频为准，
            # 而复制品上的标注是 09-20 批量导入的、原视频的是 08-31，正好反了。
            same = [o for o in labels_by_vid.get(orig, ())
                    if abs(o["t_sec"] - r["t_sec"]) <= tol_dup]
            had_same = bool(same)
            if same:
                win, _losers = LO.latest([r] + same)
                if win is not r:
                    n_dup_skip += 1
                    _db_skip(r, "这段(#%d)是 #%d 的重复副本(%s);那一刻原视频上有一条"
                                "更新的标注(#%s),按最新为准跳过"
                             % (r["video_id"], orig, ev, win["lid"]), SK_DUPVIDEO)
                    continue
                # 复制品这条更新 -> 改配到原视频（原视频那条会在后面
                # "同一拍以最新为准"里被跳掉），技术用复制品这条
                n_dup_latest += 1
            o = vids.get(orig)
            if not o:
                n_dup_skip += 1
                _db_skip(r, "重复副本 #%d,但原视频 #%d 不在库里" % (r["video_id"], orig),
                         SK_DUPVIDEO)
                continue
            # 原视频没有对应拍 -> 别丢，改配到原视频的拍上（骨架也换成原视频的）
            src = r["video_id"]
            r = dict(r)
            for k in ("orig_name", "work_dir", "session_key", "content_hash"):
                r[k] = o[k]
            r["video_id"] = orig
            r["_from_dup"] = src
            if not had_same:
                n_dup_move += 1        # 原视频那边根本没有这一拍
            kept.append(r)
        rows = kept
        DB_COUNTS["-重复视频副本(原视频那条更新,跳过)"] = n_dup_skip
        DB_COUNTS["复制品/原视频以最新为准改用"] = n_dup_latest
        DB_COUNTS["  ·副本标注改配到原视频(原视频没有这一拍)"] = n_dup_move

    byvid = {}
    n_amb = n_unmapped = n_ex = 0
    for r in rows:
        cn = (r["technique"] or "").strip()
        if cn in AMBIGUOUS:
            n_amb += 1
            continue
        if cn not in CN2SLUG:
            n_unmapped += 1
            _db_skip(r, "分类表里没有『%s』,不乱归类" % cn, SK_UNMAPPED)
            continue
        if r["lid"] in ex:
            n_ex += 1
            _db_skip(r, "排除名单: " + (ex[r["lid"]] or "(没写原因)"), SK_EXCLUDED)
            continue
        byvid.setdefault(r["video_id"], []).append(r)
    DB_COUNTS["-含糊说法(发球类等,不归类)"] = n_amb
    DB_COUNTS["-分类表里没有的说法"] = n_unmapped
    DB_COUNTS["-排除名单(挂错视频,暂不进)"] = n_ex

    X_all, y_all, g_all, p_all = [], [], [], []
    n_nodir = n_noskel = n_badid = 0
    n_same = [0]
    n_cut = n_cut_snapped = 0        # 按标注时刻现切的
    n_ball_saved = 0                 # 原拍被球验证删、改用原拍
    n_would_neighbor = 0             # 以前会配到 0.6~1.5 秒的邻拍
    n_would_drop = 0                 # 以前直接丢（超 1.5 秒）
    dup_tol = _dup_tol()

    def _same_stroke_drop(drop_r, keep_r, t_stroke, vid, skel, why=None):
        """同一拍上的第二条及以后：跳过；技术不一样就单独记下来给人定。"""
        n_same[0] += 1
        _db_skip(drop_r, why or
                 "同一拍只留一个样本：这一拍(%.2fs)已经用了离它更近的标注(%.2fs)"
                 % (t_stroke, keep_r["t_sec"]), SK_SAMESTROKE)
        a = CN2SLUG.get((keep_r["technique"] or "").strip())
        b = CN2SLUG.get((drop_r["technique"] or "").strip())
        if a and b and a != b:
            DB_CONFLICTS.append({
                "标注id": drop_r["lid"], "视频id": vid,
                "视频": drop_r["orig_name"], "时刻": float(t_stroke),
                "拍号": None, "骨架": skel,
                "被跳过的技术": (drop_r["technique"] or ""),
                "留下来的技术": (keep_r["technique"] or ""),
                "留下来标注id": keep_r["lid"]})
    n_person = {LP.SKIP_PENDING: 0, LP.SKIP_FAILED: 0, LP.SKIP_STALE: 0}
    for vid, lst in sorted(byvid.items()):
        v0 = lst[0]
        wd = (v0["work_dir"] or "").strip()
        if not wd or not os.path.isdir(wd):
            n_nodir += len(lst)
            for r in lst:
                _db_skip(r, "库里这段视频没有可用的分析目录(work_dir=%s)" % (wd or "空"),
                         SK_NODIR)
            continue
        # 身份核对:这副骨架是不是库里这段视频跑出来的(每段视频对 wd 做一次;
        # me/K 是从同一段视频按轨迹重跑的,跟着 wd 走)
        sc = VI.read_sidecar(wd)
        if sc and v0["content_hash"]:
            mine = "%s-%s" % (sc.get("源文件大小"), sc.get("前8MB哈希"))
            if mine != v0["content_hash"]:
                n_badid += len(lst)
                for r in lst:
                    _db_skip(r, "骨架目录的身份跟库里这段视频对不上"
                                "(旁证 %s,库里 %s)" % (mine, v0["content_hash"]), SK_BADID)
                continue
        ac = glob.glob(os.path.join(glob.escape(wd), "*_angles.csv"))
        if not ac:
            n_noskel += len(lst)
            for r in lst:
                _db_skip(r, "分析目录里没有角度表: %s" % wd, SK_NOSKEL)
            continue
        # 球文件只在 wd 里:me 目录没有 _ball.csv,两个人的击球本来就在同一条球轨迹里
        bc = glob.glob(os.path.join(glob.escape(wd), "*_ball.csv"))
        # 按人找骨架。没记人的不碰任何文件,直接归"main"
        groups = {}                     # "main" / "me/K" -> [(标注, 解析结果)]
        for r in lst:
            k = r["track_id"]
            res = LP.resolve_skeleton(wd, k, r["track_npz"], r["track_box"], r["t_sec"],
                                      jobs.get((vid, int(k))) if k is not None else None)
            if res["skip"]:
                n_person[res["skip"]] += 1
                _db_skip(r, res["how"], res["skip"])
                continue
            groups.setdefault(res["skel"], []).append((r, res))
        # 先"用 wd 的那一组"(NULL 加上解析到 wd 的 K,保持 t_sec 顺序),
        # 再按 K 从小到大处理各个 me/K 组 —— NULL 那部分的顺序和数值都和以前一样
        order = (["main"] if "main" in groups else []) + sorted(
            (s for s in groups if s != "main"), key=lambda s: int(s.split("/")[1]))
        # 分组用"独立素材来源":同一段源视频裁出的 cam1/cam2 必须同组,
        # 否则同一段画面会同时出现在训练集和验证集里(见 db.session_group)
        gid = _session_group((v0["session_key"] or "").strip()) or ("video%d" % vid)
        for skel in order:
            items = groups[skel]
            if skel == "main":
                angles, who = ac[0], ""
            else:
                mac = glob.glob(os.path.join(glob.escape(items[0][1]["dir"]), "*_angles.csv"))
                angles, who = (mac[0] if mac else None), skel + " "
            # label_override 只认标注本身（id/t_sec/created_at）
            items_rows = [r for r, _res in items]
            try:
                if angles is None:
                    raise FileNotFoundError("重算骨架目录里没有角度表")
                # **全部原始拍 + 每拍 ball_ok**（任务-008）：人标的拍不过球验证，
                # 所以配拍要在"没被球验证筛过"的全集里找。
                X, times, fps, ball_ok, _binfo = extract_strokes_ex(
                    angles, bc[0] if bc else None)
            except Exception as e:
                n_noskel += len(items)
                for r, _res in items:
                    _db_skip(r, "%s挥拍切分失败: %s" % (who, e), SK_NOSKEL)
                continue
            if len(X) == 0:
                n_noskel += len(items)
                for r, _res in items:
                    _db_skip(r, ("%s一拍都没切出来" % who) if who
                             else "这段视频一拍都没切出来", SK_NOSKEL)
                continue
            # **同一拍以最新为准**（任务-010，用户 2026-10-31:"任何位置的标记以
            # 时间最靠后的为准"）。以前留"离拍最近"的那条 —— 组员后标的一条
            # 只要离拍稍远一点，就会被先标的盖掉，和用户定的规矩正相反。
            #
            # 分组口径和平台显示用的是同一个函数（label_override.group_by_stroke）：
            # 0.6 秒内有检出拍归那一拍，没有就按标注时刻自己算一拍（相差 ≤0.25 秒
            # 算同一拍）。两边各写一套一定会对不上，这个项目栽过。
            res_by_id = {int(r["lid"]): res for r, res in items}
            # 按"人"分组再按拍分组，和平台显示走同一个函数（`groups_by_person`）。
            # 这里一批都是同一个 skel（main 或 me/K），所以 person_of 返回常量；
            # **两个人的标注不会互相覆盖**——各在自己的骨架上算拍时刻（核对退回第一条）。
            for g in LO.groups_by_person(items_rows, lambda r: skel,
                                         lambda key: times,
                                         tol=tol_match, dup_tol=dup_tol):
                win, losers = LO.latest(g["labels"])
                for r in losers:
                    _same_stroke_drop(
                        r, win, g["center"], vid, skel,
                        why="同一拍以最新为准：已被 #%s（%s 标的）覆盖"
                            % (win["lid"], win["created_at"] or "时间不明"))
                r, res = win, res_by_id[int(win["lid"])]
                if g["stroke"] is not None:
                    # 配到检出拍 → 用那一拍的特征。**不看 ball_ok**：人逐拍看过
                    # 的标注不过球验证，球说"没击球"是球检出那头的事（任务-008）。
                    di = int(g["stroke"])
                    if not bool(ball_ok[di]):
                        n_ball_saved += 1
                    feats, center, extra = X[di], float(times[di]), None
                    kind = 0
                else:
                    # 0.6 秒内没有原始拍 → 按标注时刻现切窗口。
                    # **不再配 1.5 秒外的邻拍**：拿隔壁那一下的动作配这条技术是错样本。
                    # 顺手统计"按老代码会怎样"：老代码是在**球验证之后**剩下的拍里
                    # 找最近的，所以要比的是 gap_old，不是 gap。
                    gap_old = (float(np.min(np.abs(times[ball_ok] - r["t_sec"])))
                               if ball_ok.any() else float("inf"))
                    old_tol = tol_explicit if res.get("explicit") else OLD_MATCH_TOL
                    if gap_old <= old_tol:
                        n_would_neighbor += 1
                    else:
                        n_would_drop += 1
                    feats, used, snapped = features_at_time(angles, r["t_sec"])
                    if feats is None:
                        n_noskel += 1
                        _db_skip(r, "%s按标注时刻也切不出窗口(%.2fs 太靠片头片尾)"
                                    % (who, r["t_sec"]), SK_NOSKEL)
                        continue
                    n_cut += 1
                    n_cut_snapped += int(snapped)
                    center, extra, kind = float(used), (feats, bool(snapped)), 1
                X_all.append(feats)
                y_all.append(CN2SLUG[(r["technique"] or "").strip()])
                g_all.append(gid)
                p_all.append(r["kind"] or "来源不明")
                man = {"label_id": r["lid"], "video_id": vid,
                       "video": r["orig_name"], "group": gid,
                       "sec": r["t_sec"],
                       "slug": y_all[-1], "kind": p_all[-1],
                       "track_id": r["track_id"], "skel": skel,
                       "how": res["how"]}
                if kind == 0:
                    man["matched"] = float(times[int(g["stroke"])])
                else:
                    man["matched"] = "label_time"
                    man["used"] = round(float(center), 3)
                    man["snapped"] = bool(extra[1])
                if r.get("_from_dup"):
                    man["from_dup"] = r["_from_dup"]
                DB_MANIFEST.append(man)
    DB_COUNTS["-视频没有分析目录"] = n_nodir
    DB_COUNTS["-骨架目录身份对不上"] = n_badid
    DB_COUNTS["-角度表缺失/切不出挥拍"] = n_noskel
    DB_COUNTS["-" + LP.SKIP_PENDING] = n_person[LP.SKIP_PENDING]
    DB_COUNTS["-" + LP.SKIP_FAILED] = n_person[LP.SKIP_FAILED]
    DB_COUNTS["-" + LP.SKIP_STALE] = n_person[LP.SKIP_STALE]
    DB_COUNTS["-同一拍以最新为准跳过"] = n_same[0]
    DB_COUNTS["按标注时刻切拍"] = n_cut
    DB_COUNTS["  ·其中吸附到腕速峰"] = n_cut_snapped
    DB_COUNTS["原拍被球验证删、改用原拍"] = n_ball_saved
    DB_COUNTS["原来会配到邻拍(已取消)"] = n_would_neighbor
    DB_COUNTS["  ·其中以前直接丢(超 %.1f 秒)" % OLD_MATCH_TOL] = n_would_drop
    DB_COUNTS["=进入训练的样本"] = len(y_all)
    con.close()
    if not X_all:
        return (np.empty((0, len(FEATURE_NAMES))), np.array([]), np.array([]),
                np.array([]), DB_COUNTS)
    return (np.vstack(X_all), np.array(y_all), np.array(g_all),
            np.array(p_all), DB_COUNTS)


BASELINE_KEYS = ("classes", "cv_accuracy", "recommended_conf", "cv_grouping",
                 "chance_level", "coverage_accuracy", "trained", "note")


def _baseline_meta(path):
    """读一份模型自报的指标(读不出来就空着,不猜)。"""
    try:
        import joblib
        d = joblib.load(path)
        return {k: d.get(k) for k in BASELINE_KEYS}
    except Exception as e:
        print(f"  (基线模型的指标读不出来: {e})")
        return {}


# 认证要求的精确率:答了就要对。90% 是"给教练的判断可以信"的下限 ——
# 再低的话,每十拍里有一拍以上是错的,而用户没有办法知道是哪一拍。
CERT_PRECISION = 0.90
# 阈值下至少要有这么多拍被答出来,否则"精确率 100%"可能只是 1 拍碰巧对了
CERT_MIN_ANSWERS = 10


def _cert_table(y, pred, proba, conf, g, classes, source):
    """逐类:场次数 / 拍数 / 召回 / 达到目标精确率的阈值 / 那个阈值下的覆盖率。

    精确率就是"答了这个类的拍里有多少真是它"(TP/(TP+FP)),
    也就是把它当二分类(是/不是这个类)来看的精确率 —— 不拿多分类总准确率糊。
    """
    import numpy as _np
    out = {}
    for ci, c in enumerate(classes):
        idx = (y == c)
        n = int(idx.sum())
        sess = len({g[i] for i in range(len(y)) if y[i] == c})
        recall = float((pred[idx] == c).mean()) if n else 0.0
        pc = proba[:, ci]
        best = None
        for t in [round(0.30 + 0.01 * i, 2) for i in range(70)]:
            said = (pred == c) & (pc >= t)
            k = int(said.sum())
            if k < CERT_MIN_ANSWERS:
                continue
            prec = float((y[said] == c).mean())
            if prec >= CERT_PRECISION:
                best = {"阈值": t, "精确率": round(prec, 3), "答了几拍": k,
                        "覆盖率": round(k / max(1, n), 3)}
                break
        out[c] = {"场次数": sess, "拍数": n, "召回": round(recall, 3),
                  "达标阈值": best}
    return out


def _save_cert(cert, acc, base, grouping):
    """认证数据落盘给运行时读(analysis/models/technique_cert.json)。

    **和模型分开存**:正式模型是 2026-09-01 训的,这份评估是现在的数据上
    重新做的;混在一起会让人以为模型也换了。运行时两份都读,
    对不上就当没认证(宁可少答)。
    """
    import json
    import time as _t
    pth = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "models", "technique_cert.json")
    os.makedirs(os.path.dirname(pth), exist_ok=True)
    with open(pth, "w", encoding="utf-8") as f:
        json.dump({"生成时间": _t.strftime("%Y-%m-%d %H:%M"),
                   "分组口径": grouping, "总准确率": round(float(acc), 3),
                   "瞎猜(最大类)": round(float(base), 3),
                   "目标精确率": CERT_PRECISION,
                   "最少答几拍才算数": CERT_MIN_ANSWERS,
                   "逐类": cert}, f, ensure_ascii=False, indent=1)
    print("\n逐类认证数据(能不能给确定答案,由它决定):")
    print("%-22s%8s%8s%8s%10s%10s%10s"
          % ("技术", "场次数", "拍数", "召回", "阈值", "精确率", "覆盖率"))
    for c, d in sorted(cert.items()):
        b = d["达标阈值"]
        if b:
            print("%-22s%8d%8d%7.0f%%%10.2f%9.0f%%%9.0f%%"
                  % (c, d["场次数"], d["拍数"], d["召回"] * 100, b["阈值"],
                     b["精确率"] * 100, b["覆盖率"] * 100))
        else:
            print("%-22s%8d%8d%7.0f%%%10s"
                  % (c, d["场次数"], d["拍数"], d["召回"] * 100,
                     "**没有任何阈值能让精确率到 %d%%**" % int(CERT_PRECISION * 100)))
    print("  写到 %s" % os.path.basename(pth))


def save_baseline():
    """把**现在正式在用的**模型和它自报的指标另存一份 -> 基线路径。

    重训之前先留底:不留的话,新数字好还是不好没有参照,想回滚也没得回。
    正式模型本身一个字节都不动(只有 --save 才会覆盖它)。
    """
    import json
    import shutil
    import time as _t
    here = os.path.dirname(os.path.abspath(__file__))
    cur = os.path.join(here, "models", "technique_clf.joblib")
    if not os.path.exists(cur):
        return None, {}
    out_dir = os.path.join(here, "models", "baselines")
    os.makedirs(out_dir, exist_ok=True)
    # 正式模型没换过就别再拷一份:一份 5MB,跑几次报告就是几十 MB 的同样内容
    import hashlib
    h = hashlib.md5(open(cur, "rb").read()).hexdigest()[:8]
    for old in sorted(glob.glob(os.path.join(glob.escape(out_dir), "*.joblib"))):
        if (os.path.getsize(old) == os.path.getsize(cur)
                and hashlib.md5(open(old, "rb").read()).hexdigest()[:8] == h):
            return old, _baseline_meta(old)
    stamp = _t.strftime("%Y%m%d_%H%M%S")
    dst = os.path.join(out_dir, f"technique_clf_{stamp}.joblib")
    shutil.copy2(cur, dst)
    meta = _baseline_meta(cur)
    if meta:
        with open(dst.replace(".joblib", "_指标.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1, default=str)
    return dst, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-strokes", type=int, default=15)
    ap.add_argument("--min-videos", type=int, default=2,
                    help="每类至少要有几段**内容不同**的视频。只有1段时"
                         "\n模型只能背那一段的画面,留出验证必然崩")
    ap.add_argument("--save", action="store_true", help="训练结果覆盖正式模型")
    ap.add_argument("--source", choices=["db", "csv"], default="db",
                    help="用户标注从哪来。db=平台库(默认,唯一数据源:"
                         "\n软删、以新替旧、出处都只有库里有);"
                         "\ncsv=盘上那四张历史表,只为跟老结果对账时用")
    ap.add_argument("--user-only", action="store_true",
                    help="只用人工标注训练,完全不用文件夹标签。实测文件夹标签"
                         "有 33%% 自相矛盾(同一段挂在多个技术下),"
                         "人工标注才是可信的那一份")
    ap.add_argument("--report-thresholds", type=float, nargs="+",
                    default=[0.65, 0.75, 0.85],
                    help="逐技术去向表要看哪几个置信度门槛")
    ap.add_argument("--exclude", default="",
                    help="排除的类别(逗号分隔)。样本够但召回太低的类别硬加进来"
                         "\n只会拖累其他类,不如先不认它、老实输出'不确定'")
    ap.add_argument("--merge", default="",
                    help="【慎用】合并类别,格式 A=B。**默认不要用**: 不同技术"
                         "\n就是不同技术,模型分不开时应输出'不确定'而不是宣称"
                         "\n它们是同一个动作。仅在教练确认两个代号指同一技术时才用")
    args = ap.parse_args()
    from collections import Counter
    excluded = {c.strip() for c in args.exclude.split(",") if c.strip()}
    merges = {}
    for pair in args.merge.split(","):
        if "=" in pair:
            a, b = pair.split("=", 1)
            merges[a.strip()] = b.strip()

    if args.user_only:
        Xa = np.empty((0, len(FEATURE_NAMES)))
        ya = ga = np.array([])
        per_auto = {}
        print("[只用人工标注] 文件夹标签全部不用")
    else:
        Xa, ya, ga, per_auto = harvest_auto()
    skipped, dup_skipped = {}, {}
    if args.source == "db":
        Xu, yu, gu, pu, counts = harvest_db()
        print(f"自动标注(参考库): {len(Xa)} 拍")
        print(f"用户标注(来自平台库): {len(Xu)} 拍  —— 库: {DB_PATH}")
        print("\n标注怎么从库里的 %d 条变成 %d 个训练样本(逐项对得平):"
              % (counts.get("库里生效标注(有技术)", 0), len(Xu)))
        for k, v in counts.items():
            if v or k.startswith("="):
                print(f"    {k:<28} {v:>5}")
        if DB_CONFLICTS:
            print(f"\n同一拍有两个不同技术的标注 {len(DB_CONFLICTS)} 处"
                  "（按「时间最新」留了一个、另一个跳过；到底哪个对由人定）:")
            for c in DB_CONFLICTS:
                print("      视频#%s %6.2fs 留「%s」(标注#%s) / 跳过「%s」(标注#%s)"
                      % (c["视频id"], c["时刻"], c["留下来的技术"], c["留下来标注id"],
                         c["被跳过的技术"], c["标注id"]))
        by_kind = Counter(pu.tolist()) if len(pu) else Counter()
        if by_kind:
            print("  进样本的按出处: " + ", ".join(
                f"{k} {v}" for k, v in by_kind.most_common()))
        if DB_SKIPS:
            why = Counter(re.sub(r"[\d.]+", "N", d["原因"])[:52] for d in DB_SKIPS)
            print(f"\n没进样本的 {len(DB_SKIPS)} 条,按原因:")
            for k, v in why.most_common():
                print(f"    {v:4d} 条: {k}")
            for d in DB_SKIPS:
                print(f"      标注#{d['标注id']} {d['视频']} {d['时间']}s "
                      f"{d['技术']}({d['出处']}) -> {d['原因']}")
    else:
        Xu, yu, gu, skipped, dup_skipped = harvest_user()
        pu = np.array(["历史CSV"] * len(yu))
        print(f"自动标注(参考库): {len(Xa)} 拍")
        print(f"用户标注(可用):   {len(Xu)} 拍")
    if dup_skipped:
        n = sum(v[0] for v in dup_skipped.values())
        print(f"\n重复素材去重: 跳过 {len(dup_skipped)} 份副本的 {n} 条标注")
        print("  (指纹证实是同一份字节的副本,丢掉不损失信息;"
              "代表取日期靠后的那份)")
        for name, (cnt, canon) in sorted(dup_skipped.items()):
            print(f"    弃用 {name} 的 {cnt} 条 → 采用 {canon}")
    if NOTES:
        print(f"\n落在同名多份分析目录上的标注: {len(NOTES)} 段视频")
        for n in NOTES:
            print(f"    {n}")
    if SKIPS:
        print(f"\n配不上骨架、本轮跳过的标注: {len(SKIPS)} 条"
              "(宁可少一条,也不把标注配到别的视频上)")
        by_why = {}
        for s in SKIPS:
            key = re.sub(r"[\d.]+", "N", s["原因"])[:60]
            by_why[key] = by_why.get(key, 0) + 1
        for k, n in sorted(by_why.items(), key=lambda x: -x[1]):
            print(f"    {n:4d} 条: {k}")
        for s in SKIPS:
            print(f"      [{s['来源']}] {s['视频']} 拍{s['拍号'] or '-'} "
                  f"{s['时间']}s {s['技术']} -> {s['原因']}")
    if skipped:
        print("\n用户标注中分类表里没有的说法,本轮跳过(不乱归类):")
        for k, v in sorted(skipped.items(), key=lambda x: -x[1]):
            note = PENDING_CN.get(k, "分类表里没有,需确认归属或补进分类表")
            print(f"    {k}({v}拍): {note}")

    # 防重: 打分表纠正的拍可能已以"文件夹标签"进了自动集(同一拍两个标签)
    # → 特征向量完全相同的自动样本剔除,用户标签获胜
    if len(Xu):
        dup = np.zeros(len(Xa), dtype=bool)
        for xu in Xu:
            eq = np.all(np.isclose(Xa, xu, equal_nan=True), axis=1)
            dup |= eq
        if dup.any():
            print(f"用户标签覆盖自动标签: 剔除 {int(dup.sum())} 个重复自动样本")
            Xa, ya, ga = Xa[~dup], ya[~dup], ga[~dup]

    # 合并(group 现在是内容规范ID字符串,自动/用户两边共用同一套 → 同素材必同组)
    X = np.vstack([Xa, Xu]) if len(Xu) else Xa
    y = np.concatenate([ya, yu]) if len(Xu) else ya
    g = np.concatenate([ga.astype(str), gu.astype(str)]) if len(Xu) else ga.astype(str)
    is_user = np.concatenate([np.zeros(len(ya), bool), np.ones(len(yu), bool)]) \
        if len(Xu) else np.zeros(len(ya), bool)
    # 每条样本的出处,一路带到评估:整段(按文件夹名)和逐拍(人一拍一拍标的)
    # 准确率必须分开看 —— 混在一起报,整段标注的噪声会被逐拍的成绩盖住
    prov = np.concatenate([np.array(["文件夹标签"] * len(ya)), pu]) \
        if len(Xu) else np.array(["文件夹标签"] * len(ya))

    if merges:
        y = np.array([merges.get(v, v) for v in y])
        print("\n已合并类别: " + ", ".join(f"{a}→{b}" for a, b in merges.items()))
    cnt = Counter(y)
    # 独立视频数(去重后)才是真正的证据量: 同一段素材连打 60 拍不等于 60 份证据。
    # 反手快攻曾有 76 拍看着够,其实全部来自 1 段视频,留出验证时召回为 0。
    vids = {k: len({g[i] for i in range(len(y)) if y[i] == k}) for k in cnt}
    keep = {k for k, v in cnt.items()
            if v >= args.min_strokes and vids[k] >= args.min_videos} - excluded
    print(f"\n各类样本(需 ≥{args.min_strokes}拍 且 ≥{args.min_videos}个独立视频):")
    for k, v in cnt.most_common():
        if k in excluded:
            mark = "⊘已排除"
        elif k in keep:
            mark = "✅参与"
        elif v < args.min_strokes:
            mark = "✗拍数不足"
        else:
            mark = f"✗只有{vids[k]}段独立素材(拍数够但都是同一段,学不出泛化)"
        u = int(np.sum((y == k) & is_user))
        print(f"    {SLUG2CN.get(k, k):<10}{k:<22}{v:>4}拍/{vids[k]:>2}段"
              f"  (含你标{u})  {mark}")
    if len(keep) < 2:
        sys.exit("参与类别不足2个")
    dropped = [k for k in cnt if k not in keep and k not in excluded]
    if dropped:
        print("\n以上未参与的技术**仍在分类表里**,只是暂时认不了 —— "
              "不是把它们并进别的类,\n是需要更多**不同视频**的素材。"
              f"缺素材的类: {', '.join(SLUG2CN.get(k, k) for k in dropped)}")

    m = np.isin(y, list(keep))
    X, y, g, prov = X[m], y[m], g[m], prov[m]
    Xi, medians = impute(X)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import accuracy_score

    # 重训之前先把**现在正式在用的**模型留一份底:没有基线,新数字是好是坏
    # 没有参照,想回滚也无从回滚。正式模型本身不动(只有 --save 才覆盖)。
    base_path, base_meta = save_baseline()
    if base_path:
        print(f"\n基线已留底: {base_path}")
        if base_meta.get("cv_accuracy") is not None:
            print(f"  基线自报: 跨视频准确率 {base_meta['cv_accuracy']*100:.1f}%"
                  f", 分组口径「{base_meta.get('cv_grouping')}」"
                  f", 训练于 {base_meta.get('trained')}")
    else:
        print("\n(models/technique_clf.joblib 不在,没有基线可留)")

    clf = RandomForestClassifier(n_estimators=300, random_state=0,
                                 class_weight="balanced")
    n_groups = len(np.unique(g))
    nsplit = min(5, n_groups)
    pred = cross_val_predict(clf, Xi, y, groups=g, cv=GroupKFold(nsplit))
    acc = accuracy_score(y, pred)
    proba = cross_val_predict(clf, Xi, y, groups=g, cv=GroupKFold(nsplit),
                              method="predict_proba")
    conf = proba.max(axis=1)

    print(f"\n{'='*56}")
    print("重训结果 vs 旧模型")
    print(f"{'='*56}")
    print("旧模型: 3 类, 跨视频准确率 83.9% "
          "(⚠️该数字按**文件名**分组测得,数据集里有 9 组重复视频,虚高)")
    grouping = ("按**独立素材来源**分组(同一天同一机位同一场地算一组,"
                "比按视频分更严)" if args.source == "db"
                else "按**内容**分组,重复视频已并为同组")
    print(f"新模型: {len(keep)} 类, 跨视频准确率 {acc*100:.1f}% ({grouping})")
    base = max(Counter(y).values()) / len(y)
    print(f"参照: 永远猜最大类 = {base*100:.1f}%")
    if acc <= base + 0.01:
        # 这一行必须打。准确率看着有七成,其实还不如"闭着眼睛全猜最大类",
        # 说明模型没学到东西 —— 报一个漂亮的总准确率而不说这句,就是在骗人。
        print("  ⚠️ **本轮准确率没超过『永远猜最大类』** —— 这个数字不能当成"
              "模型学到了东西。")
        print("     看下面的逐类召回:多半是少数类全被认成了最大类。")
    print(f"新增可识别类: {sorted(keep - {'backhand_push_block','forehand_drive','forehand_loop'})}")

    # ---- 按出处分开报(整段 vs 逐拍) --------------------------------------
    # 「整段」= 按文件夹名给整段视频挂一个技术,那一段里每一拍都算这个技术;
    # 「逐拍」= 人一拍一拍标的。两者可信度差一个量级,混在一起报没有意义。
    # 这张表的分母是**训练集**(已过类别门槛),不是"库里取到多少条标注" ——
    # 两个数不一样,不写清楚就会被当成对不上(2026-09-20 就被问过一次)。
    print(f"\n按标注出处分开看 —— 分母是训练集 {len(y)} 拍:"
          f"用户标注 {int((prov != '文件夹标签').sum())} 拍"
          f" + 文件夹标签 {int((prov == '文件夹标签').sum())} 拍")
    print(f"  (库里取到的用户标注是 {len(yu)} 拍,其中 "
          f"{len(yu) - int((prov != '文件夹标签').sum())} 拍属于样本不足、"
          "本轮不参与的技术,没进这张表)")
    for kind in sorted(set(prov.tolist()), key=lambda k: -int((prov == k).sum())):
        idx = prov == kind
        if idx.sum() < 5:
            print(f"    {kind:<10} n={int(idx.sum()):<5} 太少,不报准确率")
            continue
        print(f"    {kind:<10} n={int(idx.sum()):<5} "
              f"跨视频准确率 {accuracy_score(y[idx], pred[idx])*100:5.1f}%")
    print("  整段标注天然有噪声(一段里并非每拍都是那个技术),"
          "它的准确率低不代表模型差;")
    print("  逐拍标注是人一拍一拍看过的,那一档才是模型真实水平的参照。")

    # ---- 数字涨了,先怀疑是不是分组放松造成的泄漏 --------------------------
    if base_meta.get("cv_accuracy") is not None:
        delta = acc - float(base_meta["cv_accuracy"])
        print(f"\n与基线相比: {delta*100:+.1f} 个百分点"
              f"(基线 {float(base_meta['cv_accuracy'])*100:.1f}%"
              f" → 本轮 {acc*100:.1f}%)")
        if acc <= base + 0.01:
            print("  但两边都没超过『永远猜最大类』,这个±几个百分点不说明"
                  "谁强谁弱 —— 先把少数类召回做起来再谈涨跌。")
        if delta > 0.03:
            print("  ⚠️ 涨得明显。**先别当成改进** —— 这个项目吃过"
                  "『数字变好其实是判据放松』的亏。先核这三条:")
            print(f"    · 分组数 {n_groups} 组 / {len(y)} 拍,"
                  f"最大一组 {max(Counter(g.tolist()).values())} 拍")
            print("    · 同一段素材有没有被拆进两个组(拆了就等于跨折泄漏)")
            print("    · 基线的分组口径是「%s」,本轮是「%s」,两者可比吗"
                  % (base_meta.get("cv_grouping"),
                     "库里的 session_key(同机位同场次)"
                     if args.source == "db" else "内容规范ID"))

    # 每类召回(看新类靠不靠谱)
    print("\n各类单独准确率(召回):")
    classes = sorted(keep)
    for c in classes:
        idx = y == c
        if idx.sum():
            r = accuracy_score(y[idx], pred[idx])
            tag = "  <-低样本,不可靠" if cnt[c] < 40 else ""
            # 瞎猜的水平随类数变化(2类=50%,3类=33%)。只走完"瞎猜→满分"
            # 这段距离的 30% 以内,就算没学到东西。
            chance = 1.0 / len(classes)
            if r < chance + (1 - chance) * 0.3:
                tag += "  <-离瞎猜太近,不该上线"
            print(f"    {c:<22} {r*100:>5.0f}%  (n={int(idx.sum())}){tag}")

    # ---- 把(累计分钟, 场次数, 条数, 该类召回)记下来,让门槛将来由数据定 ----
    # "30 条 / 累计 N 分钟算够用"是**代理特征**,"该类召回到了多少"才是要测的。
    # 这个项目栽过好几次代理特征的跟头,所以每轮都往这份只增不改的表里追加一行,
    # 攒够几轮就能看出召回从多少分钟开始起来。
    # 2026-11-04 用户定:素材够不够按累计时长算、不按场次(任务-024,db.TARGET_MINUTES
    # 临时 30)。所以表尾加一列「累计分钟」;老行这一列留空,**已有的列和行一个不删**。
    try:
        import csv as _csv
        import time as _t
        rec = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "models", "baselines", "场次与召回.csv")
        os.makedirs(os.path.dirname(rec), exist_ok=True)
        _ensure_minutes_col(rec)
        mins = _tech_minutes()
        new_file = not os.path.exists(rec)
        with open(rec, "a", newline="", encoding="utf-8-sig") as f:
            w = _csv.writer(f)
            if new_file:
                # 不写"独立视频数":库这条路的分组本来就是场次,
                # 两列会算出同一个数,看着像两份证据,其实是一份
                w.writerow(REC_HEADER)
            for c in classes:
                idx = y == c
                if not idx.sum():
                    continue
                w.writerow([_t.strftime("%Y-%m-%d %H:%M"), args.source,
                            grouping[:20], SLUG2CN.get(c, c),
                            len({g[i] for i in range(len(y)) if y[i] == c}),
                            int(idx.sum()),
                            round(float(accuracy_score(y[idx], pred[idx])), 3),
                            round(float(acc), 3), round(float(base), 3),
                            mins.get(SLUG2CN.get(c, c), "")])
        print(f"\n  (已追加进 {os.path.basename(rec)}:场次数 → 该类召回,"
              "攒几轮就能把'要几个场次'从拍脑袋改成按曲线定)")
    except Exception as e:
        print(f"\n  (场次与召回没记成: {e})")

    # ---- 逐类认证数据:凭什么允许这个类给出确定答案 --------------------
    # 现在的模型对任何一拍都答"反手推挡",四个类召回 0% —— 那不是准确率
    # 问题,是**它在假装会**。所以每个类要自己挣到"能答"的资格:
    #   够不够素材(场次数、拍数)由库里的现状决定(db.TARGET_*);
    #   答得准不准由这里的留出评估决定(精确率 >= 目标才给阈值)。
    # 阈值**按目标精确率反推**,不是拍一个 0.95 —— 并且必须同时报覆盖率,
    # 只报其中一个等于没报。
    cert = _cert_table(y, pred, proba, conf, g, sorted(keep), args.source)
    _save_cert(cert, acc, base, grouping)

    # 混淆矩阵: 召回低的类到底被认成了什么(决定该不该合并/剔除)
    print("\n混淆矩阵(行=真实, 列=预测, 跨视频交叉验证):")
    short = {c: c.replace("backhand", "bh").replace("forehand", "fh")
             for c in classes}
    hdr = "真实 \\ 预测"
    print(f"{hdr:<20}" + "".join(f"{short[c][:11]:>13}" for c in classes))
    for a in classes:
        idx = y == a
        line = f"{short[a]:<20}"
        for b in classes:
            n = int(np.sum(pred[idx] == b))
            line += f"{n:>13}" if n else f"{'.':>13}"
        print(line)
    print("\n读法: 某行除对角线外有个大数字 = 这两个技术模型分不开。")
    print("      **分不开不等于是同一个技术** —— 不要合并类别去把数字做好看,")
    print("      正确做法是让它输出'不确定'(或给出候选),再补该技术的素材。")

    # ---- 分层评估: 细类分不对,大类分对了没有? ----------------------------
    # 【为什么不合并类】不同技术就是不同技术。模型分不开是模型的局限,
    # 不能反过来宣称"正手攻球和正手拉球是同一个动作"——那是在改动作定义。
    # 正确做法: 分类表原样保留,这里额外报告"大类(正手/反手/发球)对不对"和
    # "正确答案在不在前2名候选里",让产品能诚实地说
    # "这拍是正手类,攻球还是拉球分不清",而不是硬报一个错技术。
    gy = np.array([group_of(v) for v in y])
    gp = np.array([group_of(v) for v in pred])
    print(f"\n分层准确率(不合并类,只是换个粒度看):")
    print(f"    细类(具体技术): {acc*100:.1f}%")
    print(f"    大类(正手/反手/发球): {accuracy_score(gy, gp)*100:.1f}%")
    order = np.argsort(-proba, axis=1)
    cls_arr = np.array(classes)
    top2 = np.array([y[i] in cls_arr[order[i, :2]] for i in range(len(y))])
    top3 = np.array([y[i] in cls_arr[order[i, :3]] for i in range(len(y))])
    print(f"    正确答案在前2名候选里: {top2.mean()*100:.1f}%")
    if len(classes) > 3:
        print(f"    正确答案在前3名候选里: {top3.mean()*100:.1f}%")
    print("  大类明显高于细类 = 模型认得出正手还是反手,但认不准是哪一板;")
    print("  前2名命中率高 = 可以输出'最像A或B'的候选,好过硬报一个。")

    # 产品里真正生效的是"没把握就说不确定"。看不同门槛下:
    # 还敢答多少拍(覆盖率),答了的对多少(答对率)。
    print("\n置信度门槛的取舍(产品里 <门槛 输出'不确定'):")
    print(f"{'门槛':>6}{'敢答比例':>10}{'细类准确率':>12}{'大类准确率':>12}")
    for th in (0.0, 0.5, 0.65, 0.75, 0.85):
        m2 = conf >= th
        if m2.sum() == 0:
            continue
        print(f"{th:>6.2f}{m2.mean()*100:>9.0f}%"
              f"{accuracy_score(y[m2], pred[m2])*100:>11.0f}%"
              f"{accuracy_score(gy[m2], gp[m2])*100:>11.0f}%")
    print("  覆盖率掉太快说明模型对多数拍都没把握;"
          "答对率升不上去说明特征本身分不开。")

    # ---- 产品真正该关心的: 会不会**自信地说错** ---------------------------
    # 弱类的危害不在"认不出",而在"认错了还很自信"——那会给教练假情报。
    # 认不出只要老实说"不确定",危害就小得多。
    for TH in args.report_thresholds:
        print(f"\n每个技术在门槛 {TH} 下的去向(这才是上线该看的表):")
        print(f"{'技术':<12}{'拍数':>5}{'认对':>7}{'说不确定':>9}{'自信判错':>9}  "
              f"自信判错时被认成了什么")
        n_wrong_total = 0
        for c in classes:
            idx = np.where(y == c)[0]
            if not len(idx):
                continue
            sure = conf[idx] >= TH
            right = sure & (pred[idx] == c)
            wrong = sure & (pred[idx] != c)
            n_wrong_total += int(wrong.sum())
            wc = Counter(pred[idx][wrong])
            wtxt = ", ".join(f"{SLUG2CN.get(k, k)}×{v}"
                             for k, v in wc.most_common(2))
            flag = "  ←不安全" if wrong.sum() > max(2, 0.1 * len(idx)) else ""
            print(f"{SLUG2CN.get(c, c):<12}{len(idx):>5}{right.sum():>7}"
                  f"{(~sure).sum():>9}{wrong.sum():>9}  {wtxt}{flag}")
        print(f"  自信判错合计 {n_wrong_total} 拍 "
              f"(占全部 {n_wrong_total/len(y)*100:.1f}%)")
    print("\n  『自信判错』越小越好 —— 认不出不可怕,认错还嘴硬才害人。")
    print("  选门槛的标准不是准确率最高,是**每个技术都安全失败**"
          "(认不出时说不确定,而不是自信地说成别的技术)。")

    if args.save:
        clf.fit(Xi, y)
        import joblib
        import shutil
        import time
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "models", "technique_clf.joblib")
        if os.path.exists(out):     # 新模型未必更好,旧的留一份能回滚
            bak = out.replace(".joblib",
                              f"_备份{time.strftime('%Y%m%d_%H%M')}.joblib")
            shutil.copy2(out, bak)
            print(f"\n旧模型已备份: {bak}")
        cov = {f"{th:.2f}": (round(float((conf >= th).mean()), 3),
                             round(float(accuracy_score(y[conf >= th],
                                                        pred[conf >= th])), 3))
               for th in (0.5, 0.65, 0.75, 0.85) if (conf >= th).any()}
        # 推荐门槛 = 让**每个**技术都安全失败的最低门槛。
        # 实测 0.65 时有 73 拍自信判错(反手快攻 36 拍里错 17),0.75 时降到 15 拍
        # 且每类都在 10% 以内 —— 选它不是因为准确率最高,是因为它不说假话。
        # 在 0.50~0.95 上自己搜,不用 --report-thresholds 那几个点:
        # 那几个点里可能一个安全值都没有,回落到写死的默认值会把不安全的
        # 门槛发上线(5类模型实测要 0.90 才安全,而默认 0.75 时反手快攻
        # 36 拍里 31 拍被自信判成反手推挡)。
        grid = [round(0.50 + 0.05 * i, 2) for i in range(10)]
        rec_th = None
        for th in grid:
            if all(int(((conf[y == c] >= th) & (pred[y == c] != c)).sum())
                   <= max(2, 0.1 * int((y == c).sum())) for c in classes):
                rec_th = th
                break
        if rec_th is None:
            rec_th = grid[-1]
            print(f"\n⚠️ 0.50~0.95 内找不到让每个技术都安全失败的门槛,"
                  f"取最高的 {rec_th}。\n   说明某个技术即使在高置信度下"
                  "也会被整类认错,该技术需要补素材后再上线。")
        else:
            print(f"\n推荐置信度门槛 {rec_th}(最低的'每类都安全失败'门槛)")
        joblib.dump({"model": clf, "features": FEATURE_NAMES,
                     "classes": sorted(keep), "medians": medians,
                     "cv_accuracy": acc,
                     "recommended_conf": rec_th,
                     "recommended_conf_reason":
                         "满足'每个技术自信判错≤10%'的最低门槛;"
                         "低于它会出现整类被自信认成别的技术",
                     "cv_grouping": ("库里的 session_key(同机位同场次)"
                                     if args.source == "db"
                                     else "内容规范ID(重复视频已合并)"),
                     "label_source": ("平台库 " + DB_PATH if args.source == "db"
                                      else "盘上历史 CSV"),
                     "excluded_labels": sorted(_exclusions().keys()),
                     "prov_counts": {k: int((prov == k).sum())
                                     for k in sorted(set(prov.tolist()))},
                     "baseline": base_path,
                     "chance_level": round(float(base), 3),
                     "coverage_accuracy": cov,
                     "merges": merges, "excluded": sorted(excluded),
                     "trained": time.strftime("%Y-%m-%d %H:%M"),
                     "note": "准确率按内容分组测得。此前 83.9% 是按文件名分组、"
                             "数据集含 9 组重复视频时的虚高值,不可比。"}, out)
        print(f"已保存新模型: {out}")
        print(f"  类别: {sorted(keep)}")
        print(f"  跨视频准确率 {acc*100:.1f}% (瞎猜 {base*100:.1f}%)")
    else:
        print("\n(未保存。加 --save 才覆盖正式模型)")


if __name__ == "__main__":
    main()
