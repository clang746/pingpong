# -*- coding: utf-8 -*-
"""从视频标题猜里面可能是什么技术 —— **只作提示,不作判定**。

## 为什么要这个

标注人力是最稀缺的资源,而现在 346/554 条标注是同一个技术(反手推挡)。
`db.wanted()` 已经能算出缺什么,但标注者面对一列文件名
(`ok_9hNxowBZMJc_cam2.mp4`)根本看不出该先标哪个。

爬来的视频标题信息量很大 —— "The Perfect Forehand Loop"、
"2-Ball Drill: Forehand Drop Short"、"COMBINED MULTIBALL + BLOCK"。
把标题和缺口对上,就能把人力先导向零样本的那几个技术。

## **这只是提示,绝不能变成标签**

标题说是正手弧圈,视频里可能大半是别的。所以:

  - 只用来**排序和提示**,决定"先看哪个视频"
  - **绝不预填到技术选择框** —— 那会诱导标注者顺着提示误标,
    而错标比不标有害得多(错标会污染训练集,不标只是慢)
  - UI 上必须写明"标题猜的,未必准"

## 匹配表从哪来

`auto_harvest.TERM_MAP` 本来是"技术 -> 英文搜索词",倒过来用正好。
另外补一些标题里常见但搜索词里没有的说法。
"""

import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

# 英文关键词 -> 技术中文名。**顺序有意义**:先匹配长的、具体的,
# 免得 "backhand loop" 被 "loop" 抢先匹配成正手弧圈。
KEYWORDS = [
    (r"backhand\s+(top\s*spin|loop|drive)", "反手弧圈"),
    (r"backhand\s+(push|chop)", "反手搓球"),
    (r"backhand\s+(smash|kill)", "反手扣杀"),
    (r"backhand\s+(block|counter)", "反手推挡"),
    (r"backhand\s+flick|banana", "反手拧拉"),
    (r"backhand", "反手快攻"),
    (r"forehand\s+loop\s+against\s+backspin|open(ing)?\s+up", "正手高吊弧圈"),
    (r"forehand\s+(top\s*spin|loop|drive)", "正手前冲弧圈"),
    (r"forehand\s+(smash|kill)", "正手扣杀"),
    (r"forehand\s+(push|chop)", "正手快搓"),
    (r"forehand\s+(block|counter)", "正手推挡"),
    # **pivot 必须排在笼统的 forehand 前面。** 同侧只取最先匹配的一条,
    # 放在后面的话 "Pivot Forehand" 会被 forehand 先占掉,得出"正手攻球"。
    # 只认 pivot。**去掉了 footwork** —— "Forehand Footwork Drill" 既可能是
    # 侧身,也可能是正手移动中击球,证据不足。宁可猜不出,不要猜错:
    # 这个提示会影响标注者先看哪个视频,猜错就是把人力导向错误的方向。
    (r"pivot", "侧身正手攻"),
    (r"forehand", "正手攻球"),
    (r"serve|service", "平击发球"),
    (r"pendulum|side\s*spin", "侧下旋"),
    (r"chop|defen[cs]e", "削球"),
    (r"(fh|bh)\s*(and|/|\+)\s*(fh|bh)|alternate", "左推右攻"),
]

# 中文标题里的说法
KEYWORDS_CN = [
    (r"反手(拧|拧拉)", "反手拧拉"),
    (r"反手(弧圈|拉球)", "反手弧圈"),
    (r"反手(搓|摆短)", "反手搓球"),
    (r"反手(推挡|挡球)", "反手推挡"),
    (r"反手(快攻|攻球)", "反手快攻"),
    (r"正手(前冲|冲球)", "正手前冲弧圈"),
    (r"正手(高吊|拉下旋)", "正手高吊弧圈"),
    (r"正手(弧圈|拉球)", "正手弧圈"),
    (r"正手(扣杀|杀球)", "正手扣杀"),
    (r"正手(搓|摆短)", "正手快搓"),
    (r"正手(攻球|快攻)", "正手攻球"),
    (r"侧身", "侧身正手攻"),
    (r"发球", "平击发球"),
    (r"削球", "削球"),
]


# 每条规则属于哪一"侧"。**同一侧只取最先匹配的那条**(表里已按从具体到
# 笼统排列),否则 "backhand drive" 会既匹配 backhand+drive 得到反手弧圈,
# 又落到笼统的 backhand 得到反手快攻 —— 一个词组给出两个互斥的猜测。
# 而 "2 Backhand + 2 Forehand Loop" 这种**两侧都提到**的,两个都该给。
def _side(tech):
    if tech.startswith("反手"):
        return "bh"
    if tech.startswith("正手") or tech.startswith("侧身"):
        return "fh"
    return tech             # 发球/削球等各成一类


def guess(title):
    """→ [技术名]。猜不出返回空表。**只作提示,不作判定。**"""
    if not title:
        return []
    t = title.lower()
    out, seen_side = [], set()
    for pats, text in ((KEYWORDS, t), (KEYWORDS_CN, title)):
        for pat, tech in pats:
            sd = _side(tech)
            if sd in seen_side:
                continue        # 这一侧已经有更具体的匹配了
            if re.search(pat, text):
                out.append(tech)
                seen_side.add(sd)
    return out[:2]          # 最多两个,再多就是噪声


def backfill_titles(con):
    """把试验库里的标题回填进主库。→ (回填数, 总数)

    主库的 `orig_name` 形如 `ok_9hNxowBZMJc_cam2.mp4`,中间 11 位是
    视频站的 id;试验库的 `candidates.url` 里也有同一个 id。实测 100% 能对上。
    """
    import import_trial as IT
    cols = [r["name"] for r in con.execute("PRAGMA table_info(videos)")]
    with con:
        if "title" not in cols:
            con.execute("ALTER TABLE videos ADD COLUMN title TEXT")
    try:
        ct = IT.tdb()
    except Exception:
        return 0, 0
    tt = {}
    for r in ct.execute("SELECT url,title FROM candidates"
                        " WHERE title IS NOT NULL"):
        m = re.search(r"(?:v=|/)([A-Za-z0-9_-]{11})", r["url"] or "")
        if m:
            tt[m.group(1)] = r["title"]
    rows = con.execute("SELECT id, orig_name FROM videos"
                       " WHERE title IS NULL OR title=''").fetchall()
    n = 0
    with con:
        for v in rows:
            m = re.search(r"([A-Za-z0-9_-]{11})",
                          (v["orig_name"] or "").replace("ok_", ""))
            if m and m.group(1) in tt:
                con.execute("UPDATE videos SET title=? WHERE id=?",
                            (tt[m.group(1)], v["id"]))
                n += 1
    return n, len(rows)


# 从网上爬来的视频文件名里抠 YouTube 编号。**只认这两种命名**:
#     ok_<11位编号>_cam3.mp4      web_<11位编号>_cam1
# 编号本身可能以 _ 或 - 开头(比如 ok__gimAIORQrE_cam1)。
# **不能用宽松的 [A-Za-z0-9_-]{11}** —— 用户自己上传的
# video_20260701_163741.mp4 里也能凑出 11 个字符,拿去问 YouTube 就是乱查。
_YT_NAME = re.compile(r"^(?:ok|web)_([A-Za-z0-9_-]{11})_cam\d+")


def fetch_missing_titles(con, timeout=8, pause=0.2, limit=None):
    """给没有标题的网上视频联网补标题。→ (补上, 尝试的编号数, 失败)

    ## 为什么要联网补

    缺口排序全靠标题猜技术。2026-09-18 查:221 个已处理视频里 146 个没标题,
    **只能拿 0 分,永远排不到前面**。本地的 backfill_titles 只对上 1 个 ——
    这批视频的编号在试验库 candidates 里都在,但那边的标题字段就是空的,
    seen 表里也没有;采集时根本没抓标题。

    用 YouTube 的 oEmbed 接口按编号查,公开信息,不需要账号,实测 0.3 秒一个。
    同一个编号的 cam1/cam2/… 只查一次。

    **失败一律跳过,不抛异常**:网络不通、视频下架都很正常,
    标题是提示不是必需品,补不上的继续按 0 分排就是了。
    """
    import json
    import time
    import urllib.request

    rows = con.execute("SELECT id, orig_name FROM videos"
                       " WHERE title IS NULL OR title=''").fetchall()
    by_id = {}
    for v in rows:
        m = _YT_NAME.match(v["orig_name"] or "")
        if m:
            by_id.setdefault(m.group(1), []).append(v["id"])
    ids = list(by_id)[:limit] if limit else list(by_id)
    got = fail = 0
    for yid in ids:
        url = ("https://www.youtube.com/oembed?format=json&url="
               "https://www.youtube.com/watch?v=" + yid)
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                title = (json.loads(r.read().decode("utf-8")).get("title")
                         or "").strip()
        except Exception:
            fail += 1
            continue
        if not title:
            fail += 1
            continue
        with con:
            for vid in by_id[yid]:
                con.execute("UPDATE videos SET title=? WHERE id=?",
                            (title[:200], vid))
        got += len(by_id[yid])
        time.sleep(pause)            # 别连珠炮似的打人家接口
    return got, len(ids), fail


# 多少分算"优先"(界面上标红并置顶)。
#
# 对应 rank_videos 里的档位:100 = 这个技术一条标注都没有,
# 60 = 只来自 1 个机位(学不出泛化)。30 分那档是"条数不够",
# 不算紧急 —— 已经有样本了,慢慢补就行。
#
# **门槛要让红的足够少才有意义。** 实测 172 个已处理视频:
#     100 分 1 个   60 分 2 个   10 分 28 个   0 分 136 个
# 定在 60 只有 3 个视频变红。定到 10 就是 31 个,满屏红等于没有优先级。
PRIO_MIN = 60


def rank_videos(con, rows):
    """按"标注价值"给视频排序。→ [(row, 分数, 说明)]

    分数只来自**缺口**,不来自视频本身好坏 —— 素材质量由剪辑判据管,
    这里管的是"同样都是好素材,先标哪个"。
    """
    import db as D
    want = {w["tech"]: w for w in D.wanted(con, limit=100)}
    scored = []
    for r in rows:
        g = guess(r["title"] if "title" in r.keys() else None)
        best, why, tech0 = 0, "", None
        for tech in g:
            w = want.get(tech)
            if not w:
                continue
            # priority 0=一条都没有 1=只来自1个机位 2=场次不够 3=条数不够
            sc = {0: 100, 1: 60, 2: 30, 3: 10}.get(w["priority"], 0)
            if sc > best:
                best, why, tech0 = sc, "%s:%s" % (tech, w["why"]), tech
        scored.append([r, best, why, tech0])
    scored.sort(key=lambda x: -x[1])

    # **同一个技术、同一个场次的第 2 段起要降序。**
    # 缺的是**场次**不是拍数:一个场次里再标 5 段,那个技术还是只有 1 个场次。
    # 队列前排全是同一场次的话,标注者辛苦一天也补不上缺口
    # (2026-09-20 实测:正手弧圈 32 段候选里一多半来自同几个视频)。
    # 不清零,只降到同技术后面 —— 万一那个场次真的是唯一素材,还得标它。
    seen = collections.Counter()
    out = []
    for r, sc, why, tech in scored:
        if tech and sc > 0:
            sess = (r["session_key"] if "session_key" in r.keys() else None) or "?"
            k = (tech, sess)
            seen[k] += 1
            if seen[k] > 1:
                sc = max(1, int(sc / (2 ** (seen[k] - 1))))
                why += "(这个场次的第 %d 段,补不了新场次,已降序)" % seen[k]
        out.append((r, sc, why))
    out.sort(key=lambda x: -x[1])
    return out


def video_hints(con, video_rows):
    """给一批视频算"标题提示 + 缺口分数"。→ {video_id: {...}}

    **这是给 UI 用的唯一入口。** 界面那边只要调它,不用关心匹配细节。

    返回每个视频:
        title    标题(可能为 None)
        guess    ["正手前冲弧圈", ...] 标题猜的技术,可能为空
        score    缺口分数,越大越该先标(0 = 猜不出或不缺)
        why      为什么该先标,给人看的一句话

    **score 只来自缺口,不代表视频质量。** 素材好不好由剪辑判据管。
    """
    ranked = rank_videos(con, video_rows)
    ids = [r["id"] for r, _, _ in ranked]
    # 素材质量提示:盘点判据的结论(audit_queue 写入)。**是提示不是判定** ——
    # 门槛附近那档准确率只有 50%,所以盘点只落库"毫无争议"的两类。
    qn = {}
    if ids:
        qs = ",".join("?" * len(ids))
        for x in con.execute(
                "SELECT id, quality_note FROM videos WHERE id IN (%s)" % qs, ids):
            if x["quality_note"]:
                qn[x["id"]] = x["quality_note"]
    # 骨架跟踪结论(worker 写进 intake_checks,detail 形如"严重:跳变 4 次,…")。
    # 一个视频可能有多条,取最新的那条。
    trk = {}
    if ids:
        for x in con.execute(
                "SELECT video_id, detail FROM intake_checks"
                " WHERE name LIKE '%%跟踪%%' AND video_id IN (%s)"
                " ORDER BY id" % qs, ids):
            trk[x["video_id"]] = x["detail"] or ""
    out = {}
    for r, sc, why in ranked:
        q = qn.get(r["id"], "")
        # **有质量警告的一律不进推荐前列。**
        # 实测撞上过:"The Stool Trick" 同时拿到最高缺口分(正手高吊弧圈一条都没有)
        # 和质量警告(整片一次都没检到球在飞) —— 等于把最可疑的素材推到第一位,
        # 给标注者的是自相矛盾的指引。
        # 不直接清零:万一是误判(门槛附近那档准确率只有 50%),
        # 清零会让它彻底沉底再也没人看。降到"排在所有干净素材之后"即可。
        if q and sc > 0:
            why = why + "(但有质量警告,已降序)"
            sc = 1
        # **骨架跟踪严重的同样不进前列。** 这条比质量警告更该拦:
        # 骨架跟错了人,这段标的每一拍都是**错归属**的数据,而且事后极难发现
        # (数据看着完整,只是标到了别人身上)—— 标注组批量标注时栽过。
        # 实测 2026-09-18:红行里的 #130 就是"严重:跳变 4 次",优先级等于把
        # 标注者**首先**引到最可能标错的视频上。
        # 只拦"严重";"可疑"照常排,点开后标注页本来就会显示跟踪警告。
        if sc > 0 and trk.get(r["id"], "").startswith("严重"):
            why = why + "(但骨架跟踪严重,已降序)"
            sc = 1
        out[r["id"]] = {
            "title": r["title"] if "title" in r.keys() else None,
            "guess": guess(r["title"] if "title" in r.keys() else None),
            "score": sc, "why": why,
            # 界面靠它决定标红置顶。**门槛写在这里,不写在前端** ——
            # 分数怎么给和多少算"优先"是同一件事,分两处早晚对不上。
            "prio": sc >= PRIO_MIN,
            "quality": q,
        }
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import db as D
    con = D.init()
    n, tot = backfill_titles(con)
    print("标题回填:%d / %d" % (n, tot))
    rows = con.execute("SELECT id, orig_name, title FROM videos"
                       " WHERE title IS NOT NULL AND label_status=''"
                       " LIMIT 200").fetchall()
    ranked = rank_videos(con, rows)
    print()
    print("按缺口排序,最该先标的:")
    for r, sc, why in ranked[:12]:
        if sc <= 0:
            continue
        print("  %3d  %-30s %s" % (sc, (r["title"] or "")[:30], why))
    n_none = sum(1 for _, s, _ in ranked if s <= 0)
    print()
    print("猜不出技术的 %d 个(标题里没提,或不是练单一技术)" % n_none)
