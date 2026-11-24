#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""产出"候选素材清单"——**只搜索,不下载**。

## 为什么是这个形态

2026-09-20 实测:YouTube 下载已被反爬挡死(一律 `Sign in to confirm
you're not a bot`,3/3 一致),B站 `bilisearch` 返回 HTTP 412。
绕过这两个都要用登录态去过机器人检测,**本项目不做**。

但**搜索接口还能用**(能拿到标题、时长、频道)。所以改成:
程序出候选清单,**由人决定要不要、怎么取**。

## 清单里给什么

每条给出标题、时长、频道、链接,以及**这条最可能补哪个类、凭什么**。
凭据只有标题关键词 —— 所以写的是「标题线索」不是「技术」,
判不准就写"不确定",不硬派。

## 两条硬规矩(方向规划会话 2026-09-20 定)

1. **同一频道每个技术最多 2 条。** 卡点是"场次数"不是"标注条数":
   实测正手推挡有 54 条标注却召回 0%,因为只来自 4 个场次;
   留一个场次考只有 59.5%,打不赢瞎猜 —— 模型在认场地不在认动作。
   同一频道同一块场地收十条,等于只加了 1 个场次。
2. **反手推挡一律不收。** 它已经 22 个场次,再多只会让不平衡更严重。

## 去重

和试验库的 `seen` / `candidates` 比对,**收过的、搜到过的都不再列**。
不然每轮清单都是同一批东西。

用法:
    python backend/candidate_list.py --out 候选清单.md
    python backend/candidate_list.py --per-term 12 --max-per-channel 2
"""

import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

# 缺口优先级(方向规划会话 2026-09-20 给的,按"场次数"不是"标注条数")
# 每个技术配几个搜索词,中英都给 —— 实测中文词在 YouTube 上也能搜到东西。
WANTED = [
    ("正手推挡", 1, ["table tennis forehand push technique drill",
                     "乒乓球 正手推挡 教学", "table tennis forehand push multiball"]),
    ("反手快攻", 1, ["table tennis backhand drive drill multiball",
                     "乒乓球 反手快攻 多球", "table tennis backhand counter drill"]),
    ("正手攻球", 2, ["table tennis forehand drive drill practice",
                     "乒乓球 正手攻球 多球训练"]),
    ("正手弧圈", 2, ["table tennis forehand loop drill multiball",
                     "乒乓球 正手弧圈 训练"]),
    ("反手弧圈", 2, ["table tennis backhand loop drill multiball",
                     "乒乓球 反手弧圈 训练"]),
    ("发球类", 3, ["table tennis serve practice drill fixed camera",
                   "乒乓球 发球 练习"]),
    ("反手搓球", 3, ["table tennis backhand push chop drill"]),
]
# 明确不要的:已经 22 个场次,再收只会加剧不平衡
SKIP_TECH = {"反手推挡"}

MIN_DUR, MAX_DUR = 60, 1800


def search(term, n):
    """→ (结果列表, 出错了吗)。**只搜不下。**

    **必须把"失败"和"没结果"分开返回。** 第一版失败时返回空列表,
    调用方没法区分"搜到了但都见过"和"网络挂了" —— 实测一次
    SSL 中断就让整份清单报出理直气壮的「共 0 条候选」,
    看不出任何异常。空报告比报错更危险。
    """
    import yt_dlp
    opts = {"quiet": True, "no_warnings": True, "noprogress": True,
            "extract_flat": True, "skip_download": True,
            "ignoreerrors": True, "socket_timeout": 25}
    out = []
    failed = False
    try:
        with yt_dlp.YoutubeDL(opts) as y:
            info = y.extract_info("ytsearch%d:%s" % (n, term), download=False)
        for e in ((info or {}).get("entries") or []):
            if not e:
                continue
            u = e.get("url") or e.get("webpage_url") or ""
            if u and not u.startswith("http"):
                u = "https://www.youtube.com/watch?v=" + u
            if not u:
                continue
            out.append((u, (e.get("title") or "")[:110],
                        int(e.get("duration") or 0),
                        (e.get("channel") or e.get("uploader") or "")[:44]))
    except Exception as e:
        failed = True
        print("   搜索失败(%s):%s" % (term[:26], str(e)[:70]), flush=True)
    # `ignoreerrors` 会把内部错误吞掉、返回空 entries 而不抛异常,
    # 所以"一条都没有"也按失败算 —— 正常搜索不可能零结果。
    if not out:
        failed = True
    return out, failed


# 标题关键词 -> 技术。**只是线索**,命不中就写"不确定"。
HINT_PAT = [
    (r"fore\s*hand\s+push|正手推挡", "正手推挡"),
    (r"back\s*hand\s+(drive|counter|attack)|反手快攻|反手拨", "反手快攻"),
    (r"fore\s*hand\s+(drive|attack|smash)|正手攻|正手快攻", "正手攻球"),
    (r"fore\s*hand\s+(loop|topspin)|正手弧圈|正手拉", "正手弧圈"),
    (r"back\s*hand\s+(loop|topspin)|反手弧圈|反手拉", "反手弧圈"),
    (r"back\s*hand\s+push|反手推挡|反手搓", "反手推挡"),
    (r"\bserve\b|发球", "发球类"),
]


def hints(title):
    return [n for p, n in HINT_PAT if re.search(p, title or "", re.I)]


# 标题像"讲解片"的特征。**这不是多余的提醒** —— 这些搜索词在 YouTube 上
# 搜出来的绝大多数就是教程频道(PingSkills、Tom Lodziak、JOOLA 之类),
# 而讲解片正是剪辑判据废弃得最多的一类:人对着镜头讲、空挥示范、没有球。
# 不标出来的话,人照着清单下一批,结果全被判废,白费下载和处理时间。
TUTORIAL_PAT = re.compile(
    r"\bhow\s+to\b|\blearn\b|\btutorial\b|\bexplained?\b|\btips?\b|"
    r"\bguide\b|\bbasics?\b|\bmistakes?\b|\bsecrets?\b|\blesson\b|"
    r"教学|讲解|教程|技巧|要领|误区|如何|怎么|怎样|详解|分解|入门", re.I)
# 反过来,像"训练实拍"的特征
DRILL_PAT = re.compile(
    r"\bmultiball\b|\bmulti-ball\b|\bdrill\b|\btraining\s+session\b|"
    r"\bpractice\b|\bfootwork\b|多球|训练|对练|实战", re.I)


def risk_of(title):
    """→ ('讲解片风险高' / '像训练实拍' / '')。只看标题,所以只是提示。"""
    t = title or ""
    tut, drl = bool(TUTORIAL_PAT.search(t)), bool(DRILL_PAT.search(t))
    if tut and not drl:
        return "**讲解片风险高**"
    if drl and not tut:
        return "像训练实拍"
    if tut and drl:
        return "混合,存疑"
    return ""


def main():
    ap = argparse.ArgumentParser(description="产出候选素材清单(只搜不下)")
    ap.add_argument("--per-term", type=int, default=12)
    ap.add_argument("--max-per-channel", type=int, default=2,
                    help="同一频道每个技术最多几条(场次多样性是硬要求)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    import auto_harvest as AH
    import import_trial as IT

    ct = IT.tdb()
    AH._ensure_seen(ct)

    L = ["# 候选素材清单(只搜索,没有下载)", "",
         "采集通道被平台反爬挡住,程序只出清单,**取不取、怎么取由人定**。", "",
         "**怎么读这张表**:", "",
         "- 「标题线索」是从标题关键词猜的,**不是已知的技术类别**。"
         "判不准的写「不确定」,没有硬派。",
         "- 已经收过或搜到过的都不在表里(和试验库比对过)。",
         "- 同一频道每个技术最多 2 条 —— 卡点是**场次数**不是标注条数:"
         "实测正手推挡有 54 条标注却召回 0%,因为只来自 4 个场次。",
         "- 反手推挡不收(已有 22 个场次,再收只会加剧不平衡)。",
         "- 「判断」一栏是**按标题猜的风险提示**:这些搜索词在 YouTube 上"
         "搜出来大半是教程频道(How to / Learn / Tips),而讲解片正是剪辑"
         "判据废弃得最多的一类(人对着镜头讲、空挥示范、没有球)。"
         "标「像训练实拍」的排在前面,但**标题骗人的情况很常见**,"
         "最终还是要看画面。", ""]
    total = 0
    # **全局去重,不是每个技术各去各的。** 同一个视频会被多个技术的搜索词
    # 搜到(实测有 3 条在两个技术下各列了一次),分别列出来会把总数撑虚,
    # 人也会重复下载。WANTED 按急迫度排序,先到先得 = 留在最急的那个类下。
    seen_all = set()
    n_failed, n_terms, failed_terms = 0, 0, []
    for tech, rank, terms in WANTED:
        if tech in SKIP_TECH:
            continue
        print("搜 %s ..." % tech, flush=True)
        n_terms += len(terms)
        seen_chan = {}
        picked = []
        for t in terms:
            res, bad = search(t, a.per_term)
            if bad:
                n_failed += 1
                failed_terms.append(t)
            for u, title, dur, chan in res:
                vid = AH.vid_of(u)
                if vid in seen_all or AH.already_seen(ct, u):
                    continue
                seen_all.add(vid)
                if dur and not (MIN_DUR <= dur <= MAX_DUR):
                    continue
                key = chan or "(没有频道信息)"
                if seen_chan.get(key, 0) >= a.max_per_channel:
                    continue
                h = hints(title)
                if "反手推挡" in h and len(h) == 1:
                    continue          # 标题明确是不要的那个类
                seen_chan[key] = seen_chan.get(key, 0) + 1
                picked.append((u, title, dur, chan, h, risk_of(title)))
        if not picked:
            L += ["## %s(急迫度 %d)" % (tech, rank), "",
                  "这一轮没搜到没见过的新候选。", ""]
            continue
        # **像训练实拍的排前面。** 这些搜索词搜出来大半是教程频道,
        # 而讲解片正是判据废弃得最多的一类 —— 不排序的话人会从头挑,
        # 挑到的全是注定被废的。
        order = {"像训练实拍": 0, "": 1, "混合,存疑": 2, "**讲解片风险高**": 3}
        picked.sort(key=lambda x: order.get(x[5], 1))
        n_risk = sum(1 for x in picked if x[5] == "**讲解片风险高**")
        L += ["## %s(急迫度 %d)—— %d 条,其中 %d 条讲解片风险高"
              % (tech, rank, len(picked), n_risk), "",
              "| 判断 | 时长 | 频道 | 标题线索 | 标题 | 链接 |",
              "|---|---|---|---|---|---|"]
        for u, title, dur, chan, h, risk in picked:
            L.append("| %s | %s | %s | %s | %s | %s |"
                     % (risk or "—",
                        "%d:%02d" % (dur // 60, dur % 60) if dur else "?",
                        chan or "—", "、".join(h) or "**不确定**",
                        title.replace("|", "｜")[:60], u))
        L.append("")
        total += len(picked)
    L += ["---", "", "共 %d 条候选,来自 %d 个技术方向。" % (total, len(WANTED)),
          "", "**这些都没有下载。** 平台的反爬限制没有被绕过。"]
    if n_failed:
        L += ["", "## ⚠ 这份清单不完整", "",
              "**%d/%d 次搜索失败了**(网络不稳,SSL 中断)。"
              "失败的搜索词:%s" % (n_failed, n_terms,
                                   "、".join("`%s`" % t for t in failed_terms[:8])),
              "", "所以上面的条数**偏少,不代表这些方向没有素材**。"
              "网络好的时候重跑一次。"]
        print()
        print("**警告:%d/%d 次搜索失败,清单不完整**" % (n_failed, n_terms))
    txt = "\n".join(L)
    print()
    print(txt[:1500])
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
        print()
        print("已存:%s" % os.path.abspath(a.out))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
