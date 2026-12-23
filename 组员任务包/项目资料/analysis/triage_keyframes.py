#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""关键帧分诊:看 3 张带骨架的关键帧 + 标题,猜这段视频是什么技术、能不能用。

## 为什么要先"验准"

队列里 174 段没标的视频,**105 段按标题猜不出技术**。如果看关键帧能猜准,
就能拿来**排队列顺序**(让人一上手就标到最缺的技术)和**提前标出垃圾素材**。

但"能不能猜准"不能凭感觉说。所以第一阶段先在**已经有逐拍标注**的视频上
盲测:先猜,再对答案。

## 盲测是用代码结构保证的,不是靠自觉

    export   只导出 id / 标题 / 文件名 / 关键帧路径 —— **物理上拿不到标注**
    score    读我填好的猜测表,这时才去查逐拍标注对答案

两步分开写,是因为"先看一眼答案再猜"这种事,光靠"我不看"不可靠 ——
尤其当答案就在同一个库里、一条 SQL 就能带出来的时候。

## 只认「逐拍」和「平台逐拍」当答案

`label_provenance.kind` 有五种:

    整段      491  用户 08-29 按文件夹名整段打的,**没逐拍核对过**
    逐拍      160  ✓
    平台逐拍   57  ✓
    平台批量   52  里面有方向规划做端到端验证时写的**测试数据**
                  (技术按标题+抽看 4 帧定,正是本脚本要做的事 —— 拿它当答案
                   就是拿猜测验证猜测)
    来源不明    4

## 三条硬约束(用户定的,方向规划会话转达)

1. **分诊结果永远不是标注。** 存单独文件,不进 labels,不进训练。
2. **不拿它给标注者预填答案。** 预填会让人照着点确认(锚定效应),
   那等于把"看关键帧猜的"洗成"逐拍看过的"。只用来排序和标垃圾。
3. 只看已有关键帧,不跑姿态、不占 GPU。

用法:
    python analysis/triage_keyframes.py export --out 盲测清单.csv
    (看图,在 CSV 里填猜测)
    python analysis/triage_keyframes.py score --guesses 盲测清单.csv
"""

import argparse
import csv
import glob
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "backend"))

ANSWER_KINDS = ("逐拍", "平台逐拍")

# 猜测表的列。前几列 export 填,后面几列留空给人(或我)看图后填。
COLS_FIXED = ["video_id", "orig_name", "title", "duration", "kf1", "kf2", "kf3"]
COLS_GUESS = ["技术猜测", "真在打球", "机位固定", "画面人数", "骨架跟对人",
              "依据", "备注"]


def _answer_video_ids(con):
    """有逐拍答案的视频 id。**只返回 id,不返回技术** —— export 用它。"""
    q = ("SELECT DISTINCT l.video_id FROM labels l"
         " JOIN label_provenance p ON p.label_id = l.id"
         " WHERE l.deleted_at IS NULL AND l.superseded_by IS NULL"
         " AND p.kind IN (%s)" % ",".join("?" * len(ANSWER_KINDS)))
    return sorted(r[0] for r in con.execute(q, ANSWER_KINDS))


def keyframes(work_dir, vid):
    """→ [kf1, kf2, kf3] 路径(缺的给空串)。"""
    out = []
    for k in (1, 2, 3):
        hits = []
        if work_dir and os.path.isdir(work_dir):
            hits = sorted(glob.glob(os.path.join(work_dir, "%s_kf%d_*.jpg" % (vid, k))))
            if not hits:
                hits = sorted(glob.glob(os.path.join(work_dir, "*_kf%d_*.jpg" % k)))
        out.append(hits[0] if hits else "")
    return out


def cmd_export(out):
    import db as D
    con = D.init()
    ids = _answer_video_ids(con)
    rows = []
    for vid in ids:
        v = con.execute("SELECT id, orig_name, title, duration, work_dir"
                        " FROM videos WHERE id=?", (vid,)).fetchone()
        if not v:
            continue
        kf = keyframes(v["work_dir"], v["id"])
        rows.append({
            "video_id": v["id"], "orig_name": v["orig_name"] or "",
            "title": v["title"] or "", "duration": "%.0f" % (v["duration"] or 0),
            "kf1": kf[0], "kf2": kf[1], "kf3": kf[2],
            **{c: "" for c in COLS_GUESS},
        })
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS_FIXED + COLS_GUESS)
        w.writeheader()
        w.writerows(rows)
    n_kf = sum(1 for r in rows if r["kf1"] and r["kf2"] and r["kf3"])
    print("有逐拍答案的视频 %d 段,其中 %d 段三张关键帧齐全" % (len(rows), n_kf))
    print("盲测清单(**不含任何标注**):%s" % os.path.abspath(out))
    return 0


def _norm(t):
    return (t or "").strip()


# **粗粒度计分规则 —— 在看任何答案之前定的(2026-09-24)。**
#
# 单帧关键帧分得出"正手/反手"和"大动作类型",但分不出"前冲弧圈 vs 高吊弧圈"
# 这类细分。只报精确匹配会把"方向对了、细分没分出"也算成错,低估能力;
# 只报粗粒度又会掩盖细分上的无能。所以两个都报。
#
# 规则是看图到第 4 段时定的,**那时还没看过任何一条答案** ——
# 事后再定口径,就成了看着结果挑对自己有利的算法。
def coarse(t):
    """→ (正/反/—, 大类)。认不出的返回 None。"""
    t = _norm(t)
    if not t or t in ("不确定", "?"):
        return None
    side = "正" if t.startswith("正手") else ("反" if t.startswith("反手") else "—")
    for key, cls in (("弧圈", "弧圈"), ("推挡", "推挡"), ("搓", "搓"),
                     ("攻", "攻"), ("拨", "攻"), ("扣杀", "攻"),
                     ("发球", "发球"), ("旋", "发球")):
        if key in t:
            return (side, cls)
    return (side, t)


def cmd_score(guesses):
    import db as D
    con = D.init()
    with open(guesses, encoding="utf-8-sig", newline="") as f:
        G = list(csv.DictReader(f))

    # 每段视频的答案 = 逐拍标注的**多数技术**,同时记下占比(不纯的要标出来)
    ans = {}
    for g in G:
        vid = int(g["video_id"])
        ts = [r[0] for r in con.execute(
            "SELECT l.technique FROM labels l"
            " JOIN label_provenance p ON p.label_id = l.id"
            " WHERE l.video_id=? AND l.deleted_at IS NULL"
            " AND l.superseded_by IS NULL AND p.kind IN (%s)"
            % ",".join("?" * len(ANSWER_KINDS)), (vid,) + ANSWER_KINDS)
            if r[0]]
        if not ts:
            continue
        c = Counter(ts)
        top, n = c.most_common(1)[0]
        ans[vid] = {"top": top, "purity": n / len(ts), "n": len(ts),
                    "all": dict(c)}

    rows = []
    for g in G:
        vid = int(g["video_id"])
        if vid not in ans:
            continue
        guess = _norm(g["技术猜测"])
        abstain = guess in ("", "不确定", "?")
        cg, ca = coarse(guess), coarse(ans[vid]["top"])
        rows.append({"vid": vid, "guess": guess, "abstain": abstain,
                     "hit": (not abstain) and guess == ans[vid]["top"],
                     "chit": (not abstain) and cg is not None and cg == ca,
                     "basis": _norm(g["依据"]), **ans[vid]})

    N = len(rows)
    ab = [r for r in rows if r["abstain"]]
    ans_rows = [r for r in rows if not r["abstain"]]
    hit = sum(r["hit"] for r in ans_rows)
    chit = sum(r["chit"] for r in ans_rows)
    top_cls, top_n = Counter(r["top"] for r in rows).most_common(1)[0]
    ctop, ctop_n = Counter(coarse(r["top"]) for r in rows).most_common(1)[0]

    L = ["# 关键帧分诊 · 第一阶段验准结果", "",
         "答案 = 每段视频**逐拍/平台逐拍**标注的多数技术"
         "(整段 / 平台批量 / 来源不明的不算答案)。", "",
         "## 总数", "",
         "| 项 | 数 |", "|---|---|",
         "| 参与验准的视频 | %d |" % N,
         "| **弃答(猜「不确定」)** | %d |" % len(ab),
         "| 作答 | %d |" % len(ans_rows),
         "| 作答中猜对 | %d |" % hit,
         "| **命中率(分母=作答数)** | %s |" % (
             "%.0f%% (%d/%d)" % (100 * hit / len(ans_rows), hit, len(ans_rows))
             if ans_rows else "—"),
         "| 粗粒度命中率(正反手×大类,分母=作答数) | %s |" % (
             "%.0f%% (%d/%d)" % (100 * chit / len(ans_rows), chit, len(ans_rows))
             if ans_rows else "—"),
         "| 覆盖率(作答数/总数) | %.0f%% (%d/%d) |" % (
             100 * len(ans_rows) / N if N else 0, len(ans_rows), N),
         "", "## 基线:一律猜最大类", "",
         "这批视频里最大类是 **%s**(%d/%d 段)。"
         "什么都不看、一律答它,命中率就是 **%.0f%%**,覆盖率 100%%。"
         % (top_cls, top_n, N, 100 * top_n / N if N else 0),
         "粗粒度下最大类是 **%s**(%d/%d 段),一律答它的粗粒度命中率 **%.0f%%**。"
         % ("".join(ctop) if ctop else "—", ctop_n, N,
            100 * ctop_n / N if N else 0),
         "**分诊的命中率要明显高过这个,且不能只是在最大类上猜对。**", "",
         "## 按技术分开", "",
         "| 答案技术 | 段数 | 猜对 | 猜错 | 弃答 | 猜错猜成了什么 |",
         "|---|---|---|---|---|---|"]
    for tech, grp in sorted(
            ((t, [r for r in rows if r["top"] == t])
             for t in {r["top"] for r in rows}), key=lambda x: -len(x[1])):
        ok = sum(r["hit"] for r in grp)
        bad = [r for r in grp if not r["abstain"] and not r["hit"]]
        abn = sum(r["abstain"] for r in grp)
        L.append("| %s | %d | %d | %d | %d | %s |" % (
            tech, len(grp), ok, len(bad), abn,
            "、".join(r["guess"] for r in bad) or "—"))
    L += ["", "## 判断依据", "",
          "| 依据 | 作答数 | 猜对 |", "|---|---|---|"]
    for b, grp in Counter(r["basis"] or "(没写)" for r in ans_rows).items():
        g2 = [r for r in ans_rows if (r["basis"] or "(没写)") == b]
        L.append("| %s | %d | %d |" % (b, len(g2), sum(r["hit"] for r in g2)))
    L += ["", "## 逐段明细", "",
          "| id | 猜测 | 依据 | 答案(多数) | 答案纯度 | 结果 |",
          "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: x["vid"]):
        res = "弃答" if r["abstain"] else ("✓" if r["hit"] else "✗")
        L.append("| %d | %s | %s | %s | %.0f%%(%d 拍) | %s |" % (
            r["vid"], r["guess"] or "—", r["basis"] or "—", r["top"],
            100 * r["purity"], r["n"], res))
    txt = "\n".join(L)
    print(txt)
    return txt


def main():
    ap = argparse.ArgumentParser(description="关键帧分诊(盲测验准)")
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("export")
    e.add_argument("--out", required=True)
    s = sp.add_parser("score")
    s.add_argument("--guesses", required=True)
    s.add_argument("--report", default="")
    a = ap.parse_args()
    if a.cmd == "export":
        return cmd_export(a.out)
    txt = cmd_score(a.guesses)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
        print()
        print("已存:%s" % os.path.abspath(a.report))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
