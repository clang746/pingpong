# -*- coding: utf-8 -*-
"""模型什么时候**可以**给确定答案 —— 全项目只有这一份判断。

## 为什么要有这道闸门

2026-09-21 的实测:模型对任何一拍都答"反手推挡",另外四个类召回 0%。
**这不只是准确率低,是它在假装会。** 标注台上"模型识别"那一栏会把组员带偏,
进了成长报告就是直接误导用户 —— 而用户没有任何办法知道哪一拍是编的。

所以规矩反过来:**默认不答**,一个技术要自己挣到"能答"的资格。

## 一个类要同时满足四条才算"认证过"

1. **累计时长 ≥ `db.TARGET_MINUTES`**(现在 30 分钟,**临时值**;2026-11-03 起
   素材够不够按**累计分钟**算,不再按场次数 —— 用户原话:「不按场次计数,
   按累计时间」「至少 8 个场次这条:改掉,按我说的来」。口径见 `db.coverage()`:
   带生效标注的视频时长求和,同一段视频只算一次,不同视频互不相关);
2. **拍数 ≥ `db.TARGET_N`**(现在 30);
3. **留出评估里该类召回 ≥ 瞎猜线往上 30%**(`1/K + (1-1/K)*0.3`)——
   和报告里"离瞎猜太近,不该上线"用的是同一条线,不另立一套;
4. **存在一个阈值,让该类精确率 ≥ 90%**(见 `retrain_with_labels._cert_table`;
   精确率就是"答了这个类的拍里有多少真是它",也就是把它当二分类看)。

第 1、2 条从**库里实时算**(素材补上来就自动放行);第 3、4 条来自
`models/technique_cert.json`(每次重训重算)。**两边都不写死。**

## 三种输出,调用方必须分清

    答了     tech=X, conf=0.97
    不确定   原因:模型没把握(0.62 < 阈值 0.95)
    不确定   原因:素材还不够,模型还没学会(现在累计 14.6 分钟,需要 30 分钟)

第三种带着还差多少分钟 —— 和缺口报告同一套数字,界面可以顺手把人引到缺口素材。

## 弃答要能被统计

`log_batch()` 往 `platform/弃答统计.csv` 追一行。**弃答率高不是问题**,
是现状的如实反映;素材补上来之后这个数掉下来,才是真进展。
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "backend"))

from technique_taxonomy import SLUG2CN, CN2SLUG  # noqa: E402

CERT_PATH = os.path.join(HERE, "models", "technique_cert.json")
_CACHE = {"cert": None, "cov": None}


def _cert():
    if _CACHE["cert"] is None:
        try:
            with open(CERT_PATH, encoding="utf-8") as f:
                _CACHE["cert"] = json.load(f)
        except (OSError, ValueError):
            _CACHE["cert"] = {}
    return _CACHE["cert"]


def _coverage():
    """库里现在每个技术有多少拍、累计多少分钟。读不到库就退回认证文件里的数。

    **读不到不等于够了**:退回的是训练时那份快照,只会更保守。
    快照里没有「分钟」这个键(旧版 retrain_with_labels 写的),按 0 处理 ——
    认证闸门宁紧勿松。
    """
    if _CACHE["cov"] is not None:
        return _CACHE["cov"]
    cov = {}
    try:
        import sqlite3
        import db as D
        con = sqlite3.connect("file:" + D.DB_PATH.replace("\\", "/")
                              + "?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        for r in D.coverage(con):
            slug = CN2SLUG.get(r["tech"])
            if slug:
                cov[slug] = {"分钟": r["minutes"], "拍数": r["n"],
                             "场次数": r["n_sess"]}   # 旧键,留着给还在读它的地方
        con.close()
    except Exception:
        for slug, d in (_cert().get("逐类") or {}).items():
            cov[slug] = {"分钟": d.get("分钟", 0), "拍数": d.get("拍数", 0),
                         "场次数": d.get("场次数", 0)}
    _CACHE["cov"] = cov
    return cov


def targets():
    """(要多少分钟, 要几拍)。从 db 读,读不到用同样的默认值。"""
    try:
        import db as D
        return D.TARGET_MINUTES, D.TARGET_N
    except Exception:
        return 30, 30


def recall_floor(n_classes):
    """召回下限 = 瞎猜线往上走完剩余距离的 30%,和报告里那条线同一套。"""
    if not n_classes:
        return 0.3
    chance = 1.0 / n_classes
    return chance + (1 - chance) * 0.3


def status(slug):
    """这个技术能不能给确定答案 → dict。

    键:认证(bool)、阈值(认证过才有)、原因(没认证时给人看的一句话)、
        分钟/要几分钟/拍数/召回/精确率/覆盖率
    """
    c = _cert()
    per = (c.get("逐类") or {}).get(slug) or {}
    cov = _coverage().get(slug) or {}
    need_m, need_n = targets()
    mins = cov.get("分钟", per.get("分钟", 0))
    n = cov.get("拍数", per.get("拍数", 0))
    recall = per.get("召回")
    best = per.get("达标阈值")
    floor = recall_floor(len(c.get("逐类") or {}))
    out = {"认证": False, "阈值": None, "分钟": mins, "要几分钟": need_m,
           "拍数": n, "召回": recall,
           "精确率": (best or {}).get("精确率"),
           "覆盖率": (best or {}).get("覆盖率"), "原因": ""}
    if not per:
        out["原因"] = "这个动作模型还没学过(训练里就没有它)"
        return out
    if mins < need_m:
        out["原因"] = ("这个动作的素材还不够,模型还没学会:现在累计 %.1f 分钟,"
                       "需要 %d 分钟" % (mins, need_m))
        return out
    if n < need_n:
        out["原因"] = "这个动作的标注还太少:现在 %d 拍,需要 %d 拍" % (n, need_n)
        return out
    if recall is None or recall < floor:
        out["原因"] = ("模型对这个动作还没学会:留出评估里只认出 %.0f%%,"
                       "要 %.0f%% 以上" % ((recall or 0) * 100, floor * 100))
        return out
    if not best:
        out["原因"] = ("模型答这个动作时不够准:任何把握程度下精确率都到不了 %.0f%%"
                       % ((c.get("目标精确率") or 0.9) * 100))
        return out
    out["认证"] = True
    out["阈值"] = best["阈值"]
    return out


def table():
    """所有出现在认证文件里的技术 → {slug: status}。给界面和报告用。"""
    return {slug: status(slug) for slug in (_cert().get("逐类") or {})}


def decide(slug, conf):
    """模型说这一拍是 slug、把握 conf —— 到底能不能这么答。

    → {"答了": bool, "tech": slug 或 None, "cn": 中文名或 '不确定',
       "conf": conf, "原因": ''(答了) / 一句人话(没答), "档": 三种之一}
    """
    st = status(slug)
    if not st["认证"]:
        return {"答了": False, "tech": None, "cn": "不确定", "conf": conf,
                "原因": st["原因"], "档": "素材不够", "详情": st}
    if conf < st["阈值"]:
        return {"答了": False, "tech": None, "cn": "不确定", "conf": conf,
                "原因": "模型没把握(%.2f,要 %.2f 以上)" % (conf, st["阈值"]),
                "档": "没把握", "详情": st}
    return {"答了": True, "tech": slug, "cn": SLUG2CN.get(slug, slug),
            "conf": conf, "原因": "", "档": "答了", "详情": st}


def log_batch(where, counts):
    """记一次预测的去向。counts: {'答了':n, '没把握':n, '素材不够':n}

    弃答率要能被统计 —— 不记的话,"模型现在基本不表态"这件事
    只能靠人一次次去翻界面才发现。
    """
    import csv
    import time
    try:
        import paths as P
        pth = P.under("platform", "弃答统计.csv")
        os.makedirs(os.path.dirname(pth), exist_ok=True)
        new = not os.path.exists(pth)
        with open(pth, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["时间", "哪里", "总拍数", "答了", "没把握",
                            "素材不够", "弃答率"])
            tot = sum(counts.values())
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), where, tot,
                        counts.get("答了", 0), counts.get("没把握", 0),
                        counts.get("素材不够", 0),
                        round(1 - counts.get("答了", 0) / tot, 3) if tot else ""])
    except Exception:
        pass            # 统计是附带的,绝不能因为它挂掉正事


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    c = _cert()
    if not c:
        print("还没有认证数据(analysis/models/technique_cert.json)。")
        print("跑一次 python analysis/retrain_with_labels.py 会生成。")
        return 1
    need_m, need_n = targets()
    print("认证数据生成于 %s;门槛:累计 %d 分钟 / %d 拍 / 精确率 %.0f%%"
          % (c.get("生成时间"), need_m, need_n,
             (c.get("目标精确率") or 0.9) * 100))
    print("\n%-14s%-22s%8s%8s%8s%8s%8s  %s"
          % ("技术", "代号", "分钟", "拍数", "召回", "阈值", "覆盖", "结论"))
    for slug, st in sorted(table().items(), key=lambda kv: -(kv[1]["拍数"] or 0)):
        print("%-14s%-22s%7.1f%8s%8s%8s%8s  %s"
              % (SLUG2CN.get(slug, slug), slug, st["分钟"], st["拍数"],
                 ("%d%%" % int((st["召回"] or 0) * 100)),
                 ("%.2f" % st["阈值"]) if st["阈值"] else "-",
                 ("%d%%" % int((st["覆盖率"] or 0) * 100)),
                 "**可以答**" if st["认证"] else st["原因"]))
    ok = [s for s, st in table().items() if st["认证"]]
    print("\n现在只有 %d 个技术可以给确定答案:%s"
          % (len(ok), "、".join(SLUG2CN.get(s, s) for s in ok) or "一个都没有"))
    print("其余一律输出「不确定」,并说明是**没把握**还是**素材不够**。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
