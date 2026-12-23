# -*- coding: utf-8 -*-
"""同一拍上有好几条标注时，**以时间最靠后的为准** —— 训练和平台共用这一个判法。

用户 2026-10-31 定的规矩：

> 「任何位置的标记以时间最靠后的为准，如果覆盖了之前的标记，平台会显示已覆盖。」

为什么单独一个文件
------------------
训练那边（`analysis/retrain_with_labels.py`）和平台那边（`backend/server.py` 读标注
列表时）都要回答"这条标注被谁覆盖了"。**这个项目反复栽在粒度不一致上**：同一个
指标整片级量完全重叠、窗口级才分得开；同一段视频两边各写一套判法，最后一定对不上。
所以判法只写在这里，两边都调。

这里全是纯函数：**不写库、不删标注、不改任何行**。被覆盖的那条照旧在库里，
平台只是把"它被谁盖了"算出来显示。

两个粒度，和训练那边完全一致
----------------------------
1. **同一段视频内**：先按"这条标注算在谁身上"分开（`person_key`），**只有同一个
   人的标注才互相覆盖**；再在各人自己的骨架上按"落在哪一拍上"分组 —— 0.6 秒内
   有检出的腕速峰就归那一拍（和 `stroke_technique.HUMAN_TOL_S` 一致）；没有就按
   标注时刻自己算一拍，两条"没配上拍"的相差 ≤0.25 秒（`db.DUP_TOL`）算同一拍。
   两个人对打时各打一拍、时间又挨得近，是**两拍**，谁也不盖谁（2026-10-31 核对
   退回的第一条）。人的口径、拍时刻和训练一样，见 `label_person.resolve_skeleton`
   与 `harvest_db`：没记人的走原来那份单人骨架，记了 K 号的走 K 自己的骨架；
   K 的骨架还没算好就**只用 0.25 秒兜底**，绝不借别人的拍去判。
2. **复制品 ↔ 原视频**：对应时刻 0.25 秒内的算同一拍（任务-007 的配对表就是这么
   判的）。复制品上的标注大多是 09-20 批量导入的，比原视频里 08-31 的更新 ——
   按"最新为准"，技术该取复制品那条。配对表里两边的标注目前都没记人（都是
   "main"），所以这一层不分人；哪天副本上记了人，要回来补这一维。

"最新"怎么比
------------
`created_at` 字符串（`YYYY-MM-DD HH:MM:SS`，字典序就是时间序），一样的话取
`id` 大的。**不按"离拍最近"** —— 那会让组员后标的那条被先标的盖掉。
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# 这两个数必须和训练、标注两边一致，所以能 import 就 import，失败才退回默认值。
try:
    import db as _D
    DUP_TOL = float(_D.DUP_TOL)               # 0.25：同一拍的时间容差
except Exception:                             # pragma: no cover
    DUP_TOL = 0.25
try:
    sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "analysis"))
    from stroke_technique import HUMAN_TOL_S as MATCH_TOL   # 0.6：标注↔检出拍
except Exception:                             # pragma: no cover
    MATCH_TOL = 0.6


def _num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def sort_key(r):
    """谁更新：先比 created_at，一样就比 id。→ (字符串, 整数)"""
    return (str(r["created_at"] or ""), int(r["id"] or 0))


def latest(rows):
    """这一组里最新的那条。→ (赢家, [其余])"""
    rows = [r for r in rows if r is not None]
    if not rows:
        return None, []
    win = max(rows, key=sort_key)
    return win, [r for r in rows if int(r["id"]) != int(win["id"])]


def match_stroke(t_sec, times, tol=MATCH_TOL):
    """这条标注落在哪一拍上。→ (下标 or None, 差多少秒)

    0.6 秒内没有检出的腕速峰就返回 (None, gap) —— 训练那边会给它按标注时刻
    现切一个窗口（任务-008），这里同样把它当成"自己一拍"。
    """
    t = _num(t_sec)
    if times is None or len(times) == 0:      # numpy 数组不能直接 bool()
        return None, float("inf")
    best, bi = float("inf"), None
    for i, x in enumerate(times):
        d = abs(_num(x) - t)
        if d < best:
            best, bi = d, i
    if bi is not None and best <= tol:
        return bi, best
    return None, best


def person_key(track_id, skel):
    """这条标注算在谁身上。→ "main" / "me/K"

    `skel` 来自 `label_person.resolve_skeleton`（"main" / "me/K" / None）。
    **骨架还没算好的 K 仍然算 K**（None + track_id=K → "me/K"），不能并到别人
    身上 —— 否则两个人的标注又会互相盖。这种人的拍时刻是空的，见
    `groups_by_person` 里 0.25 秒的兜底。
    """
    if skel:
        return str(skel)
    return ("me/%d" % int(track_id)) if track_id is not None else "main"


def group_by_stroke(rows, times, tol=MATCH_TOL, dup_tol=DUP_TOL):
    """把同一拍的标注分到一组。→ [{"stroke": 下标/None, "center": 秒, "labels": [...]}]

    口径和训练完全一致（见文件头）。`rows` 要能取 `id` / `t_sec` / `created_at`，
    而且**必须来自同一个人**（外面用 `groups_by_person` 按人分开后再进来）。
    `times` 是这个人的骨架的拍时刻；None/空 = 骨架还没好，只按 0.25 秒兜底。
    """
    groups, by_idx = [], {}
    cuts = []
    for r in rows:
        k, _gap = match_stroke(r["t_sec"], times, tol)
        if k is None:
            cuts.append(r)
            continue
        g = by_idx.get(k)
        if g is None:
            g = {"stroke": k, "center": _num(times[k]), "labels": []}
            by_idx[k] = g
            groups.append(g)
        g["labels"].append(r)
    # 没配上检出拍的：按标注时刻聚 —— 同一次挥拍被标了两下，时刻会差零点几秒
    cut_groups = []
    for r in sorted(cuts, key=lambda x: _num(x["t_sec"])):
        t = _num(r["t_sec"])
        for g in cut_groups:
            if abs(g["center"] - t) <= dup_tol:
                g["labels"].append(r)
                break
        else:
            g = {"stroke": None, "center": t, "labels": [r]}
            cut_groups.append(g)
            groups.append(g)
    return groups


def groups_by_person(rows, person_of, times_of, tol=MATCH_TOL, dup_tol=DUP_TOL):
    """先按人分开，再各自按拍分组。→ 组列表（一组里的标注都是同一个人）。

    - `person_of(row)` → "main" / "me/K"，用 `person_key` 算
    - `times_of(key)`  → 那个人的骨架的拍时刻（list 或 None）
    - `times_of` 给 None/空：这个人只用"两条标注相差 ≤0.25 秒算同一拍"兜底，
      **不拿别的骨架的拍去凑数**

    训练（`harvest_db`）和平台（`server._label_overrides`）都走这一个函数。
    """
    by = {}
    for r in rows:
        by.setdefault(person_of(r), []).append(r)
    out = []
    for key, bunch in by.items():
        out.extend(group_by_stroke(bunch, times_of(key), tol, dup_tol))
    return out


def overridden(rows, person_of, times_of, tol=MATCH_TOL, dup_tol=DUP_TOL):
    """同一段视频内：被覆盖的标注 → 覆盖它的标注。→ {输家id: 赢家id}

    **只算，不写库。** 输家那条照旧在库里、照旧显示，平台上只是多一行灰字。
    参数含义见 `groups_by_person`。
    """
    out = {}
    for g in groups_by_person(rows, person_of, times_of, tol, dup_tol):
        win, losers = latest(g["labels"])
        for r in losers:
            out[int(r["id"])] = int(win["id"])
    return out


def overridden_by_other(rows, others, tol=DUP_TOL):
    """复制品 ↔ 原视频：对应时刻（0.25 秒内）被对面更新的标注盖掉的那些。

    → {输家id: 赢家id}。只返回 `rows` 这边输掉的；对面输掉的不在这里管
    （对面自己调用时自然算得出来）。
    """
    out = {}
    if not others:
        return out
    for r in rows:
        t = _num(r["t_sec"])
        cand = [o for o in others if abs(_num(o["t_sec"]) - t) <= tol]
        if not cand:
            continue
        win, _losers = latest([r] + cand)
        if win is not None and int(win["id"]) != int(r["id"]):
            out[int(r["id"])] = int(win["id"])
    return out
