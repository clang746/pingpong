# -*- coding: utf-8 -*-
"""任务-050 第十轮：**用组员的线当尺子**评球台四角（按帧、按视频，绝不跨场次比）。

口径（照 `tbl52_humanline_check.py`，负责人 11-17 定）
----------------------------------------------------
每条组员线段的两个端点 → 到预测四边形四条**边所在直线**的最近距离 → 除以预测四边形的
长边像素长 → 该端点的误差 % 台长。一张图取所有端点的中位，即这一帧的误差。

× 不跨视频、不跨场次比（事实 2：同 session_key 不同视频机位差 3–28% 台长）。
√ 预测给到**帧级**（每个 frame_id 一个四角）时最严格；给到**场次级**时只在
  「该场次只有一段视频」的子集上比，并把这条限制打印出来。

判定（用户 11-17 定，先看留出场次）
----------------------------------
  中位 ≤ 3% 台长、≥ 80% 的帧 ≤ 5%  → 达标
  另外单独报零样本 / 微调后 / 接 044 精配准后三个数。

用法：
  python tbl50_lineeval.py --pred /gemini/data-1/tbl50_human/pred_zs.json --holdout 联调测试,ball_trajectory__side
"""
import argparse
import json
import os

import numpy as np

HUMAN = "/gemini/data-1/tbl50_human/labels.json"


def base_key(sk):
    parts = sk.rsplit("_", 1)
    if len(parts) == 2 and len(parts[1]) == 6 and all(c in "0123456789abcdef" for c in parts[1]):
        return parts[0]
    return sk


def frame_err(q, lines):
    """→ (该帧误差 %, 长边 px, 端点数)"""
    q = np.asarray(q, float).reshape(4, 2)
    edges = [(q[i], q[(i + 1) % 4]) for i in range(4)]
    L = max(float(np.linalg.norm(b - a)) for a, b in edges)
    ds = []
    for s in lines:
        for p in s:
            p = np.asarray(p, float)
            best = 9e9
            for a, b in edges:
                d = b - a
                n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
                best = min(best, abs(float((p - a) @ n)))
            ds.append(best)
    return (100.0 * float(np.median(ds)) / max(L, 1e-6) if ds else None), L, len(ds)


def load_pred(path):
    """支持两种：{"frames": {fid: quad}} 或 [{sk, quad}] / [{sk, quad, video_id}]。"""
    j = json.load(open(path, encoding="utf-8"))
    if isinstance(j, dict) and "frames" in j:
        return {k: np.asarray(v, float) for k, v in j["frames"].items()}, "frame"
    by_sk, by_vid, per_frame = {}, {}, {}
    for e in j if isinstance(j, list) else []:
        if not e.get("ok", True) or e.get("quad") is None:
            continue
        q = np.asarray(e["quad"], float)
        if "frame_id" in e:
            per_frame[e["frame_id"]] = q
        elif "video_id" in e:
            by_vid[e["video_id"]] = q
        else:
            by_sk[base_key(e["sk"])] = q
    if per_frame:
        return per_frame, "frame"
    if by_vid:
        return by_vid, "video"
    return by_sk, "session"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--human", default=HUMAN)
    ap.add_argument("--holdout", default="", help="留出场次（逗号分隔），只统计这些")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    labels = json.load(open(a.human, encoding="utf-8"))
    P, lvl = load_pred(a.pred)
    hold = {x.strip() for x in a.holdout.split(",") if x.strip()}
    rows, skipped = [], 0
    n_scope = 0
    vids_per_sk = {}
    for r in labels:
        vids_per_sk.setdefault(base_key(r["session_key"]), set()).add(r["video_id"])
    for r in labels:
        sk = base_key(r["session_key"])
        if hold and sk not in hold:
            continue
        n_scope += 1
        if lvl == "frame":
            q = P.get(r["frame_id"])
        elif lvl == "video":
            q = P.get(r["video_id"])
        else:
            q = P.get(sk)
            if q is not None and len(vids_per_sk.get(sk, ())) > 1:
                skipped += 1        # 同场次多段视频：跨视频比不成立，跳过
                q = None
        if q is None:
            continue
        pct, L, n = frame_err(q, r["lines"])
        if pct is None:
            continue
        rows.append(dict(frame_id=r["frame_id"], sk=sk, video_id=r["video_id"],
                         orig=r["orig_name"], pct=pct, side=L, n_pts=n,
                         holdout=(not hold) or (sk in hold)))
    if not rows:
        print("没有可比帧（预测格式 %s，留出 %s）" % (lvl, hold or "全部"))
        return
    pcts = np.array([r["pct"] for r in rows])
    print("== %s（预测粒度：%s；%d 帧 / %d 视频 / %d 场次）"
          % (a.tag or os.path.basename(a.pred), lvl, len(rows),
             len({r["video_id"] for r in rows}), len({r["sk"] for r in rows})))
    if skipped:
        print("   跳过 %d 帧：同场次有多段视频，跨视频比不成立（要帧级预测才能评）" % skipped)
    by = {}
    for r in rows:
        by.setdefault(r["sk"], []).append(r["pct"])
    for sk in sorted(by, key=lambda s: np.median(by[s])):
        p = np.array(by[sk])
        print("   %-30s %2d 帧  中位 %5.1f%%  ≤5%%: %d/%d"
              % (sk, len(p), np.median(p), int((p <= 5).sum()), len(p)))
    print("   出结果覆盖率：%d/%d 帧（%.0f%%）—— 没出结果的帧产品上要进人工兜底"
          % (len(rows), n_scope, 100.0 * len(rows) / max(n_scope, 1)))
    print("   全部：中位 %.1f%% 台长 | ≤3%%: %d/%d | ≤5%%: %d/%d | 均值 %.1f%%"
          % (np.median(pcts), int((pcts <= 3).sum()), len(pcts),
             int((pcts <= 5).sum()), len(pcts), pcts.mean()))
    verdict = "达标" if (np.median(pcts) <= 3 and (pcts <= 5).mean() >= 0.8) else "未达标"
    print("   判定：%s（门槛 中位≤3%% 且 ≥80%% 帧≤5%%）" % verdict)
    if a.out:
        json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("LINEEVAL_OK → %s" % a.out)


if __name__ == "__main__":
    main()
