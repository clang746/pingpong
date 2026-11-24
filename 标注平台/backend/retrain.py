#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动重训触发 —— 数据库攒够新数据就重训模型。

用户要求:"每次检测到数据库增加比较多的时候就进行模型更新"。

**触发条件不能只看条数。** 本项目最惨痛的教训是:
技术与拍摄场次共线时,标注再多也只是让模型更会认机位
(见 项目现状.md 第五节第 2 条:88.6% 的"突破"就是这么来的)。
所以触发条件是两个**同时**满足:
    ① 新增标注 ≥ MIN_NEW_LABELS
    ② 新增**独立拍摄场次** ≥ MIN_NEW_SESSIONS
只满足①不训 —— 那种"增长"不会让模型变好,只会浪费算力并制造虚假进步感。

重训后无条件记录:准确率、瞎猜基线、类别、当时的标注量与场次数。
**准确率必须和瞎猜基线一起存**,否则下次没人看得出 69.3% 其实低于基线 70.5%。

用法:
    python backend/retrain.py --check     # 只看够不够,不训
    python backend/retrain.py             # 够了就训
    python backend/retrain.py --force     # 不管够不够都训
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

import db as D

MIN_NEW_LABELS = 200      # 新增标注条数
MIN_NEW_SESSIONS = 2      # 新增独立拍摄场次数(关键,别只看条数)


def status(con):
    s = D.since_last_train(con)
    cov = D.coverage(con)
    return s, cov


def should_train(s):
    if s.get("first_run"):
        return (s["n_labels"] >= MIN_NEW_LABELS,
                f"首次训练:已有 {s['n_labels']} 条标注 / "
                f"{s['n_sessions']} 个场次(训练分组口径)")
    ok = (s["new_labels"] >= MIN_NEW_LABELS
          and s["new_sessions"] >= MIN_NEW_SESSIONS)
    return ok, (f"距上次训练({s.get('last_trained')})新增 "
                f"{s['new_labels']} 条标注 / {s['new_sessions']} 个新场次"
                f"(门槛 {MIN_NEW_LABELS} 条 且 {MIN_NEW_SESSIONS} 个场次;"
                f"这是**训练分组**的口径,和素材够不够的累计分钟是两回事)")


def report(con):
    s, cov = status(con)
    ok, why = should_train(s)
    print("=" * 70)
    print("重训触发检查")
    print("=" * 70)
    print(why)
    if not s.get("first_run") and s.get("last_acc") is not None:
        print(f"上次模型:跨视频准确率 {s['last_acc']*100:.1f}%")
    print("\n各技术覆盖(条数 / 累计分钟 —— 门槛看 db.TARGET_MINUTES):")
    if not cov:
        print("  (库里还没有技术标注)")
    for r in cov:
        flag = "" if r["minutes"] >= D.TARGET_MINUTES else \
            "   <= 素材还不到 %d 分钟,模型学不会" % D.TARGET_MINUTES
        print(f"  {r['tech']:<14}{r['n']:>5} 条 / {r['minutes']:.1f} 分钟{flag}")
    thin = [r for r in cov if r["minutes"] < D.TARGET_MINUTES]
    if thin:
        print(f"\n⚠️ {len(thin)} 个技术累计不到 {D.TARGET_MINUTES} 分钟。"
              "这些类哪怕条数再多,素材也撑不起一个能用的类。")
    print(f"\n结论:{'达到门槛,可以重训' if ok else '尚未达到门槛,不训'}")
    return ok


def do_train(con):
    """调用现有训练脚本,并把结果记进 model_runs。"""
    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "..", "analysis", "retrain_with_labels.py")
    print("\n开始重训...")
    r = subprocess.run([sys.executable, "-u", script, "--save"],
                       capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    print(out[-3000:])
    acc = chance = None
    classes = []
    for line in out.splitlines():
        if "跨视频准确率" in line and "新模型" in line:
            try:
                acc = float(line.split("跨视频准确率")[1].split("%")[0]) / 100
            except (IndexError, ValueError):
                pass
        if "永远猜最大类" in line:
            try:
                chance = float(line.split("=")[1].split("%")[0]) / 100
            except (IndexError, ValueError):
                pass
        if line.strip().startswith("类别:"):
            classes = [c.strip(" '[]") for c in
                       line.split("类别:")[1].split(",")]
    s = D.since_last_train(con)
    D.record_train(con, s["n_labels"], s["n_sessions"], classes,
                   acc, chance, note="auto")
    print("\n已记录本次训练:")
    print(f"  标注 {s['n_labels']} 条 / 处理过的视频场次 {s['n_sessions']} 个"
          "(model_runs 表的口径,训练分组仍按它)")
    if acc is not None and chance is not None:
        d = (acc - chance) * 100
        print(f"  准确率 {acc*100:.1f}%  瞎猜基线 {chance*100:.1f}%  "
              f"高出 {d:+.1f} 个点")
        if d <= 0:
            print("  ⚠️ **低于或等于瞎猜基线** —— 这个模型不该上线。"
                  "多半是某一类占比过高,或技术与场次共线。")
    else:
        print("  (没能从训练输出里解析出准确率,请看上面的完整日志)")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="自动重训触发")
    ap.add_argument("--check", action="store_true", help="只检查,不训练")
    ap.add_argument("--force", action="store_true", help="强制训练")
    args = ap.parse_args()
    con = D.init()
    ok = report(con)
    if args.check:
        return
    if ok or args.force:
        do_train(con)
    else:
        print("\n(未训练。加 --force 可强制训练)")


if __name__ == "__main__":
    main()
