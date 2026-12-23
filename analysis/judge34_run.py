#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-034 第 8 步：统一入口。换页面只换配置，不换代码。

用法：
    python analysis/judge34_run.py --config analysis/judge34_cfg_pose025.json --step agree

五个步骤：
    render   把考题画面画成统一样式（含错题版本）
    vlm      看图模型判（要 --model-path，且必须套共用锁）
    teacher  大骨架模型当老师
    agree    和用户对答案，出一致率
    fill     放行的替用户填，其余做成一页待复核

换页面的规矩：**每一页都要重新拿用户判过的帧考一遍**。
这次（pose025）的放行结论不能挪到 032 的 3D 判断或 033 的球拍判断上。
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# 每个 step 用哪个脚本；参数顺序由脚本自己的 argparse 决定
SCRIPTS = {
    "render": "judge34_render.py",
    "vlm": "judge34_vlm.py",
    "teacher": "judge34_teacher.py",
    "agree": "judge34_agree.py",
    "fill": "judge34_fill.py",
}

REQUIRED = {
    "render": ["frames_csv", "videos_root"],
    "vlm": ["frames_csv", "videos_root"],
    "teacher": ["frames_csv", "anchor_npz"],
    "agree": ["frames_csv"],
    "fill": ["frames_csv"],
}


def die(msg):
    print("[judge34_run] %s" % msg, file=sys.stderr)
    return 2


def check(cfg, step):
    """配置读不读得动、缺什么文件 —— 好好报错，不崩。"""
    if not isinstance(cfg, dict):
        return "配置不是 JSON 对象"
    inp = cfg.get("inputs") or {}
    for k in REQUIRED.get(step, []):
        if k not in inp:
            return "配置里缺 inputs.%s（%s 步要用）" % (k, step)
        p = inp[k]
        if isinstance(p, str) and not os.path.exists(p):
            return "inputs.%s 指向的文件不存在：%s（%s 步要用）" % (k, p, step)
    if step == "vlm":
        mp = inp.get("model_path") or os.environ.get("JUDGE34_MODEL", "")
        if not mp:
            return "跑 vlm 要给 inputs.model_path（或环境变量 JUDGE34_MODEL）"
        if not os.path.isdir(mp):
            return "模型目录不存在：%s" % mp
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", required=True, choices=sorted(SCRIPTS) + ["list"])
    ap.add_argument("--dry-run", action="store_true", help="只检查配置和文件，不真跑")
    ap.add_argument("rest", nargs=argparse.REMAINDER,
                    help="余下参数原样传给子脚本，例如 -- --model-path /x --level 0.25")
    args = ap.parse_args()

    if args.step == "list":
        print(json.dumps({"steps": sorted(SCRIPTS)}, ensure_ascii=False))
        return 0

    if not os.path.isfile(args.config):
        return die("配置文件不存在：%s" % args.config)
    try:
        cfg = json.load(open(args.config, encoding="utf-8"))
    except Exception as e:
        return die("配置文件读不动（不是合法 JSON）：%s" % e)

    print("[judge34_run] 配置：%s" % args.config)
    print("[judge34_run] status：%s" % cfg.get("status", "（没写）"))
    bad = check(cfg, args.step)
    if bad:
        return die("%s 步不能跑：%s" % (args.step, bad))
    if args.dry_run:
        print("[judge34_run] 干跑通过：%s 步要的文件都在" % args.step)
        return 0

    script = os.path.join(HERE, SCRIPTS[args.step])
    if not os.path.isfile(script):
        return die("子脚本不存在：%s" % script)

    rest = list(args.rest)
    if rest and rest[0] == "--":
        rest = rest[1:]
    # 配置里可以预置这一步的参数，路径里的 {out} / {work} 自动替换
    preset = ((cfg.get("run") or {}).get(args.step) or {}).get("args") or []
    outdir = (cfg.get("outputs") or {}).get("dir", "")
    workdir = os.path.dirname((cfg.get("inputs") or {}).get("frames_csv", "")) or ""
    preset = [x.replace("{out}", outdir).replace("{work}", workdir) for x in preset]
    rest = preset + rest
    cmd = [sys.executable, script] + rest
    print("[judge34_run] 执行：%s" % " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
