#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-016：从 TrackNetV3 的 TensorBoard 事件文件里读每轮训练/验证读数。

train.py 每轮只打印 runtime，val_loss/accuracy 只写进 TB：
  - add_scalars("TrackNet_Loss/WBCE", {'train':..,'val':..}) → 子目录 *_train / *_val
  - add_scalar("TrackNet_Metric/Accurcy"(上游拼写就是这样)/...) → 根事件文件
任务单要求「每个 epoch 的验证损失要往下走」，这个读数器免改上游。

用法（服务器上）：

    python ballnet_tb_read.py --logdir /gemini/code/ballnet_016/exp016/logs
"""

import argparse
import glob
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", required=True)
    args = ap.parse_args()

    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    # rows[step][列名] = 值
    rows = {}
    for ev in glob.glob(os.path.join(args.logdir, "**", "events.out.tfevents.*"),
                        recursive=True):
        sub = os.path.relpath(os.path.dirname(ev), args.logdir)
        acc = EventAccumulator(os.path.dirname(ev))
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            for s in acc.Scalars(tag):
                col = None
                if "Loss" in tag or "loss" in tag:
                    col = "train_loss" if sub.endswith("_train") else "val_loss"
                elif "ccur" in tag:          # Accurcy / accuracy，容忍上游拼写
                    col = "accuracy"
                elif "recis" in tag:
                    col = "precision"
                elif "ecall" in tag:
                    col = "recall"
                elif "f1" in tag.lower():
                    col = "f1"
                if col:
                    rows.setdefault(s.step, {})[col] = s.value

    if not rows:
        print("没有读到任何标量；logdir 对吗？")
        return 1

    cols = ["train_loss", "val_loss", "accuracy", "precision", "recall", "f1"]
    print("%-6s" % "epoch" + "".join("%-12s" % c for c in cols))
    for step in sorted(rows):
        r = rows[step]
        line = "%-6d" % step
        for c in cols:
            v = r.get(c)
            line += "%-12.5f" % v if isinstance(v, float) else "%-12s" % "-"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
