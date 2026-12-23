#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-022：整包下完后出全量片段表并送上服务器。

复用 017 的 pub_parse.py（不改它）：387 个 round 的 aligned_downsampled.json 都在
本机（017 已取），展开成全部 8773 拍的片段表；fps 用 017 实测的常数 60/1920x1080
（55 个样本视频全部 60.0fps，见任务-017-结果.md 第 4 步）。生成后 scp 到
服务器 /gemini/code/pub022/seg_full.csv，给 pub_pose.py 补齐用。

用法：
    python analysis/pub2_fullseg.py
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WB = r"E:\pingpong_data\_wb_022"
DL17 = r"E:\pingpong_data\_wb_017\_dl"          # 017 留下的标注与中央目录（只读）
SEG_OUT = os.path.join(WB, "pub_segments_full.csv")
REMOTE_DIR = "/gemini/code/pub022"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="顺带 scp 到服务器")
    a = ap.parse_args()

    seg = os.path.join(HERE, "pub_parse.py")
    cmd = [sys.executable, seg,
           "--t3set", os.path.join(DL17, "t3set"),
           "--cd", os.path.join(DL17, "cd.json"),
           "--out", SEG_OUT]
    print(" ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit("pub_parse 失败")
    if not os.path.exists(SEG_OUT):
        sys.exit("片段表没生成")

    if a.upload:
        subprocess.run(["ssh", "-o", "BatchMode=yes", "ks2", f"mkdir -p {REMOTE_DIR}"], check=True)
        r = subprocess.run(["scp", "-O", "-o", "BatchMode=yes", SEG_OUT,
                            f"ks2:{REMOTE_DIR}/seg_full.csv"], capture_output=True)
        if r.returncode != 0:
            sys.exit(f"scp 失败: {r.stderr.decode('utf-8', 'replace')[:200]}")
        print("已上传 → ks2:%s/seg_full.csv" % REMOTE_DIR)


if __name__ == "__main__":
    main()
