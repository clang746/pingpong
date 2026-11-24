#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
不可用素材名单 —— 全项目唯一权威,所有采数脚本都必须过一遍这里。

为什么要单独一份:
    素材本身有问题的视频(不是代码 bug),如果只在某一个脚本里剔掉,
    其他脚本照样会把它捡回去,过一阵又"重新发现"一次同样的问题。
    集中在这里,并写清**为什么**,避免以后重新排查。

判定原则:
    只放"素材层面根本不可用"的,不放"结果不好看"的。
    每条必须写明依据(用户告知 / 实测数据),以及影响面。
"""

# 视频名(分析目录名)或前缀 → 排除原因
EXCLUDED = {
    # 用户 2026-08-30 告知:这几段是**移动机位**,摄像机一直在动、不断切换视角。
    # 后果比"跟错人"更根本:
    #   ① 画面里被追踪的人本来就在变,不是姿态算法的错
    #   ② 单机位 2D 角度的全部前提是"同一机位",移动机位下逐帧角度不可比
    #   ③ 跟踪体检也把它们标为"严重"(wide__003 跳变 10 次、最大 14.3 躯干长),
    #      与用户的说法互相印证
    # 影响:正手弧圈的标注从 20 拍/6 段掉到 4 拍/3 段,跌破训练门槛。
    # 这是诚实的损失 —— 那 16 拍本来就是从移动机位算出来的,留着只会污染基准。
    "school_team__wide": "移动机位(摄像机不断切换视角),单机位2D前提不成立",
}


def is_excluded(video_name):
    """这个视频是不是不可用素材。前缀匹配,便于覆盖整个系列。"""
    n = str(video_name)
    for key in EXCLUDED:
        if n == key or n.startswith(key):
            return True
    return False


def reason(video_name):
    n = str(video_name)
    for key, why in EXCLUDED.items():
        if n == key or n.startswith(key):
            return why
    return None


def filter_names(names):
    """→ (保留的, 被剔除的[(名字, 原因)])。"""
    keep, drop = [], []
    for n in names:
        r = reason(n)
        (drop.append((n, r)) if r else keep.append(n))
    return keep, drop


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print("不可用素材名单")
    print("=" * 60)
    for k, v in EXCLUDED.items():
        print(f"  {k}")
        print(f"      {v}")
    print("\n所有采数脚本(训练/基准/对照/标注工具)都会跳过这些。")
