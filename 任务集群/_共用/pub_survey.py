#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 2 步调研表：公开乒乓数据集，一行一个。

只写核实过的东西；没核实的一律写「未核实」。来源链接留在 source 列。
2026-11-03 核实。
"""
import csv
import os
from paths import DATA_ROOT

OUT = DATA_ROOT + "/_wb_017\pub_datasets.csv"

COLS = ["名称", "论文链接", "下载页链接", "技术类别", "片段数", "总时长",
        "帧率", "分辨率", "机位", "自带骨架", "许可名称", "许可关键句",
        "获取方式", "总大小", "存放位置", "核实来源", "备注"]

ROWS = [
    dict(
        名称="T3Set",
        论文链接="https://doi.org/10.1145/3711896.3737407 (KDD'25)",
        下载页链接="https://zenodo.org/records/15516144",
        技术类别="topspin / push / block / attack / flick / short / pendulum（7 类，标注里不带正反手）",
        片段数="论文 8,655 拍；我们解析 387 个 round 目录得 8,773 拍（差 1.4%）",
        总时长="380 个多球训练 round，单 round 约 40–60 秒，合计约 5–6 小时",
        帧率="60 fps（服务器 cv2 实测）",
        分辨率="1920×1080（服务器 cv2 实测）",
        机位="训练馆固定机位，双机位（video/remote 远端主视角 + video/right 右侧）",
        自带骨架="有，33 点归一化骨架（pose/pose_full.json、aligned_downsampled.json），不是我们的 Halpe26",
        许可名称="CC BY-NC-SA 4.0",
        许可关键句="Zenodo 记录 metadata.license = cc-by-nc-sa-4.0；仓库 README 写明参与者已签署开放使用知情同意",
        获取方式="直接下载",
        总大小="27.96 GB（34 个分卷 zip，Zenodo 直链）",
        存放位置="Zenodo",
        核实来源="https://zenodo.org/api/records/15516144；https://github.com/jima-cs/t3set",
        备注="本次唯一真正下下来并转骨架的数据集。非商用许可，只能内部研究用。",
    ),
    dict(
        名称="TTStroke-21",
        论文链接="https://ceur-ws.org/Vol-3583/paper26.pdf (MediaEval 2022 Sport Task)",
        下载页链接="https://multimediaeval.github.io/editions/2022/tasks/sportsvideo",
        技术类别=("20 类 + 非挥拍：Serve Forehand Backspin / Serve Forehand Loop / Serve Forehand Sidespin / "
                  "Serve Forehand Topspin / Serve Backhand Spin / Serve Backhand Loop / Serve Backhand Sidespin / "
                  "Serve Backhand Topspin / Offensive Forehand Hit / Offensive Forehand Loop / Offensive Forehand Flip / "
                  "Offensive Backhand Hit / Offensive Backhand Loop / Offensive Backhand Flip / Defensive Forehand Push / "
                  "Defensive Forehand Block / Defensive Forehand Backspin / Defensive Backhand Push / "
                  "Defensive Backhand Block / Defensive Backhand Backspin"),
        片段数="分类子任务 1,155 段（>210,000 帧）；检测子任务 28 个视频、约 100 分钟",
        总时长="约 100 分钟（检测集）+ 1,155 个短片段",
        帧率="120 fps（检测子任务；分类片段帧率未核实）",
        分辨率="1920×1080",
        机位="GoPro 固定机位、球员居中的自然训练画面（非转播）",
        自带骨架="无（只有 XML 的起止帧 + 类别）",
        许可名称="MediaEval / 代尔夫特理工大学 使用协议（Special Conditions）",
        许可关键句=("\"this dataset is subject to a usage agreement ... The full and complete acceptance ... "
                    "is a mandatory prerequisite for the provision of the Images\"；还要求发表前给人脸打码、"
                    "并在指定日期前销毁数据"),
        获取方式="要申请（已记下、未申请）",
        总大小="46.1 GB",
        存放位置="MediaEval 官方（注册后给下载方式）",
        核实来源="https://ceur-ws.org/Vol-3583/paper26.pdf；https://multimediaeval.github.io/editions/2022/tasks/sportsvideo",
        备注="类名带正反手，是对我们最有用的一个；但必须本人签使用协议，未下。",
    ),
    dict(
        名称="P2ANet",
        论文链接="https://arxiv.org/abs/2207.12730 (ACM TOMM 2023)",
        下载页链接="https://github.com/Fred1991/P2ANET",
        技术类别=("14 类 = 7 种发球 + 7 种非发球；论文只在正文点名 Side Spin Serve / Side Spin / Neutral / "
                  "Drive / Control / Serve 六个，完整 14 类名单在 Figure 1（图片），未核实"),
        片段数="139,075 拍（论文 Table 1）",
        总时长="272 小时",
        帧率="未核实",
        分辨率="未核实",
        机位="比赛转播（broadcast TV），单目 RGB",
        自带骨架="无（逐拍类别 + 起止帧）",
        许可名称="仓库 MIT License；数据集本身许可未核实",
        许可关键句="README: \"This project is licensed under the MIT License.\"（指代码仓库，不代表数据）",
        获取方式="要申请（已记下、未申请）",
        总大小="未核实（272 小时转播视频，估计数百 GB）",
        存放位置="百度网盘，提取码要发邮件向作者申请（bj911125@outlook.com）",
        核实来源="https://github.com/Fred1991/P2ANET；https://arxiv.org/abs/2207.12730",
        备注="仓库已声明停止维护，网盘里是 archived 版本。转播机位和我们的固定机位差得最远。",
    ),
    dict(
        名称="OpenTTGames",
        论文链接="https://arxiv.org/abs/2004.09927 (TTNet, CVPRW 2020)",
        下载页链接="https://lab.osai.ai/",
        技术类别="没有挥拍类别。事件 3 类：ball bounce / net hit / empty event",
        片段数="4,271 个事件；5 个训练视频 + 7 个测试视频",
        总时长="训练视频 10–25 分钟不等，合计约 50 分钟",
        帧率="120 fps",
        分辨率="Full HD（1920×1080）",
        机位="工业相机固定机位拍比赛",
        自带骨架="无骨架；有人/球台/记分牌语义分割 mask + 球坐标",
        许可名称="CC BY-NC-SA 4.0",
        许可关键句="\"The OpenTTGames Dataset is licensed under a Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License\"",
        获取方式="直接下载",
        总大小="约 35 GB（5 个训练视频 5.6+10.8+4.6+3.9+4.5 GB，测试 7 个共约 6 GB）",
        存放位置="lab.osai.ai 直链；任务-016 负责下载到 /gemini/data-1/openttgames/",
        核实来源="https://lab.osai.ai/",
        备注="确认没有挥拍类别，按任务书不转骨架，只登记。",
    ),
    dict(
        名称="SPIN",
        论文链接="https://arxiv.org/abs/1912.06640",
        下载页链接="论文与 arXiv 页面均未给出下载地址",
        技术类别="没有挥拍类别；标注是球位置、人体姿态（15 点）、球的旋转（no spin / light topspin / heavy topspin）",
        片段数="未核实（按帧标注）",
        总时长="训练 53 小时 + 测试 1 小时",
        帧率="150 fps",
        分辨率="1024×1280（双目）",
        机位="双目高速相机，侧上方俯拍",
        自带骨架="有人体姿态标注（15 点）",
        许可名称="未核实（论文未写）",
        许可关键句="论文只写 \"We offer the dataset to the vision research community\"，无许可条款",
        获取方式="下不到（论文和 arXiv 页面都没有下载链接或许可）",
        总大小="未核实（54 小时双目高清）",
        存放位置="未核实",
        核实来源="https://ar5iv.labs.arxiv.org/html/1912.06640",
        备注="没有挥拍类别，即使能下也不能直接用。",
    ),
    dict(
        名称="BNDSTT (HuggingFace)",
        论文链接="未核实",
        下载页链接="https://huggingface.co/datasets/J0LE/BNDSTT",
        技术类别="未核实",
        片段数="未核实",
        总时长="未核实",
        帧率="未核实",
        分辨率="未核实",
        机位="未核实（看名称是转播类）",
        自带骨架="未核实",
        许可名称="未核实",
        许可关键句="页面要求登录并同意条款后才能下载（gated）",
        获取方式="要申请（已记下、未申请）",
        总大小="未核实",
        存放位置="HuggingFace（gated）",
        核实来源="https://huggingface.co/datasets/J0LE/BNDSTT",
        备注="要注册账号 + 勾同意，按规矩只登记。",
    ),
]


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(ROWS)
    print(f"{len(ROWS)} 个数据集 → {OUT}")


if __name__ == "__main__":
    main()
