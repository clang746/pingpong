# 任务 025 · 火柴人现在准不准

> 三个模型（现用 balanced、performance、wholebody）在 83 张难画面上都跑通了，并排对比网页已生成；

## 本目录有什么

- `code/` 3 个脚本
- `out/` 25 个小产物（表、图、配置；单个 ≤1 MB）

## 怎么找完整资料

- 任务单与结论：项目内 `交接/任务单与结果/任务-025-*.md`（不进仓库）
- 原始数据：`PINGPONG_DATA/_wb_025/`（不在仓库里）

## 运行前提

`code/` 里的脚本默认从 `paths.py` 读数据根目录。设 `PINGPONG_DATA` 指向你自己的数据目录即可；不设时 Windows 用 `E:\pingpong_data`，Linux 用 `/srv/pingpong/data`。
脚本多为当时的一次性研究代码，路径常量、依赖与输入格式请先看文件头注释。
