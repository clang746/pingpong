# 任务 059 · 整理现有GitHub仓库

> `clang746/pingpong` 根目录从 **11 份 Markdown 收到 2 份**：新增面向读者的 `README.md`，另外 10 份按用途 `git mv` 进 `docs/`（3 份仍在用）和 `docs/archive/`（7 份历史方案/调研/快照），**全部 R100、零内容改动**。从远端 `main` 基准 `06085cd` 开 `docs/059-repository-readme` 分支，提交 `9f214be`，已向 `main` 提 PR **[#7](https://github.com/clang746/pingpong/pull/7) 留待评审**。`main` 全程未动（推前推后都是 `06085cd`），`members` 分支和程序代码均只读未改。

## 本目录有什么

- `code/` 2 个脚本
- `out/` 无产物

## 怎么找完整资料

- 任务单与结论：项目内 `交接/任务单与结果/任务-059-*.md`（不进仓库）
- 原始数据：`PINGPONG_DATA/_wb_059/`（不在仓库里）

## 运行前提

`code/` 里的脚本默认从 `paths.py` 读数据根目录。设 `PINGPONG_DATA` 指向你自己的数据目录即可；不设时 Windows 用 `E:\pingpong_data`，Linux 用 `/srv/pingpong/data`。
脚本多为当时的一次性研究代码，路径常量、依赖与输入格式请先看文件头注释。
