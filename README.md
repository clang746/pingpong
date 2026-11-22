# 乒乓球动作识别

用手机拍摄的乒乓球视频，重建人体骨架、算关节角度，再判断技术动作是否规范。
仓库里是一套已经跑通的**采集 → 质检 → 骨架 → 标注 → 入库 → 重训**流程，以及支撑它的后端服务和网页。

> **先说清现状**（数字都在 [`docs/项目现状.md`](docs/项目现状.md)，2026-08-30 重测）：
> 平台全链路实测通过（上传、质检修拒、骨架处理、标注写入读回、重训触发都能跑）；
> **但技术识别还不准**——跨视频 69.3%，瞎猜基线 70.5%，实际退化成「几乎都判反手推挡」；
> 规范性判定尚未成立。所以这里的一套流程能跑、能产数据，**不等于能替教练下结论**。

---

## 这里有什么

| 目录 | 是什么 | 从哪进 |
|---|---|---|
| `backend/` | 平台后端（FastAPI + SQLite）：上传、质检、鉴权、标注入库、处理队列、重训 | `backend/server.py`、`backend/worker.py` |
| `webapp/` | 所有网页：首页、上传、标注台、成长记录、球台、账号、管理 | 平台起后浏览器访问 |
| `analysis/` | 分析与训练脚本：骨架、关节角度、剪辑、找球、落点、技术分类、回归测试 | 各脚本头部注释写了用法 |
| `platform/` | 小程序对接文档 | `platform/小程序对接文档.md` |
| `docs/` | 读者文档（SOP、参考库收集指南、开发记录） | 见下面「文档在哪」 |
| `_已废弃/` | 已停用的代码，只作追溯，**不维护、不要 import** | — |
| 根目录 `*.bat` | 一键入口，双击即用（Windows） | 见下表 |

数据（视频、数据库、模型权重）**不在仓库里**，`.gitignore` 已经挡住视频、db、权重。

---

## 跑起来

**前提**（三条，缺一条就起不来）：

1. **Windows + Python 环境**。批处理里写死了一个本机 conda 环境的 python 路径，换机器要改 `启动平台.bat` 里的 `set PY=` 那一行；`检查重训.bat` 等几个脚本里也是同一路径，一起改。
2. **数据目录**。默认 `E:\pingpong_data`，可用环境变量 `PINGPONG_DATA` 指到别处。没有这个目录，界面能打开，但处理队列没有素材可跑，历史列表也是空的。
3. **端口 8620**（平台）未被占用。服务默认监听 `0.0.0.0`，同一局域网内的手机把 `127.0.0.1` 换成本机 IP 也能访问。

**一键入口（双击）**：

| 双击这个 | 干什么 |
|---|---|
| `启动平台.bat` | **最常用**：起处理队列（`worker.py --watch`）+ 后端（`server.py`），并打开浏览器 http://127.0.0.1:8620 |
| `启动后端服务.bat` | 小程序用的另一个 API（`webapp/api_server.py`，uvicorn，端口 8600），和平台不是同一个服务 |
| `check.bat` | 只读体检：`status.py` 看系统状态 + `ssh_check.py` 查服务器连通性，跑多少次都不会改东西 |
| `跟踪体检.bat` | 批量检查骨架有没有跟错人 |
| `生成骨架视频.bat` | 把骨架画回视频，人工核对 |
| `验证标注.bat` | 检验标注能不能分开「规范 / 不规范」 |
| `素材盘点.bat` | 老素材用了多少、卡在哪一关 |
| `补跑轨迹坐标.bat` | 给老视频补关键点（约 14 小时，可续跑） |
| `落点分析.bat` / `标定球台.bat` | 落点检测、球台四角标定 |
| `检查重训.bat` | 看数据攒够没有，够了就重训 |
| `账号后路.bat` | 网页登录不进去时，用命令行管账号 |

**命令行**：

```bash
python backend/server.py        # 平台后端，默认 http://127.0.0.1:8620
                                # PINGPONG_HOST / PINGPONG_PORT / PINGPONG_DATA 可覆盖
python status.py                # 只读：后台任务、标注平台、机器资源、待办
```

平台起来后的页面：`/` 首页、`/upload` 上传、`/label` 标注台、`/growth` 成长记录、
`/table` 球台、`/myvideo` 我的视频、`/account` 账号、`/admin` 管理。

---

## 组员：去 `members` 分支，不在 `main`

组员的任务包单独放在 **`members`** 分支：规范、四个方向的工作目录、参考代码、参考资料、算力服务器教程。
它和 `main` **没有共同历史**，不要混着用。

- `members` 分支：<https://github.com/clang746/pingpong/tree/members>
- 任务包入口：`README.md`（[链接](https://github.com/clang746/pingpong/blob/members/README.md)）
- 协作规矩：`GitHub协作使用说明.md`（[链接](https://github.com/clang746/pingpong/blob/members/GitHub%E5%8D%8F%E4%BD%9C%E4%BD%BF%E7%94%A8%E8%AF%B4%E6%98%8E.md)）
- 四个方向与验收标准：`组员四个方向规范.md`（[链接](https://github.com/clang746/pingpong/blob/members/%E7%BB%84%E5%91%98%E5%9B%9B%E4%B8%AA%E6%96%B9%E5%90%91%E8%A7%84%E8%8C%83.md)）

克隆（**一定要带分支参数**，否则拉到的是主线）：

```bash
git clone -b members --single-branch https://github.com/clang746/pingpong.git
```

组员的提交流程：**从 `members` 开任务分支 → 提 PR 回 `members`**。

```bash
git checkout -b feature/d2-ball-contact      # d1 / d2 / d3 / d4 对应四个方向
git add directions/d2_ball_contact/src/xxx.py  # 只 add 自己目录下的具体文件
git commit -m "feat: 一句话说明改了什么"
git push -u origin feature/d2-ball-contact
# 然后到 GitHub 网页提 Pull Request，base 选 members
```

不要直接 push 到 `members`，也不要动 `main`。

---

## 改主线代码的规矩

- **永远不要 `git add -A`**，只 add 具体文件 —— 会卷走别人未提交的工作。
- **改动走分支 + PR**，不在 `main` 上直接改。
- 动了写库的代码（`backend/db.py`、`server.py`、标注台、任何脚本）之后必须跑
  `python backend/label_guard.py <改动前的备份>`，有 ✗ 不许收工。
- 平台怎么改，都**不能删掉组员的标注成果**：硬删标注、改写已存标注、删有标注的视频，
  都会被库里的触发器直接拒绝（见 `CLAUDE.md`）。
- 改剪辑判据要同步更新 `docs/项目现状.md` 的「判据变更全表」，并跑 `python analysis/clip_regression.py --quick`。

---

## 文档在哪

读者文档都收进了 `docs/`，历史方案和阶段记录收进 `docs/archive/`，**原文未改、文件名未改**。

| 位置 | 是什么 | 时效 |
|---|---|---|
| [`docs/项目现状.md`](docs/项目现状.md) | 开发记录、踩坑、试过并被否掉的做法、判据变更全表 | **活文档**，仍在更新 |
| [`docs/拍摄操作规程SOP.md`](docs/拍摄操作规程SOP.md) | 多机位采集的出发前检查单、标定与同步步骤、作废原因 | 现行操作规范 |
| [`docs/标准动作参考库-收集指南.md`](docs/标准动作参考库-收集指南.md) | 参考库的目录结构与收集要求 | 现行 |
| [`docs/archive/项目方案.md`](docs/archive/项目方案.md) | 2026-07-10 的方案定稿 v3，后续实现的出发点 | 历史：方向已按 `项目现状.md` 演过 |
| [`docs/archive/待办队列.md`](docs/archive/待办队列.md) | 2026-08-09 月的执行队列 | 历史：多数已完成或失效，别再照着做 |
| [`docs/archive/视频清单.md`](docs/archive/视频清单.md) | 2026-09-01 的素材清单快照（97 段） | 历史快照：现状以平台库为准 |
| [`docs/archive/规划-界面视觉升级.md`](docs/archive/规划-界面视觉升级.md) | 2026-09-24 的界面升级规划，当时未开工 | 历史 |
| [`docs/archive/规划-外观盘点.md`](docs/archive/规划-外观盘点.md) | 视觉升级第一阶段的配色/字号盘点 | 历史盘点记录 |
| [`docs/archive/调研-IMU选型.md`](docs/archive/调研-IMU选型.md) | 测力 IMU 的选型调研（结论：先不买） | 历史结论 |
| [`docs/archive/调研-动作角度文献.md`](docs/archive/调研-动作角度文献.md) | 关节角度的文献值，只能当起点、必须校准 | 历史参考 |

根目录只留 `README.md`（本文件）和 `CLAUDE.md`（开工必读的协作约定）。
其余固定入口按用途留在根目录：上面那些 `.bat`、`status.py`、`ssh_check.py`、`urls.txt`
（`backend/import_accept.py --file urls.txt` 要读它）。

**旧文件名对照**（代码注释、旧文档里提到老名字时，按这张表找）：

| 旧名字（原来在根目录） | 现在的位置 |
|---|---|
| `项目现状.md` | `docs/项目现状.md` |
| `拍摄操作规程SOP.md` | `docs/拍摄操作规程SOP.md` |
| `标准动作参考库-收集指南.md` | `docs/标准动作参考库-收集指南.md` |
| `项目方案.md` | `docs/archive/项目方案.md` |
| `待办队列.md` | `docs/archive/待办队列.md` |
| `视频清单.md` | `docs/archive/视频清单.md` |
| `规划-界面视觉升级.md` | `docs/archive/规划-界面视觉升级.md` |
| `规划-外观盘点.md` | `docs/archive/规划-外观盘点.md` |
| `调研-IMU选型.md` | `docs/archive/调研-IMU选型.md` |
| `调研-动作角度文献.md` | `docs/archive/调研-动作角度文献.md` |

---

仓库：<https://github.com/clang746/pingpong>（私有，仅受邀成员可见）
