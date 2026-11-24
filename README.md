# 乒乓球动作识别

用手机拍摄的乒乓球视频，重建**带手部的 3D 人体骨架**、识别**球台**，并给出关节角度与技术动作判断。

仓库按功能分成五个模块，每个模块自带 `README.md`，互相独立、可按需取用。

## 仓库结构

| 模块 | 内容 | 适合谁看 |
|---|---|---|
| [`人体3D识别/`](人体3D识别/README.md) | H 档技术栈：GVHMR → IK → 手（MANO）→ 算法纠偏 → 带手 3D 骨架，输入一段空白视频即可出结果 | 做人体姿态、动作分析的人 |
| [`球台识别/`](球台识别/README.md) | 球台自动识别全部代码 + 最新训练模型（U-Net 系，六点热图） | 做目标检测、场地标定的人 |
| [`标注平台/`](标注平台/README.md) | pingponglable.xyz 平台后端 + 全部网页（上传、质检、标注台、成长记录） | 需要标注工具、数据管理的人 |
| [`任务集群/`](任务集群/README.md) | 每个任务（032–061）的源码与关键产物，一个任务一个目录 | 想知道"某件事当时怎么做的" |
| [`组员资料/`](组员资料/README.md) | 四个方向规范、GitHub 协作说明、算力服务器使用、参考代码 | 新加入的组员，先读这里 |

## 一句话原理

单目视频 → 人体骨架（GVHMR，SMPL/MANO 参数）→ 手部（HaMeR + 时序模型）→ 接触约束（脚不穿地）→ 世界坐标（球台标定给尺度）→ 关节角度/发力指标 → 技术动作判断。

球台识别是前提：没有球台就没有相机标定和世界坐标系，人体的尺度、深度、朝向都定不准。

## 快速开始

仓库里是**研究脚本**，不是打包好的命令行工具：数据路径写在脚本顶部常量或 `--out` 参数里，默认指向本项目的数据目录（`E:/pingpong_data`）。换机器先改路径。

### 1. 人体 3D（从一段视频出带手的骨架）

```bash
cd 人体3D识别/code
python hum40_batch_g.py --limit 1      # 先跑一段，确认环境与路径通
```

完整七步（骨架 → 接触约束 → 手 → 手性纠偏 → 网格 → 指标 → 核对页）见 [`人体3D识别/README.md`](人体3D识别/README.md)，每步脚本开头的 docstring 写了输入输出和口径。

### 2. 球台识别（出一段视频的球台四角）

```bash
cd 球台识别/code
python tbl50_ident.py                  # 单段：六点热图 → 四角 + 位姿 + 焦距
```

批量与分割入口见 [`球台识别/README.md`](球台识别/README.md)。

### 3. 标注平台（本地起服务）

```bash
cd 标注平台
python -m pip install fastapi uvicorn
python backend/server.py               # http://127.0.0.1:8620
```

## 数据目录配置（所有模块统一）

整个仓库只有一个数据根目录开关：`PINGPONG_DATA`。所有模块的 `paths.py` 都读它；不设时 Windows 退回 `E:\pingpong_data`，Linux 退回 `/srv/pingpong/data`。

```bash
# Linux 服务器 / 组员自己的机器
export PINGPONG_DATA=/srv/pingpong/data

# Windows 开发机（不设也可以，默认值就是它）
set PINGPONG_DATA=E:\pingpong_data
```

数据目录的约定结构：`_wb_0XX/`（各任务产物）、`platform/`（标注平台的数据库与上传视频）、`reference_analysis/`。脚本里不再有写死的开发机路径；`PINGPONG_DB`、`PINGPONG_UPLOADS` 可单独覆盖标注平台的库和上传目录。

换机器或改完代码后跑一次自检（不需要 GPU 和权重，秒级）：

```bash
python verify_repo.py            # 路径 / 结构 / 配置；退出码 0 = 全过
python verify_repo.py --deep     # 再查一次 torch/CUDA 是否可用
```

## 数据与权重

- **视频不进仓库**。训练用的 244 段视频（4.5 GB）在学校算力平台 `/gemini/data-1/videos`，清单见同目录 `清单.csv`。
- **人体权重已在服务器上，不用重新下载**：GVHMR、HMR2、ViTPose、HaMeR、SMPL、SMPL-H、FlowHMR 的完整路径见 [`人体3D识别/README.md`](人体3D识别/README.md#权重在哪学校算力服务器已经就位)。
- **MANO / SMPL 系列有许可证限制**（MPI 版权）。仓库里只放 `人体3D识别/models/MANO_RIGHT.pkl` 供内部复现，外部使用者请自行到 [MANO 官网](https://mano.is.tue.mpg.de/) 注册下载。
- 球台模型是自训权重，随仓库发布，同类**只留最新版**（旧版从工作树删、历史可追溯），详见[模型管理规范](模型管理规范.md)；训练中间权重在服务器 `/gemini/code/zoo/tbl50/`。

## 引用

```bibtex
@misc{pingpong2026,
  title  = {PingPong Action Analysis: monocular 3D human and table reconstruction},
  author = {PingPong Lab},
  year   = {2026},
  note   = {https://github.com/clang746/pingpong}
}
```

## 约定

- 一个功能一个模块，模块之间只通过目录入口引用；不把不相干的东西塞进同一目录。
- 只放最新版本：同类新版本合入时，旧版本在同一次提交里删除，历史由 git 记录。
- 不放个人机器路径、凭据、数据库、视频。

## 许可

本仓库为**项目组内部私有**资料，仅限组内本项目使用，不得对外发布或用于项目外用途，详见 [LICENSE](LICENSE)。第三方模型（GVHMR、HaMeR、MANO、SMPL 等）遵循各自原始许可，权重不在仓库里，见 [NOTICE.md](NOTICE.md)。版本变化见 [CHANGELOG.md](CHANGELOG.md)。
