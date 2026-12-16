# 球台识别

从一段乒乓球视频里找出球台：**四个台角、球网两个交点、台面掩膜**，并给出相机位姿与焦距。
球台是整个人体 3D 的坐标系来源——没有它就没有米制尺度和世界系。

## 目录

```
code/     174 个脚本，按前缀分三组
  tbl50_*   120 个：当前主线（六点热图 U-Net + 几何约束 + 版本化核对页）
  tbl44_*    46 个：矩形精配准、深度反解焦距、千问/SAM 路线
  tbl48_*    13 个：/edge 球台线标注台（软删 + 触发器保护）
  table_detect.py / table_label_loop.py / paths.py / video_io.py：旧入口与公共函数
models/   不放权重；运行前从 ks2 取 tbl50a_self3_best.pt（见“模型”）
```

## 模型

| 文件 | 训练时间 | 用途 |
|---|---|---|
| `tbl50a_self3_best.pt` | 2026-11-17 | **当前版本**（自训练 + 三轮自举），98,430,410 字节，sha256 `c2511fb681c3204de227567542cebfd3c85a1a7a078253004058b64f7f8cec05` |

权重**不随仓库分发**，放在学校服务器 ks2：`/srv/pingpong/data/models/tbl50a_self3_best.pt`（与训练输出 `/gemini/code/zoo/tbl50/out_self3/tbl50_unet34_best.pt` 为同一文件）。连校园网/VPN 后取到本地：

```bash
mkdir -p 球台识别/models
scp <用户名>@ks2:/srv/pingpong/data/models/tbl50a_self3_best.pt 球台识别/models/
```

- 结构：U-Net（resnet34 骨干），输出 **6 个关键点热图**：4 个台角 + 2 个网交点。
- 输入：单帧 RGB；输出：热图 → 亚像素角点 → 几何拟合（台面 2.74 m × 1.525 m 已知刚体）。
- 许可：自训权重，仅由项目组在服务器提供，不进 GitHub 仓库。
- 其余训练中间产物与早期版本在服务器 `/gemini/code/zoo/tbl50/out*/`，版本约定见[模型管理规范](../模型管理规范.md)。

## 训练在服务器（A40）

球台模型**不在本机训**，数据在服务器、GPU 任务持锁串行：

| 项 | 位置 / 命令 |
|---|---|
| 训练数据 | `/gemini/data-1/tbl50_kp/groups_*.json`（每个 group 是一段视频的帧与六点标注） |
| 训练脚本 | `tbl50_kptrain.py`（角点热图，当前主线）、`tbl50_train.py`（掩膜）、`tbl50_segtrain.py`（分割） |
| 环境 | `/gemini/code/envs/tbl36/bin/python`（torch + ultralytics） |
| 启动范例 | `/gemini/code/zoo/tbl50/tbl50_train9.sh`：`960×544`、σ=4、`--shape-w 5.0`、45 epoch、`--lock /gemini/code/zoo/gpu_big.lock --lock-wait 1200` |
| 输出 | `/gemini/code/zoo/tbl50/out_kp9/`（每轮 `*_best.pt` / `*_last.pt`）；当前发布权重由 `out_self3/tbl50_unet34_best.pt` 导出到 `/srv/pingpong/data/models/tbl50a_self3_best.pt` |
| 评估 | `/gemini/code/zoo/tbl50/compare061/`、`out*/` 的对比页 |

要点：

- 一块 A40、**没有 NVLink**，训练与推理一律串行，不开双 worker。
- 训练前先 `bash /gemini/code/who.sh` 看显卡锁被谁占着。
- 单轮完整训练的数小时量级；改口径（四角定义、σ、损失权重）时**一次只改一样**，否则指标差了分不清是谁造成的。

## 怎么用

这些是**研究脚本**，不是打包好的命令行工具：数据路径由环境变量 `PINGPONG_DATA` 指定（ks2 为 `/srv/pingpong/data`），或写在脚本顶部常量 / `--out` 参数里。换机器时先设好环境变量；运行前请先从 ks2 取回权重放到 `球台识别/models/tbl50a_self3_best.pt`。

常用入口：

| 脚本 | 干什么 |
|---|---|
| `tbl50_ident.py` | 单帧/单段：六点热图 → 四角 + 位姿 + 焦距，输出可信度（角点不确定度 % 台长） |
| `tbl50_corner_batch.py` | 批量出角点 |
| `tbl50_run.py` / `tbl50_segrun.py` | 整段视频跑分割 + 角点 |
| `tbl44_infer.py` | 给定粗定位做矩形精配准（白线级，0.1–1.5 px） |

每个脚本开头都有 docstring，写明输入、输出、口径和已知限制，**以那个为准**。

## 已知边界（实测，别当万能）

- **从零全自动**：8 条路线都试过，最好到 **7.2% 台长**，不够用；给定粗定位再精配准才能到白线级。
- **零样本底线**：YOLO-World + SAM2.1 + 矩形拟合，中位 **3.7% 台长**、≤5% 占 61%、覆盖 87/101 段。
- **检测置信度不可当门槛**：三档模型都只给 0.01–0.04。
- 球台被挡掉一半时，能"贴得好"但**定不住位姿**（雅可比接近奇异）——`tbl50_ident.py` 会把这个情况量化成不确定度。

## 数据

训练与验证用的球台标注在 `/edge` 标注台产生（`tbl48_*`），不入仓库。
