# 人体 3D 识别（H 档）

输入一段普通手机拍的乒乓球视频，输出**带手部的 3D 骨架**：世界坐标系下每帧的关节坐标、手部 MANO 参数、球拍位姿，以及由骨架算出的关节角度与发力链。

## 技术栈（从视频到结果）

```
视频
 └─ GVHMR            人体骨架初值（SMPL 参数、相机系）
     └─ 接触约束/IK   脚踩地、骨长一致（H 档）
         └─ HaMeR + 时序模型   手部 MANO 参数（看不清的帧按时间插值）
             └─ 手性纠偏        左手/右手镜像判定（χ 判据 + 生物力学投票）
                 └─ 球拍刚体     握拍手网格 + 拍面法向
                     └─ 世界坐标  球台标定给尺度与朝向
                         └─ 指标   关节角、腕速、发力链、技术动作
```

关键设计：**看不清不等于猜**。手被身体挡住或出画时，不按"平时握姿"硬推，而是在前后可信观测帧之间按时间插值；每个阶段都输出可信度，供下游决定用不用。

## 目录

```
code/      83 个脚本
  hum40_*   人体主链（48 个）：GVHMR 批跑、IK/接触约束、腕角、网格导出、页面重建
  hand43_*  手部（7 个）：跟踪、先验、MANO 拟合、渲染
  hum45–53  球拍锁手、手部输入清洗、保极值 H、选人链路、新骨架、拍面规则
  lift3d.py / make_3d_player.py / skeleton_sequence.py：2D→3D 提升与 3D 查看页
models/
  MANO_RIGHT.pkl   右手 MANO 模板（内部复现用，见下方许可）
```

## 权重在哪（学校算力服务器，已经就位）

**不需要重新下载**：这些权重已经在 `ks2` 上，按下面的路径取。

| 权重 | 服务器路径 | 体积 |
|---|---|---|
| GVHMR | `/gemini/code/zoo/hum32/weights/gvhmr/gvhmr_siga24_release.ckpt` | 156 MB |
| HMR2（GVHMR 依赖） | `/gemini/code/zoo/hum32/weights/hmr2/epoch=10-step=25000.ckpt` | 2.6 GB |
| ViTPose（人体 2D） | `/gemini/code/zoo/hum32/weights/vitpose/vitpose-h-multi-coco.pth` | — |
| SMPL neutral | `/gemini/code/zoo/hum32/weights/body_models/smpl/SMPL_NEUTRAL.pkl` | 38 MB |
| HaMeR（手部） | `/gemini/code/zoo/hamer/_DATA/hamer_ckpts/checkpoints/hamer.ckpt` | 2.6 GB |
| HaMeR 用 ViTPose wholebody | `/gemini/code/zoo/hamer/_DATA/vitpose_ckpts/vitpose+_huge/wholebody.pth` | — |
| MANO 右手 | `/gemini/code/zoo/hamer/_DATA/data/mano/MANO_RIGHT.pkl` | 3.7 MB |
| SMPL-H（FlowHMR 用） | `/gemini/code/zoo/flowhmr/out/smplh_full.tar.xz` | — |
| FlowHMR | `/gemini/code/zoo/flowhmr/ckpts/flowhmr_latest/flowhmr_latest.ckpt` | 1.8 GB |

拉回本地（要先连校园网/VPN，账号见 `组员资料/算力服务器使用说明/`）：

```bash
mkdir -p weights
scp -P 30022 <用户名>@ks2.sufe.edu.cn:/gemini/code/zoo/hum32/weights/gvhmr/gvhmr_siga24_release.ckpt weights/
scp -P 30022 <用户名>@ks2.sufe.edu.cn:/gemini/code/zoo/hamer/_DATA/hamer_ckpts/checkpoints/hamer.ckpt weights/
```

### 许可

| 权重 | 说明 |
|---|---|
| `models/MANO_RIGHT.pkl` | MANO 是 MPI 版权作品，**原始许可禁止再分发**。仓库里这份只为本项目内部复现保留；外部使用者请到 <https://mano.is.tue.mpg.de/> 自行注册下载 |
| GVHMR / HaMeR / HMR2 / FlowHMR | 各自遵循原始仓库许可（研究用途）；权重不入仓库，只放在学校服务器 |
| SMPL / SMPL-H | MPI 许可，需自行注册；服务器上的是项目内部使用 |

## 怎么用

这些是**研究脚本**：路径常量写在脚本顶部，默认指向本项目的数据目录（`E:/pingpong_data`）。换机器要先改路径。

主链顺序（每步的 docstring 写了输入、输出、口径）：

| 顺序 | 脚本 | 产出 |
|---|---|---|
| 1 | `hum40_batch_g.py` / `hum40_batch_h.py` | GVHMR 骨架 npz（相机系关节） |
| 2 | `hum40_batch.py` / `hum40_batch_f.py` | 接触约束后的 H 档骨架（脚踩地、骨长一致） |
| 3 | `hum40_hamer_runner.py` → `hum40_hand_apply.py` | 手部 MANO 参数与时序校正 |
| 4 | `hum40_hand_biomech.py` | 手性判定与生物力学纠偏 |
| 5 | `hum40_mesh_export.py` | 手/拍网格导出（`--align` 做三轴对齐） |
| 6 | `hum40_wrist_metrics.py` | 腕角、发力链指标 |
| 7 | `hum40_rebuild_page.py` | 生成可交互 3D 核对页 |

## 已知边界

- 只有 4/17 段视频的**下肢完整**（膝盖以上取景的段，踝点是由比例外推的，不能当测量值）。
- 绝对尺度依赖球台标定；球台不准，力矩/速度都会偏。
- 手部在被完全遮挡的帧上是插值，不是观测；结果里带 `state` 标记，区分观测/推测。
- 没有 GRF（地面反力），只有关节力矩，不能直接算冲击力。

## 输出格式

每段一个 npz：`joints_cam (T, J, 3)`（相机系，x 右 / y 下 / z 前）、`trans`、`betas`、手部 `mano` 参数、`state` 可信度标记。字段含义见 `hum40_batch.py` 顶部注释。
