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
code/      100 个脚本
  hum32_*   M2 阶段（17 个）：GVHMR 包装、片段切分、坐标换算、平滑
  hum40_*   人体主链（47 个）：批跑、IK/接触约束、腕角、网格导出、页面重建
  hand43_*  手部（4 个）：跟踪、先验、MANO 拟合、渲染
  hum45–53  球拍锁手、手部输入清洗、保极值 H、选人链路、拍面规则（26 个）
  lift3d.py / make_3d_player.py / skeleton_sequence.py：2D→3D 提升与 3D 查看页
models/   不放权重；MANO_RIGHT.pkl 从服务器或 MANO 官网获取后放这里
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
| `MANO_RIGHT.pkl` | MANO 是 MPI 版权作品，**原始许可禁止再分发**，不随仓库分发；请到 <https://mano.is.tue.mpg.de/> 自行注册下载，或从学校服务器 `/gemini/code/zoo/hamer/_DATA/data/mano/MANO_RIGHT.pkl` 取到 `人体3D识别/models/` |
| GVHMR / HaMeR / HMR2 / FlowHMR | 各自遵循原始仓库许可（研究用途）；权重不入仓库，只放在学校服务器 |
| SMPL / SMPL-H | MPI 许可，需自行注册；服务器上的是项目内部使用 |

## 怎么跑：本机 + 服务器分工

整条链**不是全在一台机器上跑**：3D 推理和手部推理在学校的 A40 上，IK、纠偏、指标、页面在本机（CPU）。分工和产物如下。

| # | 步骤 | 在哪 | 脚本 | 输入 → 输出 |
|---|---|---|---|---|
| 1 | GVHMR 出 3D | **服务器 GPU** | `hum32_batch.py` | 视频 → M2 npz（相机系 17 关节 + 焦距） |
| 2 | 手部推理（HaMeR） | **服务器 GPU** | `hum40_hamer_runner.py` | 手部裁图 → 21 点腕相对坐标 |
| 3 | 接触约束 / IK | 本机 CPU | `hum40_batch.py` | M2 → `B_hum40_*.npz`（H 档，脚踩地） |
| 4 | 手挂到腕上 | 本机 CPU | `hum40_hand_apply.py` | H + 21 点 → 带手的 npz |
| 5 | 手性纠偏 | 本机 CPU | `hum40_hand_biomech.py` | χ 判据 + 力学投票，修镜像手 |
| 6 | 手 / 拍网格 | 本机 CPU | `hum40_mesh_export.py --align` | 手网格、拍面法向 |
| 7 | 指标 | 本机 CPU | `hum40_wrist_metrics.py` | 腕角、发力链 csv |
| 8 | 出页面 | 本机 CPU | `hum40_rebuild_page.py` | 可交互 3D 核对页 |

### 0. 环境

| 在哪 | 用什么 |
|---|---|
| 本机（Windows） | `Pose2Sim` 环境：`C:/Users/<你>/Miniconda3/envs/Pose2Sim/python.exe`，只要 numpy / opencv / scipy，CPU 就够 |
| 服务器（GVHMR） | `/gemini/code/envs/hum32_gvhmr/bin/python`，仓库 `/gemini/code/zoo/hum32/repos/GVHMR` |
| 服务器（HaMeR） | `/gemini/code/envs/hamer/bin/python`，代码 `/gemini/code/zoo/hamer` |

服务器上每个 GPU 任务都必须持锁，且只有一块 A40、无 NVLink，**一律串行**：

```bash
source /gemini/code/zoo/hum32/env.sh          # 把 TMPDIR 指到 /gemini/code/zoo/hum32/tmp
flock -w 7200 /gemini/code/zoo/gpu_big.lock <python> -u <脚本>
```

### 1. 服务器：GVHMR 出 3D（M2）

```bash
cd /gemini/code/zoo/hum32
flock -w 7200 /gemini/code/zoo/gpu_big.lock \
  /gemini/code/envs/hum32_gvhmr/bin/python -u \
  /gemini/code/zoo/hum32/code/hum32_batch.py --clips 0 --limit 1 --tag try1
# 验证通了一次再跑全量：--tag v1
```

要点（`hum32_batch.py` 头部有完整说明）：

- **不改 GVHMR 仓库任何文件**：先把平台跟踪的人框写成 `preprocess/bbx.pt`，让官方预处理的 YOLO 跳过，避免锁错人。
- 焦距用球台四角 PnP 算出的值替换官方 `estimate_K()` 的随机值；主点固定。
- 不做渲染（渲染段会因 `SMPL_NEUTRAL.pkl` 崩，而且禁止看画面）。

产物：`_wb_032/npz/hum32_*.npz`，`method = M2_gvhmr_rtmw_kp2d_platform_box`，字段 `joints_cam (T,17,3)`、`kp2d`、`bbx_xyxy`、`settings`（含焦距来源）。

### 2. 服务器：HaMeR 出手部

```bash
cd /gemini/code/zoo/hamer
flock -w 7200 /gemini/code/zoo/gpu_big.lock \
  /gemini/code/envs/hamer/bin/python -u out/run_hamer.py \
  --crops /gemini/code/zoo/hamer/crops --out /gemini/code/zoo/hamer/hamer_out
```

- 左手会自动翻转输入、输出 x 乘 −1 还原；质量闸：手长 0.03–0.30 m 才算有效。
- 仓库里的 `hum40_hamer_runner.py` 就是这脚本的同源版本。

### 3–8. 本机：把骨架修对、挂上手、出页面

```bash
cd 人体3D识别/code
PY="C:/Users/<你>/Miniconda3/envs/Pose2Sim/python.exe"

$PY hum40_batch.py --limit 2        # 先两段看数字
$PY hum40_hand_apply.py
$PY hum40_hand_biomech.py
$PY hum40_mesh_export.py --align
$PY hum40_wrist_metrics.py
$PY hum40_rebuild_page.py
```

路径由环境变量 `PINGPONG_DATA` 指定（ks2 为 `/srv/pingpong/data`）；换机器先设它。

## 一条命令出 H 模型：`h_model.py`

从一段视频到带 MANO 手（hand 21 点 + mesh + h43 + 拍 + 腕角）并上服务器核对台，只走这一个顶层入口（阶段只对外叫「H 模型」）：

```bash
python h_model.py --video 86 --start 628 --end 848 --track 1
```

阶段顺序：`calib → motion → ground → body → hand → hand3d → racket → mesh → wrist → clip → page`，已完成自动跳过（`--force` 重做，`--stages a,b` 只跑几步，`--dry-run` 看计划）。
每段状态记在 `$PINGPONG_DATA/_wb_040/_h_model/<vNN_start_end>/state.json`。

- **标定 `table_pnp_solve.py`**：球台四角 + 已知台面 2.74×1.525 m 就能解出焦距和位姿（越靠下的边越近，镜头从上往下拍）。
  标注页 `/edge` 只需沿看得见的四条边拖线，**不用区分近边/远边、不用点球网**；程序按图像 y 自动认近/远，拖线两两求交得四角再解 PnP。
  来源优先级：`session_pnp_ext.json` 已有场次 → `table_calib` 人工四角 → `/edge` 拖线。
- **手部 `hum40_hamer.py --only <段>`**：单段 prepare/upload/pull/attach（单段 tar 用 `hamer_crops_only.tgz`，不覆盖全量 `hamer_crops.tgz`）。
- **mesh `hum40_mesh_export.py --pick/--server/--align --only <段>`**：单段写 `_mesh_manifest_pending.json`，不覆盖全量 manifest。
- 单段补算写旁边 CSV（`hand43_指标_one.csv` / `racket45_判定_only.csv`），不覆盖全量表。
- `ks2_page_add_items.py`：把新 H 条目并入服务器核对台 p032（只追加 items/videos，不整页重建）。
- **批量 `--batch <清单>`**：清单可以是 json（`{"items":{"151":{"track":0,"start":512,"end":704}}}`）或文本（每行 `video` 或 `video,track,start,end`，缺的自动选）；`--all-missing` 跑 `_H补齐清单_163.csv` 里还没做 H 的段。
  批量是**阶段优先**：选段（一次 ks2 `h_model_select.py`）→ 标定逐段 → 动作轨迹一次 ks2 启动（已有 npz 跳过）→ F 合集一次 → H 逐段 → 手部 prepare 全量打一个 tar / 一次 upload+run+tar pull+attach → 下游逐段 → 上页；断点续跑（已有产物自动跳过），失败段不阻塞其它段。
  台账 `$PINGPONG_DATA/_wb_040/_h_model/_ledger.json`；每段状态 `_h_model/<vNN_start_end>/state.json`。
- **自动选段选人 `h_model_select.py`**（ks2 上跑，pose 数据在 ks2）：平台口径 人高≥0.25、腕动≥0.30、跨度≥200 帧，另加校验 肩宽≥8px / 采样密度≥0.80 / 骨架覆盖≥0.80 / 帧数≥30（防止选到远处小人的碎片轨迹）；严格档没有候选才放宽到 人高 0.15 / 腕动 0.10。单段用 `h_model.py --select`。
- **片段视频必须与骨架逐帧同步（固定 30fps）**：`stage_clip` 按帧号逐帧切（第 k 帧 = 源帧 `start+k` = 骨架第 k 帧），620 宽、libx264；**不要用 `ffmpeg -ss/-t` 按时间切**（输出会沿用源视频帧率 60/50/25/24…，页面按 30fps 找视频帧，60fps 源会让骨架看起来像慢动作）。已有片段会先用 ffprobe 验证 30fps + 帧数=骨架帧数，不匹配自动重切；截断段只切有骨架的帧。
- `table_pnp_solve.py` 的两条拖线兜底（2026-12-22）：四边齐全但有一角出画 → 四线环序外推求交（extrap4）；只拍到台面一半、三条线（2 角 + 2 条延长边）→ 用夹角透视重建缺角（tri2corner，两角以上单解、一角多解；f 未知靠先验与「缺角出画」筛）。每帧优先级 quad4 → extrap4 → tri2corner。

## 已知边界

- 只有 4/17 段视频的**下肢完整**（膝盖以上取景的段，踝点是由比例外推的，不能当测量值）。
- 绝对尺度依赖球台标定；球台不准，力矩/速度都会偏。
- 手部在被完全遮挡的帧上是插值，不是观测；结果里带 `state` 标记，区分观测/推测。
- 没有 GRF（地面反力），只有关节力矩，不能直接算冲击力。

## 输出格式

每段一个 npz：`joints_cam (T, J, 3)`（相机系，x 右 / y 下 / z 前）、`trans`、`betas`、手部 `mano` 参数、`state` 可信度标记。字段含义见 `hum40_batch.py` 顶部注释。
