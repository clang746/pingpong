# 参考代码说明

这里是负责人项目里和「找球」有关的代码副本，主要给**方向二（球轨迹与击球帧）**参考，方向一也可以借用 `video_io.py`。

## 方向一专用：d1 正式 CPU 分析入口（2026-11-30 新增）

**07 联验的正式入口和前置信号工具已就位**，全部经 ks2 服务器 CPU 实跑验证：

- `analyze_reference_video.py` + `video_io.py` + `paths.py` —— 平台同源 2D 轨迹入口
- `multi_person.py` `check_tracking.py` —— 多人跟踪与轨迹体检
- `shot_split.py` `d1_pre_signals.py` —— 硬切点 + 四份前置信号一键提取
- `examples/` —— v53 / v74 / v94 的真实示例输出与完整说明

**先读 `examples/README.md`**（环境、依赖、模型位置、跑通命令、帧号约定、npz 坑）。

先说三件最要紧的事：

1. **只有 3 个文件能单独用**：`video_io.py`、`ball_tracker.py`、`ball_quality.py`（只限 `flight_quality` 那部分）。其余文件都依赖任务包里没有的模块、项目数据库或负责人电脑上的路径，**拷过去一跑就 ImportError**，只能读思路、按需要拷某个函数。
2. **找球的起点是 `/gemini/data-3`（找球基础）里的微调模型**（`exp016/TrackNet_best.pt`、`exp016/tracknet016.onnx`），不是这里的帧差法，也不是从零训练。这里的帧差法只当「老方法基线」用来对比。
3. **不要改这个目录。** 要用哪段，就拷到 `directions/<你的方向>/src/` 里再改，并在文件开头写一行来源（格式和《组员四个方向规范》第三节、第十一节的提示词一样）：
   `# 拷自 members 分支 参考代码/<文件名>（原项目 analysis/<文件名>）@ <提交号>`
   提交号是在仓库里运行 `git log -1 --format=%h -- 参考代码/<文件名>` 的输出，查不到就不写，不许编。只拷了某个函数的，在这行后面接着写函数名。

## 每个文件是什么

「原路径」是这个文件在负责人项目里的位置。任务包里同名的脱敏副本在 `项目资料/analysis/` 下面，两边内容基本一样（下表注明了不一样的地方）。

| 文件 | 原路径 | 是干什么的 | 能不能直接用 | 依赖了什么（任务包里有脱敏副本的写在括号里） |
|---|---|---|---|---|
| `video_io.py` | `analysis/video_io.py` | 统一的打开视频入口 `open_video`：手机竖拍的视频会自动转正 | **能** | 只要 `opencv-python` |
| `ball_tracker.py` | `analysis/ball_tracker.py` | 老方法本体：三帧差分找候选点（`detect_candidates`），再按重力挑轨迹（`track_ball`、`track_ball_segments`）；`--selftest` 用画出来的假球自检 | **能**，但看下面「坑」一节 | `video_io.py`、`numpy`、`opencv-python` |
| `ball_quality.py` | `analysis/ball_quality.py` | 重力自检：`flight_quality(csv, torso)` 量一段球轨迹服不服从重力，读数是 `n_win`、`up_frac`、`a_med`（a/躯干长，应接近 9.81）、`ok` | `segments`、`flight_quality` **能**；文件末尾的 `main()` 不能 | `main()` 要 `paths`、`growth_metrics`、`stroke_features`（都在 `项目资料/analysis/`） |
| `compare_to_reference.py` | `analysis/compare_to_reference.py` | 学员动作和示范动作比对；里面的 `find_contacts`（按手腕速度峰值找击球时刻）和 `read_angle_csv`（读骨架角度表）方向二用得上 | **不能整个 import**：文件顶上就 `from dtw_compare import ...` | `dtw_compare`（`项目资料/analysis/dtw_compare.py`）、`analyze_reference_video`（同目录）、`rtmlib`、`scipy` |
| `ballnet_old_baseline.py` | `analysis/ballnet_old_baseline.py` | 任务-016 第 1 步：在 9 个视频的前 60 秒重跑老方法基线；`track_chunked` 是分块读视频的写法 | **不能** | `growth_metrics`、`compare_to_reference`→`dtw_compare`（都在 `项目资料/analysis/`）、项目数据库 |
| `ballnet_infer.py` | `analysis/ballnet_infer.py` | 用 ONNX 跑 TrackNet：中位背景图、输入怎么拼、热力图怎么取点、时序集成权重。**跑 `tracknet016.onnx` 时，前后处理照这里的口径写** | **不能** | `gpu_lock`（`项目资料/backend/gpu_lock.py`，组员不需要它）、项目数据库、Windows 专用的 CUDA DLL 预加载（服务器 Linux 上删掉那段） |
| `ballnet_eval.py` | `analysis/ballnet_eval.py` | 新、旧、零样本三列对比：检出率、静止误检、两边一致率、`flight_quality` 四项，另出核对小图 | **不能** | `ball_quality.py`、项目数据库、`E:\` 路径 |
| `ballnet_landing.py` | `analysis/ballnet_landing.py` | 在 side__002 上复现 7 个落点 | **不能** | `ball_landing`、`table_detect`（都在 `项目资料/analysis/`）、`ball_tracker.py`、项目数据库（球台角点） |
| `ballnet_make_ttgames.py` | `analysis/ballnet_make_ttgames.py` | 把 OpenTTGames 转成 TrackNetV3 的训练格式（事件前 4 帧后 12 帧、每 4 帧取 1 帧） | 能跑，但**默认路径要改**：`--root` 改成 `/gemini/data-2`，`--out` 改成 `/gemini/code/` 下你自己的目录 | `numpy`、`opencv-python` |
| `ballnet_prune_data.py` | `analysis/ballnet_prune_data.py` | 剔除转换时没写完整的 rally 目录 | 能跑，`--data` 改成自己的目录 | 只用标准库 |
| `ballnet_patch_train.py` | `analysis/ballnet_patch_train.py` | 给 TrackNetV3 的 `train.py` 打「从已有权重起步」的补丁（`--init_ckpt`） | 能跑，文件里写死的 `TRAIN` 路径改成你自己 clone 的 TrackNetV3 | TrackNetV3 仓库（GitHub 上公开） |
| `ballnet_train016.sh` | `analysis/ballnet_train016.sh` | 当时的服务器训练启动脚本（seq_len 3、bg concat、30 轮） | **不能照抄**：路径都是负责人服务器上的 | TrackNetV3 + 自己建的 conda 环境 |

任务包对这几个文件做过的改动（和 `项目资料/analysis/` 里的副本不一样的地方）：

- `ball_quality.py` 的 `segments`：时间列 `time_s` 和 `t_sec` 两种名字都认；表头里两个都没有、或缺 `x_px`/`y_px` 时直接报错，不再静静地读出 0 个窗。原因见下一节第 1 条。
- `ballnet_*.py` 里的数据库路径换成了占位符 `<平台数据库(组员没有)>`。
- `ballnet_train016.sh` 顶上加了一段说明。

## 用的时候最容易踩的坑

1. **`flight_quality` 的列名。** 它要的是 `time_s,x_px,y_px`（任务包这份也认 `t_sec`）。方向二规范定的 `d2_ball.csv` 时间列叫 `t_sec`；如果你拷的是 `项目资料/analysis/` 里的原版，要么把读列那行的 `time_s` 改成 `t_sec`，要么喂之前先改列名。**`n_win` 是 0 的时候先查列名**，不许直接写成「球太少」。
2. **躯干长 torso 怎么算。** `flight_quality` 的第二个参数。全项目只用一个口径：`项目资料/analysis/growth_metrics.py` 的 `_torso_len`，和《组员四个方向规范》第十二节-3 写的一样：
   - 用数据集角度表 `angles/v<id>_angles.csv` 的 `shoulder_x/y` 和 `hip_x/y`，也就是**右肩（Halpe 第 6 号）到右髋（第 12 号）**，逐帧算像素距离。**不管持拍手是哪只，一律用右侧**：这张表由 `项目资料/analysis/batch_reference.py` 按默认右手写出，本来就只有右侧的点；
   - 置信度低于 0.3 的点在表里已经是空的，空的帧丢掉，距离 ≤1 像素的帧也丢掉；
   - 剩下的取**中位数**；不足 10 帧就当「拿不到躯干长」，不要硬给一个数。
   - 没有角度表、只有主骨架 npz 时，照同样的规矩自己算：取第 6、12 号点，两点 `scores` 都 ≥ 0.3 的帧才用，其余同上。
3. **`ball_tracker.py` 的 `main()` 会把整段视频一次读进内存**，几分钟的 720p 视频就是好几 GB。分块读只照抄 `ballnet_old_baseline.py` 里 `track_chunked` 这一个函数（每块 900 帧、相邻两块重叠 12 帧，重叠区同一帧保留先出现的点），**不要 import 整个文件**。
4. **「老方法」一律用 `track_ball_segments` 的结果。** `track_ball` 只是它的外壳（点完全一样，只是不返回飞行段）；`track_ball_greedy` 是更早的旧版，不要用。做基线只拷 `ball_tracker.py` 里 `detect_candidates` 到 `track_ball_segments` 这几段，再加 `video_io.py`，每个视频只跑前 60 秒。
5. **`find_contacts` 只拷这一个函数。** 它在 `compare_to_reference.py` 里，但那个文件顶上 import 了任务包没有可运行版本的 `dtw_compare`，整个 import 会失败。拷函数时记得带上 `from scipy.signal import find_peaks`。
6. **那 7 个落点（`v21`，资料里叫 side__002，第 495、530、567、742、776、911、1152 帧）只当时间核对（±3 帧内要有竖直反向），不能当轨迹位置真值**：每个帧号前后 ±3 帧内，你的轨迹应该有一次竖直方向反向（画面 y 速度由向下变成向上）。原来的落点检测要用 `ball_landing`、`table_detect` 和数据库里的球台四角，组员这边没有，**不要求复现落点检测，也不要求用球台四角**。
7. 文件里和注释里出现的 `E:\...` 路径、`gpu_lock`、项目数据库、`/gemini/code/ballnet_016`、`/root/miniconda3/envs/ballnet016`、`/gemini/data-1/openttgames`，都是负责人那边的，组员没有，不要去找，也不要照抄。组员的数据位置以《组员四个方向规范》第十二节-0 为准：视频 `/gemini/data-1/videos/`，角度表 `/gemini/data-1/angles/`，OpenTTGames `/gemini/data-2`，找球基础 `/gemini/data-3`。

## 关于提交号

参考资料和代码注释里偶尔会提到提交号（一串十六进制字符）或 `wb-016` 之类的分支名。组员用的 `members` 分支是**单独起的一条新分支，不带项目的任何历史**，这些提交号和分支在这里都查不到，`git show` 也看不了。要看当时改了什么，读 `项目资料/交接/` 下对应任务的结果文件和 `项目资料/项目现状.md`。
