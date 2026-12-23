> **难度：中偏难。** 不用训练，但要在服务器上装一套 2026 年 4 月才发布的新代码库（要求 Python 3.12 以上），还要下载约 30 GB 权重。关节点编号和 COCO 的顺序不一样，很容易对错号。要同时管姿态、分割、表面朝向、深度四种输出，最后还得交出一份固定格式的结果给任务-025 用。建议派推理能力强一点的模型来做。

# 任务-029：Sapiens 部署（人体 308 点、深度、表面朝向、部位分割）

**先读**：`交接/README.md`（规矩和结果文件格式）、`CLAUDE.md`、`交接/任务-025-火柴人现在准不准.md`（它和本任务有交叉，见第 7 步）、`交接/任务-012-结果.md` 第 3 步「镜头分段」那张表、`组员任务包/组员四个方向规范.md` 第九节（服务器环境规矩）和第十节（隐私）。服务器怎么登录看 `交接/讨论-3D路线-进展与卡点.md` 第 2.1 节和第 6 节，密码见那里点名的文件。**登录信息和密码不许写进任何文件、提交或结果文件**，文档里一律写 `<服务器>`。

**结果写到** `交接/任务-029-结果.md`，写在你的副本里，和代码一起提交。副本是 `E:\乒乓球动作识别-WB-029`，分支 `wb-029`，从最新主干切。新脚本一律叫 `analysis/sapiens29_*.py`。本机产物只放 `E:\pingpong_data\_wb_029\`，服务器产物只放 `/gemini/code/zoo/sapiens29/`，服务器 conda 环境放 `/gemini/code/envs/sapiens29`。

## 为什么做

用户 11-05 定：「我们这边直接先把这些方向都做了，当做打地基。部署好模型。」负责人这边要把火柴人做准，以后还要给组员用。所以先把几个好的开源人体模型在服务器上装好、跑通，并且包成一条固定的命令，以后谁要用都是一条命令出结果。

Sapiens 是 Meta 出的一族"专看人"的大模型，一张图能同时给出四样东西：

- 很细的关节点：308 个，比现在平台用的 26 个多得多，含手指、脚和脸；
- 人身上每个像素属于哪个部位（部位分割）；
- 每个像素表面朝哪个方向（表面朝向）；
- 每个像素离镜头多远（深度）。

这次只做部署和体检：装好、跑通、量清楚准不准和快不快、给用户一页能看的图。**不训练，不改平台。**

## 任务单原先的说法哪里不对（已经查证过，照下面做）

1. **Sapiens 有两代。**
   - 第一代：2024 年，代码库 `facebookresearch/sapiens`。大小 0.3B/0.6B/1B/2B（B 是"十亿参数"），任务有姿态、部位分割、深度、表面朝向。
   - 第二代 **Sapiens2**：2026-04-24 发布，代码库 `facebookresearch/sapiens2`。任务用的大小是 0.4B/0.8B/1B/5B（0.1B 只有预训练底座，没有任务头）。任务有姿态 308 点、部位分割 29 类、表面朝向、**点云图（pointmap，每个像素的 3D 坐标）**、抠图（matting），**没有单独的深度模型**。
   - 本任务**以 Sapiens2 1B 为主**，"深度"用两样东西来做：Sapiens2 点云图的 z 分量，加上第一代的深度模型 `sapiens-depth-1b`。第一代的姿态 1B 留作对照和兜底。
2. **第一代 308 点姿态没有 2B 版本**，只有 0.3B/0.6B/1B。第一代 2B 只出现在深度、表面朝向这些任务里，以你在 HuggingFace 页面上实际看到的为准。原单子说"量一下 2B"，改成：量 Sapiens2 5B 能不能塞进服务器显卡（见第 6 步），放得下就再量一下第一代 2B 的深度或表面朝向。
3. **"轻量版"只有第一代有。** 第一代有 TorchScript 格式的"lite"权重（文件名以 `_torchscript.pt2` 结尾），只要 PyTorch 2.2 以上、numpy、cv2 就能跑。它的 bfloat16 版本官方写着"Coming Soon"，**别找**。Sapiens2 没有 lite 版，要装它自己的代码库。
4. **308 个点的编号顺序和 COCO 不一样。这是最大的坑。**
   - 前 9 个（鼻子、眼、耳、肩、肘）和 COCO 一样；
   - 从髋开始就不同：`left_hip=9`、`right_hip=10`、`left_knee=11`、`right_knee=12`、`left_ankle=13`、`right_ankle=14`；
   - 脚：`left_big_toe_tip=15`、`left_small_toe_tip=16`、`left_heel=17`、`right_big_toe_tip=18`、`right_small_toe_tip=19`、`right_heel=20`；
   - 手腕在手部那一段：`right_wrist=41`、`left_wrist=62`；脖子是 `neck=69`。
   - 以上数字来自 Sapiens2 代码库里的 `sapiens/pose/configs/_base_/keypoints308.py`，文件里 `dataset_info` 下的 `original_keypoint_info`。同一个文件前面还有一张按 COCO-WholeBody 排的表，**不是**模型输出的顺序，别看错。
   - **一律按名字对，不许照抄编号。** 脚本启动时从这个文件读出名字表，把上面几个数核一遍，对不上就报错退出。
5. **找人框用的检测器，官方说法前后不一。** 代码库文档写的是 `facebook/detr-resnet-101-dc5`（Apache-2.0，0.24 GB），模型卡写的是 RTMDet。照代码库文档用 DETR。
6. **许可证不是一回事。**
   - 第一代代码和权重：**CC BY-NC 4.0**（只许非商用，要署名）。
   - Sapiens2：**自定义的「Sapiens2 License」**。它列了禁止的用途，其中有"生物特征处理、识别个人身份、监控"。我们用来分析动作，不认人。但这条要让用户知道，**不许拿它去认学生是谁**。是否合规由用户判断，你只如实列出来（以仓库里的 LICENSE 原文为准）。
7. **HuggingFace 上同一个仓库会有两份一样大的文件。** 比如 `facebook/sapiens2-pose-1b` 里 `model.safetensors` 和 `sapiens2_1b_pose.safetensors` 各 6.08 GB。**只下 `sapiens2_1b_pose.safetensors` 这一份。** 另一份是给 transformers 那条路用的，只在兜底时才下。
8. **Sapiens2 要 Python 3.12 以上、PyTorch 2.7 以上。** 服务器自带 Python 3.12 + torch 2.8，正好合适。笔记本只有 6 GB 显存，**1B 光权重就 6 GB，本机跑不动**；本机最多试 0.4B，这一项可做可不做。

## 用户定的前提

- **只用"一张球台、固定机位对打"的视频。** 镜头会动的场次不用。
- 视频互不相关，**不做多机位合并**。
- 平台现在用的骨架：`backend/worker.py` 的 `_pose_model`，rtmlib 的 `BodyWithFeet(mode="balanced")`，Halpe26，26 个点。每段视频已经算好的结果在视频工作目录的 `*_keypoints.npz` 里，**只读**，里面的内容是：

  | 键 | 形状 | 是什么 |
  |---|---|---|
  | `kpts` | (N,26,2) | 只有平台追踪的那一个打球的人 |
  | `scores` | (N,26) | 置信度 |
  | `frames` | (N,) | 帧号 |
  | `fps`、`stride` | 单个数 | 帧率、隔几帧算一次 |

  Halpe26 编号：0 鼻，1/2 左/右眼，3/4 左/右耳，5/6 左/右肩，7/8 左/右肘，9/10 左/右腕，11/12 左/右髋，13/14 左/右膝，15/16 左/右踝，17 头顶，18 脖子，19 髋中点，20/21 左/右大脚趾，22/23 左/右小脚趾，24/25 左/右脚跟。
- **我们的视频可以在学校服务器上用**，已经作为平台数据集挂在 `/gemini/data-1/`，视频是 `videos/v<视频号>.mp4`，视频号就是平台库里的 `videos.id`。目录说明看 `/gemini/data-1/说明.md`。
- **不往 C 盘落任何东西**。E 盘只剩约 7 GB（`E:\pingpong_data` 已经链到 D 盘，往那里写可以）。本机环境放 `D:\envs\sapiens29`，缓存放 `D:\cache`（`TORCH_HOME`、`HF_HOME`、`PIP_CACHE_DIR`、`CONDA_PKGS_DIRS` 都指过去）。
- **显卡**：本机用显卡必须 `with gpu_lock.hold("任务029")`（`backend/gpu_lock.py`）。服务器显卡是共用的：开跑前先查 `python -c "import torch;print(torch.cuda.mem_get_info())"`，别人在跑就把 batch 调小；**不许杀别人的进程**，用 `pgrep -f "sapiens29[_]"` 这种带方括号的写法，免得把自己的 shell 也匹配进去。详细见「并行规矩」里的「四个部署任务共用服务器」。

## 并行规矩

- 队列在**主目录**的 `E:\乒乓球动作识别\交接\队列.md`，第 29 行。**只改这一行的状态格**：「⏳ 等会话认领」→「🔨 WorkBuddy 在做（11-0X HH:MM）」→「📬 待核对」。别的行一个字都不动。
- 第 29 行现在还没有：开工时在表末尾照格式加**自己这一行**，只加这一行。027–030 四个会话可能同时加行，所以**改之前重新读一遍文件，改完再读一遍**，确认别人的行没被你覆盖。
- 主目录里除了这一格，任何文件都不许动；代码只在副本 `E:\乒乓球动作识别-WB-029` 里写。
- 开工先跑：`python backend/work_claim.py list`、`python backend/session_log.py read`，再 `python backend/work_claim.py claim analysis/sapiens29_ --who WorkBuddy-029 --why "Sapiens 部署"`。收工跑 `session_log.py done` 和 `work_claim.py release`。
- 只碰自己前缀的脚本 `analysis/sapiens29_*.py` 和自己的产物目录。服务器上只碰 `/gemini/code/zoo/sapiens29/`、`/gemini/code/envs/sapiens29`，共用缓存 `/gemini/code/cache/` 只往里加、不许删。
- **四个部署任务共用服务器**（027 深度、028 SAM 2、029 Sapiens、030 找球，可能同一时间在跑；服务器只有一块约 22.5 GB 的显卡切片，本机只有一块约 6 GB 的显卡）：
  - 服务器每次开跑前先查 `mem_get_info()`。空闲显存要 ≥ 这次预计峰值 + 2 GB；不够就把 batch 调小，或者等一会儿再跑。读数写进结果。
  - 预计峰值超过 8 GB 的活，一律套共用锁排队：`flock -w 7200 /gemini/code/zoo/gpu_big.lock python ...`。本任务里所有 1B 的运行都按这条办，5B 更是必须。这把锁四个任务共用，**不许删这个文件**。等 2 小时还拿不到，就先做别的步骤。
  - 硬盘：`/gemini/code` 的配额负责人还没填，四个任务加起来要下约 60–80 GB，本任务一家就占约 30 GB（加 5B 再多 20 GB）。每次大下载前先查空间：`df -h /gemini/code`、`du -sh /gemini/code/zoo/* /gemini/code/envs/* 2>/dev/null`。剩余不到这次要下的 2 倍，就跳过可选的大文件（5B、第一代 pose 对照），写进结果。
  - 服务器的环境变量文件只用自己的 `/gemini/code/zoo/sapiens29/env.sh`，**不要改 `/gemini/code/env.sh`**（组员和别的任务也在用）；临时文件只放自己的 `/gemini/code/zoo/sapiens29/tmp/`。
- 提交作者写 WorkBuddy：`git -c user.name=WorkBuddy -c user.email=workbuddy@local commit ...`。**只 `git add` 具体文件，永远不 `git add -A`。** 不合并，不推送。
- 任务-025 正在另一个会话里跑，**它的目录 `_wb_025\` 只读**，往里写一个字都不行。025 任务单里 Sapiens 是可选项，**这次 Sapiens 归本任务管**；你跑出来交给它用，不用等它。

## 绝对不许

- 不许改 `backend/`、`webapp/`，不许动平台正在用的骨架模型和已经算好的 `*_keypoints.npz`。
- 不许写真库。读库只用 `sqlite3.connect('file:E:/pingpong_data/platform/pingpong.db?mode=ro', uri=True)`，**不许 import `backend/db.py`**。
- 不许跑 `retrain_with_labels.py`。
- 不许往 C 盘装或缓存任何东西。服务器上不许用 `conda create -n`（会建到只有 10 GB 的临时盘，超了开发环境会被强行重启），不许往 base 环境装包。
- **我们的画面不许传到学校服务器以外的任何地方。** 不许用在线看图、在线演示（包括 HuggingFace 的 Sapiens2 演示页），核对网页只在本机打开。
- **你（AI）自己不许打开我们视频生成的任何图片**，包括抽帧、叠加图、分割图。你只看数字、日志和代码；图只给用户看（规范第十节）。要调画图代码，用公开画面：OpenTTGames 在 `/gemini/data-2`，或者代码库自带的 demo 图。
- 不许删东西；要退役的文件搬进 `_已废弃/`。

## 分步做法

### 第 1 步：选测试视频和时间窗（只读库）

**原理**：我们要的是固定机位、单台、真在对打的片段。镜头稳不稳，任务-012 已经量过（ORB 逐帧对齐，单位是 px@1920）。

**怎么做**：用下面 5 段视频，第 6 段 v6 是备用。全是 1280×720、30 帧/秒，都有组员标注和人工点的球台四角（`table_calib` 里 `src='human'`）。

| 视频号 | 场次 | 时长 | 选它的理由 |
|---|---|---|---|
| 14 | ball_trajectory__front_side | 43 s | 任务-012 里最稳，中位漂移 1.7 px |
| 17 | ball_trajectory__front_side | 96 s | 同一机位，标注 27 条 |
| 73 | matches__009_8dc3d0 | 46 s | 漂移小，来回抖但不单向摇 |
| 74 | matches__010_d3938c | 37 s | 任务-025 难画面的主要来源之一 |
| 21 | ball_trajectory__side | 39 s | 侧面机位，标注 18 条 |
| 6（备用） | ball_trajectory__back | 38 s | 背后机位 |

**不要用** matches__001（单向摇镜）、matches__008 和 matches__006（漂移大）。

每段挑一个 **20 秒窗口**：用只读库查 `labels` 表（`deleted_at IS NULL`），找标注 `t_sec` 最密的 20 秒。把视频号、起止秒、窗口里有几条标注写进 `_wb_029\测试片段.csv`。

**对的样子**：5 行，每个窗口至少 3 条标注。

**兜底**：哪段标注太少，换成备用的 v6，写明原因，接着做。

### 第 2 步：服务器装环境（先做 Sapiens2）

**原理**：Sapiens2 要 Python 3.12 + PyTorch 2.7 以上，服务器自带的正好合适。环境、缓存、临时文件都要放在持久盘 `/gemini/code/` 下。

**怎么做**：

1. 建目录、写自己的 `env.sh`（**不要碰 `/gemini/code/env.sh`**）：

   ```bash
   mkdir -p /gemini/code/zoo/sapiens29/{weights,code,outputs,tmp} /gemini/code/cache/{pip,hf,torch,conda_pkgs}
   cat > /gemini/code/zoo/sapiens29/env.sh <<'E'
   export TORCH_HOME=/gemini/code/cache/torch
   export HF_HOME=/gemini/code/cache/hf
   export PIP_CACHE_DIR=/gemini/code/cache/pip
   export CONDA_PKGS_DIRS=/gemini/code/cache/conda_pkgs
   export TMPDIR=/gemini/code/zoo/sapiens29/tmp
   export HF_ENDPOINT=https://hf-mirror.com
   E
   ```

   之后每次开终端先 `source /gemini/code/zoo/sapiens29/env.sh`。
2. 建环境并装代码库：

   ```bash
   conda create -p /gemini/code/envs/sapiens29 python=3.12 -y
   conda activate /gemini/code/envs/sapiens29
   pip install torch==2.8.0 torchvision==0.23.0
   python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   cd /gemini/code/zoo/sapiens29
   git clone https://github.com/facebookresearch/sapiens2.git
   cd sapiens2 && git rev-parse HEAD
   pip install -e .
   pip install opencv-python-headless huggingface_hub safetensors
   df -h /gemini/code /tmp
   ```

   记下 `git rev-parse HEAD` 打出的提交号。
3. 要对照第一代时再加：`git clone https://github.com/facebookresearch/sapiens.git`，放在同一个 `zoo/sapiens29/` 下面，只用它的 `lite/` 那部分。lite 只要 torch、numpy、cv2，和 Sapiens2 共用这一个环境就行，**不要跑它的 `conda.sh`**。

**对的样子**：第 2 小步那行 python 打出 `2.8.0... True NVIDIA A40...`；`pip install -e .` 没有报错；`/tmp` 用量没有明显上涨。

**兜底**：

- PyPI 上的 torch 装不上，或者 `cuda.is_available()` 是 False：先试 `--index-url https://download.pytorch.org/whl/cu126`。还不行，就把这个环境搬进 `_已废弃` 的说法不适用于服务器——直接改用 `/root/miniconda3/bin/python -m venv --system-site-packages /gemini/code/envs/sapiens29_venv`，借用服务器自带的 torch 2.8（这不算往 base 装包，包装在 venv 里）。
- 每种做法的报错原样贴进结果文件。

### 第 3 步：下权重，登记来源和指纹

**怎么做**：下之前先按并行规矩查一次 `df -h /gemini/code`。一律走镜像，`hf download <仓库> <文件名> --local-dir /gemini/code/zoo/sapiens29/weights/<仓库名>`；`hf` 命令没有就用 `huggingface-cli download`。下好以后设 `HF_HUB_OFFLINE=1`。要下的（按顺序，空间不够就从后往前砍）：

| 仓库 | 只下这个文件 | 大小 |
|---|---|---|
| facebook/sapiens2-pose-1b | `sapiens2_1b_pose.safetensors` | 6.08 GB |
| facebook/detr-resnet-101-dc5 | 整个仓库（文档就是这么下的） | 约 0.24 GB |
| facebook/sapiens2-seg-1b | `sapiens2_1b_seg.safetensors` | 约 6 GB，以实际为准 |
| facebook/sapiens2-normal-1b | `sapiens2_1b_normal.safetensors` | 约 6 GB |
| facebook/sapiens2-pointmap-1b | `sapiens2_1b_pointmap.safetensors` | 约 6 GB |
| facebook/sapiens-depth-1b-torchscript | `sapiens_1b_render_people_epoch_88_torchscript.pt2` | 4.63 GB |
| facebook/sapiens-pose-1b-torchscript（对照，可选） | `sapiens_1b_goliath_best_goliath_AP_639_torchscript.pt2` | 4.68 GB |

每个文件都用 `sha256sum` 算一遍指纹，和 HuggingFace 网页上这个文件的 LFS sha256 比，写进 `weights/清单.csv`（仓库、文件名、字节数、sha256、是否一致、许可证）。已知的两个值：

- 第一代深度 1B：`4ff0c7a8fa48f1d30f97a49aee05abb905f64ee4fe6a35efa805821be5756a8c`
- DETR 的 `model.safetensors`：`707de69ca32dee6b518798a866219809eb3e76c190f70acda1c1f67c9f7de6c7`

另外，HuggingFace 把第一代 pose-1b 的 `.pt2` 文件标了"可疑"（这类格式里面带 pickle）。**只在服务器上加载它，指纹对上了才加载。**

**对的样子**：每个文件的指纹都和网页一致；`weights/` 一共约 30 GB。

**兜底**：镜像下不动的那一个，写清楚卡在哪，跳过它，接着做。Sapiens2 的 pose 或 seg 只要有一个能下，这一步就算过。

### 第 4 步：先在公开画面上跑通官方 demo

**原理**：先确认装对了，再碰我们的视频。你自己能看的只有公开画面。

**怎么做**：照 `sapiens2/docs/POSE.md`、`SEG.md`、`NORMAL.md`、`POINTMAP.md` 跑官方 demo 脚本，比如 `sapiens/pose/scripts/demo/keypoints308.sh`。这些脚本**靠改脚本里的变量传参**：`INPUT`、`OUTPUT`、`MODEL_NAME`、`GPU_IDS`。服务器只有一块卡，`GPU_IDS` 改成 `0`，`JOBS_PER_GPU` 改成 `1`。改的是你拷到 `/gemini/code/zoo/sapiens29/code/` 下的副本。输入用代码库自带的 demo 图，或者从 `/gemini/data-2` 的 OpenTTGames 抽 10 张。跑之前按并行规矩查显存、套共用锁。

然后看一眼官方输出的 json 里有哪些字段，记进结果文件。下一步要照这些字段来写。

**对的样子**：每个任务都出了图和 json，没有报 CUDA 显存不足。308 点的名字表里，`left_hip` 是 9、`right_wrist` 是 41、`left_wrist` 是 62、`neck` 是 69。

**兜底**：官方脚本跑不通的那个任务，改走模型卡上的 transformers 写法（`Sapiens2ForPoseEstimation.from_pretrained(...)`，这时要另下仓库里的 `model.safetensors` 和 `config.json`）。还不行，就写明卡在哪，跳过这个任务。

### 第 5 步：写一个统一的入口脚本

**原理**：以后谁要用都是同一条命令、同一种输出，不用每次重新摸索。

**怎么做**：写 `analysis/sapiens29_run.py`（辅助代码放 `analysis/sapiens29_*.py`），用法固定成：

```
python analysis/sapiens29_run.py --video <视频路径> --out <输出目录>
       [--frames 120,135,150 | --frames-csv <csv> | --t0 秒 --t1 秒 --every N]
       [--tasks pose,seg,normal,pointmap,depth] [--size 1b] [--batch 4]
       [--halpe-npz <平台骨架npz>]
```

**读视频必须走 `analysis/video_io.py` 的 `open_video()`**（这个文件存在，它会把手机竖拍的画面转正）。所有像素坐标都是"转正以后"那张画面上的坐标。脚本开头用 `rotation_of()` 记下旋转角，写进 meta。服务器上没有我们的仓库，把 `video_io.py` 和你的 `sapiens29_*.py` 一起拷到 `/gemini/code/zoo/sapiens29/code/` 再跑。

**找人**：先用 DETR 找人框，每帧最多留 4 个人。给了 `--halpe-npz` 的话，再用平台骨架（取置信度 0.3 以上的点）算出一个外框，外扩 15%，和每个检测框算重叠率（IoU），重叠最大且大于 0.3 的那个人就是"平台追的那个人"。DETR 漏掉这个人时，就直接用这个外扩框，记下来源 `src="halpe_box"`。

**输出目录格式（写死，写进 `<out>/README.md`）：**

- `meta.json`：视频路径、视频号、宽高（转正后）、fps、旋转角、模型名和文件、sha256、尺寸、代码库提交号、各任务类别表（分割类别表照抄代码库定义）、308 点名字表、Halpe26 映射表、batch、开跑时空闲显存、开始和结束时间。
- `pose308.npz`：

  | 键 | 形状 | 是什么 |
  |---|---|---|
  | `frame_idx` | (F,) int32 | 帧号 |
  | `t_sec` | (F,) float32 | 秒，等于帧号 ÷ fps |
  | `kpts` | (F,P,308,2) float32 | 像素 x,y，没有就填 NaN，P=4 |
  | `scores` | (F,P,308) float32 | 置信度 |
  | `bbox` | (F,P,4) | x1,y1,x2,y2 |
  | `det_score` | (F,P) | 检测分 |
  | `player_idx` | (F,) int8 | 平台追的那个人是第几个，没有就是 -1 |
  | `player_iou` | (F,) | 重叠率 |
  | `player_src` | (F,) | 字符串：`det` 或 `halpe_box` |
  | `halpe26` | (F,26,2) | 平台追的那个人，按名字映射成 Halpe26 后的坐标 |
  | `halpe26_scores` | (F,26) | 映射后的置信度 |

- `dense/<帧号6位>_seg.png`：类别号，单通道 uint8，原尺寸。
- `dense/<帧号6位>_normal.npz`：(H/2,W/2,3) float16，单位向量。
- `dense/<帧号6位>_depth.npz`：第一代深度，(H/2,W/2) float16，只在人身上有值，别处是 NaN。
- `dense/<帧号6位>_pointmap.npz`：(H/2,W/2,3) float16。
- `viz/` 下每帧一张 JPEG 叠加图：骨架（Sapiens 画实线，平台 Halpe26 画虚线）、分割上色、表面朝向转成 RGB、深度伪彩。

**Halpe26 映射**（按名字对）：

- 0–16 一一对应：鼻、眼、耳、肩、肘、腕、髋、膝、踝。注意 Sapiens 的髋、膝、踝编号是 9–14，腕是 62 和 41。
- 18 脖子 ← `neck`；19 髋中点 ← 两髋的平均。
- 20/21 ← `left_big_toe_tip` / `right_big_toe_tip`；22/23 ← 小脚趾 tip；24/25 ← `left_heel` / `right_heel`。
- 17 头顶**没有对应点**，填 NaN，写明。

**对的样子**：在 v14 上跑 `--t0 10 --t1 12 --every 1 --tasks pose`，出 60 帧。`frame_idx[0]` 是 300，`t_sec[0]` 是 10.0。`player_idx` 不等于 -1 的帧超过 90%。

**兜底**：dense 任务太慢，就只在 `--every 10` 的帧上算，pose 照样逐帧算。写明。

### 第 6 步：5 段测试片段全跑一遍，记速度和显存

**怎么做**（每次运行都套共用锁）：

- 第 1 步那 5 个 20 秒窗口：pose **逐帧**跑（每段 600 帧，后面算抖动要用）；seg、normal、pointmap、depth 每 10 帧跑一次（每段 60 帧）。
- 每个任务都记：每帧多少秒、每秒几帧、`torch.cuda.max_memory_allocated()` 峰值、batch，以及开跑前 `mem_get_info()` 看到的空闲显存。
- **大模型量一次（可选，条件都满足才做）**：Sapiens2 5B 只试 pose，下 `sapiens2_5b_pose.safetensors`（约 20 GB）。条件：`df -h /gemini/code` 剩余 ≥ 40 GB；跑的时候拿到共用锁，而且 `mem_get_info()` 空闲 ≥ 21 GB。用 bfloat16（`model.to(torch.bfloat16)`）、batch=1，在 v14 的 30 帧上试。记能不能放下、峰值显存、速度，以及和 1B 结果的像素差中位数。放不下就把报错原样记下来；条件不满足就写"没试，原因：……"。试完把 5B 权重挪出 `weights/` 还是留着，写进结果让负责人定（不许删）。
- 5B 放得下，再试第一代 2B 的深度或表面朝向（以 HuggingFace 上实际有的为准），量同样几样数。

**对的样子**（估计值，以实测为准）：1B pose 峰值显存 8–14 GB，每秒几帧到十几帧；5B 用 fp32 肯定放不下（光权重就 20 GB）。

**兜底**：别人占着显卡，就调小 batch 或者晚点再跑。把当时 `mem_get_info` 的读数写进结果文件。

### 第 7 步：在任务-025 的难画面上跑 pose，交给任务-025

**原理**：任务-025 在比几个骨架模型谁准，Sapiens 是它的"可选"一项。**这次 Sapiens 归本任务管**，你跑好，它直接拿来用。

**怎么做**：读 `E:\pingpong_data\_wb_025\挑中的画面.csv`（**只读**）。现在已经有 83 行，列是 `category,video_id,session_key,frame,t,why,thumb`。用你开跑那一刻的版本，记下行数和文件修改时间（只看行数和列名，不要把整个 csv 读进对话）。对每一行，在服务器上开 `/gemini/data-1/videos/v<video_id>.mp4`，取第 `frame` 帧，跑 Sapiens2 1B pose，同时传 `--halpe-npz`（对应视频的 `*_keypoints.npz`）。

产物放 `E:\pingpong_data\_wb_029\给025\`：

- `sapiens2_1b_pose.npz`：格式同第 5 步，另加 `video_id` (F,) 和 `category` (F,) 两个键；
- `sapiens2_1b_halpe26.csv`：长表，列是 `category,video_id,frame,t,halpe_idx,joint,x,y,score,player_src,player_iou`；
- `README.md`：写明坐标系（转正后的像素）、映射表、"17 头顶没有对应点"、用的 csv 版本（行数和修改时间）。

平台骨架 npz 是隔 `stride` 帧算一次的。要的帧号如果不在 `frames` 里，取最近的那一帧，在 csv 里记差了几帧。

**对的样子**：83 行（或者开跑时的实际行数）都有结果；`player_src=halpe_box` 的不超过 20%。

**兜底**：csv 不在，或者被 025 改成了别的列名：自己从第 1 步的 5 段里挑 30 帧，覆盖侧身、手臂朝镜头、背对、远景这几类（用骨架数字挑，不看图），照同样格式输出，并在结果文件里写明"025 的 csv 当时不可用"。**不许为这个去改 025 的任何文件。**

### 第 8 步：体检数字（只当参考，最后以用户看图为准）

写 `analysis/sapiens29_check.py`，对第 6 步和第 7 步的结果算下面这些，写进 `_wb_029\体检.csv` 和结果文件：

1. **Sapiens 和现用骨架差多远**：每一帧、每个关节算两者的像素距离，除以躯干长（两肩中点到两髋中点，用平台骨架算）。按关节分组（肩、肘、腕、髋、膝、踝、脚）报中位数和 P90。**任意一个主要关节**（肩、肘、腕、髋、膝、踝）差超过 0.3 个躯干长的帧，列成"大分歧清单"：视频号、帧号、秒、哪个关节、差多少。
2. **左右反了没有**：把 Sapiens 的左右对调以后再算一遍距离，对调后反而小很多的帧（小于原来的一半）记成"疑似左右反"，单独计数。
3. **检测率**：每段视频 `player_idx` 不等于 -1 的比例，以及平均置信度。
4. **抖动**：pose 逐帧的那 5 段里，相邻帧腕、肘的位移中位数（除以躯干长），和平台骨架的同一个量并排放。
5. **分割自洽**：平台骨架上置信度 0.5 以上的身体点，有多少比例落在 Sapiens 分割的"非背景"像素上；手腕落在手臂或手那几类上的比例。
6. **表面朝向自洽**：人身上的像素，法向量的长度是不是约等于 1（误差 0.02 以内的比例）。
7. **深度和点云图**：人身上的像素，相邻 10 帧同一个人深度中位数的相对变化；两人都检到时，近处的人（框更大）深度是不是更小（只是个读数，因为第一代深度可能是每张图内部的相对值）。

**对的样子**（估计值）：

- 好画面上腕关节的差中位数在 0.15 个躯干长以内，肩、髋更小；
- 分割自洽超过 90%；
- 法向量长度合格超过 99%；
- 大分歧主要出在任务-025 那几类难画面上。

**兜底**：哪一项算不出来，把原始读数写进去，说明原因，接着做下一项。**这些数字说明不了谁对谁错**：置信度高不等于点得准，两个模型一致也可能是一起错。结果文件里要写明这一点。

### 第 9 步：本机核对网页（只在本机看）

**怎么做**：把服务器上的 `viz/`、`pose308.npz`、体检结果拉回 `E:\pingpong_data\_wb_029\`。只拉 JPEG 和 npz，不拉 dense 原件，控制在 2 GB 以内。照 `analysis/blocker_gallery.py` 的写法，写 `analysis/sapiens29_gallery.py`，生成 `E:\pingpong_data\_wb_029\核对页.html`：

- 每行一帧，**大分歧的排在最前面**，接着是 025 的难画面，最后是 5 段测试片段各抽 10 帧；
- 每行 4 张小图：骨架对比（Sapiens 实线，现用的虚线，颜色区分）、部位分割、表面朝向、深度；
- 每行给用户几个按钮：「Sapiens 更准」「现用更准」「差不多」「都不准」，再加一个备注框。照 blocker_gallery 的做法存在浏览器本地（localStorage），能一键导出。

**你自己不许打开这些图看。** 生成以后只检查：网页文件能被解析、图片路径都在、行数对得上。

**对的样子**：本机双击能打开（请用户确认），行数等于大分歧帧数 + 025 的帧数 + 50。

### 第 10 步：本机环境（可选，做不了不扣分）

有余力再做：`conda create -p D:\envs\sapiens29 python=3.12`，缓存全部指到 `D:\cache`，在 `with gpu_lock.hold("任务029"):` 里跑 Sapiens2 **0.4B** pose，用 v14 的 30 帧，记显存和速度。0.4B 权重放 `E:\pingpong_data\_wb_029\weights\`（实际在 D 盘）。开工和收工各报一次 C、E 盘剩余空间。

## 做完的标准

- 服务器上：环境 `/gemini/code/envs/sapiens29` 能用；`/gemini/code/zoo/sapiens29/` 下有 `env.sh`、两个代码库（记下提交号）、`weights/` 加 `清单.csv`（文件名、大小、sha256 对上没有、许可证）、`code/`、`outputs/`；`tmp/` 已清空。结果里报 `du -sh /gemini/code/zoo/sapiens29 /gemini/code/envs/sapiens29`。
- `analysis/sapiens29_run.py` 的命令行和输出格式写死，有 README，一条命令能复现第 6 步任意一段。
- `_wb_029\给025\` 的三个文件齐全，格式按第 7 步写。
- 体检表、大分歧清单、速度和显存表（每个任务、每个尺寸）、5B 能不能放下的结论（或没试的原因）。
- **许可证表**：

  | 东西 | 许可证 |
  |---|---|
  | Sapiens 第一代代码和权重 | CC BY-NC 4.0 |
  | Sapiens2 | Sapiens2 License，原文列出禁止用途中和我们相关的几条 |
  | DETR | Apache-2.0 |
  | 我们怎么用 | 校内非商用、不认人 |

- 本机核对页的路径。结果文件里写明"请用户打开看，导出判断"。
- 结果文件按 `交接/README.md` 的格式写齐，**每一处和本任务单不一样的地方都要写明**。
- 提交在 `wb-029` 分支上，作者是 WorkBuddy，只 `git add` 具体文件，工作区干净。
- 主目录 `交接/队列.md` 第 29 行改成「📬 待核对」。

## 预计时长

1.5–2 天。下载约 30 GB 权重要几个小时，环境踩坑约半天，跑和写脚本约半天，体检和网页约半天。共用显卡锁要排队时会更久，等的时候先写脚本。5B 和本机环境是加分项，时间不够就跳过，写明为什么。
