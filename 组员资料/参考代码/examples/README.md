# d1 正式 CPU 分析入口 · 交付说明（2026-11-30）

> 方向一 03/04/07 联验材料。全部脚本与示例输出都经过实际跑通验证（ks2 服务器 CPU）。
> 本目录脚本 = 平台正式队列同源（`backend/worker.py` 复用 `analysis/batch_reference.py`
> 的 analyze_one，后者复用本目录 `analyze_reference_video.py`）。

## 一、文件清单

| 文件 | 作用 |
|---|---|
| `analyze_reference_video.py` | **正式 2D 轨迹入口**：单视频 → Halpe26 逐帧关键点 + 角度表 CSV + 曲线 PNG + 挥拍时刻 |
| `video_io.py` | 视频读取（自动处理手机竖拍的元数据旋转），不要自己 `cv2.VideoCapture` |
| `paths.py` | 数据目录唯一来源（环境变量 `PINGPONG_DATA`，Linux 默认 `/srv/pingpong/data`） |
| `multi_person.py` | 多人跟踪：画面里每个人都跟成一条轨迹 → `<名>_persons.npz` |
| `check_tracking.py` | 轨迹体检：自动找"骨架在人之间跳"的视频与受影响的拍 |
| `shot_split.py` | 硬切点检测（帧差法，被 `d1_pre_signals.py` 复用） |
| `d1_pre_signals.py` | **一键前置信号**：对单个视频输出四份 JSON（见下） |
| `examples/` | v53 / v74 / v94 的示例输出（已跑通的真实产物） |

## 二、环境与依赖（实测版本）

- Python **3.10**（ks2 服务器上现成环境：`/gemini/code/envs/d1_video_check/bin/python`）
- 依赖：`numpy` `opencv-python` `rtmlib` `onnxruntime` `scipy`（1.15.3）`matplotlib`
  - scipy / matplotlib 是 `analyze_reference_video.py` 后处理必需（峰值定位、画曲线），
    2026-11-30 已装进 d1_video_check 环境
- **模型权重**：首次运行自动下载（无需手动准备）：
  - YOLOX 检测 89.9 MB + RTMPose-Halpe26 49.7 MB
  - 缓存位置 `~/.cache/rtmlib/hub/checkpoints/`（服务器实测 `/root/.cache/rtmlib/hub/checkpoints/`）

## 三、实际跑通的命令与日志

```bash
# 1) 正式 2D 轨迹（6 秒冒烟示例）
/gemini/code/envs/d1_video_check/bin/python analyze_reference_video.py \
    /gemini/data-1/videos/v53.mp4 --mode balanced --device cpu --max-seconds 6 --out-dir smoke
# 实测日志：CPU 上约 1 分 38 秒（180 帧全部检出人体），产物：
#   v53_angles.csv（逐帧角度表）/ v53_curves.png（曲线）
#   v53_keyframe1_f3.jpg 等 3 张关键帧
#   3 个挥拍时刻：t=0.10s 腕速 157px/s 肘内角 105°；t=3.97s 166px/s 110°；t=5.33s 281px/s 137°

# 2) 前置信号一键提取（三条视频 67 秒跑完）
/gemini/code/envs/d1_video_check/bin/python d1_pre_signals.py \
    /gemini/data-1/videos/v53.mp4 /gemini/data-1/videos/v74.mp4 /gemini/data-1/videos/v94.mp4 \
    --npz-dir /gemini/data-1/pose --out-dir signals
```

跑整段视频去掉 `--max-seconds` 即可（`--stride 2` 可对长视频提速一倍）。

## 四、d1_pre_signals.py 的四份信号（帧号约定重要）

**所有帧号从 0 起（与 OpenCV 帧索引一致）；所有区间 `[start, end)` 半开，end 不包含。**
fps 与总帧数取自视频文件本身；段边界按真实帧率换算（旧版"每 450 采样当 15 秒"的假设已修正——
采样 npz 里 stride 可能不为 1）。

| 信号 | 判据出处（常量照搬主线，不重新发明） | 输出 |
|---|---|---|
| `shots` | shot_split：帧差 >0.45 = 切点，<2s 镜头丢弃 | 切点与镜头区间 `[start,end)` 帧 |
| `camera` | camera_segments：每 5 帧相位相关（480×270 缩略图），|位移|≤0.25 px/帧算静止 | 每采样位移+响应值、全部连续静止段（≥3s）、中位、占比 |
| `quality` | video_quality_segments：15 秒/段，踝可信采样 ≥20，人高(鼻-踝中垂距)/画面高 ≥0.30 判"好" | 每段起止帧/秒、人高占比、好/坏及原因；旋转判定（包围盒高宽比中位 <1.1 → 疑似转 90°，只判"转没转"，往哪边转用骨架头脚语义另判） |
| `tracks` | check_tracking：髋中点一帧挪动 >1 个躯干长 = 跳变；躯干长突变 >0.4 = 疑似换人 | 每条轨迹的跳变次数/时刻/等级（严重/可疑/干净） |

## 五、三条视频示例输出的关键数字（examples/signals/）

| 视频 | 帧/尺寸 | 镜头 | 静止占比 | 旋转 | 好段 | 轨迹体检 |
|---|---|---|---|---|---|---|
| v53（lessons__019） | 715 帧 960×544 | 1 | 0.46 | 正常（2.03） | 1/2（帧 [450,715) 人高 0.66） | 严重 0 / 可疑 2 / 干净 5 |
| v74（matches__010） | 1104 帧 1280×720 | 1 | 0.74 | 正常（2.51） | **3/3 全好**（人高 0.57–0.60） | **严重 0 / 可疑 0 / 干净 4** |
| v94（students__015） | 4923 帧 1920×1080 | **2** | 0.42 | 正常（2.17） | 3/11 | **严重 12** / 可疑 2 / 干净 1 |

三个看点：

1. **v94 的镜头切点帧 1776（约 59.2s）**——shot_split 独立复现了任务-011 人工记录的
   "前半段打球、后半段讲解"分界，两个区间 `[0,1776)`、`[1796,4923)`（中间 20 帧是被
   2 秒最短镜头规则丢弃的转场）。
2. **v94 有 12 条"严重"级轨迹**——正是"同一个人 ID 变来变去"的直接证据（讲解段人物频繁
   走位/交叉）。下游消费 persons.npz 前先看 `tracks` 信号，受影响拍剔除或降权；
   ID 断裂重开是正常现象，不要裸信 track_id。
3. **v74 全部干净**——固定机位正式比赛画面，适合作为骨架逐分切分（T4）的首选核对素材；
   v53 后半段（帧 450 起）人最近，发球标注 t=3.68–17.10s（快照可抄）都落在可用段内。

## 六、npz 格式与两个坑

- `<名>_keypoints.npz`：`kpts[N,26,2]` `scores[N,26]` `frames[N]`（**采样帧号**）`fps` `stride`
- `<名>_persons.npz`：`n_tracks` `ids` + 每条轨迹 `kp_<tid>` `sc_<tid>` `fr_<tid>`
- **坑 1**：`persons.npz` 的键名按**原轨迹号**存（`kp_4` 的 4 是 ids 里的 tid），
  断轨重开后编号不连续——遍历要按 `ids[t]` 取键，不要按 0..n-1。
- **坑 2**：`check_tracking.py` 的 `label_risk()` 依赖 `test_path_features`（内部工具），
  组员环境没有就忽略该函数，`check()` 部分不受影响；`d1_pre_signals.py` 的 `tracks`
  信号已内置同判据，可直接用。

## 七、ks2 服务器上的位置

- 脚本：`/gemini/code/zoo/d1_materials/`（与本目录同源）
- 冒烟产物（含 3 张关键帧 JPG）：`/gemini/code/zoo/d1_materials/smoke/`
- 示例信号 JSON：`/gemini/code/zoo/d1_materials/signals/`

## 八、旋转的两层说明（做 T1 前必读）

- **元数据层**（手机竖拍、文件里横存）：`video_io.open_video` 已经自动转正
  （读 `CAP_PROP_ORIENTATION_META`），已有能力，读取一律用它；
- **内容层**（画面内容真的躺了 90°、元数据没标）：这是 T1 要判和要转的对象
  （`quality.rotation_check` 给出"疑似转没转"），转正后仍走 `open_video` 读取。
