# ks2 的 GPU 是 orion 池化 vGPU —— 完整诊断记录（2026-11-17）

> 起因：连续两次把「平台空闲回收」误判成「A40 掉线，需要重启服务器」。
> 这份文件留证据和判据，以后同类现象直接查表，不要再走一遍误判。
> 面向组员的简版在 `组员任务包/算力服务器使用说明/GPU使用注意事项.md`。

## 一、误判经过

| 时间 | 我看到的 | 我的错误结论 |
|---|---|---|
| 11-15 | `nvidia-smi` → `Driver N/A` | 「A40 掉线，要重启」 |
| 11-17 | 同上，且 `torch.cuda.is_available()` 报 `insufficient GPU resources` | 「显卡又掉了，要重启」 |

实际两次都不是故障。

## 二、决定性证据

### 1. `nvidia-smi` 根本不是 NVIDIA 的 nvidia-smi

```
$ which nvidia-smi
/usr/bin/nvidia-smi                      # 9505040 字节，与 orion-nv-smi 完全一样大
$ nvidia-smi --version
Error: unknown flag: --version
Usage:
  orion [flags]
  orion [command]
```

同目录的兄弟文件：

```
/usr/bin/orion-nv-smi
/usr/bin/orion-nv-smi-native
/usr/bin/orion-smi            # 237 字节脚本，转调 orion-nv-smi-native
/usr/bin/orion-client-ctl
/usr/bin/orion_aux
/usr/bin/orion_client_exporter
```

`orion-smi` 脚本原文（证明是 VirtAI 的方案）：

```sh
#This is orion-smi
if [ $# -eq 0 ];then
/usr/bin/orion-nv-smi-native -l;
elif [ "$1" = "-l" ]; then
/usr/bin/orion-nv-smi-native;
elif [ "$1" = "-j" ]; then
/usr/bin/orion-nv-smi-native --virtaitech-json;
else
echo "invalid argument"
fi
```

### 2. NVML 直连：卡在

```python
lib = ctypes.CDLL('libnvidia-ml.so.1')
lib.nvmlInit_v2()                       # → 0（正常）
lib.nvmlDeviceGetCount_v2(...)          # → 0（调用成功），卡数 = 1
nvmlDeviceGetName(...)                  # → NVIDIA A40
```

### 3. torch 实测：能用

```
cuda available: True
kernel ok, device: NVIDIA A40
```

**在 `nvidia-smi` 报 `Driver N/A` 的同一时刻，torch 能正常跑。**

### 4. 平台配置（`/etc/orion/env/env.conf`）

```ini
[ENV]
  ORION_DEVICE_ENABLE  = 1
  ORION_VGPU           = 1         # ← 虚拟 GPU
  ORION_DEVICE_TYPE    = GPU
  ORION_GMEM           = 46059     # ← 显存配额 45 GB（整张 A40）
  ORION_RATIO          = 100
  ORION_DEVICE_NAME    = NVIDIA A40
  ORION_RESERVED       = 0
  ORION_CROSS_NODE     = 0
  ORION_SCHEDULE_RULE  = local-first
  ORION_TASK_IDLE_TIME = 3600      # ★★★ 空闲 1 小时回收
  ORION_TARGET_SERVER  = 10.2.170.104,10.2.186.17,10.2.170.111,10.2.170.110,
                         10.2.170.105,10.2.170.108,10.2.170.107,10.2.186.7,
                         10.2.170.103,10.2.170.106,10.2.170.109,10.2.170.112
  ORION_GROUP_ID       = e7e95f51-...   # = k8s pod uid
  ORION_K8S_POD_NAME   = 303b4937...-taskrole1-0
```

### 5. 客户端日志：卡是"借"来的

```
[INFO] [bootstrap] Using resource (e7e95f51-...) 44617177-... :
       10.2.170.105:9960/0/0/46059/100/GPU-00000000-0000-000a-02aa-6926e8000000
[INFO] [session] Opening session 0 to 10.2.170.105:9960
[INFO] [session] Fall back to TCP mode to connect to Server service.
[INFO] [bootstrap] Initializing remote environment (66, 0, 0) ...
[INFO] Using vgpu memory controller v2
```

- 卡在 `10.2.170.105` 上（12 台候选机器之一），我们 pod 只是客户端。
- GPU UUID `GPU-00000000-0000-000a-...` 前两段全 0 —— 典型的虚拟 UUID。
- `Fall back to TCP mode` —— RDMA/IB 没建起来，退化走 TCP，所以训练比本地卡慢一点。

### 6. 运行环境：k8s pod，不是物理机

```
/proc/1/cgroup  → /kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod e7e95f51-... 
/.dockerenv     → 存在
hostname        → 303b4937e81f2ddc94ff2bb9711132a2-taskrole1-0
```

`burstable` QoS + `ORION_VGPU=1` ⇒ GPU 不常驻，按需借、空闲还。

## 三、结论（写死，别再推翻）

| 现象 | 真因 |
|---|---|
| `nvidia-smi` → `Driver N/A` / `NO GPU FOUND` | orion 的 smi 在 vGPU 未激活时的正常显示 |
| `insufficient GPU resources` | 池子里 12 台的空闲 vGPU 被占满，申请失败；过一会儿会释放 |
| 训练中途没问题，训完歇一阵就"没卡" | `ORION_TASK_IDLE_TIME=3600` 空闲回收 |
| 设备节点时间是旧的（11-15 21:57） | 节点在 pod 启动时创建，之后不变，与"掉卡"无关 |

**唯一可信的可用性判据**：`torch.cuda.is_available()` / NVML 直连。
**绝不用 `nvidia-smi` 判断，绝不因此重启机器或重装驱动。**

## 四、排查命令（照抄可用）

```bash
# 1) 真假 nvidia-smi（看它报的是 orion 还是 NVIDIA 的用法）
nvidia-smi --version 2>&1 | head -3

# 2) 平台配置（配额 / 空闲回收 / 调度池）
cat /etc/orion/env/env.conf

# 3) 借卡记录（哪台机器、多少显存、虚拟 UUID）
orion-client-ctl lastlog 2>&1 | tail -20
orion-client-ctl netstats 2>&1 | head -5

# 4) 原始 NVML（不依赖 nvidia-smi）
python3 -c "
import ctypes
lib = ctypes.CDLL('libnvidia-ml.so.1')
print('nvmlInit', lib.nvmlInit_v2())
n = ctypes.c_uint(); lib.nvmlDeviceGetCount_v2(ctypes.byref(n)); print('卡数', n.value)
"

# 5) 最实际的判据
python -c "import torch; print(torch.cuda.is_available()); torch.zeros(4).cuda(); print('借到')"
```

## 五、对训练流程的影响（已落到脚本里）

- 训练前加「借卡重试」：`tbl50_train.py` 启动前先探测，借不到就等，**不把平台限流当代码错误**。
- 长时间训练（>1h）反而安全：GPU 一直在用，不会被判空闲。
- 评估/推理这类短任务，每次开始前重新借卡，属正常，不必惊慌。

## 六、顺带确认的一件事

机器上有 **2 张物理 A40**（`/sys/bus/pci/devices/0000:0b:00.0`、`0000:14:00.0`，都是 0x030200），
但**容器里只分到 1 张 vGPU**（`ORION_GMEM=46059`、`ORION_RATIO=100`）。
`/proc/driver/nvidia/gpus/` 能看到两张，是因为那个目录是宿主机的全局视图，不代表你能用两张。

---

## 池子满了怎么重新申请 GPU（11-18 WorkBuddy 会话1 实测，负责人核过）

> 用户 11-18 要求「重新申请 GPU，方法在文档里」。

### 一、先看池子缺什么

```bash
orion-client-ctl lastlog 2>&1 | tail -6
```

11-18 池子满时的原文：

```
[WARNING] Fail to get resource from Controller. error: not enough vdevice available,
  Filtered details: FORMAT ['reason': number of devices],
  ['not enough ratio': 20], ['device name mismatch': 16], ['target ip mismatch': 8]
```

`not enough ratio: 20` = 20 台同名 A40 **都被占满**（我们申请整卡：`ORION_RATIO=100`、
`ORION_GMEM=46059`）。不是配置错，也不是卡坏。

### 二、试过、**不管用**的路子（别再花时间）

| 做法 | 结果 |
|---|---|
| `ORION_RES_SHARED_ALL=1`（超分算力+显存） | 仍 `insufficient GPU resources` |
| `ORION_RES_SHARED_CORE=1`（只超分算力） | 同上 |
| `ORION_CROSS_NODE=1` | 同上 |
| `ORION_RES_PRIORITY=8 ORION_ACTIVELY_PREEMPT=true` | 同上 |
| `orion-client-ctl run -r 30 -m 8000 ...` | `Client not Installed/Running.`（容器内该子命令不可用） |

原因：这些变量是**提交任务/创建开发环境时**由平台写进 pod 规格的；容器已经起来了，
改环境变量不会重新走调度。

### 三、真正管用的两条（平台文档）

1. **排队等**：文档「排队管理」——资源不足时任务照样能提交，等别的任务释放后自动拿到资源。
   落到我们这边就是**每 5 分钟重试一次**的循环（`wait_and_train960.sh`），不要 60 秒高频刷。
2. **停止 → 启动开发环境**：文档「管理开发环境」——重启会重新提交 pod、重新调度（IP 会变），
   这才是真正意义上的"重新申请"。这一步只能人在平台上点。

### 四、实测

- 11-18 14:56 池子刚好空出一张，**第 1 次重试就借到**。多数时候是时机问题，挂个 5 分钟一次的
  重试循环比人盯着刷有效。
- **一个任务只挂一个重试循环**：11-18 因为叠了两个 60 秒循环，抢到卡后同时起了 9 个训练进程
  抢同一个输出目录，白烧半小时。循环里用 `best.pt` 是否存在当退出条件。
