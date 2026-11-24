# GPU 使用注意事项（重要，先读这一页）

> 这份说明是踩坑踩出来的。2026-11-17 我们连续两次把「平台回收 GPU」误判成「显卡掉线」，
> 白等了几小时。按下面判断，能省掉这类误判。

## 一句话

这个平台的 GPU **不是本机显卡**，是从平台服务器池里**借来的虚拟 GPU（vGPU）**。
`nvidia-smi` 显示 `Driver N/A` / `NO GPU FOUND` **不代表显卡坏了**。

## 平台机制（照实记录）

| 项 | 说明 |
|---|---|
| GPU 形态 | 虚拟 GPU（vGPU），从平台服务器池调度；**可能不在你登录的这台机器上** |
| 空闲回收 | **任务空闲 1 小时**，平台自动把 vGPU 收回（配置项 `ORION_TASK_IDLE_TIME=3600`） |
| 借不到时 | 报 `insufficient GPU resources` —— 池子里的空闲卡被别的任务占满了，**不是故障** |
| `nvidia-smi` | 已被平台替换成自家的 smi 工具；vGPU 未激活时它**固定**显示 `N/A` |

## 正确判断 GPU 能不能用

```python
import torch
print(torch.cuda.is_available())          # 只有 True 才是真的能用
print(torch.cuda.get_device_name(0))
```

或者更直接：

```bash
python -c "import torch; torch.zeros(4).cuda(); print('借到卡了')"
```

**不要用 `nvidia-smi` 判断。** 它显示 `N/A` 的时候，GPU 完全可能是好的
（实测：`nvidia-smi` 报 `Driver N/A` 的同时，`torch.cuda.is_available()` 返回 `True`，
小算子也能跑）。

## 现象对照表

| 你看到的 | 真实含义 | 怎么办 |
|---|---|---|
| `nvidia-smi` → `Driver N/A` / `NO GPU FOUND` | vGPU 未激活（可能被回收了） | 跑一行 torch 试；能用就无视它 |
| `insufficient GPU resources` | 池子里暂时没有空闲卡 | 等几分钟重试；**不要改代码、不要重装驱动** |
| 训练跑完过一阵再跑，说没卡 | 空闲 1 小时被平台回收 | 正常现象，重新借即可 |
| 训练中途报 CUDA OOM | 是你自己的显存不够 | 这才是真该调 batch/分辨率 |

## 什么时候会被回收 / 怎么避免

- **训练期间不会掉**：GPU 一直在用，平台不认为空闲。所以长训练（几小时）反而是安全的。
- **只在「用完歇着」之后掉**：所以「跑完 → 隔一阵再用」必然要重新借，属于正常。
- 如果两段任务之间要长期持有 GPU，中间别空超过 1 小时。
- **不要**为了「保住卡」而空转刷显存——这既浪费也算违规占用。

## 查自己借到的是哪张卡

```bash
orion-client-ctl lastlog     # 最近一次借卡记录（哪台机器、多少显存、GPU UUID）
orion-client-ctl netstats    # 与调度服务器的网络延迟
```

## 训练脚本里应该怎么写

借卡是有失败的可能的，**别把「借不到」当成「代码错了」**：

```bash
# 重试到借到为止（简单可靠）
for i in $(seq 1 20); do
  if python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "借到卡，开始训练"; break
  fi
  echo "第 $i 次没借到，等 30 秒"; sleep 30
done
python train.py
```

## 三条「不要」

1. **不要**看到 `nvidia-smi` 报 N/A 就去重启机器 / 重装驱动 —— 那不是你的问题，也不是驱动的问题。
2. **不要**把自己的进程被杀当成「卡坏了」——先看日志里是不是 OOM 或被平台抢占。
3. **不要**在多卡机器上假设「本机能用几张卡」——你能看到的卡数是平台分给你的，不是机器的全部。
