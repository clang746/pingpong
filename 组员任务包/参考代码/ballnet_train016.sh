#!/bin/bash
# 任务-016 第 5 步：用 OpenTTGames 微调 TrackNet
# 用法：./train016.sh smoke    -> debug 模式 1 epoch，验流水线
#       ./train016.sh full     -> 正式 30 epoch
set -u
cd /gemini/code/ballnet_016
PY=/root/miniconda3/envs/ballnet016/bin/python
CKPT=TrackNetV3/ckpts/TrackNet_best.pt
MODE=${1:-full}

if [ "$MODE" = "smoke" ]; then
  OUT=exp016_smoke
  EXTRA="--debug --epochs 1 --batch_size 4"
else
  OUT=exp016
  EXTRA="--epochs 30 --batch_size 8"
fi

echo "=== GPU 现状 ==="
$PY - <<'PYEOF'
import torch
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    print("GPU %s  %.2f/%.2f GB 空闲" % (p.name, free/1e9, total/1e9))
else:
    print("没有可用 GPU")
PYEOF

# 训练集/验证集规模
echo "=== 数据规模 ==="
for s in train val; do
  echo -n "$s: "
  ls -d data/$s/match*/frame/rally_* 2>/dev/null | wc -l
  echo " 个 rally"
done

$PY -u TrackNetV3/train.py \
  --model_name TrackNet --seq_len 3 --bg_mode concat \
  --init_ckpt "$CKPT" \
  --learning_rate 0.001 \
  --tolerance 4 \
  --save_dir "$OUT" \
  $EXTRA 2>&1
echo "=== TRAIN EXIT=$? ==="
