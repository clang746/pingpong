#!/bin/bash
# 任务-051 变体 C 批量：21 个 ok 段 × 4 相位，串行单进程（A40 无 NVLink 规矩）
# 每相位一次 GVHMR 模型加载，段间复用；gpu_big.lock 释放即删，每相位前 touch。
cd /gemini/code/zoo/rv49/code
mkdir -p /gemini/code/zoo/rv51
CASES=$(/gemini/code/envs/rv48/bin/python -c "
import json
v=json.load(open('/gemini/code/zoo/rv49/out/vote5.json',encoding='utf-8'))
ok=[k for k,r in v.items() if r['confidence']=='ok']
print(' '.join('%s:%s'%tuple(k.rsplit('_',1)) for k in ok))
")
echo "CASES: $CASES" >> /gemini/code/zoo/rv51/varc.log
for p in 0 1 2 3; do
  touch /gemini/code/zoo/gpu_big.lock
  echo "=== phase $p start $(date +%H:%M:%S) ===" >> /gemini/code/zoo/rv51/varc.log
  /gemini/code/envs/hum32_gvhmr/bin/python -u hum49_fps_ablation.py \
      --cases $CASES --strides 4 --phase $p \
      --out /gemini/code/zoo/rv51/varc_p$p >> /gemini/code/zoo/rv51/varc.log 2>&1
  echo "=== phase $p exit $? $(date +%H:%M:%S) ===" >> /gemini/code/zoo/rv51/varc.log
done
echo ALLDONE51 >> /gemini/code/zoo/rv51/varc.log
