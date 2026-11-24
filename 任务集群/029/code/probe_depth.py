# -*- coding: utf-8 -*-
"""探查第一代 Sapiens 深度 torchscript 模型的输入输出。"""
import torch

P = '/gemini/code/zoo/sapiens29/weights_root/depth/sapiens_1b_render_people_epoch_88_torchscript.pt2'
m = torch.jit.load(P, map_location='cpu')
print('type:', type(m).__name__)
try:
    print('schema:', m.forward.schema)
except Exception as e:
    print('schema err:', e)
code = str(m.code)
print('code 前 800 字:')
print(code[:800])
# 试跑一次随机输入，看输出形状
for shape in [(1, 3, 768, 1024), (1, 3, 1024, 768)]:
    try:
        x = torch.rand(*shape)
        with torch.no_grad():
            y = m(x)
        if isinstance(y, (tuple, list)):
            print(shape, '->', [tuple(t.shape) for t in y])
        else:
            print(shape, '->', tuple(y.shape))
    except Exception as e:
        print(shape, '失败:', type(e).__name__, str(e)[:200])
