# -*- coding: utf-8 -*-
"""任务-023 方向四更新：改组员通知 Word 的 6 个段落，保持其余一字不动。"""
import os
import shutil
from docx import Document

BASE = r'E:\乒乓球动作识别\output\20261104-pingpong-notice\stage3\乒乓球项目四方向任务通知.docx'
BAK = r'E:\乒乓球动作识别\output\20261104-pingpong-notice\stage3\乒乓球项目四方向任务通知_方向四更新前.docx'

shutil.copy2(BASE, BAK)
print('备份:', os.path.basename(BAK))

NEW = {
    29: ('方向四 把 3D 人做得像真人（难度 ★★★★）', None),
    30: ('做什么：', '现在的 3D 人像火柴人，只有关节点和连线。你要把两名球员变成像 Blender 人体模型那样光滑的 3D 人体——身上附着很多点、连成光滑的表面，胖瘦、体型、四肢和躯干的轮廓要贴着视频里的真人。以现有 3D 模型输出的人体网格为起点，按人的轮廓和关键点贴合，同一个人前后一个体型。不管球拍和球，球台只当场景参照。'),
    31: ('为什么：', '火柴人缩略了太多细节，看不出人的轮廓。负责人这边在把火柴人做准，你做的是火柴人外面那层"皮"，两边不冲突，你不用等负责人那边。'),
    32: ('适合谁：', '会 Blender（Python 脚本）或 Unity，懂一点 3D 几何，会用 PyTorch 做优化。'),
    33: ('月底验收：', '光滑人体叠回原视频（贴合前后并排）+ 每段视频的轮廓重合度 + 两名球员加球台的光滑 3D 回放（能转视角）+ 同一个人体型一致 + 配截图的失败清单 + 一条命令复现。'),
    39: ('方向四：', '在 Blender 里装 SMPL 插件，把人体模型平滑着色后从 4 个角度各截一张图。'),
}

d = Document(BASE)
ps = d.paragraphs
for i, (label, body) in NEW.items():
    p = ps[i]
    runs = p.runs
    if body is None:                       # 标题行：整段一个加粗 run
        assert len(runs) == 1 and runs[0].bold, f'[{i}] 标题结构不符'
        runs[0].text = label
    else:
        assert len(runs) >= 2 and runs[0].bold and not runs[1].bold, f'[{i}] run 结构不符'
        runs[0].text = label               # 加粗小标题保留原 run 格式
        runs[1].text = body                # 正文保留原 run 格式
        for r in runs[2:]:                 # 多余的旧 run（旧文里的局部加粗）删掉
            r._element.getparent().remove(r._element)
    print(f'[{i:02d}] 已改 -> {p.text[:36]}...')

d.save(BASE)
print('已保存原文件')

# ---- 自查：逐段对比 ----
a = Document(BAK)
b = Document(BASE)
pa = [p.text for p in a.paragraphs]
pb = [p.text for p in b.paragraphs]
assert len(pa) == len(pb), '段落数变了'
diffs = [i for i in range(len(pa)) if pa[i] != pb[i]]
print('\n段落数:', len(pa), '| 变化的段落:', diffs)
print('预期:', sorted(NEW))
print('一致吗:', diffs == sorted(NEW))
for i in diffs:
    ba = ''.join('B' if r.bold else '.' for r in a.paragraphs[i].runs)
    bb = ''.join('B' if r.bold else '.' for r in b.paragraphs[i].runs)
    print(f'\n[{i}] 样式 {a.paragraphs[i].style.name} | bold {ba} -> {bb}')
    print('  旧:', pa[i])
    print('  新:', pb[i])
    assert b.paragraphs[i].runs[0].bold, f'[{i}] 加粗小标题丢了'
# 表格也没动
print('\n表格数:', len(a.tables), '->', len(b.tables))
print('表格文本一致:', [[c.text for c in row.cells] for t in a.tables for row in t.rows] ==
      [[c.text for c in row.cells] for t in b.tables for row in t.rows])
