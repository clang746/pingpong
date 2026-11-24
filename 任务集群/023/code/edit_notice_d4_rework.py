# -*- coding: utf-8 -*-
"""任务-023 方向四 Word 返工：只改 [2][10][33] 三段，其余一字不动。"""
import shutil, pathlib, hashlib
from docx import Document
from paths import DATA_ROOT

BASE = pathlib.Path(r'E:\乒乓球动作识别\output\20261104-pingpong-notice\stage3\乒乓球项目四方向任务通知.docx')
BAK = pathlib.Path(r'<DATA_ROOT>/_wb_023\通知文档旧版归档\stage3\乒乓球项目四方向任务通知_方向四Word返工前.docx')
BAK.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(BASE, BAK)
print('备份:', BAK)

d = Document(BASE)
ps = d.paragraphs

# [2] 副标题：整段一个普通 run
assert ps[2].text == '视频体检 · 球的轨迹与击球帧 · 球拍 · 数字孪生'
assert len(ps[2].runs) == 1
ps[2].runs[0].text = '视频体检 · 球的轨迹与击球帧 · 球拍 · 把 3D 人做得像真人'

# [10] 议题列表：只替换「方向四 数字孪生」这一处
old10 = ps[10].text
assert '方向四 数字孪生' in old10 and len(ps[10].runs) == 1
ps[10].runs[0].text = old10.replace('方向四 数字孪生', '方向四 3D 人像真人')

# [33] 月底验收：末尾补半句，保留加粗「月底验收：」
r = ps[33].runs
assert len(r) == 2 and r[0].bold and not r[1].bold and r[0].text == '月底验收：'
assert r[1].text.endswith('一条命令复现。')
r[1].text = r[1].text[:-1] + ' + 人和球台的相对位置要准（没有球台四角就手标）。'

d.save(BASE)
print('已保存:', BASE)

# ---- 逐段对比 ----
a = Document(BAK)
b = Document(BASE)
pa = [p.text for p in a.paragraphs]
pb = [p.text for p in b.paragraphs]
assert len(pa) == len(pb), '段落数变化'
diffs = [i for i in range(len(pa)) if pa[i] != pb[i]]
print('\n段落总数:', len(pa), '| 变化段落:', diffs)
assert diffs == [2, 10, 33], f'不止这 3 段变化: {diffs}'
for i in diffs:
    ba = ''.join('B' if x.bold else '.' for x in a.paragraphs[i].runs)
    bb = ''.join('B' if x.bold else '.' for x in b.paragraphs[i].runs)
    print(f'\n[{i}] style {a.paragraphs[i].style.name} | bold {ba} -> {bb}')
    print('  旧:', pa[i])
    print('  新:', pb[i])
    assert ba == bb, f'[{i}] 加粗结构变了'
assert ([[c.text for c in row.cells] for t in a.tables for row in t.rows] ==
        [[c.text for c in row.cells] for t in b.tables for row in t.rows]), '表格变了'
print('\n表格 1 个，文本一致；其余 48 段一字未动；加粗结构不变 ✓')
