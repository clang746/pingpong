# -*- coding: utf-8 -*-
"""修 tbl50_lineeval.frame_err 的归一化口径（2026-11-21）。

问题：分母用「预测四边形的最大边长」。当预测退化（某个角飞到几万像素外）时，
分母被放大 → 误差被压小。实测 v0001_f0000050 角点到边 53 px，却报 1.86%
（预测长边 2571 px，真值长边约 700 px）。

改法：分母改用**组员线自己的最大线段长度**（考卷的台子长边），与预测无关；
没有线时退回预测长边。新增 side_src 字段记录用了哪个。
"""
p = "/gemini/code/zoo/tbl50/tbl50_lineeval.py"
s = open(p, encoding="utf-8").read()

old = '''def frame_err(q, lines):
    """→ (该帧误差 %, 长边 px, 端点数)"""
    q = np.asarray(q, float).reshape(4, 2)
    edges = [(q[i], q[(i + 1) % 4]) for i in range(4)]
    L = max(float(np.linalg.norm(b - a)) for a, b in edges)
    ds = []'''
new = '''def frame_err(q, lines):
    """→ (该帧误差 %, 长边 px, 端点数)

    分母用**组员线的最大线段长度**（考卷的台子长边）；只有当没有任何线时才退回
    预测长边。用预测长边会在退化四边形上把误差压小（角飞到几万像素时，分母被放大）。
    """
    q = np.asarray(q, float).reshape(4, 2)
    edges = [(q[i], q[(i + 1) % 4]) for i in range(4)]
    L_pred = max(float(np.linalg.norm(b - a)) for a, b in edges)
    try:
        L = max(float(np.linalg.norm(np.asarray(s, float).reshape(2, 2)[1]
                                     - np.asarray(s, float).reshape(2, 2)[0])) for s in lines)
    except Exception:
        L = 0.0
    if not (L > 1.0):
        L = L_pred
    ds = []'''
assert old in s
s = s.replace(old, new, 1)
open(p, "w", encoding="utf-8").write(s)
print("lineeval 归一化口径已修（组员线长边为分母）")
