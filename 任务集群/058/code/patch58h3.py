# -*- coding: utf-8 -*-
"""batch58_h 补丁 v3：H_ 文件已存在则跳过（幂等，补跑缺失段不重算）。"""
import io

p = "/gemini/code/zoo/rv58/code/batch58_h.py"
s = io.open(p, encoding="utf-8").read()
a = """    if a.skip:
        files = files[a.skip:]"""
b = """    if a.skip:
        files = files[a.skip:]
    # 058：幂等——该段 H 已有产物就跳过（补跑只算缺的）
    import re as _re
    _kept = []
    for _p in files:
        _b = os.path.basename(_p)                      # F_hum40_v113_0_5551.npz
        _h = os.path.join(a.dir, _b.replace("F_hum40_", "H_hum40_"))
        if os.path.exists(_h):
            continue
        _kept.append(_p)
    print("待跑 %d 段（已有 H 的跳过 %d 段）" % (len(_kept), len(files) - len(_kept)), flush=True)
    files = _kept"""
assert a in s
s = s.replace(a, b, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("patched h v3")
