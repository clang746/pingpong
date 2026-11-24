# -*- coding: utf-8 -*-
"""把 I 档（FlowHMR）增量注入 040 对比页，不重新生成整页。

为什么注入而不是重新跑 hum40_view.py：
  现有 compare.html 里的 G/H 档说明、tagOf 分支、review35_autosave.js、
  hub41 参数是别的会话后加的，主目录模板不是最新版；整页重生成会把它们全丢。
  注入只改三处：内嵌 D.items 追加、tagOf 加 I_ 分支、noteDesc 加 iNote。
  **旧 items 一律不重排**（批注按 video_id/start/end/method 定位，且兜底用下标）。

用法：
  python analysis/hum40_inject_flowhmr.py --dry     # 预演，不写文件
  python analysis/hum40_inject_flowhmr.py           # 正式注入（先备份）
  python analysis/hum40_inject_flowhmr.py --restore # 回滚到最近一次 .bak_before_I_*
"""
from __future__ import print_function

import argparse
import glob
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PAGE = DATA_ROOT + "/_wb_040\对比页\compare.html"
NPZ_DIR = DATA_ROOT + "/_wb_040\npz"
JUDGE = DATA_ROOT + "/_wb_040\对比页\判断_自动保存.json"
DATA_RE = re.compile(r'(<script id="data" type="application/json">)(.*?)(</script>)', re.S)

I_NOTE_JS = """  const iNote = (tagOf(it.method)==='I')
    ? '<div style="border-left:3px solid #818cf8;padding:6px 8px;margin:4px 0 6px;background:rgba(129,140,248,.08)">'+
      '<b>I 档 = FlowHMR 生成式单目 3D 人</b>（SMPL-H 52 关节 / 16 betas，30 fps，固定机位 static_camera）。'+
      '这里显示的是把 52 关节映射到 COCO17 后的骨架，头面 5 点由 head 近似、只用于可视化。'+
      '<br>它<b>只输出运动学</b>：没有 GRF、接触力或关节力矩；输出在重力对齐世界系、'+
      '<b>没有米制绝对尺度</b>，深度给的是常数偏移，别拿它量身高或落点。'+
      '<br><span style="color:#f59e0b">13/17 段只拍到膝盖以上：脚是生成模型按先验补出来的，'+
      '看着规矩也<b>不能当脚的位置数据</b>、不能进指标，只能看整体姿态与力的时序观感。</span>'+
      '</div>'
    : '';
"""


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def judge_count(p):
    if not os.path.isfile(p):
        return 0
    try:
        d = json.load(io.open(p, encoding="utf-8"))
        return len(d) if isinstance(d, dict) else len(d)
    except Exception:
        return -1


def load_items():
    import hum40_view
    files = sorted(glob.glob(os.path.join(NPZ_DIR, "I_hum40_*.npz")))
    if not files:
        raise RuntimeError("没有 I_hum40_*.npz，先跑 hum40_flowhmr.py")
    items = []
    for f in files:
        it = hum40_view.load_item(f)
        try:
            import hum32_metrics as M
            it["metrics"] = M.compute(f)
        except Exception:
            it["metrics"] = {}
        items.append(it)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args()

    if args.restore:
        baks = sorted(glob.glob(PAGE + ".bak_before_I_*"))
        if not baks:
            print("没有备份可回滚")
            return 1
        shutil.copy2(baks[-1], PAGE)
        print("已回滚到", baks[-1])
        return 0

    if not os.path.isfile(PAGE):
        print("页面不存在", PAGE)
        return 3
    new_items = load_items()
    print("待注入 I 档 %d 项" % len(new_items))

    s = io.open(PAGE, encoding="utf-8").read()
    m = DATA_RE.search(s)
    if not m:
        raise RuntimeError("找不到内嵌 data script")
    D = json.loads(m.group(2))
    old_n = len(D["items"])
    old_methods = sorted(set(x.get("method", "") for x in D["items"]))
    have = set((str(x.get("video_id")), x.get("start"), x.get("end"), x.get("method"))
               for x in D["items"])
    add = [x for x in new_items
           if (str(x.get("video_id")), x.get("start"), x.get("end"), x.get("method")) not in have]
    print("现有 %d 项 / 档 %s；新增 %d 项（已存在的会跳过，不重排、不覆盖）"
          % (old_n, old_methods, len(add)))

    D["items"] = D["items"] + add        # 只追加，旧下标一个不动
    new_json = json.dumps(D, ensure_ascii=False, separators=(",", ":"))
    out = s[:m.start(2)] + new_json + s[m.end(2):]

    # tagOf 加 I_ 分支
    tagold = "  if(mm.indexOf('H_')===0) return 'H';\n  return 'M2';"
    tagnew = "  if(mm.indexOf('H_')===0) return 'H';\n  if(mm.indexOf('I_')===0) return 'I';\n  return 'M2';"
    if "indexOf('I_')" not in out:
        if tagold not in out:
            raise RuntimeError("tagOf 结构变了，停手人工看")
        out = out.replace(tagold, tagnew, 1)
    # noteDesc 加 iNote
    if "const iNote" not in out:
        anchor = "  const H = it.H;"
        if anchor not in out:
            raise RuntimeError("找不到 hNote 定义位置，停手人工看")
        out = out.replace(anchor, I_NOTE_JS + anchor, 1)
        # 拼接行可能带手部图例（hHand，2026-11-10 加的）也可能不带，两种都认
        done = False
        for cur in ("q('noteDesc').innerHTML = fNote + gNote + hNote + hHand + legWarn +",
                    "q('noteDesc').innerHTML = fNote + gNote + hNote + legWarn +"):
            if cur in out:
                out = out.replace(cur, cur.replace("legWarn", "iNote + legWarn"), 1)
                done = True
                break
        if not done:
            raise RuntimeError("找不到 noteDesc 拼接，停手人工看")

    # 静态校验
    m2 = DATA_RE.search(out)
    D2 = json.loads(m2.group(2))
    assert len(D2["items"]) == old_n + len(add)
    want_methods = set(old_methods)
    if add:
        want_methods.add("I_hum40_flowhmr")
    assert set(x.get("method", "") for x in D2["items"]) == want_methods
    assert "review35_autosave.js" in out, "自动存盘脚本丢了"
    assert "indexOf('I_')" in out and "const iNote" in out
    # 这个页没有 hub41 参数：autosave.js 会从目录 _wb_040/对比页 推断出 p032，
    # server.py 的 PAGES 里 p032 是 040 会话维护的老条目，一个字都不用改。
    print("静态校验通过：items %d -> %d，autosave 引用在、tagOf/iNote 已加"
          % (old_n, len(D2["items"])))

    if args.dry:
        print("DRY RUN，未写文件")
        return 0

    ts = time.strftime("%Y%m%d_%H%M%S")
    bak = PAGE + ".bak_before_I_" + ts
    shutil.copy2(PAGE, bak)
    if os.path.isfile(JUDGE):
        shutil.copy2(JUDGE, JUDGE + ".bak_before_I_" + ts)
    j_before = (md5(JUDGE), judge_count(JUDGE)) if os.path.isfile(JUDGE) else ("", 0)

    tmp = PAGE + ".tmp"
    with io.open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(out)
    os.replace(tmp, PAGE)

    j_after = (md5(JUDGE), judge_count(JUDGE)) if os.path.isfile(JUDGE) else ("", 0)
    print("已写出 %s（%d 字节）" % (PAGE, os.path.getsize(PAGE)))
    print("备份 %s" % bak)
    print("判断文件 md5/条数 前=%s 后=%s 一致=%s"
          % (j_before, j_after, j_before == j_after))
    if j_before != j_after:
        print("!!! 判断文件变了，立刻用 --restore 回滚并查原因")
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
