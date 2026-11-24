# -*- coding: utf-8 -*-
"""任务-058 · 导出核对页数据：每段一个 JSON（按需加载，避免 26MB 全内嵌）。

数据来源（ks2）：/gemini/data-1/wb058/f/H_hum40_*.npz
输出：/gemini/data-1/wb058/page_data/v{vid}.json

每段 JSON 字段（照 040 compare.html 的 item 结构，去掉视频与 2D 冗余）：
  name / video_id / start / end / track_id / focal / session_key / width / height
  frames / fps / first_frame / j（T×17×3，世界系米，**保留 2 位小数**）/ center / radius
  ground_z / metrics（H 的骨误差等）/ n_labels / labels（该段的逐拍标注摘要）
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

DATA = "/gemini/data-1/wb058"
LABELS = "/gemini/code/zoo/rv58_labels.csv"
OUT = os.path.join(DATA, "page_data")
PNP = "/gemini/code/zoo/rv58_pnp.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pnp = json.load(open(PNP, encoding="utf-8"))
    labs = {}
    for r in csv.DictReader(open(LABELS, encoding="utf-8-sig")):
        if r.get("kind") in ("逐拍", "平台逐拍") and abs(float(r.get("t_sec") or 0)) > 1e-9:
            labs.setdefault(int(r["video_id"]), []).append(
                dict(t=round(float(r["t_sec"]), 3), tech=r.get("technique", ""),
                     track=str(r.get("track_id", "")), quality=r.get("quality", "")))
    n = 0
    for p in sorted(glob.glob(os.path.join(DATA, "f", "H_hum40_*.npz"))):
        b = os.path.basename(p)
        m = re.match(r"H_hum40_v(\d+)_(\d+)_(\d+)\.npz", b)
        if not m:
            continue
        vid = int(m.group(1))
        d = np.load(p, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        X = np.asarray(d["joints_cam"], np.float64)          # 相机系，米
        R = np.asarray(pnp[st["session_key"]]["R"], np.float64)
        t = np.asarray(pnp[st["session_key"]]["t"], np.float64).reshape(3)
        Xw = np.einsum("ij,nkj->nki", R, X) + t[None, None, :]   # 世界系（p_W = Rᵀ(p_C − t)）
        # 世界系：p_W = R^T (p_C - t) → 等价于 (p_C - t) @ R
        Xw = (X - t[None, None, :]) @ R
        T = len(Xw)
        # 中心/半径（用于相机取景，取全段包围盒）
        c = Xw.reshape(-1, 3).mean(0)
        rad = float(np.percentile(np.linalg.norm(Xw.reshape(-1, 3) - c, axis=1), 95)) + 0.2
        j = [[[round(float(v), 3) for v in pt] for pt in fr] for fr in Xw]
        rec = dict(name="v%d_%d_%d" % (vid, int(m.group(2)), int(m.group(3))),
                   video_id=str(vid), start=int(m.group(2)), end=int(m.group(3)),
                   track_id=int(d["track_id"]) if "track_id" in d.files else -1,
                   focal=round(float(st.get("focal", 0)), 2),
                   session_key=st.get("session_key", ""),
                   width=int(st.get("width", 0)), height=int(st.get("height", 0)),
                   frames=T, fps=round(float(d["fps"]), 3), first_frame=int(m.group(2)),
                   j=j, center=[round(float(x), 3) for x in c], radius=round(rad, 3),
                   ground_z=round(float(st.get("F", {}).get("ground_z", -0.76)), 3),
                   metrics=(d["settings"] and json.loads(str(d["settings"])).get("H", {}) or {}).get("diag", {}),
                   n_labels=len(labs.get(vid, [])),
                   labels=sorted(labs.get(vid, []), key=lambda x: x["t"])[:200])
        # metrics 里可能有 numpy 类型，转成基础类型
        try:
            json.dumps(rec["metrics"])
        except TypeError:
            rec["metrics"] = {}
        op = os.path.join(a.out, "v%d.json" % vid)
        json.dump(rec, open(op, "w", encoding="utf-8"), ensure_ascii=False)
        n += 1
        if n % 12 == 0:
            print("  %d 段…" % n, flush=True)
    print("导出 %d 段 → %s" % (n, a.out))
    tot = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out) if f.endswith(".json"))
    print("总大小 %.1f MB（平均 %.0f KB/段）" % (tot / 1e6, tot / 1e3 / max(n, 1)))


if __name__ == "__main__":
    main()
