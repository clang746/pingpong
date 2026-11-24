# -*- coding: utf-8 -*-
"""把 058 的 72 段转成 040 compare.html 的 item 结构（含 kp/bbx，视频走外部路径）。

输出：/gemini/data-1/wb058/items58.json（list，72 条）
字段照 040：name/method/video_id/start/end/track_id/focal/session_key/width/height/
            frames/fps/first_frame/j/center/radius/ground_z/kp/leg_*/bbx/metrics
视频：不内嵌，另给 ext 键（video_id_start_end → 相对路径 v58/v{vid}.mp4）
"""
import glob
import json
import os
import re

import numpy as np

DATA = "/gemini/data-1/wb058"
PNP = "/gemini/code/zoo/rv58_pnp.json"
OUT = os.path.join(DATA, "items58.json")
TB = os.path.join(DATA, "timebase_fast.json")


def main():
    pnp = json.load(open(PNP, encoding="utf-8"))
    tb = json.load(open(TB, encoding="utf-8"))
    items, ext = [], {}
    for p in sorted(glob.glob(os.path.join(DATA, "f", "H_hum40_*.npz"))):
        b = os.path.basename(p)
        m = re.match(r"H_hum40_v(\d+)_(\d+)_(\d+)\.npz", b)
        vid, s0, s1 = int(m.group(1)), int(m.group(2)), int(m.group(3))
        d = np.load(p, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        sk = st.get("session_key", "")
        if sk not in pnp:
            print("v%d 缺标定，跳过" % vid)
            continue
        R = np.asarray(pnp[sk]["R"], np.float64)
        t = np.asarray(pnp[sk]["t"], np.float64).reshape(3)
        Xc = np.asarray(d["joints_cam"], np.float64)
        Xw = (Xc - t[None, None, :]) @ R                     # 世界系
        T = len(Xw)
        kp = np.asarray(d["kp2d"], np.float64) if "kp2d" in d.files else np.zeros((T, 17, 3))
        bbx = np.asarray(d["bbx_xyxy"], np.float64) if "bbx_xyxy" in d.files else np.zeros((T, 4))
        c = Xw.reshape(-1, 3).mean(0)
        rad = float(np.percentile(np.linalg.norm(Xw.reshape(-1, 3) - c, axis=1), 95)) + 0.2
        fps = float(tb["v%d" % vid]["src_fps"])
        key = "%d_%d_%d" % (vid, s0, s1)
        items.append(dict(
            name="058_v%d_%d_%d" % (vid, s0, s1),
            method="H_hum40（058 全量）", video_id=str(vid), start=int(s0), end=int(s1),
            track_id=int(d["track_id"]) if "track_id" in d.files else -1,
            focal=round(float(st.get("focal", 0)), 2), focal_source=st.get("focal_source", ""),
            focal_note=st.get("focal_note", ""), session_key=sk,
            width=int(st.get("width", 0)), height=int(st.get("height", 0)),
            person_confidence=st.get("person_confidence", "ok"), votes={},
            frames=T, fps=round(fps, 3), first_frame=int(s0),
            j=[[[round(float(v), 3) for v in pt] for pt in fr] for fr in Xw],
            center=[round(float(x), 3) for x in c], radius=round(rad, 3),
            ground_z=round(float(st.get("F", {}).get("ground_z", -0.76)), 3),
            kp=[[[round(float(pt[0])), round(float(pt[1])), round(float(pt[2]), 2)] for pt in fr] for fr in kp],
            bbx=[[round(float(v)) for v in fr] for fr in bbx],
            metrics={}, img=None, ext="v58/v%d.mp4" % vid))
        ext[key] = "v58/v%d.mp4" % vid
    json.dump(dict(items=items, ext=ext), open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print("导出 %d 条 → %s（%.1f MB）" % (len(items), OUT, os.path.getsize(OUT) / 1e6))


if __name__ == "__main__":
    main()
