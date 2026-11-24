# -*- coding: utf-8 -*-
"""任务-058：建 person_map（每段选目标人）+ 估算用。
选人口径（049 L5 的简化版，先跑通再看要不要升级）：
  1) 有逐拍标注且 track_id 有值 → 用该 track（标注的人就是被分析的人）；
  2) 否则取"框高中位最大"的 track（画面里最显著的人）。
  3) 两者冲突 / 只有一个 track → 记在 note 里；单 track 记 confidence=ok，note=single。
输出 person_map058.json（hum32_batch 格式）。
"""
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

SEGS = os.environ.get("S58", DATA_ROOT + "/_wb_058/segs058.json")
LABELS = os.environ.get("L58", DATA_ROOT + "/_labels_snapshot/labels_20261118.csv")
OUT = os.environ.get("O58", DATA_ROOT + "/_wb_058/person_map058.json")
POSE_DIR = "/gemini/data-1/pose"


def lab_tracks():
    import csv
    d = {}
    for r in csv.DictReader(open(LABELS, encoding="utf-8-sig")):
        if r["kind"] in ("逐拍", "平台逐拍") and r["track_id"] not in ("", None):
            d.setdefault(int(r["video_id"]), set()).add(int(r["track_id"]))
    return d


def main():
    segs = json.load(open(SEGS, encoding="utf-8"))
    lt = lab_tracks()
    import csv as _csv
    rows_lab = list(_csv.DictReader(open(LABELS, encoding="utf-8-sig")))
    clips, rows = [], []
    for s in segs:
        vid = s["video_id"]
        p = os.path.join(POSE_DIR, "v%d_persons.npz" % vid)
        tid, note, conf = None, "", "ok"
        if os.path.exists(p):
            P = np.load(p, allow_pickle=True)
            ids = sorted(int(k.split("_")[1]) for k in P.files if k.startswith("fr_"))
            hh = {}
            for i in ids:
                kp = np.asarray(P["kp_%d" % i], float)
                sc = np.asarray(P["sc_%d" % i], float)
                if len(kp) < 3:
                    continue
                y = kp[:, :, 1]
                h = np.nanpercentile(y, 95, axis=1) - np.nanpercentile(y, 5, axis=1) if kp.ndim == 3 else None
                hh[i] = float(np.nanmedian(h)) if h is not None else 0.0
            best = max(hh, key=hh.get) if hh else None
            labs = lt.get(vid, set())
            if len(labs) == 1:
                tid = list(labs)[0]
                note = "标注 track_id=%d" % tid
                if best is not None and best != tid:
                    note += "（但与最大框 track=%d 不同）" % best
                    conf = "ok"
            elif len(labs) > 1:
                # 11-21 修：多个标注 track 时**取标注记录数最多的那个**（考试考的是被标的人），
                # 不能取最大框——v98 曾因此选了 track 4（标注是 1/9/11），v117 选了 2（标注是 0/1）。
                cnt = {}
                for r in rows_lab:
                    if (str(r["video_id"]) == str(vid) and r.get("track_id") not in ("", None)
                            and r.get("kind") in ("逐拍", "平台逐拍")
                            and abs(float(r.get("t_sec") or 0)) > 1e-9):
                        try:
                            cnt[int(r["track_id"])] = cnt.get(int(r["track_id"]), 0) + 1
                        except Exception:
                            pass
                pool = {k: v for k, v in cnt.items() if k in labs} or cnt
                tid = max(pool, key=pool.get) if pool else (best if best is not None else sorted(labs)[0])
                note = "多个标注 track %s，取标注最多的 %s（记录数 %s）" % (sorted(labs), tid, pool.get(tid, 0))
            else:
                tid = best
                note = "无标注→最大框 track=%s（另有 %d 个 track）" % (tid, max(0, len(hh) - 1))
                if len(hh) == 1:
                    note = "single track"
            if tid is not None and tid not in hh:
                conf, note = "weak", note + "（该 track 帧不足）"
        else:
            conf, note = "weak", "缺 persons.npz"
        if tid is None:
            conf, note = "weak", note or "无可用 track"
        # 字段照 hum32_person.py 的 clip 结构补齐（batch 会读 votes/weighted）
        clips.append(dict(video_id=str(vid), session_key="v%d__%s" % (vid, s["session_key"]),
                          start_frame=0, end_frame=int(s["n_frames"] - 1),
                          n_anchor=1,
                          votes={str(tid): 1} if tid is not None else {},
                          weighted={str(tid): float(s["duration"])} if tid is not None else {},
                          target_track=tid, confidence=conf, note=note))
        rows.append((vid, s["duration"], tid, conf, note))
    pm = dict(videos={}, clips=clips, note="058：72 段全视频；选人=标注track_id优先，否则最大框")
    json.dump(pm, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    from collections import Counter
    print("写", OUT, len(clips), "段")
    print("confidence:", Counter(c["confidence"] for c in clips))
    print("track 分布:", Counter(c["target_track"] for c in clips).most_common(6))
    for r in sorted(rows, key=lambda x: -x[1])[:8]:
        print("  v%-4d %6.1fs track=%s %s | %s" % (r[0], r[1], r[2], r[3], r[4][:60]))


if __name__ == "__main__":
    main()
