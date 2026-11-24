# -*- coding: utf-8 -*-
"""对「千问在最清晰帧上框坏/框小」的无人标场次，换次清晰的帧重试千问。

背景：部分场次最清晰帧里球台被遮挡严重（学生站在台前）或根本没对准球台，
千问只能框出半台/背景远台（面积门禁正确拒绝）。但同一视频的其他帧里
球台可能更完整——本脚本对每场依次尝试第 2/3/4 清晰帧，
取第一个「面积 ≥3% 且白线分数合格」的结果，写回 qwen_sharp.json
（tag 标注 override=帧名）。

用法：python analysis/tbl44_retry.py [场次名 ...]   # 缺省 = 当前空着的无人标场次
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G          # noqa: E402
import tbl44_qwen_sam as QS     # noqa: E402

OUT = QS.OUT
DEFAULT_SESSIONS = ["students__007_506d9b", "students__012_360902",
                    "students__014_5339ba", "students__017_376c93",
                    "students__018_c3d918"]
MIN_AREA = 0.03
N_TRY = 5


def quad_ar(q):
    q = np.asarray(q, float)
    L = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    return float(max(L[0], L[2]) / max(min(L[0], L[2]), 1e-6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*", default=DEFAULT_SESSIONS)
    a = ap.parse_args()

    import tbl44_qwen as Q
    proc, model = Q.load_model(QS.os.path.join(OUT, "weights", "qwen3vl2b"))

    def qwen_fn(bgr):
        txt = Q.ask(proc, model, bgr, Q.PROMPTS["box"])
        return Q.parse_box(txt, bgr.shape[1], bgr.shape[0]), txt

    from ultralytics import SAM
    sam = SAM(QS.os.path.join(OUT, "weights", "sam2.1_b.pt"))

    idx = json.load(open(QS.os.path.join(OUT, "tbl44_index.json"),
                         encoding="utf-8"))
    sfp = QS.os.path.join(OUT, "diag", "sharp_filter.json")
    sharp = json.load(open(sfp, encoding="utf-8"))
    sfm = {r["sk"]: r for r in sharp}
    qwenp = QS.os.path.join(OUT, "diag", "qwen_sharp.json")
    qrows = json.load(open(qwenp, encoding="utf-8"))
    qm = {r["sk"]: r for r in qrows}

    import argparse as _ap
    ns = _ap.Namespace(max_w=960, skip_sam=False, frame="sharp", coarse=0.0)

    for sk in a.sessions:
        sf = sfm.get(sk)
        if not sf:
            print("%-26s 不在清晰度清单里，跳过" % sk)
            continue
        done = False
        for fr in sf["keep"][1:1 + N_TRY]:
            QS.SHARP[G.dir_of(sk)]["best"] = fr        # 换帧
            r = QS.run(sk, idx, qwen_fn, sam, ns)
            if not r or not r.get("ok"):
                print("  %-22s 失败/无框" % QS.os.path.basename(fr["path"]))
                continue
            q = np.asarray(r["best"]["quad"], float)
            area = abs(__import__("cv2").contourArea(q.astype(np.float32))) \
                / (r["W"] * r["H"])
            ar = quad_ar(q)
            ok = area >= MIN_AREA
            print("  %-22s area=%.3f AR=%.2f white=%.2f %s"
                  % (QS.os.path.basename(fr["path"]), area, ar,
                     r["best"]["white"], "✓ 采纳" if ok else "✗ 仍不合格"))
            if ok:
                r["best"]["tag"] += " @%s(换帧)" % QS.os.path.basename(fr["path"])
                r["note_frame"] = fr["path"]
                i = next((i for i, x in enumerate(qrows) if x["sk"] == sk), None)
                r2 = {k: v for k, v in r.items() if k != "masks"}   # ndarray 不可序列化
                if i is not None:
                    qrows[i] = r2
                else:
                    qrows.append(r2)
                done = True
                break
        if not done:
            print("%-26s 前 %d 个备选帧均无合格结果，保持现状" % (sk, N_TRY))

    json.dump(qrows, open(qwenp, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已写回 diag/qwen_sharp.json")


if __name__ == "__main__":
    main()
