# -*- coding: utf-8 -*-
"""任务-050：把「贴视频」的定稿轨迹画到画面上，出联系表给用户目视。

每个场次抽 8 帧（均匀覆盖全片，包含球员挡台面的帧），把该帧**自己的**四角画上去，
标帧号 / 段号 / 是否推断帧 / 该帧白线分。输出：
  每场一张横条 jpg（8 帧）+ 两张大拼板（前 10 场 / 后 10 场），拉回本机给用户看。

服务器上跑（视频在服务器）：
  python tbl50_contact.py --tl /gemini/data-1/tbl50_track/timeline.json
"""
import argparse
import json
import os

import cv2
import numpy as np

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"
OUT = "/gemini/data-1/tbl50_contact"
CW, CH = 400, 225          # 每格尺寸
BAR = 16                   # 每格下方文字条


def draw_cell(fr, quad, s, label, color):
    im = cv2.resize(fr, (CW, CH), interpolation=cv2.INTER_AREA)
    qq = np.round(np.asarray(quad, float) * s).astype(np.int32)
    cv2.polylines(im, [qq], True, color, 2, cv2.LINE_AA)
    for pt in qq:
        cv2.circle(im, tuple(pt), 2, color, -1, cv2.LINE_AA)
    cell = np.zeros((CH + BAR, CW, 3), np.uint8)
    cell[:CH] = im
    cv2.putText(cell, label, (4, CH + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (235, 235, 235), 1, cv2.LINE_AA)
    return cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tl", default="/gemini/data-1/tbl50_track/timeline.json")
    ap.add_argument("--n", type=int, default=8, help="每场抽几帧")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    idx = json.load(open(INDEX, encoding="utf-8"))
    rows = json.load(open(a.tl, encoding="utf-8"))
    os.makedirs(OUT, exist_ok=True)
    strips = []
    for r in rows:
        if not r.get("ok"):
            continue
        if a.only and r["sk"] not in set(a.only):
            continue
        sk = r["sk"]
        tl = r.get("timeline") or []
        if not tl:
            continue
        by_f = {int(e["f"]): e for e in tl}
        v = idx.get(sk, {})
        vp = os.path.join(VIDEOS, "v%s.mp4" % v.get("ref_video_id"))
        if not os.path.exists(vp):
            print("%-26s 无视频" % sk, flush=True)
            continue
        n = int(r.get("n_frames") or 0)
        targets = np.linspace(int(n * 0.08), int(n * 0.92), a.n).astype(int)
        cap = cv2.VideoCapture(vp)
        i = 0
        cells = []
        for t in targets:
            # 找离目标最近的采样帧
            f = min(by_f, key=lambda x: abs(x - int(t)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, fr = cap.read()
            if not ok:
                continue
            s = CW / float(fr.shape[1])
            e = by_f[f]
            col = (0, 165, 255) if e.get("inferred") else (0, 235, 0)
            lab = "f%d s%d%s w%.0f" % (f, int(e.get("seg", 0)),
                                       " INF" if e.get("inferred") else "",
                                       float(e.get("white") or 0))
            cells.append(draw_cell(fr, e["quad"], s, lab, col))
        cap.release()
        if not cells:
            continue
        strip = np.zeros((CH + BAR + 20, CW * len(cells), 3), np.uint8)
        for k, c in enumerate(cells):
            strip[:c.shape[0], k * CW:(k + 1) * CW] = c
        cv2.putText(strip, "%s  %s  段%d  res %.2fpx  采样帧 %d" % (
            sk[:30], r.get("kind"), r.get("n_seg") or 1,
            r.get("res_med") if r.get("res_med") is not None else -1, len(tl)),
                    (4, CH + BAR + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        strips.append(strip)
        cv2.imwrite(os.path.join(OUT, sk.replace("__", "-") + ".jpg"), strip,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("%-26s 联系表 %d 帧" % (sk, len(cells)), flush=True)
    for bi in range(0, len(strips), 10):
        chunk = strips[bi:bi + 10]
        w = max(c.shape[1] for c in chunk)
        board = np.zeros((sum(c.shape[0] for c in chunk), w, 3), np.uint8)
        y = 0
        for c in chunk:
            board[y:y + c.shape[0], :c.shape[1]] = c
            y += c.shape[0]
        p = os.path.join(OUT, "_board%d.jpg" % (bi // 10 + 1))
        cv2.imwrite(p, board, [cv2.IMWRITE_JPEG_QUALITY, 82])
        print("拼板 %s %dx%d" % (p, board.shape[1], board.shape[0]), flush=True)
    print("CONTACT_OK %d 场 → %s" % (len(strips), OUT))


if __name__ == "__main__":
    main()
