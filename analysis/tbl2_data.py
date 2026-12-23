# -*- coding: utf-8 -*-
"""任务-014 第 1 步：清点球台四角的数据家底。

读（全部只读）：
  - 库表 table_calib：20 条人标四角（src='human'），corners 是背景帧像素坐标，
    **点的顺序不固定**；
  - 库表 videos：width/height，用来和背景帧实际尺寸核对；
  - 背景帧 E:\\pingpong_data\\platform\\table_bg\\<ref_video_id>.jpg
    （table_detect.background() 合成：整段均匀 25 帧取中位数）；
  - 库表 table_unusable：9 个「标不了」的场次，只列进排除名单，
    既不当正样本也不当负样本（用户 11-02 的口径：标不了 ≠ 画面里没台）；
  - 可选弱真值 E:\\pingpong_data\\table_label_results.json 里 status=='good' 的 11 条，
    扣掉已在 table_calib 的 3 条和 wang_demo，剩 7 条 web_*。这些是
    detect_table 的自动结果、人按键判了「准」，不是人点的，只单列，不进训练。

角点统一用 pnp_long_edge.ring() 排序：左上起、图像里顺时针。
像素误差统一乘 1280/max(W,H)，记作 px@1280。

输出 E:\\pingpong_data\\_wb_014\\samples.json
用法：python analysis/tbl2_data.py
"""
import json
import os
import sqlite3
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pnp_long_edge import ring  # noqa: E402

DB = os.environ.get("PINGPONG_DB", r"E:\pingpong_data\platform\pingpong.db")
BG = os.path.join(os.path.dirname(DB), "table_bg")
OUT = r"E:\pingpong_data\_wb_014"
WEAK_JSON = r"E:\pingpong_data\table_label_results.json"


def imread_u(path):
    """中文路径下 cv2.imread 会静默失败，统一走 imdecode。"""
    buf = np.fromfile(path, np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, 1)


def main():
    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    rows = con.execute(
        "SELECT session_key, corners, ref_video_id, flip, center_score, src"
        " FROM table_calib ORDER BY session_key").fetchall()
    unusable = con.execute(
        "SELECT session_key, reason FROM table_unusable ORDER BY session_key").fetchall()
    vid_info = {}
    for vid, w, h, fps, nf, dur, sp in con.execute(
            "SELECT id, width, height, fps, n_frames, duration, stored_path FROM videos"):
        vid_info[vid] = dict(W=w, H=h, fps=fps, n_frames=nf, duration=dur, path=sp)
    con.close()

    samples, problems = [], []
    for sk, corners, rvid, flip, cscore, src in rows:
        q = np.asarray(json.loads(corners), float).reshape(4, 2)
        vi = vid_info.get(rvid, {})
        W, H = vi.get("W"), vi.get("H")
        bgp = os.path.join(BG, "%d.jpg" % rvid)
        im = imread_u(bgp) if os.path.exists(bgp) else None
        bg_ok = im is not None
        bh, bw = (im.shape[:2] if bg_ok else (None, None))
        match = bool(bg_ok and bw == W and bh == H)
        if not match:
            problems.append((sk, "库 %sx%s / 背景帧 %sx%s" % (W, H, bw, bh)))
        qr = ring(q)
        samples.append(dict(
            session_key=sk, ref_video_id=rvid, W=W, H=H,
            corners_raw=q.tolist(), corners=qr.tolist(),
            src=src, flip=flip, center_score=cscore,
            bg=bgp if bg_ok else None, bg_size=[bw, bh] if bg_ok else None,
            bg_match=match, scale_1280=1280.0 / max(W or 1, H or 1),
            fps=vi.get("fps"), duration=vi.get("duration")))

    # ---- 弱真值：自动检测 + 人按键判「准」，只单列，不进训练 ----
    weak, weak_dropped = [], []
    if os.path.exists(WEAK_JSON):
        res = json.load(open(WEAK_JSON, encoding="utf-8"))
        have = {s["session_key"] for s in samples}
        unu = {u[0] for u in unusable}
        for sk, v in sorted(res.items()):
            if v.get("status") != "good":
                continue
            if sk in have or sk in unu:
                weak_dropped.append((sk, "已在 table_calib" if sk in have else "已标不了"))
                continue
            # web_* 的参考视频：该场次 status='processed' 里 id 最小的那个
            con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
            r = con.execute("SELECT MIN(id) FROM videos WHERE session_key=? AND status='processed'",
                            (sk,)).fetchone()
            con.close()
            rvid = r[0] if r else None
            if rvid is None:
                weak_dropped.append((sk, "库里没有该场次的 processed 视频"))
                continue
            vi = vid_info.get(rvid, {})
            W, H = vi.get("W"), vi.get("H")
            bgp = os.path.join(BG, "%d.jpg" % rvid)
            im = imread_u(bgp) if os.path.exists(bgp) else None
            if im is None:
                weak_dropped.append((sk, "没有背景帧缓存 %d.jpg" % rvid))
                continue
            q = ring(np.asarray(v["corners"], float).reshape(4, 2))
            weak.append(dict(session_key=sk, ref_video_id=rvid, W=W, H=H,
                             corners=q.tolist(), src="detect_table+human_ok",
                             bg=bgp, bg_size=list(im.shape[1::-1]),
                             bg_match=bool(im.shape[1] == W and im.shape[0] == H),
                             scale_1280=1280.0 / max(W or 1, H or 1)))

    out = dict(
        n_truth=len(samples),
        note="corners 为 ring() 排序后（左上起、图像内顺时针）；scale_1280 把像素误差换算到 1280 长边",
        samples=samples,
        n_unusable=len(unusable),
        unusable=[dict(session_key=a, reason=b) for a, b in unusable],
        n_weak=len(weak),
        weak_truth=weak,
        weak_dropped=weak_dropped,
        problems=problems,
    )
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "samples.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 打印清点结果 ----
    print("%-28s %6s %6s %5s %6s %s" % ("场次", "W", "H", "尺子", "中线分", "背景帧"))
    for s in samples:
        print("%-28s %6d %6d %5.2f %6.2f %s" % (
            s["session_key"], s["W"], s["H"], s["scale_1280"],
            s["center_score"] if s["center_score"] is not None else -1,
            "OK" if s["bg_match"] else "不一致 %s" % (s["bg_size"],)))
    from collections import Counter
    wh = Counter("%dx%d" % (s["W"], s["H"]) for s in samples)
    print("\n分辨率分布:", dict(wh))
    print("真值 %d 条，尺寸一致 %d 条，排除 %d 个，弱真值 %d 条" % (
        len(samples), sum(s["bg_match"] for s in samples), len(unusable), len(weak)))
    print("排除名单:", [u[0] for u in unusable])
    print("弱真值:", [w["session_key"] for w in weak])
    print("弱真值里被扣掉的:", weak_dropped)
    if problems:
        print("!! 尺寸不一致:", problems)
    print("→", p)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
