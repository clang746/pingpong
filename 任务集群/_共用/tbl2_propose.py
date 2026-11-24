# -*- coding: utf-8 -*-
"""任务-014 第 6 步：提议 + 验证。

① 第 5 步 20 个留一场次的预测，各跑一次 check()，做 2×2 表：
   验证器「过 / 不过」× 真实误差「≤30 / >30 px@1280」。
   **最危险的是「过但错」**（验证器放行、其实差得远），这种必须数出来。
② 用 model_all.pt 跑所有「没有任何球台记录」的场次：videos.status='processed'、
   按 session_key 取 MIN(id)、table_bg/<id>.jpg 已经存在、不在 table_calib 也不在
   table_unusable。没有背景帧缓存的只报个数，**不现算、不往 table_bg\\ 里写**。
③ 输出 proposals.json：{session_key: {ref_video_id, W, H, corners, peak_scores, check}}
   四角是背景帧像素、ring 排好顺序。字段名给 Claude 以后接 /table 页面用，别改。
④ 拼图 _wb_014\\提议拼图\\*.jpg，每张 12 个场次，缩到 320 宽，**只放本机**。

用法：python analysis/tbl2_propose.py
      python analysis/tbl2_propose.py --loso   # 只做 ①
"""
import argparse
import json
import os
import sqlite3
import sys
from paths import DATA_ROOT

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tbl2_check import check          # noqa: E402
from tbl2_train import (build_model, load_bases, predict, SAMPLES,  # noqa: E402
                        cv2_to_float, canvas_to_orig, to_canvas, decode, ring, OUT)

DB = os.environ.get("PINGPONG_DB", DATA_ROOT + "/platform\pingpong.db")
BG = os.path.join(os.path.dirname(DB), "table_bg")


def imread_u(p):
    import cv2
    return cv2.imdecode(np.fromfile(p, np.uint8), 1)


def table_2x2(rows):
    """验证器 × 真实误差 的 2×2 表。→ (表, 危险清单)"""
    cells = {("过", "≤30"): [], ("过", ">30"): [], ("不过", "≤30"): [], ("不过", ">30"): []}
    for r in rows:
        if r.get("err") is None or r.get("check") is None:
            continue
        v = r["check"]["verdict"]
        if v == "说不准":
            continue
        key = ("过" if v == "过" else "不过", "≤30" if r["err"] <= 30 else ">30")
        cells[key].append(dict(session_key=r["session_key"], err=round(r["err"], 2),
                               dev=r["check"].get("dev")))
    return cells, cells[("过", ">30")]


def load_model(path=None):
    import torch
    p = path or os.path.join(OUT, "model_all.pt")
    ck = torch.load(p, map_location="cpu")
    net = build_model(True, freeze_trunk=True)
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck


def propose_all(net):
    """对没有球台记录的场次逐一出提议。"""
    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    rows = con.execute(
        "SELECT session_key, MIN(id) vid FROM videos WHERE status='processed'"
        " AND session_key IS NOT NULL GROUP BY session_key").fetchall()
    have = {r[0] for r in con.execute("SELECT session_key FROM table_calib")}
    have |= {r[0] for r in con.execute("SELECT session_key FROM table_unusable")}
    meta = {}
    for sk, vid in rows:
        r = con.execute("SELECT width, height FROM videos WHERE id=?", (vid,)).fetchone()
        meta[sk] = (r[0], r[1])
    con.close()

    todo, no_bg = [], []
    for sk, vid in rows:
        if sk in have:
            continue
        p = os.path.join(BG, "%d.jpg" % vid)
        if os.path.exists(p):
            todo.append((sk, vid))
        else:
            no_bg.append((sk, vid))
    print("候选场次 %d 个（有背景帧），另外 %d 个没有背景帧缓存、跳过不现算" %
          (len(todo), len(no_bg)))

    out = {}
    for k, (sk, vid) in enumerate(todo, 1):
        im = imread_u(os.path.join(BG, "%d.jpg" % vid))
        if im is None:
            continue
        H, W = im.shape[:2]
        can, q0, mp = to_canvas(im, np.zeros((4, 2)))     # 只为了拿 mp
        q, sc, hm = predict(net, can, mp)
        c = check(q, W, H)
        out[sk] = dict(ref_video_id=int(vid), W=int(W), H=int(H),
                       corners=np.asarray(q, float).tolist(),
                       peak_scores=[float(x) for x in sc],
                       check=dict(a=c["a"], f=c["f"], dev=c["dev"], err=c["err"],
                                  verdict=c["verdict"],
                                  f_over_max=c.get("f_over_max")))
        if k % 20 == 0:
            print("  %d/%d" % (k, len(todo)), flush=True)
    return out, no_bg, len(todo)


def mosaics(prop, per=12, width=320):
    """按 过/不过/说不准 分组出拼图，每张 per 个场次。"""
    import cv2
    d = os.path.join(OUT, "提议拼图")
    os.makedirs(d, exist_ok=True)
    groups = {"过": [], "不过": [], "说不准": []}
    for sk, v in prop.items():
        groups[v["check"]["verdict"]].append(sk)
    n = 0
    for verdict, sks in groups.items():
        for i in range(0, len(sks), per):
            chunk = sks[i:i + per]
            tiles = []
            for sk in chunk:
                v = prop[sk]
                im = imread_u(os.path.join(BG, "%d.jpg" % v["ref_video_id"]))
                if im is None:
                    continue
                s = width / float(im.shape[1])
                t = cv2.resize(im, (width, max(1, int(im.shape[0] * s))))
                pts = (np.asarray(v["corners"]) * s).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(t, [pts], True, (0, 0, 255), 2)
                cv2.putText(t, "%s %s" % (verdict, sk[:20]), (4, 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
                cv2.putText(t, "%s %s" % (verdict, sk[:20]), (4, 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
                cv2.putText(t, "pk %.2f" % np.mean(v["peak_scores"]), (4, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                tiles.append(t)
            if not tiles:
                continue
            hmax = max(t.shape[0] for t in tiles)
            tiles = [t if t.shape[0] == hmax else cv2.copyMakeBorder(
                t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                for t in tiles]
            cols = 4
            while len(tiles) % cols:
                tiles.append(np.zeros_like(tiles[0]))
            rows = [np.hstack(tiles[j:j + cols]) for j in range(0, len(tiles), cols)]
            p = os.path.join(d, "%s_%02d.jpg" % (verdict, i // per + 1))
            cv2.imencode(".jpg", np.vstack(rows))[1].tofile(p)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loso", action="store_true")
    a = ap.parse_args()

    rows = json.load(open(os.path.join(OUT, "loso.json"), encoding="utf-8"))
    cells, danger = table_2x2(rows)
    print("== ① 验证器 × 真实误差（%d 个留一场次）==" % len(rows))
    print("%-8s %-10s %-10s" % ("", "误差≤30", "误差>30"))
    print("%-8s %-10d %-10d" % ("过", len(cells[("过", "≤30")]), len(cells[("过", ">30")])))
    print("%-8s %-10d %-10d" % ("不过", len(cells[("不过", "≤30")]), len(cells[("不过", ">30")])))
    if danger:
        print("过但错：", [(d["session_key"], d["err"], d["dev"]) for d in danger])
    json.dump({"%s|%s" % k: v for k, v in cells.items()},
              open(os.path.join(OUT, "verify_2x2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    if a.loso:
        return

    net, ck = load_model()
    prop, no_bg, n_todo = propose_all(net)
    json.dump(prop, open(os.path.join(OUT, "proposals.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    from collections import Counter
    cnt = Counter(v["check"]["verdict"] for v in prop.values())
    print("提议 %d 个场次：过 %d / 不过 %d / 说不准 %d" % (
        len(prop), cnt["过"], cnt["不过"], cnt["说不准"]))
    pk = [np.mean(v["peak_scores"]) for v in prop.values()]
    print("峰值分数 中位 %.2f（<0.15 的 %d 个，多半画面里没台）" % (
        float(np.median(pk)), sum(p < 0.15 for p in pk)))
    n = mosaics(prop)
    print("拼图 %d 张 → %s" % (n, os.path.join(OUT, "提议拼图")))
    json.dump(dict(n_todo=n_todo, n_no_bg=len(no_bg),
                   no_bg=[{"session_key": s, "vid": v} for s, v in no_bg],
                   counts=dict(cnt)),
              open(os.path.join(OUT, "proposals_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
