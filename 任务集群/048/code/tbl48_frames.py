# -*- coding: utf-8 -*-
"""任务-048：为平台「球台边缘批量标注」抽取候选帧（均匀按时间、稀疏、自动筛选）。

规则（用户 2026-11-13 拍板）：
  · 覆盖所有可播视频；每段按时间均匀抽 2~3 帧，**不密集连帧**
  · 总量 ≤500 张
  · 自动剔除：模糊帧（Laplacian 方差 <350）、无球台帧（LATTE 球台分割无掩膜）
  · 用户（老师）已手工标过的帧不再派给组员（click_corners.json / manual_infer.json）
  · 只写独立目录 _wb_048，不动平台库/页面/主干

输出：_wb_048/frames/*.jpg + frames_manifest.json
"""
import io
import json
import os
import shutil
import sqlite3
import sys
import tempfile

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G  # noqa: E402

PLAT_DB = DATA_ROOT + "/platform/pingpong.db"
OUT = DATA_ROOT + "/_wb_048"
FRAMES = os.path.join(OUT, "frames")
W044 = DATA_ROOT + "/_wb_044"

MAX_IMAGES = 500          # 硬上限
PER_VIDEO = 2             # 每段最多保留 2 帧（稀疏，避免连续帧）
MIN_GAP_SEC = 8.0         # 同段两帧至少隔 8 秒（用户：不要对连续帧密集标注）
SHARP_MIN = 350.0         # 清晰度门槛（480x270 Laplacian 方差，与 tbl44_sharp 一致）
TABLE_AREA_MIN = 0.025    # 最大球台掩膜至少占画面 2.5%（端视机位台面投影小）
YOLO_CONF = 0.08          # 放宽检出，避免误杀「只露半个台」的帧
N_TIMEPTS = 8             # 每段均匀取 8 个候选时刻，留足备选
EXCLUDE_SESSIONS = set()  # 老师已整段标过的场次（运行时从 044 自动补）
LATTE = os.path.normpath(os.path.join(
    HERE, "..", "_repos", "LATTE-MV", "TableTracker"))


def platform_rows():
    """只读副本，绝不打开真库写。"""
    q = os.path.join(tempfile.gettempdir(), "_pp_db_probe048.db")
    shutil.copy2(PLAT_DB, q)
    con = sqlite3.connect(q)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT id,orig_name,stored_path,session_key,duration,n_frames,fps,status"
        " FROM videos").fetchall()
    con.close()
    return [dict(r) for r in rows]


def labeled_frames():
    """老师已手工标过的 (session_key, 帧号) 集合 + 整段已标的场次。

    012/014 在点角页被整段逐帧手标过（manual_infer.json 里有 H），
    这些场次整段不再派给组员，避免重复劳动/结论打架。
    """
    out = set()
    for fn in ("click_corners.json", "manual_infer.json"):
        p = os.path.join(W044, "diag", fn)
        if not os.path.exists(p):
            continue
        d = json.load(io.open(p, encoding="utf-8"))
        for sk, items in d.items():
            if not isinstance(items, list):
                continue
            EXCLUDE_SESSIONS.add(sk)
            for e in items:
                fr = str(e.get("frame") or "")
                tag = fr.split("__f")[-1].split(".")[0]
                if tag.isdigit():
                    out.add((sk, int(tag)))
    return out


def sharpness(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (480, 270), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def main():
    os.makedirs(FRAMES, exist_ok=True)
    skip = labeled_frames()
    print("已标帧（排除）:", len(skip), "条", flush=True)

    # 球台分割模型（LATTE-MV 随仓库权重，CPU）
    os.chdir(LATTE)
    sys.path.insert(0, LATTE)
    from ultralytics import YOLO
    yolo = YOLO(os.path.join(LATTE, "models_yolo",
                             "yolov8n-seg-finetuned1.pt"))
    print("YOLO 就绪", flush=True)

    def table_area(bgr):
        r = yolo(bgr, verbose=False, conf=YOLO_CONF, device="cpu")[0]
        if r.masks is None or r.boxes is None:
            return 0.0, 0
        best, cnt = 0.0, 0
        Hh, Ww = bgr.shape[:2]
        for i, c in enumerate(r.boxes.cls):
            if int(c) != 0:
                continue
            m = (r.masks.data[i].cpu().numpy() > 0.5).astype(np.uint8)
            a = m.sum() / (m.shape[0] * m.shape[1])
            best = max(best, float(a))
            cnt += 1
        return best, cnt

    rows = platform_rows()
    cand = [r for r in rows
            if r["stored_path"] and os.path.isfile(r["stored_path"])
            and r["duration"] and float(r["duration"]) > 0
            and r["status"] == "processed"]
    print("候选视频:", len(cand), flush=True)
    print("整段排除（老师已逐帧标过）:", sorted(EXCLUDE_SESSIONS), flush=True)

    # 清单带**全部**可播视频：即使某段一张帧都没抽到（全是废帧），
    # 组员仍能给它标 1号/2号 握法、点「标完了」，这才叫「全部标完」。
    videos = [dict(video_id=v["id"],
                   session_key=v["session_key"] or ("视频" + str(v["id"])),
                   orig_name=v["orig_name"],
                   duration=round(float(v["duration"]), 1))
              for v in cand]

    manifest, saved = [], 0
    n_drop_blur = n_drop_notable = n_drop_labeled = 0
    n_skip_session = 0
    for vi, v in enumerate(cand):
        if v["session_key"] in EXCLUDE_SESSIONS:
            n_skip_session += 1
            continue
        if saved >= MAX_IMAGES:
            break
        dur = float(v["duration"])
        cap = cv2.VideoCapture(v["stored_path"])
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(dur * 30)
        # 均匀按时间取 8 个候选点（6%~94%），留足备选；两端避开片头/片尾黑屏
        times = [dur * (0.06 + 0.88 * i / (N_TIMEPTS - 1))
                 for i in range(N_TIMEPTS)]
        picks = [int(t / max(dur, 1e-6) * total) for t in times]
        got, kept_t = 0, []
        for fno in picks:
            if saved >= MAX_IMAGES or got >= PER_VIDEO:
                break
            t = fno / max(total, 1) * dur
            # 稀疏：和本段已留帧至少隔 MIN_GAP_SEC 秒
            if any(abs(t - u) < MIN_GAP_SEC for u in kept_t):
                continue
            # 老师已标过的帧及其邻域（±30 帧）不派给组员
            if any(k == v["session_key"] and abs(f - fno) <= 30
                   for k, f in skip):
                n_drop_labeled += 1
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fno))
            ok, im = cap.read()
            if not ok or im is None:
                continue
            sh = sharpness(im)
            if sh < SHARP_MIN:
                n_drop_blur += 1
                continue
            area, nbox = table_area(im)
            if area < TABLE_AREA_MIN:
                n_drop_notable += 1
                continue
            h0, w0 = im.shape[:2]
            if w0 > 960:                    # 统一缩到 960 宽，减小外网加载
                s = 960 / w0
                im = cv2.resize(im, None, fx=s, fy=s,
                                interpolation=cv2.INTER_AREA)
            name = "v%04d_f%07d.jpg" % (v["id"], fno)
            fp = os.path.join(FRAMES, name)
            okw, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 86])
            if not okw:
                continue
            open(fp, "wb").write(buf.tobytes())   # 中文路径安全写法
            manifest.append(dict(
                frame_id=name[:-4], video_id=v["id"],
                session_key=v["session_key"],
                orig_name=v["orig_name"],
                frame_no=fno, t_sec=round(fno / max(total, 1) * dur, 2),
                img="frames/" + name,
                W=im.shape[1], H=im.shape[0],
                sharp=round(sh, 1), table_area=round(area, 3),
                n_tables=nbox))
            saved += 1
            got += 1
            kept_t.append(t)
        cap.release()
        if (vi + 1) % 40 == 0:
            print("  进度 %d/%d 视频，已留 %d 帧" % (vi + 1, len(cand), saved),
                  flush=True)
    os.chdir(HERE)

    out = dict(
        total_frames=len(manifest),
        total_videos=len(videos),
        videos_with_frames=len(set(m["video_id"] for m in manifest)),
        limit=MAX_IMAGES, per_video=PER_VIDEO, min_gap=MIN_GAP_SEC,
        drop_blur=n_drop_blur, drop_no_table=n_drop_notable,
        drop_labeled=n_drop_labeled,
        excluded_sessions=sorted(EXCLUDE_SESSIONS),
        excluded_labeled=[[k, f] for k, f in sorted(skip)],
        videos=videos, frames=manifest)
    io.open(os.path.join(OUT, "frames_manifest.json"), "w",
            encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("→ frames_manifest.json：%d 帧 / %d 视频（其中 %d 段有帧）；"
          "剔除 糊=%d 无台=%d 已标=%d 整段排除=%d"
          % (len(manifest), len(videos), out["videos_with_frames"],
             n_drop_blur, n_drop_notable, n_drop_labeled, n_skip_session),
          flush=True)


if __name__ == "__main__":
    main()
