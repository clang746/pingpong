#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
逐拍标注工具 —— 在**整段未切断的视频**上标注。

设计原则(用户 2026-08-30 定):
    标注者看整段视频,自己发现哪一拍需要标就暂停,在当前时刻记一条。
    **不切片**:切成碎片会强迫标注者跟着系统的挥拍分段走,而那个分段本身
    可能是错的;而且几十个文件来回点开非常难用。

    所以系统检测到的挥拍只作为**时间轴上的灰色刻度**提示,可以一键跳过去,
    但标注者完全可以无视它们,在任何时刻记录任何一拍。

标注结果直接写盘(不用下载再导入):
    E:\pingpong_data\标注工具\标注结果.csv
    列: 视频文件名,时间点秒,动作类型,身体动作是否规范,主要姿态缺陷,
        非姿态问题,备注,标注时间

启动: 双击 启动标注工具.bat  (或 python webapp/label_server.py)
"""
import csv, glob, io, os, re, sys, time
from urllib.parse import unquote

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse, Response

RA = "E:/pingpong_data/reference_analysis"
OUT_DIR = "E:/pingpong_data/标注工具"
CSV_PATH = os.path.join(OUT_DIR, "标注结果.csv")
COLS = ["视频文件名", "时间点秒", "动作类型", "身体动作是否规范",
        "主要姿态缺陷", "非姿态问题", "备注", "标注时间"]

app = FastAPI(title="乒乓逐拍标注")
_VIDEOS = None


def taxonomy():
    from technique_taxonomy import TAXONOMY
    return {g: [[s, cn] for s, cn, _a in items] for g, items in TAXONOMY.items()}


def defects():
    import build_label_batch as blb
    return {"posture": [n for n, _d in blb.POSTURE_DEFECTS],
            "nonpose": list(blb.NON_POSTURE)}


def list_videos():
    """所有已分析且能找到源视频的片段。"""
    global _VIDEOS
    if _VIDEOS is not None:
        return _VIDEOS
    import make_scoring_package as msp
    from video_dedup import is_canonical
    from excluded_videos import is_excluded
    out, seen = [], set()
    for sub in sorted(os.listdir(RA)):
        d = os.path.join(RA, sub)
        if not os.path.isdir(d):
            continue
        for vd in sorted(glob.glob(os.path.join(d, "*"))):
            if not os.path.isdir(vd):
                continue
            name = os.path.basename(vd)
            if name in seen or not is_canonical(name) or is_excluded(name):
                continue
            if not glob.glob(os.path.join(vd, "*_angles.csv")):
                continue
            src = msp.resolve_source(sub, name)
            if not src:
                continue
            seen.add(name)
            # 播放**原视频**,骨架由前端用 canvas 实时叠加。
            # 为什么不直接播放预渲染的 _skeleton.mp4:那是 OpenCV 写的 mp4v 编码,
            # 浏览器放不了(实测 DEMUXER_ERROR_NO_SUPPORTED_STREAMS,只认 H.264)。
            # 用 canvas 叠加反而更好:不用转码、暂停逐帧时骨架也跟着走。
            has_kp = os.path.exists(os.path.join(vd, name + "_keypoints.npz"))
            out.append({"name": name, "subset": sub, "dir": vd,
                        "path": msp.ascii_video(src, name),
                        "skeleton": has_kp})
    # 有骨架的排前面
    out.sort(key=lambda v: (not v["skeleton"], v["subset"], v["name"]))
    _VIDEOS = out
    return out


def find_video(name):
    for v in list_videos():
        if v["name"] == name:
            return v
    return None


def stroke_hints(vd):
    """系统检测到的挥拍时刻(只作提示,标注者可无视)。"""
    try:
        from compare_to_reference import read_angle_csv, find_contacts, infer_fps
        ac = glob.glob(os.path.join(vd, "*_angles.csv"))
        if not ac:
            return []
        cols = read_angle_csv(ac[0])
        f = infer_fps(cols)
        return [round(c / f - 0.12, 2)
                for c in find_contacts(cols["wrist_speed_px_s"], f)]
    except Exception:
        return []


def read_labels():
    if not os.path.exists(CSV_PATH):
        return []
    for enc in ("utf-8-sig", "gbk", "gb18030"):
        try:
            with open(CSV_PATH, encoding=enc) as f:
                return list(csv.DictReader(f))
        except (UnicodeDecodeError, LookupError):
            continue
    return []


def write_labels(rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = CSV_PATH + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, CSV_PATH)


@app.get("/api/videos")
def api_videos():
    labs = read_labels()
    cnt = {}
    for r in labs:
        cnt[r.get("视频文件名", "")] = cnt.get(r.get("视频文件名", ""), 0) + 1
    return [{"name": v["name"], "subset": v["subset"],
             "skeleton": v["skeleton"],
             "labeled": cnt.get(v["name"], 0)} for v in list_videos()]


@app.get("/api/meta/{name}")
def api_meta(name: str):
    v = find_video(unquote(name))
    if not v:
        return JSONResponse({"error": "找不到该视频"}, status_code=404)
    return {"name": v["name"], "hints": stroke_hints(v["dir"]),
            "labels": [r for r in read_labels()
                       if r.get("视频文件名") == v["name"]],
            "taxonomy": taxonomy(), "defects": defects()}


@app.get("/api/keypoints/{name}")
def api_keypoints(name: str):
    """关键点序列 → 前端 canvas 叠加用。

    只发画骨架需要的那些点、坐标取一位小数,把体积压下来
    (一段 1000 帧的视频约 300KB JSON,浏览器一次读完即可)。
    """
    v = find_video(unquote(name))
    if not v:
        return JSONResponse({"error": "找不到"}, status_code=404)
    from skeleton_sequence import load_keypoints
    got = load_keypoints(v["dir"], v["name"])
    if got is None:
        return {"has": False}
    kp, sc, frames, fps = got
    import analyze_reference_video as arv
    keep = sorted({i for pair in arv.SKELETON for i in pair})
    idx = {j: k for k, j in enumerate(keep)}
    pts = [[[round(float(kp[i, j, 0]), 1), round(float(kp[i, j, 1]), 1),
             round(float(sc[i, j]), 2)] for j in keep]
           for i in range(len(frames))]
    return {"has": True, "fps": fps, "min_score": arv.MIN_SCORE,
            "frames": [int(f) for f in frames], "joints": keep,
            "bones": [[idx[a], idx[b]] for a, b in arv.SKELETON],
            "pts": pts}


@app.post("/api/label")
async def api_label(req: Request):
    b = await req.json()
    rows = read_labels()
    rows.append({
        "视频文件名": b.get("video", ""),
        "时间点秒": round(float(b.get("t", 0)), 2),
        "动作类型": b.get("tech", ""),
        "身体动作是否规范": b.get("ok", ""),
        "主要姿态缺陷": b.get("defect", ""),
        "非姿态问题": b.get("nonpose", ""),
        "备注": b.get("note", ""),
        "标注时间": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    write_labels(rows)
    return {"ok": True, "n": len(rows)}


@app.post("/api/delete")
async def api_delete(req: Request):
    b = await req.json()
    video, t = b.get("video", ""), float(b.get("t", -1))
    rows = read_labels()
    keep, removed = [], 0
    for r in rows:
        try:
            same = (r.get("视频文件名") == video
                    and abs(float(r.get("时间点秒", 1e9)) - t) < 0.01)
        except ValueError:
            same = False
        if same and not removed:
            removed = 1
            continue
        keep.append(r)
    write_labels(keep)
    return {"ok": True, "removed": removed}


@app.get("/video/{name}")
def api_video(name: str, request: Request):
    """带 Range 支持的视频流 —— 没有它浏览器就没法拖动进度条。"""
    v = find_video(unquote(name))
    if not v:
        return Response(status_code=404)
    path = v["path"]
    size = os.path.getsize(path)
    rng = request.headers.get("range")
    if not rng:
        def whole():
            with open(path, "rb") as f:
                while True:
                    ch = f.read(1024 * 512)
                    if not ch:
                        break
                    yield ch
        return StreamingResponse(whole(), media_type="video/mp4",
                                 headers={"Accept-Ranges": "bytes",
                                          "Content-Length": str(size)})
    m = re.match(r"bytes=(\d*)-(\d*)", rng)
    start = int(m.group(1)) if m and m.group(1) else 0
    end = int(m.group(2)) if m and m.group(2) else size - 1
    end = min(end, size - 1)
    length = end - start + 1

    def part():
        with open(path, "rb") as f:
            f.seek(start)
            left = length
            while left > 0:
                ch = f.read(min(1024 * 512, left))
                if not ch:
                    break
                left -= len(ch)
                yield ch
    return StreamingResponse(part(), status_code=206, media_type="video/mp4",
                             headers={"Content-Range": f"bytes {start}-{end}/{size}",
                                      "Accept-Ranges": "bytes",
                                      "Content-Length": str(length)})


@app.get("/", response_class=HTMLResponse)
def index():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "label_ui.html")
    with io.open(p, encoding="utf-8") as f:
        return f.read()


def _probe(port):
    """看看这个端口上是不是已经跑着我们自己的标注服务。"""
    import json as _json
    import urllib.request
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/videos", timeout=3)
        return True
    except Exception:
        return False


def _pick_port(start=8610, tries=10):
    """→ (端口, 是否已在运行)。

    为什么要这段: 上一次启动没关干净时,直接 bind 会抛
    `[Errno 10048] 通常每个套接字地址只允许使用一次`,
    对使用者来说这是一句看不懂的报错,而实际上服务好好地跑着 ——
    只要打开浏览器就能用。所以这里先探一下:
      已经是我们的服务 → 不重复启动,直接叫浏览器打开
      被别的程序占了   → 自动换下一个端口,不让使用者卡住
    """
    import socket
    for p in range(start, start + tries):
        if _probe(p):
            return p, True
        s = socket.socket()
        try:
            s.bind(("127.0.0.1", p))
            return p, False
        except OSError:
            continue
        finally:
            s.close()
    return start, False


if __name__ == "__main__":
    import uvicorn
    import webbrowser
    os.makedirs(OUT_DIR, exist_ok=True)
    port, running = _pick_port()
    url = f"http://127.0.0.1:{port}"
    print("=" * 60)
    print("逐拍标注工具")
    print("=" * 60)
    if running:
        print(f"标注服务已经在运行(端口 {port}),不需要重复启动。")
        print(f"直接用浏览器打开:  {url}")
        print("(想彻底重启就先关掉那个黑窗口,或结束占用该端口的进程)")
        try:
            webbrowser.open(url)
        except Exception:
            pass
        sys.exit(0)
    if port != 8610:
        print(f"⚠️ 8610 被别的程序占用,已自动改用端口 {port}")
    print(f"浏览器打开:  {url}")
    print("标注结果实时写入:", CSV_PATH)
    print("按 Ctrl+C 停止")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
