# -*- coding: utf-8 -*-
"""任务-048：球台边缘批量标注 —— 平台接口模块（待合并，不直接改 server.py）。

合并方式（见 交接/待审批-任务048-球台边缘批量标注.md）：
  在 backend/server.py 末尾（uvicorn 启动块之前）追加：
      import sys as _s
      _s.path.insert(0, _analysis_path())
      import tbl48_api
      tbl48_api.mount(app, _need, _who, _deny, _W, _analysis_path)

约定：
  · 全部接口都经 _need(x_token, ("annotator","admin")) 鉴权（与 /table 一致）
  · 图片走 ?t= 令牌（<img src> 发不出自定义头，和 /api/table/bg 同款）
  · 只写独立库 _wb_048/edge_labels.db，不碰平台 pingpong.db/labels
  · 帧清单只读 _wb_048/frames_manifest.json（由 tbl48_frames.py 预生成）
  · 一律自动保存，无「导出」按钮
"""
import json
import os
import sys

from fastapi import Request, Header
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from paths import DATA_ROOT

OUT = os.path.join(os.environ.get("PINGPONG_DATA", DATA_ROOT), "_wb_048")
MANIFEST = os.path.join(OUT, "frames_manifest.json")
FRAMES = os.path.join(OUT, "frames")


def mount(app, need, who, deny, webapp_dir, analysis_path):
    sys.path.insert(0, analysis_path())
    import tbl48_db as DB

    async def body(req):
        """→ (dict 或 None)。请求体不是 JSON 对象时回 None，接口回 400 —— 别让坏请求变成 500。"""
        try:
            b = await req.json()
        except Exception:
            return None
        return b if isinstance(b, dict) else None

    def as_int(v):
        try:
            return int(v or 0)
        except (TypeError, ValueError):
            return None

    def bad(msg="请求格式不对"):
        return JSONResponse({"ok": False, "error": msg}, status_code=400)

    def auth(x_token, t=""):
        u = need(x_token, ("annotator", "admin")) or (
            need(t, ("annotator", "admin")) if t else None)
        # 11-14 负责人上线前在真平台（库副本）上测出来的：平台给的用户是 sqlite3.Row，没有 .get()，
        # tbl48_db 里 user.get("id") 每次保存都 500。WB 的预览服务给的是 dict，所以预览里没暴露。转成 dict。
        return dict(u) if u is not None else None

    def denied():
        return deny()

    @app.get("/edge", response_class=HTMLResponse)
    def edge_page():
        with open(os.path.join(webapp_dir, "edge_ui.html"), encoding="utf-8") as f:
            return f.read()

    @app.get("/api/edge/manifest")
    def edge_manifest(x_token: str = Header(default=""), t: str = ""):
        u = auth(x_token, t)
        if not u:
            return denied()
        if not os.path.exists(MANIFEST):
            return JSONResponse({"error": "帧清单未生成"}, status_code=503)
        m = json.load(open(MANIFEST, encoding="utf-8"))
        videos = m.get("videos")
        if not videos:                    # 兼容旧版清单：从 frames 反推视频全集
            seen, videos = set(), []
            for f in m.get("frames", []):
                if f["video_id"] in seen:
                    continue
                seen.add(f["video_id"])
                videos.append(dict(video_id=f["video_id"],
                                   session_key=f.get("session_key") or
                                   ("视频" + str(f["video_id"])),
                                   orig_name=f.get("orig_name") or "",
                                   duration=None))
        return dict(ok=True, frames=m["frames"], videos=videos,
                    total=m["total_frames"], videos_total=m["total_videos"],
                    state=DB.load_all(),
                    me=dict(id=u["id"], username=u["username"], role=u["role"]))

    @app.get("/api/edge/frame/{frame_id}")
    def edge_frame(frame_id: str, x_token: str = Header(default=""), t: str = ""):
        u = auth(x_token, t)
        if not u:
            return denied()
        if not frame_id.replace("_", "").replace("v", "").replace("f", "").isalnum():
            return JSONResponse({"error": "帧号不合法"}, status_code=400)
        fp = os.path.join(FRAMES, frame_id + ".jpg")
        if not os.path.isfile(fp):
            return JSONResponse({"error": "帧不存在"}, status_code=404)
        return FileResponse(fp, media_type="image/jpeg")

    @app.post("/api/edge/line")
    async def edge_line(req: Request):
        u = auth(req.headers.get("x-token", ""))
        if not u:
            return denied()
        b = await body(req)
        vid = as_int(b.get("video_id")) if b is not None else None
        if b is None or vid is None:
            return bad()
        s, o = DB.save_line(str(b.get("frame_id") or ""), vid, b.get("lines"), u)
        return JSONResponse(o, status_code=s)

    # 11-14 负责人加：撤销 / 清空**真的落库**（原来只从屏幕上抹掉，刷新后错线又回来，还会参与推算球台）。都是软删。
    @app.post("/api/edge/line_undo")
    async def edge_line_undo(req: Request):
        u = auth(req.headers.get("x-token", ""))
        if not u:
            return denied()
        b = await body(req)
        if b is None or not b.get("frame_id"):
            return bad()
        s, o = DB.undo_line(str(b["frame_id"]), u)
        return JSONResponse(o, status_code=s)

    @app.post("/api/edge/line_clear")
    async def edge_line_clear(req: Request):
        u = auth(req.headers.get("x-token", ""))
        if not u:
            return denied()
        b = await body(req)
        if b is None or not b.get("frame_id"):
            return bad()
        s, o = DB.clear_lines(str(b["frame_id"]), u)
        return JSONResponse(o, status_code=s)

    @app.post("/api/edge/waste")
    async def edge_waste(req: Request):
        u = auth(req.headers.get("x-token", ""))
        if not u:
            return denied()
        b = await body(req)
        vid = as_int(b.get("video_id")) if b is not None else None
        if b is None or vid is None:
            return bad()
        s, o = DB.save_waste(str(b.get("frame_id") or ""), vid, str(b.get("reason") or ""), u)
        return JSONResponse(o, status_code=s)

    @app.post("/api/edge/waste_clear")
    async def edge_waste_clear(req: Request):
        u = auth(req.headers.get("x-token", ""))
        if not u:
            return denied()
        b = await body(req)
        if b is None or not b.get("frame_id"):
            return bad()
        s, o = DB.clear_waste(str(b["frame_id"]), u)
        return JSONResponse(o, status_code=s)

    @app.post("/api/edge/grip")
    async def edge_grip(req: Request):
        u = auth(req.headers.get("x-token", ""))
        if not u:
            return denied()
        b = await body(req)
        vid = as_int(b.get("video_id")) if b is not None else None
        no = as_int(b.get("person_no")) if b is not None else None
        if b is None or vid is None or no is None:
            return bad()
        s, o = DB.save_grip(vid, no, str(b.get("grip") or ""), u)
        return JSONResponse(o, status_code=s)

    @app.post("/api/edge/done")
    async def edge_done(req: Request):
        u = auth(req.headers.get("x-token", ""))
        if not u:
            return denied()
        b = await body(req)
        vid = as_int(b.get("video_id")) if b is not None else None
        if b is None or not vid:
            return bad()
        s, o = DB.save_done(vid, u)
        return JSONResponse(o, status_code=s)

    @app.get("/api/edge/state")
    def edge_state(x_token: str = Header(default="")):
        u = auth(x_token)
        if not u:
            return denied()
        return dict(ok=True, state=DB.load_all())
