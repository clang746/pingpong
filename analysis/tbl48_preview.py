# -*- coding: utf-8 -*-
"""任务-048：本地独立预览服务（只验证，不碰 8620 平台 / 不写主干）。

用法：python analysis/tbl48_preview.py   → http://127.0.0.1:8766/edge
使用与平台完全相同的页面/接口/独立库；鉴权在预览里用固定 mock 用户。
合并到平台后由 tbl48_api.mount 接真鉴权，页面与库文件原样复用。
"""
import os
import sys

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PAGE = os.path.normpath(os.path.join(
    HERE, "..", "交接", "待审批-任务048-球台边缘批量标注"))
WEBAPP = os.path.normpath(os.path.join(HERE, "..", "webapp"))
import tbl48_api  # noqa: E402

app = FastAPI()


def fake_need(tok, roles):
    return dict(id=0, username="本机预览", role="admin")


def fake_who(tok):
    return dict(id=0, username="本机预览", role="admin")


def fake_deny():
    from fastapi.responses import JSONResponse
    return JSONResponse({"error": "no auth"}, status_code=403)


# 页面放暂存目录，tokens.css / topbar.js 复用平台静态文件（只读）
tbl48_api.mount(app, fake_need, fake_who, fake_deny, PAGE, lambda: HERE)


@app.get("/ui/tokens.css")
def css():
    from fastapi.responses import FileResponse
    return FileResponse(os.path.join(WEBAPP, "ui", "tokens.css"))


@app.get("/topbar.js")
def topbar():
    from fastapi.responses import FileResponse
    return FileResponse(os.path.join(WEBAPP, "topbar.js"))


if __name__ == "__main__":
    import uvicorn
    print("预览服务 http://127.0.0.1:8766/edge", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8766, log_level="warning")
