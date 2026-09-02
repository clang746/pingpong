# -*- coding: utf-8 -*-
"""
乒乓球动作分析后端 API(微信小程序"训练模块"对接的服务端)。

对应小程序 step2-4:
    step2 功能集成: POST /api/analyze 上传动作视频 → 系统启动匹配分析流程
    step3 多端适配: 返回纯 JSON + 静态图 URL,任何前端(小程序/网页/App)可渲染
    step4 数据交互: 任务与结果落盘 E:\\pingpong_data\\api_jobs\\<job_id>\\,
                   可重复查询;视频、结果、关键帧统一按任务 ID 组织

启动:
    python -m uvicorn api_server:app --host 0.0.0.0 --port 8600
    (或双击 启动后端服务.bat)

接口:
    GET  /api/health                     服务与模型状态
    POST /api/analyze                    multipart 上传视频(字段名 file;
                                         可选 form: hand=right|left, view=侧面…)
                                         → {"job_id": "..."}
    GET  /api/jobs/{job_id}              → {"status": queued|processing:<阶段>|done|error,
                                            "result": {...}(done 时)}
    GET  /api/jobs/{job_id}/files/{path} 关键帧图/曲线图等静态文件
"""

import os
import queue
import sys
import threading
import uuid

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse

sys.path.insert(0, r"E:\乒乓球动作识别\analysis")

JOBS_ROOT = r"E:\pingpong_data\api_jobs"
os.makedirs(JOBS_ROOT, exist_ok=True)

app = FastAPI(title="乒乓球动作分析API", version="0.1")
_jobs = {}                      # job_id -> {"status": str}
_q = queue.Queue()


def _worker():
    from api_pipeline import process_video
    while True:
        job_id, video_path, hand, view = _q.get()
        out_dir = os.path.join(JOBS_ROOT, job_id)
        try:
            def prog(stage):
                _jobs[job_id]["status"] = f"processing:{stage}"
            result = process_video(video_path, out_dir, hand=hand,
                                   view=view or None, progress=prog)
            _jobs[job_id] = {"status": "done", "result": result}
        except Exception as e:
            _jobs[job_id] = {"status": "error", "error": str(e)}
        finally:
            _q.task_done()


threading.Thread(target=_worker, daemon=True).start()


@app.get("/api/health")
def health():
    import joblib
    mp = os.path.join(r"E:\乒乓球动作识别\analysis", "models",
                      "technique_clf.joblib")
    info = {"status": "ok", "queue": _q.qsize()}
    if os.path.exists(mp):
        b = joblib.load(mp)
        info["model"] = {"classes": list(b["classes"]),
                         "cv_accuracy": round(float(b.get("cv_accuracy", 0)), 3)}
    else:
        info["model"] = None
    return info


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), hand: str = Form("right"),
                  view: str = Form("")):
    job_id = uuid.uuid4().hex[:12]
    out_dir = os.path.join(JOBS_ROOT, job_id)
    os.makedirs(out_dir, exist_ok=True)
    ext = os.path.splitext(file.filename or "v.mp4")[1] or ".mp4"
    video_path = os.path.join(out_dir, "upload" + ext)
    with open(video_path, "wb") as f:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    _jobs[job_id] = {"status": "queued"}
    _q.put((job_id, video_path, hand, view))
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    # 内存丢失(重启)时从磁盘恢复已完成结果
    if job_id not in _jobs:
        rj = os.path.join(JOBS_ROOT, job_id, "result.json")
        if os.path.exists(rj):
            import json
            with open(rj, encoding="utf-8") as f:
                return {"status": "done", "result": json.load(f)}
        raise HTTPException(404, "job 不存在")
    return _jobs[job_id]


@app.get("/api/jobs/{job_id}/files/{path:path}")
def job_file(job_id: str, path: str):
    full = os.path.normpath(os.path.join(JOBS_ROOT, job_id, path))
    if not full.startswith(os.path.normpath(JOBS_ROOT)):
        raise HTTPException(403, "非法路径")
    if not os.path.exists(full):
        raise HTTPException(404, "文件不存在")
    return FileResponse(full)
