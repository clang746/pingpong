# -*- coding: utf-8 -*-
"""任务-050：从 Roboflow 下载公开球台数据集（多场馆，CC BY 4.0 / 公有领域）。

规矩：
- 只用 API key 下载**公开数据**；我们的画面一个字都不上传（脚本里没有任何上传路径）。
- key 从环境变量 ROBOFLOW_API_KEY 读，不写进文件、不进 git。
- 每个数据集落一个子目录 + manifest 记来源/许可（论文要注明）。

用法（服务器）：
  ROBOFLOW_API_KEY=xxx /gemini/code/envs/tbl36/bin/python tbl50_rf_dl.py \
      --out /gemini/data-1/tbl50_rf
"""
import argparse
import json
import os
import traceback

from roboflow import Roboflow

# (workspace, project, 用途备注) —— 来源见 050 结果文件「第 1 步数据清单」
PROJECTS = [
    ("school-pqycw", "table-tennis-8hqds", "检测 2268 张，Table/TDiag/TLength"),
    ("tabletenniscutlabledemo", "segment-table-tennis-table", "台面语义分割 38 张"),
    ("tabletenniscutlabledemo", "instance-segementation", "实例分割 40 张"),
    ("minhos-workspace-kahmz", "table-tennis-table-keypoints",
     "台面表面多边形+角点 100 张，公有领域"),
    ("yolo-table-tennis", "tt-seg-img0291", "实例分割 160 张（台面/网/人）"),
    ("sport-ai-djhle", "table-tennis-table-gsyrb", "球台检测"),
    ("multimedia-technology-for-sports", "table-tennis-table-bplgp", "球台检测"),
    ("vincent-pysib", "table-tennis-table-wsd5o", "球台检测 88 张"),
    ("ray-y6jau", "tabel-tennis-table", "球台检测 87 张"),
]
FORMATS = ["coco-seg", "coco", "png-mask-semantic", "yolov8"]


def try_download(rf, ws, proj, out_root):
    """尽量拿分割格式（多边形/掩膜），拿不到退回 bbox。版本号从高往低试。"""
    for ver in (4, 3, 2, 1):
        try:
            p = rf.workspace(ws).project(proj)
            v = p.version(ver)
        except Exception:
            continue
        for fmt in FORMATS:
            loc = os.path.join(out_root, "%s__%s__v%d" % (ws, proj, ver))
            try:
                ds = v.download(fmt, location=loc, overwrite=True)
                return dict(ok=True, version=ver, fmt=fmt, path=ds.location)
            except Exception as e:
                last = "%s: %s" % (type(e).__name__, str(e)[:160])
                continue
    return dict(ok=False, err=locals().get("last", "没有可用版本"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/gemini/data-1/tbl50_rf")
    a = ap.parse_args()
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("没有 ROBOFLOW_API_KEY 环境变量")
    os.makedirs(a.out, exist_ok=True)
    rf = Roboflow(api_key=key)
    manifest = []
    for ws, proj, note in PROJECTS:
        print("== %s/%s（%s）" % (ws, proj, note), flush=True)
        try:
            r = try_download(rf, ws, proj, a.out)
        except Exception:
            r = dict(ok=False, err=traceback.format_exc()[-300:])
        r.update(workspace=ws, project=proj, note=note,
                 url="https://universe.roboflow.com/%s/%s" % (ws, proj))
        manifest.append(r)
        print("   %s %s" % ("OK" if r.get("ok") else "失败",
                           r.get("fmt") or r.get("err")), flush=True)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"),
              ensure_ascii=False, indent=1)
    print("RF_DL_OK %d/%d" % (sum(1 for m in manifest if m.get("ok")), len(manifest)),
          flush=True)


if __name__ == "__main__":
    main()
