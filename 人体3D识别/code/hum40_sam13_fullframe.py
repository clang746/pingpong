# -*- coding: utf-8 -*-
"""hum40_sam13_fullframe · 任务-043 第 3 步（用户 11-12 改法）：SAM 3D Body 的输入
改为 **整帧/全身图**——SAM 是全身模型，手朝向受整条胳膊约束，裁手小图用不上它的价值。

本机职责：
  1. 按 H 档 npz 的 frames（绝对帧号）+ 库只读视频路径，13 段共 ~2091 帧抽帧，
     按 H 的 bbox_xyxy 外扩 15% 裁出整个人（保真度与 SAM 输入尺寸折衷，比整帧小、
     比裁手大），写 E:\\pingpong_data\\_wb_040\\exam\\full13\\<段>\\<段>_f<帧号>.jpg；
  2. 生成 bbox13.json：{段: {帧号: [x0,y0,x1,y1]}}（裁剪后坐标系的人框）；
  3. 打包上传服务器（用户 scp 或 run_sam13_v2 前手动）。

服务器侧 run_sam13_v2（同目录 run_sam13.py 改法）：
  bboxes=人框、cam_int = H 的 focal、主点 = 原图中心 − 裁剪左上角，
  inference_type=full；锁整个任务结束才放。

用法：
  python hum40_sam13_fullframe.py            # 抽帧 + json + tar
  python hum40_sam13_fullframe.py --upload   # 抽帧后直接 scp 上传服务器
"""

import argparse
import glob
import io
import json
import os
import sqlite3
import subprocess
import sys

import cv2
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

H_NPZ_DIR = r"E:\pingpong_data\_wb_040\npz"
OUT = r"E:\pingpong_data\_wb_040\exam\full13"
DB = r"E:\pingpong_data\platform\pingpong.db"


def video_paths():
    c = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    return {str(r[0]): r[1] for r in c.execute("select id, stored_path from videos")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    vp = video_paths()
    focals = json.load(open(r"E:\pingpong_data\_wb_040\exam\focal13.json", encoding="utf-8"))
    bbox13 = {}
    n_total = 0
    for hp in sorted(glob.glob(os.path.join(H_NPZ_DIR, "H_hum40_*.npz"))):
        seg = os.path.basename(hp)[:-4]
        H = np.load(hp, allow_pickle=True)
        st = json.loads(str(H["settings"]))
        frames = [int(f) for f in np.asarray(H["frames"]).reshape(-1)]
        bbx = np.asarray(H["bbx_xyxy"], float)           # (N,4) 人框
        vid = str(st["video_id"])
        vpath = vp.get(vid)
        if not vpath or not os.path.exists(vpath):
            print("  %s: 视频 %s 不存在，跳过" % (seg, vid))
            continue
        W, Hh = int(st["width"]), int(st["height"])
        cap = cv2.VideoCapture(vpath)
        seg_dir = os.path.join(OUT, seg)
        os.makedirs(seg_dir, exist_ok=True)
        bbox13[seg] = {}
        n = 0
        for j, f in enumerate(frames):
            if f in bbox13[seg]:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                continue
            x0, y0, x1, y1 = bbx[j]
            mx = (x1 - x0) * 0.15
            my = (y1 - y0) * 0.15
            x0, y0 = max(0, int(x0 - mx)), max(0, int(y0 - my))
            x1, y1 = min(W, int(x1 + mx)), min(Hh, int(y1 + my))
            crop = img[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            cv2.imwrite(os.path.join(seg_dir, "%s_f%06d.jpg" % (seg, f)), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            # 记录【原图系】的裁剪框（含外扩）：主点 = 原图中心 − (x0,y0)；
            # 人框在裁剪图内即 [0,0,w-1,h-1]，由图像尺寸推出
            bbox13[seg][str(f)] = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
            n += 1
        cap.release()
        n_total += n
        print("  %s: %d 帧" % (seg, n))
    json.dump(bbox13, open(r"E:\pingpong_data\_wb_040\exam\bbox13.json", "w"))
    print("共 %d 帧 → %s；bbox13.json 已写" % (n_total, OUT))
    if a.upload:
        r = subprocess.run(["tar", "czf", r"E:\pingpong_data\_wb_040\exam\full13.tar.gz", "-C",
                            r"E:\pingpong_data\_wb_040\exam", "full13", "bbox13.json"])
        print("tar RC=%d" % r.returncode)
        r = subprocess.run(["scp", "-o", "BatchMode=yes", "-q",
                            r"E:\pingpong_data\_wb_040\exam\full13.tar.gz",
                            r"E:\pingpong_data\_wb_040\exam\bbox13.json", "ks2:/gemini/code/zoo/exam44/"])
        print("scp RC=%d（返回码非 0 也可能已成功，服务器上核实）" % r.returncode)


if __name__ == "__main__":
    main()
