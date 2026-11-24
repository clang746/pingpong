"""任务-011：把每个场次的参考视频按「挥拍窗口」剪成小片段（只传这些，不传整段）。

用户/核对要求：服务器是课题组共享空间，只传拍前后的小片段，不传整段学生视频。
时间窗口不改变相机内参，所以球台 PnP 的焦距/R/t 直接可用。

输出目录：<DATA_ROOT>/_wb_011\\clips\\
  <vid>.mp4        —— 只含挥拍窗口，原分辨率
  <vid>_kp.npz     —— 与片段逐帧对齐的 kpts / scores / frames（frames 是原始帧号）
"""
import glob
import os
import sqlite3
import subprocess
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
from compare_to_reference import find_contacts, infer_fps, read_angle_csv  # noqa: E402

DB = DATA_ROOT + "/platform\pingpong.db"
OUT = DATA_ROOT + "/_wb_011\clips"
HALF = 0.75      # 拍前后各 0.75 秒
MAXW = 12        # 每个场次最多取多少个拍（控制上传量）

SESSIONS = ["ball_trajectory__front_side", "matches__001_e6d12a", "matches__002_7fa8c6",
            "matches__006_944c3d", "matches__007_c93429", "matches__008_6f0887",
            "matches__009_8dc3d0", "matches__010_d3938c"]


def ro():
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row
    return con


def main():
    os.makedirs(OUT, exist_ok=True)
    con = ro()
    total_in = total_out = 0
    for sk in SESSIONS:
        r = con.execute("SELECT ref_video_id FROM table_calib WHERE session_key=?", (sk,)).fetchone()
        v = con.execute("SELECT id,stored_path,work_dir,width,height,fps FROM videos WHERE id=?",
                        (r["ref_video_id"],)).fetchone()
        vid, wd = v["id"], v["work_dir"] or ""
        kpz = glob.glob(os.path.join(wd, "*_keypoints.npz"))
        ang = glob.glob(os.path.join(wd, "*_angles.csv"))
        if not (kpz and ang):
            print("%-28s 缺素材" % sk)
            continue
        d = np.load(kpz[0])
        kpts, scores, frames = d["kpts"], d["scores"], d["frames"]
        cols = read_angle_csv(ang[0])
        fps = float(infer_fps(cols))
        strokes = [c / fps for c in find_contacts(cols["wrist_speed_px_s"], fps)]
        if len(strokes) > MAXW:
            pick = np.linspace(0, len(strokes) - 1, MAXW).round().astype(int)
            strokes = [strokes[i] for i in sorted(set(pick))]

        # 拍时刻 → 帧号，再按 fpts 对齐到 keypoints 的 frames 数组
        idx = []
        for t in strokes:
            f0 = int(round((t - HALF) * fps))
            f1 = int(round((t + HALF) * fps))
            idx.append((max(0, f0), min(len(frames) - 1, f1)))
        idx.sort()
        merged = []
        for a, b in idx:
            if merged and a <= merged[-1][1] + 2:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        keep = np.concatenate([np.arange(a, b + 1) for a, b in merged])
        keep = keep[keep < len(frames)]
        if len(keep) == 0:
            print("%-28s 没切出帧" % sk)
            continue

        cap = cv2.VideoCapture(v["stored_path"])
        Wi, Hi = int(cap.get(3)), int(cap.get(4))
        out_mp4 = os.path.join(OUT, "%d.mp4" % vid)
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", "%dx%d" % (Wi, Hi), "-r", "%.6f" % fps, "-i", "-",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
             "-an", out_mp4], stdin=subprocess.PIPE)
        pos = 0
        for fi in keep:
            while pos < fi:
                cap.grab()
                pos += 1
            ok, img = cap.read()
            pos += 1
            if not ok:
                break
            ff.stdin.write(img.tobytes())
        ff.stdin.close()
        ff.wait()
        cap.release()

        np.savez(os.path.join(OUT, "%d_kp.npz" % vid),
                 kpts=kpts[keep], scores=scores[keep], frames=frames[keep],
                 fps=np.float64(fps), strokes=np.array(strokes),
                 ranges=np.array(merged))
        in_mb = os.path.getsize(v["stored_path"]) / 1e6
        out_mb = os.path.getsize(out_mp4) / 1e6
        total_in += in_mb
        total_out += out_mb
        print("%-28s 视频#%-4d 拍 %2d → 段 %2d 帧 %4d/%4d (%.0f%%)  %.1f→%.1f MB" %
              (sk, vid, len(strokes), len(merged), len(keep), len(frames),
               100.0 * len(keep) / len(frames), in_mb, out_mb))
    print("合计：%.1f MB → %.1f MB" % (total_in, total_out))


if __name__ == "__main__":
    main()
