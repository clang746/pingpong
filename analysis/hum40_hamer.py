#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · HaMeR（MANO）手部全量：裁剪 → ks2 推理 → 拉回 → 接回 attach 链路。

背景（用户 2026-11-10 05:07）：MediaPipe 在 38–154 px 小手上手指细节蒙、出「鸡爪子」，
没有「手在握东西」的先验。HaMeR（CVPR 2024，代码 MIT）输出 MANO 姿态——低维手部
姿态空间天生手形合理，训练数据含大量手-物交互。GLAMR 不解决可见帧（HybrIK 无手指）。

链路（四个阶段，可单独跑）：
  --prepare  本地从平台源视频裁手部 ROI（复用 hum40_hand.py 的投影/ROI 逻辑），
             产出 jpg + manifest，打包 tar
  --upload   scp 上传到 ks2
  --run      ks2 tmux 后台跑 run_hamer.py（拿 gpu_big.lock，fd flock，超时退出码 2）
  --pull     拉回每段的 joints npz
  --attach   转成 hum40_hand_attach.attach 的输入格式（hand3d_rel 腕原点 + detected），
             走同一套 扶正/插值/推测/锚定；与 MP 版对比覆盖后择优落盘 hands/
             （MP 版备份到 hands_mp/）

远端视频后端不可靠（flowhmr 环境的 cv2 读不了 mp4），所以裁剪全在本机做，
远端只吃 jpg——与视频后端解耦。

用法（顺序执行）:
  python analysis/hum40_hamer.py --prepare
  python analysis/hum40_hamer.py --upload
  python analysis/hum40_hamer.py --run
  python analysis/hum40_hamer.py --pull
  python analysis/hum40_hamer.py --attach
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tarfile
import time

import numpy as np

import hum40_contact as C
import hum40_hand as H
import hum40_hand_attach as HA

DB = r"E:\pingpong_data\platform\pingpong.db"
DATA = r"E:\pingpong_data\_wb_040"
CROPS = os.path.join(DATA, "_hamer_crops")
RESULT = os.path.join(DATA, "_hamer_result")
HANDS = os.path.join(DATA, "hands")
HANDS_MP = os.path.join(DATA, "hands_mp")
REMOTE_DIR = "/gemini/code/zoo/hamer"
RUNNER_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hum40_hamer_runner.py")
SEGMENTS = sorted(glob.glob(os.path.join(DATA, "npz", "H_hum40_*.npz")))

# HaMeR 手长合理性（米）：腕→中指尖
LEN_MIN, LEN_MAX = 0.03, 0.30


def sh(cmd, timeout=None, stdin_path=None):
    """cmd 可为 list 或 str（str 在远端 ssh 内由远端 bash 解释）。
    stdin_path：本机文件以二进制喂给进程 stdin（scp 的替代，本机 scp 返回码不可信）。"""
    kw = {}
    f = None
    if stdin_path:
        f = open(stdin_path, "rb")
        kw["stdin"] = f
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       timeout=timeout, **kw)
    if f:
        f.close()
    txt = r.stdout.decode("utf-8", "replace")
    clean = "\n".join(l for l in txt.splitlines()
                      if not l.startswith("**") and "post-quantum" not in l and "store now" not in l)
    return r.returncode, clean


def source_video(video_id):
    import sqlite3
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    row = con.execute("select stored_path from videos where id=?", (video_id,)).fetchone()
    con.close()
    if not row:
        raise SystemExit("平台库里没有 video_id=%s" % video_id)
    if not os.path.exists(row[0]):
        raise SystemExit("源视频不存在：%s" % row[0])
    return row[0]


def stage_prepare(only=""):
    _pick(only)
    import cv2
    os.makedirs(CROPS, exist_ok=True)
    for p in SEGMENTS:
        name = os.path.basename(p).replace(".npz", "")
        out_seg = os.path.join(CROPS, name)
        done_flag = os.path.join(out_seg, "_done.json")
        if os.path.exists(done_flag):
            print("  %-28s 已裁过，跳过" % name)
            continue
        d = np.load(p, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        Xc = np.asarray(d["joints_cam"], np.float64)
        hw = (int(st["height"]), int(st["width"]))
        focal = float(st.get("focal") or (0.5 * hw[0] / np.tan(np.radians(30))))
        frames = np.asarray(d["frames"])
        uv = H.project_cam(Xc, focal, hw)
        fa = np.linalg.norm(uv[:, H.ELBOWS, :] - uv[:, H.WRISTS, :], axis=-1)
        hand_px = fa * 0.7
        video = source_video(int(st.get("video_id")))
        cap = cv2.VideoCapture(video)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        os.makedirs(out_seg, exist_ok=True)
        manifest, n_crop = [], 0
        for i, af in enumerate(frames):
            af = int(af)
            if af < 0 or af >= nf:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, af)
            ok, frame = cap.read()
            if not ok:
                continue
            for k in range(2):
                roi = H.roi_of(uv[i, H.WRISTS[k]], hand_px[i, k], hw, pad=2.0)
                if roi is None:
                    continue
                x0, y0, x1, y1 = roi
                crop = frame[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                fn = "%s_f%04d_k%d.jpg" % (name, i, k)
                cv2.imwrite(os.path.join(out_seg, fn), crop,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                manifest.append({"f": fn, "i": int(i), "k": int(k), "abs": af})
        cap.release()
        json.dump(manifest, open(done_flag, "w"))
        print("  %-28s %d 帧 → %d 张裁剪" % (name, len(frames), len(manifest)))
    print("裁剪完成：%s" % CROPS)
    # 打包：--only 时只打选中的段（要跑新段不用把 45 段的裁剪全塞进 tar）
    # 单段用另一个 tar 名，不覆盖全量 hamer_crops.tgz（--only 只是个增量通道）
    tar = os.path.join(DATA, "hamer_crops_only.tgz" if only else "hamer_crops.tgz")
    names = [os.path.basename(p).replace(".npz", "") for p in SEGMENTS]
    sel = [os.path.join(CROPS, n) for n in names if os.path.isdir(os.path.join(CROPS, n))] \
        if only else [CROPS]
    with tarfile.open(tar, "w:gz") as tf:
        for d in sel:
            tf.add(d, arcname="crops/" + os.path.basename(d))
    print("打包 %s（%.1f MB，%d 个段目录）" % (tar, os.path.getsize(tar) / 1048576,
                                           len(sel) if only else len(names)))


def stage_upload(only=""):
    tar = os.path.join(DATA, "hamer_crops_only.tgz" if only else "hamer_crops.tgz")
    if not os.path.exists(tar):
        raise SystemExit("找不到 %s（先跑 --prepare%s）" % (tar, " --only ..." if only else ""))
    # 本机 scp 会「传成功但返回 -1」（记忆 2026-11-07），改 ssh + stdin 传文件
    rtar = "hamer_crops_only.tgz" if only else "hamer_crops.tgz"
    rc, out = sh(["ssh", "ks2", "cat > %s/%s" % (REMOTE_DIR, rtar)],
                 timeout=600, stdin_path=tar)
    if rc != 0:
        print(out[-400:])
        raise SystemExit("上传 tar 失败")
    rc, out = sh(["ssh", "ks2", "cat > %s/out/run_hamer.py" % REMOTE_DIR],
                 stdin_path=RUNNER_LOCAL)
    if rc != 0:
        print(out[-400:])
        raise SystemExit("上传 runner 失败")
    rc, out = sh(["ssh", "ks2", "cd %s && tar xzf %s && "
                  "wc -c out/run_hamer.py && ls crops | head -2 && ls crops | wc -l" % (REMOTE_DIR, rtar)])
    print(out[-400:])
    if rc != 0:
        raise SystemExit("解包失败")


def stage_run():
    cmd = ("cd %s && tmux kill-session -t hamer_run 2>/dev/null; "
           "tmux new-session -d -s hamer_run "
           "'source /gemini/code/envs/hamer/bin/activate && "
           "python out/run_hamer.py --crops %s/crops --out %s/hamer_out "
           "> %s/hamer_run.log 2>&1; echo rc=$? >> %s/hamer_run.log'"
           % (REMOTE_DIR, REMOTE_DIR, REMOTE_DIR, REMOTE_DIR, REMOTE_DIR))
    rc, out = sh(["ssh", "ks2", cmd])
    print(out[-300:] or "已启动 tmux hamer_run")


def stage_pull(only=""):
    _pick(only)
    os.makedirs(RESULT, exist_ok=True)
    # scp 返回码在本机不可信（传成功也返回 -1），拉完按文件存在校验
    if only:
        for p in SEGMENTS:
            name = os.path.basename(p).replace(".npz", "")
            sh(["scp", "ks2:%s/hamer_out/hamer_%s.npz" % (REMOTE_DIR, name), RESULT + "/"])
        got = [os.path.join(RESULT, "hamer_%s.npz" % os.path.basename(p).replace(".npz", ""))
               for p in SEGMENTS]
        miss = [os.path.basename(x) for x in got if not os.path.exists(x)]
        print("拉回 %d/%d 个文件%s" % (len(got) - len(miss), len(got),
                                     ("，缺 " + str(miss[:4])) if miss else ""))
        return
    rc, out = sh(["scp", "ks2:%s/hamer_out/hamer_H_*.npz" % REMOTE_DIR, RESULT + "/"])
    got = glob.glob(os.path.join(RESULT, "hamer_H_*.npz"))
    print("scp rc=%s；拉回 %d 个文件" % (rc, len(got)))
    if len(got) < 13:
        print(out[-800:])
        raise SystemExit("拉回不全（%d/13）" % len(got))


def _pick(only):
    """--only a,b,c：只留名字含这些串的段（子串匹配，比如 H_hum40_v16_ 或 v16_1096）。"""
    global SEGMENTS
    if not only:
        return SEGMENTS
    keys = [k.strip() for k in only.split(",") if k.strip()]
    SEGMENTS = [p for p in SEGMENTS if any(k in os.path.basename(p) for k in keys)]
    return SEGMENTS


def stage_attach(only=""):
    _pick(only)
    os.makedirs(HANDS_MP, exist_ok=True)
    for p in SEGMENTS:
        name = os.path.basename(p).replace(".npz", "")
        res = os.path.join(RESULT, "hamer_%s.npz" % name)
        if not os.path.exists(res):
            print("  %-28s 无 HaMeR 结果，跳过" % name)
            continue
        hd = np.load(res, allow_pickle=True)
        rel = np.asarray(hd["joints"], np.float64)          # (M,21,3) 腕原点
        names = [str(x) for x in hd["names"]]
        d = np.load(p, allow_pickle=True)
        N = len(np.asarray(d["joints_cam"]))
        w = np.full((N, 2, 21, 3), np.nan)
        det = np.zeros((N, 2), bool)
        for idx, meta in enumerate(hd["meta"]):
            i, k = int(meta["i"]), int(meta["k"])
            tip = float(np.linalg.norm(rel[idx, 12] - rel[idx, 0]))
            if not (LEN_MIN <= tip <= LEN_MAX):
                continue                                    # 手长不合理的帧当没检出
            w[i, k] = rel[idx]
            det[i, k] = True
        # 消 betas 逐帧抖动：每手按「腕→中指根」长度等比缩放到段中位（形状不变，只缩尺寸）
        for k in range(2):
            idx = np.where(det[:, k])[0]
            if len(idx) < 5:
                continue
            L = np.linalg.norm(w[idx, k, 9] - w[idx, k, 0], axis=1)
            med = float(np.median(L))
            for n_i, t in enumerate(idx):
                if L[n_i] > 1e-6:
                    w[t, k] = w[t, k, 0:1, :] + (w[t, k] - w[t, k, 0:1, :]) * (med / L[n_i])
        # 与 MP 版比较覆盖，择优
        mp_path = os.path.join(HANDS, "hand_%s.npz" % name)
        mp_det = None
        if os.path.exists(mp_path):
            m = np.load(mp_path, allow_pickle=True)
            mp_det = np.asarray(m["detected"], bool)
        cov_h = det.sum() / det.size * 100
        cov_m = (mp_det.sum() / mp_det.size * 100) if mp_det is not None else -1
        # MP 版备份（只备份第一次，防重跑把 HaMeR 版卷进备份）
        if mp_det is not None:
            import shutil
            bak = os.path.join(HANDS_MP, "hand_%s.npz" % name)
            if not os.path.exists(bak):
                shutil.copy2(mp_path, bak)
        tmp = os.path.join(DATA, "_hamer_result", "hand_raw_%s.npz" % name)
        np.savez_compressed(tmp, hand3d_rel=w, detected=det)
        # HaMeR 指形保留（MANO 先验，不出鸡爪），深度朝向仍不稳（720p 小目标），
        # 与 MP 同款「保 2D + 前臂先验扶正」保证页面观看的朝向一致
        info = HA.attach(p, tmp, mp_path, pnp_path=None, fill=True,
                         orient=True, prior_mean=None, verbose=False)
        # 方法名如实改成 HaMeR 源
        hout = dict(np.load(mp_path, allow_pickle=True))
        try:
            oi = json.loads(str(hout["attach_info"]))
            oi["method"] = "hamer_mano21_anchored_to_H_wrist_cam+orient_forearm+prior_fill"
            oi["source"] = "HaMeR(MANO) 全量推理，MP 版备份在 hands_mp/"
            hout["attach_info"] = np.str_(json.dumps(oi, ensure_ascii=False))
            np.savez_compressed(mp_path, **hout)
        except Exception as e:
            print("    attach_info 改写失败：%s" % e)
        print("  %-28s HaMeR 覆盖 %.0f%%（MP %.0f%%）→ 检出 %s/%s 插值 %s/%s 推测 %s/%s"
              % (name, cov_h, cov_m,
                 info["attached_frames"][0], info["attached_frames"][1],
                 info["interpolated_frames"][0], info["interpolated_frames"][1],
                 info["filled_frames"][0], info["filled_frames"][1]))
    print("完成；产物 %s（MP 版备份在 %s）" % (HANDS, HANDS_MP))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--attach", action="store_true")
    ap.add_argument("--only", default="", help="只处理名字含这些串的段（逗号分隔，如 H_hum40_v16_）")
    a = ap.parse_args()
    if a.prepare:
        stage_prepare(a.only)
    if a.upload:
        stage_upload(a.only)
    if a.run:
        stage_run()
    if a.pull:
        stage_pull(a.only)
    if a.attach:
        stage_attach(a.only)
    if not any([a.prepare, a.upload, a.run, a.pull, a.attach]):
        print(__doc__)


if __name__ == "__main__":
    main()
