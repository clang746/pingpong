# -*- coding: utf-8 -*-
"""任务-051 第 2/3 步输入准备（服务器 CPU，不占 GPU 锁）。

产出 /gemini/code/zoo/rv51/：
  npz_in/v1_hum32_<tag>.npz      21 个 ok 段：gvhmr4 M2 → batch_f 的 v1 输入格式
  npz_in/v1_hum32_g1s{1,2,4}.npz game_1:12314 的 120/60/30 一致性三件套
                                 （kp2d 用 YOLO 在 CPU 上现检，joints 用 049 fps_ab 的现成输出）
  pnp_051.json                   opentt_<video> → R/t（solvePnP 原始值，与 session_pnp 同约定）
  prep_report.json               每段帧数/技术 + 每视频世界系 sanity（踝应贴地 z≈-0.76）
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

RV49 = "/gemini/code/zoo/rv49/out"
RV51 = "/gemini/code/zoo/rv51"
OPENTT = "/gemini/data-1/openttgames"
FIMP, HALF = 12314, 144


def log(m):
    print("[prep] %s" % m, flush=True)


def cam_to_world(Xc, R, t):
    """与 hum40_contact.cam_to_world 同式：(X - t) @ R，z 向上，台面 z=0。"""
    return (np.asarray(Xc, np.float64) - np.asarray(t, np.float64).reshape(1, 1, 3)) @ \
        np.asarray(R, np.float64)


def tracks_from(res, ref):
    """按 IoU 追人（照抄 hum49_fps_ablation.tracks_from，纯 numpy）。"""
    xyxy = np.zeros((len(res), 4), np.float32)
    kp2d = np.zeros((len(res), 17, 3), np.float32)
    ar = max((ref[2] - ref[0]) * (ref[3] - ref[1]), 1e-6)
    for t_, r in enumerate(res):
        if r.boxes is None or len(r.boxes) == 0:
            xyxy[t_] = ref
            continue
        bx = r.boxes.xyxy.cpu().numpy()
        x0 = np.maximum(bx[:, 0], ref[0]); y0 = np.maximum(bx[:, 1], ref[1])
        x1 = np.minimum(bx[:, 2], ref[2]); y1 = np.minimum(bx[:, 3], ref[3])
        inter = np.maximum(0.0, x1 - x0) * np.maximum(0.0, y1 - y0)
        a = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
        iou = inter / np.maximum(a + ar - inter, 1e-6)
        j = int(np.argmax(iou))
        xyxy[t_] = bx[j]
        xy = r.keypoints.xy.cpu().numpy()[j]
        cf = (r.keypoints.conf.cpu().numpy()[j] if r.keypoints.conf is not None
              else np.ones(17))
        kp2d[t_, :, :2] = xy
        kp2d[t_, :, 2] = cf
    return xyxy, kp2d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-trio", action="store_true", help="跳过 game_1 三件套（不装 ultralytics 时用）")
    a = ap.parse_args()

    vote = json.load(open(RV49 + "/vote5.json", encoding="utf-8"))
    jobs = json.load(open(RV49 + "/jobs_r4.json", encoding="utf-8"))
    calib = json.load(open(RV49 + "/opentt_calib.json", encoding="utf-8"))
    jm = {(x["video"], x["frame"]): x for x in jobs}
    ok = [k for k, r in vote.items() if r["confidence"] == "ok"]
    os.makedirs(RV51 + "/npz_in", exist_ok=True)

    pnp051, report = {}, {"segments": {}, "videos": {}, "trio": {}}
    videos = []
    for tag in ok:
        v, fs = tag.rsplit("_", 1)
        if v not in videos:
            videos.append(v)
        z = np.load("%s/gvhmr4/M2_%s.npz" % (RV49, tag), allow_pickle=True)
        fr = np.asarray(z["frames"], int)
        st_old = json.loads(str(z["settings"]))
        j = jm[(v, int(fs))]
        st = {"video_id": tag, "start": int(fr[0]), "end": int(fr[-1]),
              "session_key": "opentt_%s" % v,
              "width": int(st_old["width"]), "height": int(st_old["height"]),
              "focal": float(st_old["focal"]),
              "fps": float(z["fps"]) if "fps" in z.files else 30.0,
              "tech": j["tech"], "hand": j["hand"], "side": j["side"],
              "impact_frame": int(fs), "src": "gvhmr4/M2"}
        np.savez_compressed(RV51 + "/npz_in/v1_hum32_%s.npz" % tag,
                            frames=fr, fps=np.float32(st["fps"]),
                            joints_cam=np.asarray(z["joints_cam"], np.float32),
                            kp2d=np.asarray(z["kp2d"], np.float32),
                            bbx_xyxy=np.asarray(z["bbx_xyxy"], np.float32),
                            track_id=np.asarray(z["track_id"]),
                            settings=json.dumps(st, ensure_ascii=False))
        pnp051["opentt_%s" % v] = calib[v]
        report["segments"][tag] = {"n": int(len(fr)), "start": st["start"],
                                   "end": st["end"], "tech": j["tech"], "fps": st["fps"]}

    # ---- 世界系 sanity：踝应贴地（台面 0，地面 -0.76），头在踝上方 ----
    for v in videos:
        tag0 = next(t for t in ok if t.startswith(v + "_"))
        z = np.load(RV51 + "/npz_in/v1_hum32_%s.npz" % tag0, allow_pickle=True)
        J = np.asarray(z["joints_cam"], np.float64)
        R = np.asarray(calib[v]["R"], np.float64)
        t = np.asarray(calib[v]["t"], np.float64).reshape(3)
        W = cam_to_world(J, R, t)
        ank = float(np.median(W[:, [15, 16], 2]))
        head = float(np.median(W[:, 0, 2]))
        cam_z = float((-R.T @ t)[2])
        flag = "" if (-1.3 < ank < -0.2 and head > ank) else "  ← 异常！"
        report["videos"][v] = {"ankle_z_med": round(ank, 3), "head_z_med": round(head, 3),
                               "cam_z_check": round(cam_z, 3), "cam_z_calib": calib[v]["cam_z"]}
        log("世界系 %-8s 踝z %6.2f 头z %6.2f cam_z %.2f(标定 %.2f)%s"
            % (v, ank, head, cam_z, calib[v]["cam_z"], flag))

    json.dump(pnp051, open(RV51 + "/pnp_051.json", "w", encoding="utf-8"), indent=1)

    # ---- game_1:12314 三件套（120/60/30 同窗不同 stride，kp2d 现检一次共用）----
    if not a.no_trio:
        import cv2
        sys.path.insert(0, "/gemini/code/zoo/rv49/code")
        import hum49_gvhmr_opentt as G
        from ultralytics import YOLO
        pose = YOLO("/gemini/code/zoo/rv48/yolov8n-pose.pt")
        f_low = FIMP - HALF
        N = 2 * HALF + 1
        cap = cv2.VideoCapture(OPENTT + "/game_1.mp4")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_low)
        frames = []
        for _ in range(N):
            okr, img = cap.read()
            if not okr:
                break
            frames.append(img)
        cap.release()
        log("game_1 三件套：源帧 %d 起 %d 帧" % (f_low, len(frames)))
        res_full = []
        for s in range(0, len(frames), 48):
            res_full += pose.predict(frames[s:s + 48], verbose=False, device="cpu")
        focal = float(calib["game_1"]["focal"])
        for stride, name, jpath in (
                (1, "g1s1", RV49 + "/fps_ab/J_game_1_012314_120fps.npz"),
                (2, "g1s2", RV49 + "/fps_ab60b/J_game_1_012314_60fps.npz"),
                (4, "g1s4", RV49 + "/fps_ab60b/J_game_1_012314_30fps.npz")):
            zj = np.load(jpath, allow_pickle=True)
            J = np.asarray(zj["joints_cam"], np.float32)
            jfr = np.asarray(zj["frames"], int)
            res_sub = res_full[::stride]
            idx_imp = (FIMP - f_low) // stride
            who, _ = G.pick_hitter([res_sub[idx_imp]], (w / 2.0, h / 2.0), idx_imp,
                                   side=None, width=w)
            ref = G.boxes_of([res_sub[idx_imp]], who)
            xyxy, kp2d = tracks_from(res_sub, ref)
            n = min(len(J), len(kp2d))
            fr = jfr[:n]
            st = {"video_id": name, "start": int(fr[0]), "end": int(fr[-1]),
                  "session_key": "opentt_game_1", "width": w, "height": h,
                  "focal": focal, "fps": 120.0 / stride, "tech": "unknown",
                  "hand": "unknown", "impact_frame": FIMP, "src": jpath}
            np.savez_compressed(RV51 + "/npz_in/v1_hum32_%s.npz" % name,
                                frames=fr, fps=np.float32(st["fps"]),
                                joints_cam=J[:n], kp2d=kp2d[:n], bbx_xyxy=xyxy[:n],
                                track_id=np.zeros(n, np.int64),
                                settings=json.dumps(st, ensure_ascii=False))
            report["trio"][name] = {"n": n, "fps": st["fps"], "who": str(who)}
            log("  %s stride %d：joints %d kp2d %d → 存 %d 帧（fps %.0f）"
                % (name, stride, len(J), len(kp2d), n, st["fps"]))

    json.dump(report, open(RV51 + "/prep_report.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    log("完成：npz_in %d 个文件" % len(glob.glob(RV51 + "/npz_in/*.npz")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
