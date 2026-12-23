# -*- coding: utf-8 -*-
"""任务-038 第 2/3 步（本机侧）：把服务器算好的 3D 拼成统一格式 + 抽原画面小图。

输入：_wb_038\\selection.json、_wb_038\\hmr\\v<id>_all_p<P>.npz（服务器拉回，全段合并）、
      _wb_038\\hmr\\v<id>_p<P>_kp.npz（2D 点，算可见性）、_wb_011（PnP/尺度）、本机视频。
输出：
  _wb_038\\data\\seg_<场次>.npz     统一格式（见 view38_cfg.json data_format）
  _wb_038\\frames\\<场次>\\<帧号>.jpg  宽 640、质量 70，总量 <=400MB（超了重抽 480）
  _wb_038\\build_report.json       自检数字（脚底高度、缺帧、相机位置、HMR 元数据）

坐标系：台面 z=0、z 朝上、地面 z=-0.76（与 pnp_long_edge/031/032/033 一致）。
011/012 的页面数据是"地面 z=0"——即它们比这套多了 +0.76；这里不加那个 +0.76。
"""
import json
import os
import sqlite3
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from video_io import open_video  # noqa: E402

WB11 = r"E:\pingpong_data\_wb_011"
WB12 = r"E:\pingpong_data\_wb_012"
OUT = r"E:\pingpong_data\_wb_038"
HMR = os.path.join(OUT, "hmr")
TL, TW, TH = 2.74, 1.525, 0.76
FLOOR = -0.76

# Body25 → Halpe26（可见性判据用的 2D 点）；44 点里 25 以后的没有 2D 对应
B25_TO_HALPE = {
    0: 0, 1: 18, 2: 6, 3: 8, 4: 10, 5: 5, 6: 7, 7: 9, 8: 19,
    9: 12, 10: 14, 11: 16, 12: 11, 13: 13, 14: 15,
    15: 2, 16: 1, 17: 4, 18: 3,
    19: 20, 20: 22, 21: 24, 22: 21, 23: 23, 24: 25,
}
CONF_MIN = 0.3
EDGE = 10


def make_normalizer(p):
    """与 011/012/pnp_long_edge 同一套：长边沿 x、[0,2.74]×[0,1.525]，只旋转+平移。"""
    e1, e2 = (TL, TW) if p["long01"] else (TW, TL)
    sg = p["handed"]
    obj = np.array([[0, 0], [e1, 0], [e1, sg * e2], [0, sg * e2]], float)
    edges = np.roll(obj, -1, axis=0) - obj
    i = int(np.argmax(np.linalg.norm(edges, axis=1)))
    th = np.arctan2(edges[i, 1], edges[i, 0])
    c = obj.mean(0)
    ca, sa = np.cos(-th), np.sin(-th)

    def norm(P):
        P = np.asarray(P, float)
        x, y = P[:, 0] - c[0], P[:, 1] - c[1]
        return np.stack([x * ca - y * sa + TL / 2, x * sa + y * ca + TW / 2], axis=1)
    return norm


def save_jpg(path, img, q):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    buf.tofile(path)  # 中文路径安全写法
    return buf.tobytes()


def cam_to_table(J, k, R, t, norm):
    """相机系 → 球台系（canonical：台面 z=0、地面 z=-0.76）。x/y 走 011 的归一化；z 不加 0.76。"""
    X = ((J.reshape(-1, 3) * k - t) @ R).reshape(J.shape)
    xy = norm(X[:, :, :2].reshape(-1, 2)).reshape(X.shape[0], X.shape[1], 2)
    return np.concatenate([xy, X[:, :, 2:]], axis=2)


def visibility_for(kp, sc, fr, T, allf):
    """Halpe26 置信度 → Body25 每点 visible。allf 是段内原帧号列表。返回 (T,44) bool。"""
    vis = np.zeros((T, 44), bool)
    idx = {int(f): i for i, f in enumerate(fr)}
    for t, f in enumerate(allf):
        i = idx.get(int(f))
        if i is None:
            continue
        k2, s2 = kp[i], sc[i]
        if not np.isfinite(k2).all():
            continue
        for jb, hj in B25_TO_HALPE.items():
            if s2[hj] >= CONF_MIN and np.isfinite(k2[hj]).all():
                vis[t, jb] = True
    return vis


def main():
    sel = json.load(open(os.path.join(OUT, "selection.json"), encoding="utf-8"))
    pnp = json.load(open(os.path.join(WB11, "session_pnp.json"), encoding="utf-8"))
    fixk = {r["session"]: float(r.get("k", 1.0))
            for r in json.load(open(os.path.join(WB11, "scale_fix.json"), encoding="utf-8"))}
    ruler = {r["session"]: r for r in json.load(open(os.path.join(WB12, "scale_table_ruler.json"), encoding="utf-8"))}
    datadir = os.path.join(OUT, "data")
    frdir = os.path.join(OUT, "frames")
    os.makedirs(datadir, exist_ok=True)
    con = sqlite3.connect("file:E:/pingpong_data/platform/pingpong.db?mode=ro", uri=True)
    paths = {r[0]: r[1] for r in con.execute("SELECT id, stored_path FROM videos").fetchall()}
    con.close()
    report = {}

    thumb_w, q = 640, 70
    for sk, item in sel.items():
        p = pnp[sk]
        vid, fps = item["video"], item["fps"]
        R, t = np.array(p["R"]), np.array(p["t"])
        norm = make_normalizer(p)
        k = fixk.get(sk, 1.0)
        trusted = bool(item["k_trusted"])

        jobs = []
        if item["plan"]["mode"] == "segment":
            jobs.append(tuple(item["plan"]["seg"]))
            for ex in item["plan"].get("extras", []):
                jobs.append(tuple(ex["seg"]))
        else:
            raise SystemExit(f"{sk}: bookmarks_only 当前没有场次走到这里；要支持时在此拼 011 那 4 帧的 3D")

        allf = sorted({f for (s, e) in jobs for f in range(s, e + 1)})
        T = len(allf)

        joints = np.full((2, T, 44, 3), np.nan, np.float32)
        vis = np.zeros((2, T, 44), bool)
        meta = {}
        for pid in (0, 1):
            fh = os.path.join(HMR, "v%d_all_p%d.npz" % (vid, pid))
            if not os.path.isfile(fh):
                continue
            z = np.load(fh, allow_pickle=True)
            J, fr = z["joints3d"].astype(np.float64), z["frames"].astype(int)
            fpos = {int(f): i for i, f in enumerate(allf)}
            for row in range(len(fr)):
                i = fpos.get(int(fr[row]))
                if i is not None:
                    joints[pid, i] = J[row]
            meta[pid] = {kk: (float(z[kk]) if z[kk].ndim == 0 else None)
                         for kk in ("n_nofire", "peak_gb", "fps_run", "free_gpu_at_start") if kk in z.files}
            fk = os.path.join(HMR, "v%d_p%d_kp.npz" % (vid, pid))
            if os.path.isfile(fk):
                zk = np.load(fk, allow_pickle=True)
                vis[pid] = visibility_for(zk["kpts"], zk["scores"], zk["frames"].astype(int), T, allf)

        # 相机系 → 球台系（canonical）
        for pid in (0, 1):
            m = np.isfinite(joints[pid, :, 0, 0])
            if m.any():
                joints[pid, m] = cam_to_table(joints[pid, m], k, R, t, norm)

        # 脚底自检：Body25 21/24 是脚跟（P0、双脚可见帧）
        # 注意 joints[0, :, [21, 24], 2] 会把高级索引维提到最前（2, T)，先取 joints[0] 再花式索引
        heels = joints[0][:, [21, 24], 2]
        okf = np.isfinite(heels).all(axis=1) & vis[0, :, 21] & vis[0, :, 24]
        heel_z = round(float(np.median(heels[okf])), 3) if okf.any() else None

        # 相机位置（canonical，画相机标记用）
        C = (-R.T @ t).ravel()
        cam_xy = norm(C[None, :2])[0]
        cam_canonical = [round(float(cam_xy[0]), 3), round(float(cam_xy[1]), 3), round(float(C[2]), 3)]

        np.savez_compressed(
            os.path.join(datadir, "seg_%s.npz" % sk),
            frame_idx=np.array(allf, np.int32),
            t_sec=np.round(np.array(allf, np.float32) / fps, 3).astype(np.float32),
            fps=np.float32(fps),
            joints3d=joints,
            visible=vis,
            k=np.array([k, k], np.float32),
            k_trusted=np.array([trusted, trusted], bool),
            source=np.array(["4D-Humans HMR2 / 任务-012 流程"] * 2),
        )

        # 原画面小图（每个用到的帧一张）
        d = os.path.join(frdir, sk)
        os.makedirs(d, exist_ok=True)
        cap = open_video(paths[vid])
        cur = -1
        nbytes = 0
        bad = []
        for f in allf:
            if f <= cur:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f); cur = f - 1
            while cur < f - 1:
                if not cap.grab():
                    break
                cur += 1
            ok, img = cap.read()
            cur = f
            if not ok:
                bad.append(f)
                continue
            h, w = img.shape[:2]
            img = cv2.resize(img, (thumb_w, int(thumb_w * h / w)))
            nbytes += len(save_jpg(os.path.join(d, "%d.jpg" % f), img, q))
        cap.release()

        report[sk] = {
            "video": vid, "frames": T, "seg": [list(j) for j in jobs], "k": k,
            "k_trusted": trusted, "cam": cam_canonical,
            "foot_heel_z_median": heel_z, "heel_frames": int(okf.sum()),
            "hmr_meta": meta, "thumb_bytes": nbytes, "thumb_bad": bad,
            "p1_present": bool(np.isfinite(joints[1]).any()),
        }
        print(f"{sk}: {T} 帧 k={k} 可信={trusted} 脚底z={heel_z}({int(okf.sum())}帧) "
              f"图 {nbytes/1e6:.1f} MB 缺帧 {len(bad)} P1={report[sk]['p1_present']}", flush=True)

    json.dump(report, open(os.path.join(OUT, "build_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    tot = sum(os.path.getsize(os.path.join(frdir, sk2, f)) for sk2 in os.listdir(frdir)
              for f in os.listdir(os.path.join(frdir, sk2)))
    print(f"图片总大小 {tot/1e6:.1f} MB（预算 400 MB）")


if __name__ == "__main__":
    main()
