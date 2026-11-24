#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任务-032 第 4 步：给球拍留的接口 —— 每段每方案一份 `_wrist.npz`。

任务单第 4 步原文要求：
  - 左右手腕：画面像素坐标、球台系三维坐标、置信度
  - 一个标记：这一帧手腕是「2D 看得见」（RTMW 腕点置信度 > 0.5）还是「靠前后帧推出来的」

口径必须写清（任务-033 和组员方向三会直接用）：
  **这是人体模型推出来的手腕位置，不是球拍位置。** 拍子没检测，
  拍面和手腕之间有角度与偏移，做球拍轨迹时要自己补这一段，不能当拍头用。
  **M4（PromptHMR）的手腕文件不能给组员** —— 它的授权是 personally
  single-user, non-transferable，派生物（含生成结果）同样受限。

字段
----
frames            (N,)      源视频帧号
t                 (N,)      秒
wrist_px          (N,2,2)   左右手腕像素坐标 [x,y]，来自 3D 投影
wrist_px_conf     (N,2)     输入 2D 骨架里该腕点的置信度（RTMW）
wrist_cam         (N,2,3)   相机系三维坐标（米）
wrist_table       (N,2,3)   球台系三维坐标（米）；无球台标定时全 nan
wrist_table_valid (N,)      bool，是否给了球台系
visible_2d        (N,2)     bool，conf > 0.5 即「2D 看得见」，否则是「靠前后帧推」
conf_thr          ()        判定阈值，写进文件免得到时候对不上

用法
----
  python hum32_wrist.py --npz-dir <DATA_ROOT>/_wb_032/npz --pnp <DATA_ROOT>/_wb_011/session_pnp.json
  python hum32_wrist.py --self-test
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

WRIST_IDS = (9, 10)          # COCO17 的左右手腕（0 起）
VIS_CONF = 0.5               # 任务单口径：RTMW 腕点置信度 > 0.5 算"看得见"

import importlib.util
_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("hum32_coords", os.path.join(_HERE, "hum32_coords.py"))
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)


def one(npz_path, pnp, out_path):
    d = np.load(npz_path, allow_pickle=True)
    st = {}
    if "settings" in d:
        try:
            st = json.loads(str(d["settings"]))
        except Exception:
            st = {}
    j = np.asarray(d["joints_cam"], dtype=np.float64)     # (N,17,3)
    n = j.shape[0]
    focal = float(st.get("focal", 1500.0))
    W = float(st.get("width", 1920))
    H = float(st.get("height", 1080))
    K = C.make_K(focal, W, H)

    # 像素坐标：把 3D 腕点投回画面
    uv = C.reproject(j, K)[:, list(WRIST_IDS), :]         # (N,2,2)
    cam = j[:, list(WRIST_IDS), :]                        # (N,2,3)

    conf = np.zeros((n, 2), dtype=np.float64)
    if "kp2d" in d:
        kp = np.asarray(d["kp2d"], dtype=np.float64)
        conf = kp[:, list(WRIST_IDS), 2]
    vis = conf > VIS_CONF

    table = np.full((n, 2, 3), np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    sess = st.get("session_key", "")
    p = pnp.get(sess)
    if p is not None:
        R = np.asarray(p["R"], dtype=np.float64)
        t = np.asarray(p["t"], dtype=np.float64)
        table = C.cam_to_table(cam, R, t)
        valid[:] = True

    np.savez_compressed(
        out_path,
        frames=d["frames"] if "frames" in d else np.arange(n),
        t=d["t"] if "t" in d else np.arange(n) / 30.0,
        wrist_px=uv.astype(np.float32),
        wrist_px_conf=conf.astype(np.float32),
        wrist_cam=cam.astype(np.float32),
        wrist_table=table.astype(np.float32),
        wrist_table_valid=valid,
        visible_2d=vis,
        conf_thr=np.float32(VIS_CONF),
        method=str(d["method"]) if "method" in d else "",
        video_id=np.int32(st.get("video_id", -1)),
        session_key=np.str_(sess),
        source=np.str_("人体模型（SMPL-X）推断的手腕，不是球拍；拍面/拍头需另行补偏移"),
        license=np.str_("GVHMR: educational/research/non-profit only; 结果不得商用"),
        note=np.str_("wrist_table 为 nan 表示该片段没有球台 PnP 标定，只能用相机系"),
    )
    return {"file": os.path.basename(out_path), "frames": n,
            "sess": sess, "pnp": p is not None,
            "vis_ratio": round(float(vis.mean()), 3),
            "px_nan": int(np.isnan(uv[..., 0]).sum())}


def self_test():
    ok = True
    # 1) 合成：把已知球台系点经外参变到相机系，再经 cam_to_table 应能还原
    R = np.array([[1.0, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])
    t = np.array([0.1, 1.2, 0.3])
    Xt = np.array([[[0.5, 0.2, 0.0], [-0.5, 0.2, 0.0]]])
    Xc = C.table_to_cam(Xt, R, t)
    back = C.cam_to_table(Xc, R, t)
    err = float(np.abs(back - Xt).max())
    print("  1) 球台系往返最大误差 %.2e m" % err)
    ok &= err < 1e-12

    # 2) 投影：球台系点在 z=0、相机在其上方，应投到画面上部（y 小）
    j = np.zeros((1, 17, 3))
    j[0, :, 2] = 3.0            # 深度 3 m
    j[0, :, 1] = np.linspace(-0.85, 0.85, 17)
    j[0, :, 0] = 0.0
    K = C.make_K(1000.0, 1920, 1080)
    uv = C.reproject(j, K)[0]
    print("  2) 头(y=-0.85) 投到 v=%.0f，脚(y=0.85) 投到 v=%.0f（画面高 1080）" %
          (uv[0, 1], uv[16, 1]))
    ok &= (uv[0, 1] < uv[16, 1] and 0 < uv[0, 1] < 1080)

    # 3) 相机后方的点必须返回 nan，不能给出假坐标
    j2 = j.copy(); j2[0, :, 2] = -1.0
    uv2 = C.reproject(j2, K)[0]
    print("  3) 相机后方点 nan 数 = %d（应为 34）" % int(np.isnan(uv2).sum()))
    ok &= int(np.isnan(uv2).sum()) == 34

    # 4) 阈值口径：conf 恰好 0.5 算"看不见"（严格大于）
    conf = np.array([[0.5, 0.5001]])
    vis = conf > VIS_CONF
    print("  4) conf=0.5 -> %s，0.5001 -> %s" % (bool(vis[0, 0]), bool(vis[0, 1])))
    ok &= (not vis[0, 0] and vis[0, 1])

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", default=DATA_ROOT + "/_wb_032\npz")
    ap.add_argument("--npz", nargs="*", default=[])
    ap.add_argument("--pnp", default=DATA_ROOT + "/_wb_011\session_pnp.json")
    ap.add_argument("--suffix", default="_wrist")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    pnp = json.load(open(args.pnp, encoding="utf-8")) if os.path.exists(args.pnp) else {}
    print("球台标定 session 数：%d" % len(pnp))
    files = list(args.npz)
    if not files and os.path.isdir(args.npz_dir):
        files = sorted(glob.glob(os.path.join(args.npz_dir, "*.npz")))
    files = [f for f in files if args.suffix not in os.path.basename(f)]
    if not files:
        print("没找到 npz")
        return 1

    print("%-34s %6s %-24s %5s %8s %6s" % ("file", "frames", "session", "标定", "2D可见比", "px-nan"))
    n_ok = 0
    for f in files:
        try:
            out = f.replace(".npz", args.suffix + ".npz")
            r = one(f, pnp, out)
            n_ok += 1
            print("%-34s %6d %-24s %5s %8.3f %6d" % (
                r["file"][:34], r["frames"], r["sess"][:24],
                "有" if r["pnp"] else "无", r["vis_ratio"], r["px_nan"]))
        except Exception as e:
            print("失败 %s：%s" % (os.path.basename(f), e))
    print("写出 %d 份 _wrist.npz" % n_ok)
    return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
