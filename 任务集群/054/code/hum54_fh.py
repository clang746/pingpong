# -*- coding: utf-8 -*-
"""任务-054 · 在 EMDB 上跑 F 和 H（用数据集给的相机/地面代替球台标定），并做参数对照。

参照系：
  W_d（EMDB 原世界系）y 轴朝上；本脚本转成 W（z 朝上：x_w=x_d, y_w=−z_d, z_w=y_d）。
  相机系 C = EMDB 相机（x 右、y 下、z 沿光轴向前）。Xc = R_w2c·X_wd + t，转换后 R_z = R_w2c·P。

F：hum40_anthro.pin_anthro（按比例钉踝，生产同款）。
H：hum40_fit.fit（旧 H）；可选 hum47_fit_r2.fit_velmap（047 第二轮的速度项，s0 可调）。

用法：
  python hum54_fh.py --gt-dir gt --m2-dir m2 --out-dir h --who P5 \
     --variants h_old,h_vel16 --seqs 41_indoor_jogging_workout
"""
import argparse
import glob
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

AN = os.environ.get("H54_CODE", "/gemini/code/zoo/rv54/code")
sys.path.insert(0, AN)
sys.path.insert(0, "/gemini/code/zoo/hum32/code")
sys.path.insert(0, "/gemini/code/zoo/hum32/weights")

import numpy.core as _nc  # noqa: E402

for _k in ("", ".multiarray", ".numeric", ".umath", "._multiarray_umath"):
    try:
        sys.modules.setdefault("numpy._core" + _k, __import__("numpy.core" + _k, fromlist=["x"]))
    except Exception:
        pass

import hum40_anthro as A      # noqa: E402
import hum40_contact as C     # noqa: E402
import hum40_fit as HF        # noqa: E402
import hum40_smooth as S      # noqa: E402
import hum47_fit_r2 as H2     # noqa: E402

P = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])   # X_d = P @ X_w


def project_pf(Xw, sess, shape):
    """逐帧相机（EMDB 手持）投影。R 可以是 (N,3,3)，也可以是 (3,3)。"""
    R = np.asarray(sess["R"], np.float64)
    tt = sess.get("t_n", sess["t"])
    t = np.asarray(tt, np.float64).reshape(-1, 3) if np.asarray(tt).ndim > 1 else np.asarray(tt).reshape(3)
    f = float(sess["focal"])
    Hh, Ww = float(shape[0]), float(shape[1])
    if R.ndim == 2:
        Xc = Xw @ R.T + t
    else:
        Xc = np.einsum("nij,nkj->nki", R, Xw) + t[:, None, :]
    z = np.maximum(Xc[..., 2], 1e-6)
    return np.stack([f * Xc[..., 0] / z + Ww / 2.0, f * Xc[..., 1] / z + Hh / 2.0], axis=-1)


HF.project = project_pf


def load_gt(p):
    d = np.load(p, allow_pickle=True)
    return dict(J=d["joints_w"].astype(np.float64), R=d["R_w2c"].astype(np.float64),
                t=d["t_w2c"].astype(np.float64), K=d["K"], good=d["good"].astype(bool),
                wh=d["wh"], fps=float(d["fps"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--m2-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--who", default="P5")
    ap.add_argument("--seqs", default="")
    ap.add_argument("--variants", default="h_old")
    ap.add_argument("--s0", type=float, default=1.6)
    ap.add_argument("--set", default="", help="覆盖 fit 参数，形如 w_vel=0.4,w_acc=0.3")
    ap.add_argument("--contact", default="eq", choices=["eq", "low"])
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--f-mode", default="pin", choices=["pin", "off"])
    ap.add_argument("--no-anchor", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cfg = C.load_cfg()
    for kv in [x for x in a.set.split(",") if x]:
        k, v = kv.split("=")
        cfg["fit"][k] = float(v)
    if a.no_anchor:
        cfg["anchor_on"] = False
    if a.contact == "low":
        cfg["fit"]["w_contact"] = 0.0          # 只保留"不许穿地"的单边约束
    seqs = [s for s in a.seqs.split(",") if s] or sorted(
        os.path.basename(p)[len("M2_%s_" % a.who):-4] for p in glob.glob(os.path.join(a.m2_dir, "M2_%s_*.npz" % a.who)))
    tag = a.set.replace(",", "_").replace("=", "") or "def"
    for seq in seqs:
        m2p = os.path.join(a.m2_dir, "M2_%s_%s.npz" % (a.who, seq))
        gtp = os.path.join(a.gt_dir, "GT_%s_%s.npz" % (a.who, seq))
        if not (os.path.exists(m2p) and os.path.exists(gtp)):
            print("跳过（缺文件）", seq)
            continue
        d = np.load(m2p, allow_pickle=True)
        Xc = np.asarray(d["joints_cam"], np.float64)
        kp = np.asarray(d["kp2d"], np.float64)
        fps = float(d["fps"])
        g = load_gt(gtp)
        n = min(len(Xc), len(g["J"]))
        if a.max_frames:
            n = min(n, a.max_frames)
        Xc, kp, R, t = Xc[:n], kp[:n], g["R"][:n], g["t"][:n]
        # 相机系 → EMDB 世界 → z-up 世界
        Xd = np.einsum("nij,nkj->nki", R.transpose(0, 2, 1), Xc - t[:, None, :])
        Xw = np.stack([Xd[..., 0], -Xd[..., 2], Xd[..., 1]], axis=-1)
        Rz = np.einsum("nij,jk->nik", R, P)
        Hh, Ww = int(g["wh"][0]), int(g["wh"][1])
        sess = {"R": Rz, "t": np.median(t, 0), "t_n": t, "focal": float(g["K"][0, 0])}
        # 地面：数据集世界系里地面 z=0 附近；用 GT 脚高 2% 分位当"数据地面"（z-up）
        Jz = np.stack([g["J"][:n][..., 0], -g["J"][:n][..., 2], g["J"][:n][..., 1]], axis=-1)
        # 地面：SMPL 脚点(10/11)全段最低的 2% 分位再减 2 cm（脚点约在脚掌球部、离地约 2 cm）
        foot_z = np.minimum(Jz[:, 10, 2], Jz[:, 11, 2])
        gz = float(np.percentile(foot_z, 2)) - 0.02
        r_use, _ = A.measure_r(Xw, kp, Ww, Hh, cfg)
        Xf, finfo = (A.pin_anthro(Xw, gz, cfg, r=r_use) if a.f_mode == "pin"
                     else (Xw.copy(), {"method": "off"}))
        # 踝高用真值反推（每只脚 10% 分位 − 地面），相当于"人体比例也完美"
        ah_leg = np.array([float(np.percentile(Jz[:, j, 2], 10)) - gz for j in (7, 8)])
        ah_leg = np.clip(ah_leg, 0.03, 0.12)
        pl = np.abs(Xf[:, [C.L_AN, C.R_AN], 2] - (gz + ah_leg[None, :])) < 1e-9
        if a.f_mode == "off":
            pl = np.zeros_like(pl)   # F 关掉时不钉地：只用"不许穿地"的单边约束
        pl = np.stack([S.deflicker(pl[:, k], cfg["smooth"]["deadband_run"],
                                   pos=Xf[:, C.L_AN if k == 0 else C.R_AN, :2],
                                   max_jump_cm=cfg["smooth"]["deadband_jump_cm"]) for k in range(2)], axis=1)
        thr = float(cfg["fit"].get("leg_conf_seen", 0.5))
        leg_conf = np.stack([kp[:, [11, 13, 15], 2].mean(1), kp[:, [12, 14, 16], 2].mean(1)], axis=1)
        pl = pl & ~(leg_conf >= thr)
        # 存一份 F 档（用于拆分误差：M2 / F / H 各占多少）
        Yfc = np.einsum("nij,nkj->nki", Rz, Xf) + t[:, None, :]
        np.savez_compressed(os.path.join(a.out_dir, "F__%s__%s.npz" % (a.who, seq)),
                            joints_cam=Yfc.astype(np.float32), joints_w=Xf.astype(np.float32),
                            kp2d=kp[:len(Yfc)].astype(np.float32), fps=np.float32(fps),
                            R_w2c=Rz.astype(np.float32), t_w2c=t.astype(np.float32),
                            settings=json.dumps({"stage": "F"}, ensure_ascii=False))
        out_base = dict(seq=seq, who=a.who, gz=gz, n=n, planted=int(pl.sum()), r=float(r_use),
                        finfo={k: v for k, v in finfo.items() if isinstance(v, (int, float, str))})
        for var in a.variants.split(","):
            if var == "h_old":
                Y, info = HF.fit(Xf, kp, sess, cfg, planted=pl, ground_z=gz, a_h=ah_leg, image_hw=(Hh, Ww))
            elif var.startswith("h_vel"):
                s0 = float(var[5:]) / 10.0 if len(var) > 5 and var[5:].replace(".", "").isdigit() else a.s0
                Y, info = H2.fit_velmap(Xf, kp, sess, cfg, s0, None, 3.0, fps, cfg["fit"]["w_vel"],
                                        planted=pl, ground_z=gz, a_h=ah_leg, image_hw=(Hh, Ww))
            else:
                continue
            Yc = np.einsum("nij,nkj->nki", Rz, Y) + t[:, None, :]
            op = os.path.join(a.out_dir, "%s__%s__%s.npz" % (var, a.who, seq))
            np.savez_compressed(op, joints_cam=Yc.astype(np.float32), joints_w=Y.astype(np.float32),
                                kp2d=kp[:len(Y)].astype(np.float32), fps=np.float32(fps),
                                R_w2c=Rz.astype(np.float32), t_w2c=t.astype(np.float32),
                                settings=json.dumps(dict(out_base, variant=var, cfg_tag=tag,
                                                         info={k: v for k, v in info.items()
                                                               if isinstance(v, (int, float, str))}),
                                                    ensure_ascii=False))
            print("%-26s %-8s n=%d gz=%.3f 完成 %s" % (seq, var, len(Y), gz, os.path.basename(op)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
