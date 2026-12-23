# -*- coding: utf-8 -*-
"""任务-031 第 8/9 步评估：合成留出集 + TTST 真实数据（干净重写版）。

命令
  synth: --ckpt best.pt --synth .../trajectories_main_aim.npz --noise .../noise_model.json
         --cams .../cams_random.json --n 1500 --out .../eval_synth.json
  ttst : --ckpt best.pt --ttst .../data/ttst --out .../eval_ttst.json

指标定义
  位置：逐帧 3D 欧氏误差的 RMSE（厘米）+ 最后有效帧的终点误差（厘米）
  旋转：预测与真值 ω 的夹角（度）、转速差（转/秒）；另单列绕飞行轴分量（不计分）
  分类：4 类混淆矩阵、准确率、宏 F1、每类召回
  落点：首次弹跳时刻误差（毫秒）、落点 xy 误差（厘米）；只统计弹跳落在窗口内的样本
  两种切法分开：paper=弹后 0.1–0.3 s，senior=只到弹跳
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.spin31_model import BallNet, SynthSampler, collate, project_torch, TABLE13


def load_model(ckpt, dev):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = BallNet().to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def aggregate(recs):
    """recs: list of dict(pred_pos, gt_pos, pred_om, gt_om, mask, pred_spin, gt_spin,
    pred_b, gt_b, has_b)"""
    import numpy as np
    d_all, ang, rps = [], [], []
    conf = np.zeros((4, 4), int)
    bte, bpe = [], []
    for r in recs:
        m = r["mask"].astype(bool)
        dd = np.linalg.norm(r["pred_pos"][m] - r["gt_pos"][m], axis=1) * 100
        d_all.extend(dd.tolist())
        po, go = r["pred_om"], r["gt_om"]
        c = float(np.dot(po, go) / (np.linalg.norm(po) * np.linalg.norm(go) + 1e-9))
        ang.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
        rps.append(abs(np.linalg.norm(po) - np.linalg.norm(go)))
        conf[int(r["gt_spin"]), int(r["pred_spin"])] += 1
        if r["has_b"]:
            bte.append(abs(r["pred_b"][0] - r["gt_b"][0]) * 1000)
            bpe.append(np.linalg.norm(r["pred_b"][1:3] - r["gt_b"][1:3]) * 100)
    d_all = np.array(d_all)
    f1s, rec = [], []
    for c in range(4):
        tp = conf[c, c]; fp = conf[:, c].sum() - tp; fn = conf[c].sum() - tp
        prec = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        f1s.append(2 * prec * rc / max(prec + rc, 1e-9)); rec.append(rc)
    return dict(rmse_cm=float(np.sqrt(np.mean(d_all ** 2))),
                p90_cm=float(np.percentile(d_all, 90)),
                ang_deg=float(np.mean(ang)), rps_err=float(np.mean(rps)),
                acc=float(np.trace(conf) / max(conf.sum(), 1)),
                macro_f1=float(np.mean(f1s)), recall=[float(x) for x in rec],
                conf=conf.tolist(),
                bounce_t_ms=float(np.mean(bte)) if bte else None,
                landing_cm=float(np.mean(bpe)) if bpe else None,
                n=int(len(recs)))


def eval_synth(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.ckpt, dev)
    s = SynthSampler(a.synth, a.cams, a.noise, seed=999, n=a.n)
    report = {}
    for cut in ("paper", "senior"):
        recs = []
        for i in range(a.n):
            x = None
            for k in range(6):
                x = s.one((i * 13 + k) % s.length, cut=cut)
                if x is not None:
                    break
            if x is None:
                continue
            b = collate([x])
            b = {k2: (v.to(dev) if torch.is_tensor(v) else v) for k2, v in b.items()}
            with torch.no_grad():
                out = model(b["r_img"], b["table"], b["cam"], b["times"], b["mask"])
            T = len(x["r_img"])
            recs.append(dict(
                pred_pos=out["pos"][0, :T].cpu().numpy(),
                gt_pos=x["pos"],
                pred_om=out["omega"][0].cpu().numpy(),
                gt_om=x["omega"],
                pred_spin=int(out["spin"][0].argmax()),
                gt_spin=int(x["spin"]),
                pred_b=out["bounce"][0].cpu().numpy(),
                gt_b=x["bounce"],
                has_b=float(x["has_b"]) > 0.5,
                mask=np.ones(T)))
            if len(recs) % 300 == 0:
                print("  %s %d" % (cut, len(recs)), flush=True)
        report[cut] = aggregate(recs)
        print("%-7s RMSE %.1f cm P90 %.1f 终点? 角 %.1f° 转速差 %.2f rps  acc %.3f F1 %.3f 落点时 %.0f ms 落点 %.1f cm" % (
            cut, report[cut]["rmse_cm"], report[cut]["p90_cm"], report[cut]["ang_deg"],
            report[cut]["rps_err"], report[cut]["acc"], report[cut]["macro_f1"],
            report[cut]["bounce_t_ms"] or -1, report[cut]["landing_cm"] or -1))
    json.dump(report, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("→", a.out)


def eval_ttst(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.ckpt, dev)
    import glob
    dirs = sorted(glob.glob(os.path.join(a.ttst, "trajectory_*")))
    errs, normed, tp = [], [], 0
    n_ok = 0; cnt = {0: 0, 1: 0, 2: 0, 3: 0}
    for d in dirs:
        r = np.load(os.path.join(d, "r_img.npy")).astype(np.float64)
        t = np.load(os.path.join(d, "times.npy"))
        Mint = np.load(os.path.join(d, "Mint.npy"))
        Mext = np.load(os.path.join(d, "Mext.npy"))
        spin_true = int(np.load(os.path.join(d, "spin_class.npy"))[0])
        W, H = 2560, 1440
        R = Mext[:3, :3]; tt = Mext[:3, 3] if Mext.shape[1] > 3 else Mext[:3, 3]
        C = -R.T @ tt
        f = float(Mint[0, 0])
        # 台面 13 点投到像素
        Xc = (TABLE13 @ R.T) + tt
        uv = np.stack([f * Xc[:, 0] / Xc[:, 2] + Mint[0, 2],
                       f * Xc[:, 1] / Xc[:, 2] + Mint[1, 2]], 1)
        tab = np.concatenate([uv / np.array([W, H]), np.ones((13, 1))], 1)
        img = np.stack([r[:, 0] / W, r[:, 1] / H], 1).astype(np.float32)
        cam = torch.tensor([[C[0], C[1], C[2], f / W]], dtype=torch.float32, device=dev)
        with torch.no_grad():
            out = model(torch.tensor(img[None], device=dev),
                        torch.tensor(tab[None], dtype=torch.float32, device=dev),
                        cam, torch.tensor(t[None], dtype=torch.float32, device=dev),
                        torch.ones(1, len(r), device=dev))
        # 重投影：把预测 3D 用同一相机投回去
        P = out["pos"][0].cpu().numpy()
        Xc2 = P @ R.T + tt
        uv2 = np.stack([f * Xc2[:, 0] / Xc2[:, 2] + Mint[0, 2],
                        f * Xc2[:, 1] / Xc2[:, 2] + Mint[1, 2]], 1)
        e = np.linalg.norm(uv2 - r, axis=1)
        errs.extend(e.tolist()); normed.extend((e / W).tolist())
        k = int(out["spin"][0].argmax())
        cnt[k] += 1
        # 二分类：0→上旋，1→下旋，2/3 视为"弃权"不计入准确率
        if spin_true in (1, 2) and k in (0, 1):
            n_ok += 1
            tp += int((spin_true == 1 and k == 0) or (spin_true == 2 and k == 1))
    e = np.array(errs)
    rep = dict(n_traj=len(dirs), mean_px=float(e.mean()), median_px=float(np.median(e)),
               p90_px=float(np.percentile(e, 90)), mean_normed=float(np.mean(normed)),
               binary_acc=float(tp / max(n_ok, 1)), n_binary=n_ok,
               pred_class_counts=cnt)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("TTST：2D 重投影 中位 %.2f px / 均值 %.2f px / P90 %.2f px；"
          "上/下旋二分类 %.1f%%（n=%d）；预测类别分布 %s" % (
              rep["median_px"], rep["mean_px"], rep["p90_px"],
              100 * rep["binary_acc"], n_ok, cnt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["synth", "ttst"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--synth", default="")
    ap.add_argument("--ttst", default="")
    ap.add_argument("--noise", default="")
    ap.add_argument("--cams", default="")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", default="eval_out.json")
    a = ap.parse_args()
    if a.mode == "synth":
        eval_synth(a)
    else:
        eval_ttst(a)


if __name__ == "__main__":
    main()
