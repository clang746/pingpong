# -*- coding: utf-8 -*-
"""任务-051 变体 C 批量合并：N 个 ok 段 × 4 相位 → 每段 B/C 峰 + 按技术统计。

输入：--dirs varc_p0..p3（每个目录里找 J_<tag>_30fps.npz）
输出：--out json（每段 + 每技术统计）；--series-dir 存指定段的曲线 npz（画图用）。
B = 相位 0（30fps）；C = 四相位按源帧交错拼 120fps。峰一律 100 ms 时间中值。
"""
import argparse
import glob
import json
import os

import numpy as np


def wrist_series(J, fps, frames):
    """持拍腕 = 左右腕取速度更大的那只（与 F/H 链的 max(Lw,Rw) 口径一致）。"""
    # frames 是 120fps 源帧号（stride 4 采样），真实 dt = Δ源帧/120；
    # 之前除以输出 fps(30) 把速度压低 4 倍——这就是"跨链峰差 4 倍"的真因（11-16 修正）。
    dt = np.diff(frames).astype(float) / 120.0
    out = None
    for idx in (9, 10):
        d = np.linalg.norm(np.diff(J[:, idx], axis=0), axis=1)
        v = np.where(dt > 0, d / np.maximum(dt, 1e-9), 0.0)
        v = np.r_[v, v[-1]]
        out = v if out is None else np.maximum(out, v)
    return out


def medfilt_time(v, fps, ms=100.0):
    k = max(1, int(round(fps * ms / 1000.0)))
    if k % 2 == 0:
        k += 1
    if k <= 1:
        return np.asarray(v, float)
    pad = k // 2
    vp = np.pad(np.asarray(v, float), pad, mode="edge")
    return np.median(np.stack([vp[i:i + len(v)] for i in range(k)]), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--series", nargs="*", default=[],
                    help="额外存曲线的 tag（画图用）")
    ap.add_argument("--series-dir", default=None)
    a = ap.parse_args()

    parts_by_tag = {}
    for d in a.dirs:
        for f in glob.glob(d + "/J_*_30fps.npz"):
            tag = os.path.basename(f)[2:-len("_30fps.npz")]
            parts_by_tag.setdefault(tag, {})[d] = f

    jobs = json.load(open("/gemini/code/zoo/rv49/out/jobs_r4.json", encoding="utf-8"))
    jm = {(x["video"], x["frame"]): x["tech"] for x in jobs}

    res, missing, person_flag = {}, [], {}
    for tag in sorted(parts_by_tag):
        hit = parts_by_tag[tag]
        if len(hit) < len(a.dirs):
            missing.append("%s(%d/%d)" % (tag, len(hit), len(a.dirs)))
            continue
        # 跨相位人选一致性：四相位各自独立挑人，若某相位挑到了另一个人，
        # 拼回 120fps 会是两个人的腕速——用各相位平均框中心离相位 0 的距离把关。
        centers = {}
        for d in a.dirs:
            z = np.load(hit[d], allow_pickle=True)
            bx = np.asarray(z["xyxy"], float)
            centers[d] = (float(np.mean((bx[:, 0] + bx[:, 2]) / 2)),
                          float(np.mean((bx[:, 1] + bx[:, 3]) / 2)))
        c0 = np.asarray(centers[a.dirs[0]])
        dev = max(float(np.linalg.norm(np.asarray(centers[d]) - c0)) for d in a.dirs)
        if dev > 300:
            person_flag[tag] = round(dev, 0)
        parts = []
        for d in a.dirs:
            z = np.load(hit[d], allow_pickle=True)
            fr = np.asarray(z["frames"], int)
            J = np.asarray(z["joints_cam"], float)
            fps = float(z["fps"])
            parts.append((fr, wrist_series(J, fps, fr)))
        allfr = np.concatenate([p[0] for p in parts])
        allv = np.concatenate([p[1] for p in parts])
        order = np.argsort(allfr, kind="stable")
        allfr, allv = allfr[order], allv[order]
        uniq, idx = np.unique(allfr, return_index=True)
        vc = medfilt_time(allv[idx], 120.0)
        fr_b, v_b = parts[0]
        vb = medfilt_time(v_b, 30.0)
        v, fs = tag.rsplit("_", 1)
        fimp = int(fs)
        # 峰值口径与 F/H 链一致：击球 ±0.3s（±36 源帧）窗内的 100ms 中值峰。
        # 全窗 max 会被裸 GVHMR 的垃圾帧冒峰（实测 B 侧冒到 23–40 m/s）或欠拟合漏峰。
        w = 36
        m_c = np.abs(uniq - fimp) <= w
        m_b = np.abs(fr_b - fimp) <= w
        pc = float(vc[m_c].max()) if m_c.any() else None
        pb = float(vb[m_b].max()) if m_b.any() else None
        res[tag] = {
            "tech": jm.get((v, int(fs)), "?"),
            "n_c": int(len(uniq)),
            "peak_b_100ms": pb, "peak_c_100ms": pc,
            "peak_b_full": float(vb.max()), "peak_c_full": float(vc.max()),
            "peak_b_raw": float(v_b.max()), "peak_c_raw": float(allv[idx].max()),
            "ratio_100ms": (pc / pb) if (pc and pb) else None,
            "p50_b": float(np.percentile(vb, 50)), "p50_c": float(np.percentile(vc, 50)),
        }
        if tag in a.series and a.series_dir:
            os.makedirs(a.series_dir, exist_ok=True)
            np.savez(os.path.join(a.series_dir, "series_%s.npz" % tag),
                     fr_c=uniq, v_c=vc, fr_b=fr_b, v_b=vb)
            res[tag]["series"] = True

    by_tech = {}
    for tag, r in res.items():
        if tag in person_flag:
            continue
        by_tech.setdefault(r["tech"], []).append(r["ratio_100ms"])
    tech_stat = {}
    for t, rs in sorted(by_tech.items()):
        rs = np.asarray(rs)
        tech_stat[t] = {"n": int(len(rs)), "ratio_median": float(np.median(rs)),
                        "ratio_p10": float(np.percentile(rs, 10)),
                        "ratio_max": float(rs.max()), "ratio_min": float(rs.min())}
    allr = np.asarray([r["ratio_100ms"] for tag, r in res.items()
                       if tag not in person_flag])
    out = {"n_seg": len(res), "missing": missing, "person_flag": person_flag,
           "ratio_median_all": float(np.median(allr)) if len(allr) else None,
           "ratio_p10_all": float(np.percentile(allr, 10)) if len(allr) else None,
           "tech": tech_stat, "segments": res}
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "segments"},
                     ensure_ascii=False, indent=1))
    print("写出", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
