# -*- coding: utf-8 -*-
"""hum45 · 握法可分辨特征（腕/掌面级，不碰手指关节）。

背景（用户 11-13）：
  「直板握法反手的时候手心喜欢朝上」——这是**掌心朝向**，属腕部姿态；
  掌部在 040 里已实测刚体 0.00 mm、掌朝向误差 8.2°，是可观测的量，
  和「手指弯曲角」（29–99 px 下基本是先验）不是一回事。

本脚本只做测量，不改任何生产代码/页面：
  1. 每个段（13 段，右手 k=1）逐帧算：掌面法向（模板系 → 相机系 → 世界系）、
     腕屈伸角、掌面与球台夹角；
  2. 用 session_pnp 的 R 把法向转到世界系（世界 z 为竖直向上）；
  3. 报每个视频的分布：掌心朝上比例、法向 z 中位、腕屈伸中位；
  4. **一致性检验**：同视频内两段的距离 vs 不同视频之间的距离
     —— 手指弯曲角在这个检验上是 41° vs 44°（等于没有信息），
     这里看掌面级特征能不能通过；
  5. 若库里有正反手标注，按反手窗口单独统计（用户说的是反手）。

用法：
  python analysis/hum45_grip_feats.py
  python analysis/hum45_grip_feats.py --json out.json
"""
import argparse
import glob
import json
import os
import sqlite3
import sys

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
import hand43_mano as HM  # noqa: E402

DATA = os.environ.get("PINGPONG_DATA", DATA_ROOT)
H43 = os.path.join(DATA, "_claude_手部诊断", "out")
HNPZ = os.path.join(DATA, "_wb_040", "npz")
PNP = os.path.join(DATA, "_wb_011", "session_pnp.json")
DB = os.path.join(DATA, "platform", "pingpong.db")
PALM = [0, 5, 9, 13, 17]


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def palm_normal(J):
    """(...,21,3) → 掌面法向（用食指 MCP、小指 MCP 与腕构成的平面）。
    约定：右手、手指伸展时法向指向掌背侧（与 MANO rest 同向）。"""
    n = np.cross(J[..., 5, :] - J[..., 0, :], J[..., 17, :] - J[..., 0, :])
    return unit(n)


def wrist_flex(J, elbow, wrist):
    """腕屈伸：手长轴（腕→中指根）与前臂轴（肘→腕）的夹角，度。0=不弯，正=掌屈。"""
    f = unit(J[..., 9, :] - J[..., 0, :])
    a = unit(wrist - elbow)
    return np.degrees(np.arccos(np.clip((f * a).sum(-1), -1, 1)))


def load_pnp():
    with open(PNP, encoding="utf-8") as f:
        return json.load(f)


def session_of(name):
    p = os.path.join(HNPZ, "%s.npz" % name)
    if not os.path.exists(p):
        return None
    d = np.load(p, allow_pickle=True)
    try:
        return json.loads(str(d["settings"])).get("session_key")
    except Exception:
        return None


def labels_of(video_id):
    if not os.path.exists(DB):
        return []
    c = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    try:
        return c.execute(
            "select t_sec, technique from labels where video_id=? and deleted_at is null "
            "order by t_sec", (video_id,)).fetchall()
    finally:
        c.close()


SIDE = {}
for t in ("正手攻球", "正手弧圈", "正手快带", "正手快搓", "正手搓球", "正手推挡", "正手挑打"):
    SIDE[t] = "正手"
for t in ("反手弧圈", "反手弹击", "反手搓球", "反手推挡", "反手拨球", "反手快撕", "反手拧拉"):
    SIDE[t] = "反手"


def feats_one(name, mano, pnp):
    d = np.load(os.path.join(H43, "hand43_%s.npz" % name), allow_pickle=True)
    k = 1
    J = np.asarray(d["hand3d_cam"], float)[:, k]                      # (T,21,3) 相机系
    st = np.asarray(d["state"][:, k], int)
    ok = np.isfinite(J).all(axis=(1, 2))
    vidset = np.load(os.path.join(HNPZ, "%s.npz" % name), allow_pickle=True)
    fps = float(vidset["fps"])
    jc = np.asarray(vidset["joints_cam"], float)                      # COCO17
    frames = np.asarray(vidset["frames"], int)
    sk = session_of(name)
    e = pnp.get(sk) if sk else None
    out = dict(name=name, n=int(ok.sum()), fps=fps, session=sk, has_pnp=e is not None)
    if not ok.any():
        return out
    n_cam = palm_normal(J)
    # 世界系（有 PnP 才转；R 是 world→camera）
    if e is not None:
        R = np.asarray(e["R"], float)
        n_w = n_cam @ R                                                # 行向量：R^T n
    else:
        n_w = np.full_like(n_cam, np.nan)
    # 腕屈伸（H 骨架肘 8 / 腕 10，右手）
    T = len(J)
    el = np.full((T, 3), np.nan)
    wr = np.full((T, 3), np.nan)
    m = min(T, len(jc))
    el[:m] = jc[:m, 8]
    wr[:m] = jc[:m, 10]
    wf = wrist_flex(J, el, wr)
    msk = ok & np.isfinite(wf)
    out.update(
        n=int(ok.sum()),
        palm_z=float(np.nanmedian(n_w[ok, 2])) if e is not None else float("nan"),
        palm_z_abs=float(np.nanmedian(np.abs(n_w[ok, 2]))) if e is not None else float("nan"),
        up_frac=float((n_w[ok, 2] > 0.5).mean()) if e is not None else float("nan"),
        down_frac=float((n_w[ok, 2] < -0.5).mean()) if e is not None else float("nan"),
        palm_z_std=float(np.nanstd(n_w[ok, 2])) if e is not None else float("nan"),
        flex_med=float(np.nanmedian(wf[msk])) if msk.any() else float("nan"),
        flex_std=float(np.nanstd(wf[msk])) if msk.any() else float("nan"),
        # 供一致性检验用的特征向量（相机系，不依赖 PnP）
        vec=[float(np.nanmedian(n_cam[ok, 0])), float(np.nanmedian(n_cam[ok, 1])),
             float(np.nanmedian(n_cam[ok, 2])), float(np.nanmedian(wf[msk])) if msk.any() else 0.0],
        nw=n_w[ok] if e is not None else None,
        frames=frames[:m] if m else frames,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--win", type=float, default=0.45, help="击球窗口半径（秒）")
    a = ap.parse_args()
    mano = HM.Mano(os.environ.get("HAND43_MANO"))
    pnp = load_pnp()

    rows = []
    for p in sorted(glob.glob(os.path.join(H43, "hand43_H_*.npz"))):
        n = os.path.basename(p)[7:-4]
        rows.append(feats_one(n, mano, pnp))

    print("== 每段（右手，13 段）==")
    print("%-22s %-5s %-8s %-8s %-8s %-8s %-8s" %
          ("段", "帧", "法向z中位", "朝上比例", "朝下比例", "z的std", "腕屈伸中位"))
    for r in rows:
        print("%-22s %-5d %-8s %-8s %-8s %-8s %-8s" % (
            r["name"][8:], r["n"],
            "%.2f" % r["palm_z"] if np.isfinite(r["palm_z"]) else "无PnP",
            "%.0f%%" % (100 * r["up_frac"]) if np.isfinite(r["up_frac"]) else "—",
            "%.0f%%" % (100 * r["down_frac"]) if np.isfinite(r["down_frac"]) else "—",
            "%.2f" % r["palm_z_std"] if np.isfinite(r["palm_z_std"]) else "—",
            "%.0f°" % r["flex_med"] if np.isfinite(r["flex_med"]) else "—"))

    # 一致性检验：同视频 vs 跨视频
    V = np.array([r["vec"] for r in rows if "vec" in r])
    nm = [r["name"] for r in rows if "vec" in r]
    vids = np.array([x.split("_")[2] for x in nm])
    within, between = [], []
    for i in range(len(V)):
        for j in range(i + 1, len(V)):
            d = float(np.linalg.norm(V[i] - V[j]))
            (within if vids[i] == vids[j] else between).append(d)
    print("\n== 一致性检验（掌面级特征，相机系 4 维）==")
    print("同视频两段距离 中位 %.2f（n=%d）；不同视频 %.2f（n=%d）→ 比值 %.2f" % (
        np.median(within), len(within), np.median(between), len(between),
        np.median(within) / max(np.median(between), 1e-9)))
    print("参考：手指弯曲角 41° vs 44° → 比值 0.93（= 没有视频级信息）；比值越小越说明特征稳定")

    # 反手窗口
    print("\n== 反手 / 正手窗口（库里有标注的段）==")
    for r in rows:
        if "nw" not in r or r["nw"] is None:
            continue
        name = r["name"]
        d = np.load(os.path.join(HNPZ, "%s.npz" % name), allow_pickle=True)
        fps = float(d["fps"])
        f0 = int(d["frames"][0])
        try:
            vid = int(json.loads(str(d["settings"]))["video_id"])
        except Exception:
            continue
        labs = labels_of(vid)
        if not labs:
            continue
        nw = r["nw"]
        got = {"正手": [], "反手": []}
        for t_sec, tech in labs:
            side = SIDE.get(tech)
            if side is None:
                continue
            fr = t_sec * fps - f0
            idx = np.where((np.arange(len(nw)) >= fr - a.win * fps) &
                           (np.arange(len(nw)) <= fr + a.win * fps))[0]
            if len(idx) < 5:
                continue
            got[side].append(float(np.median(nw[idx, 2])))
        if got["正手"] or got["反手"]:
            print("%-22s 正手 %s | 反手 %s" % (
                name[8:],
                ("%.2f (n=%d)" % (np.median(got["正手"]), len(got["正手"]))) if got["正手"] else "—",
                ("%.2f (n=%d)" % (np.median(got["反手"]), len(got["反手"]))) if got["反手"] else "—"))

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump([{k: v for k, v in r.items() if k not in ("nw", "frames")} for r in rows],
                      f, ensure_ascii=False, indent=1)
        print("\n写出 %s" % a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
