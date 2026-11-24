# -*- coding: utf-8 -*-
"""hum45 · 握法多指标（腕/掌面级，不碰手指关节）。

用户 11-13 提出的线索：直板反手时掌心朝上。
本脚本把同一类「腕部可观测量」放在一起，看能不能把 6 个视频分开：

  1. 掌面法向在**人体坐标系**（前/上/右）里的三分量 —— 排除机位差异；
  2. 掌心朝上比例（人体系 up > 0.4）；
  3. 腕屈伸（手长轴 vs 前臂轴）；
  4. 掌面法向与前臂轴的夹角（腕的"旋前程度"代理）；
  5. 虎口张开角（拇指 MCP 与食指 MCP 的夹角）；
  6. 掌面法向的逐帧转动范围（腕活动量）。

同时给两个判据：
  A. **一致性**：同视频内两段距离 / 不同视频距离（<0.7 才算有视频级信息；
     手指弯曲角是 0.93，等于没有）；
  B. 库里正反手标注的窗口里，各自掌心朝上比例（用户说的是"反手"）。

用法：python analysis/hum45_grip_multi.py
"""
import glob
import json
import os
import sqlite3
import sys

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")

DATA = os.environ.get("PINGPONG_DATA", DATA_ROOT)
H43 = os.path.join(DATA, "_claude_手部诊断", "out")
HNPZ = os.path.join(DATA, "_wb_040", "npz")
PNP = os.path.join(DATA, "_wb_011", "session_pnp.json")
DB = os.path.join(DATA, "platform", "pingpong.db")

SIDE = {t: "正手" for t in ("正手攻球", "正手弧圈", "正手快带", "正手快搓", "正手搓球", "正手推挡", "正手挑打")}
SIDE.update({t: "反手" for t in ("反手弧圈", "反手弹击", "反手搓球", "反手推挡", "反手拨球", "反手快撕", "反手拧拉")})


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def seg_feats(name, pnp):
    d = np.load(os.path.join(H43, "hand43_%s.npz" % name), allow_pickle=True)
    J = np.asarray(d["hand3d_cam"], float)[:, 1]
    ok = np.isfinite(J).all(axis=(1, 2))
    h = np.load(os.path.join(HNPZ, "%s.npz" % name), allow_pickle=True)
    st = json.loads(str(h["settings"]))
    e = pnp.get(st.get("session_key"))
    if e is None or ok.sum() < 10:
        return None
    R = np.asarray(e["R"], float)
    jc = np.asarray(h["joints_cam"], float)
    m = min(len(J), len(jc))
    okm = ok[:m]

    nn = unit(np.cross(J[:m, 5] - J[:m, 0], J[:m, 17] - J[:m, 0]))[okm]
    up = R[:, 2]
    right = unit(jc[:m, 6] - jc[:m, 5])[okm]
    fwd = unit(np.cross(right, up))
    nb = np.stack([(nn * fwd).sum(1), (nn * up).sum(1), (nn * right).sum(1)], 1)

    fa = unit(jc[:m, 10] - jc[:m, 8])[okm]
    hand = unit(J[:m, 9] - J[:m, 0])[okm]
    flex = np.degrees(np.arccos(np.clip((hand * fa).sum(1), -1, 1)))
    tw = np.degrees(np.arccos(np.clip(np.abs((nn * fa).sum(1)), -1, 1)))

    t1 = unit(J[:m, 2] - J[:m, 0])[okm]
    i1 = unit(J[:m, 5] - J[:m, 0])[okm]
    web = np.degrees(np.arccos(np.clip((t1 * i1).sum(1), -1, 1)))

    # 掌面转角幅度：法向相邻帧转角的中位（°/帧）
    turn = np.degrees(np.arccos(np.clip((nn[1:] * nn[:-1]).sum(1), -1, 1)))

    return dict(
        name=name, video=name.split("_")[2], n=int(okm.sum()),
        fwd=float(np.median(nb[:, 0])), up=float(np.median(nb[:, 1])),
        right=float(np.median(nb[:, 2])),
        up_frac=float((nb[:, 1] > 0.4).mean()),
        flex=float(np.median(flex)), twist=float(np.median(tw)),
        web=float(np.median(web)), turn=float(np.median(turn)),
        vec=(float(np.median(nb[:, 0])), float(np.median(nb[:, 1])),
             float(np.median(nb[:, 2])), float(np.median(flex)),
             float(np.median(tw)), float(np.median(web))),
        nb=nb, fps=float(h["fps"]), f0=int(np.asarray(h["frames"])[0]),
        video_id=int(st.get("video_id", -1)),
        frames=np.asarray(h["frames"])[:m][okm],
    )


def main():
    pnp = json.load(open(PNP, encoding="utf-8"))
    rows = [r for r in (seg_feats(os.path.basename(p)[7:-4], pnp)
                        for p in sorted(glob.glob(os.path.join(H43, "hand43_H_*.npz")))) if r]

    print("== 逐段（人体系：前 / 上 / 右；法向指向掌心）==")
    print("%-22s %-6s %-24s %-8s %-8s %-9s %-8s %-8s" %
          ("段", "帧", "掌面(前,上,右)", "朝上比例", "腕屈伸", "法向·前臂", "虎口角", "法向转角"))
    for r in rows:
        print("%-22s %-6d (%+.2f %+.2f %+.2f)  %-8s %-8s %-9s %-8s %-8s" % (
            r["name"][8:], r["n"], r["fwd"], r["up"], r["right"],
            "%.0f%%" % (100 * r["up_frac"]), "%.0f°" % r["flex"],
            "%.0f°" % r["twist"], "%.0f°" % r["web"], "%.1f°" % r["turn"]))

    print("\n== 视频级（同视频两段取中位）==")
    print("%-6s %-6s %-24s %-8s %-8s %-8s %-8s" %
          ("视频", "段数", "掌面(前,上,右)", "朝上比例", "腕屈伸", "法向·前臂", "虎口角"))
    byv = {}
    for r in rows:
        byv.setdefault(r["video"], []).append(r)
    for v, rs in sorted(byv.items()):
        print("%-6s %-6d (%+.2f %+.2f %+.2f)  %-8s %-8s %-8s %-8s" % (
            v, len(rs), np.median([x["fwd"] for x in rs]), np.median([x["up"] for x in rs]),
            np.median([x["right"] for x in rs]), "%.0f%%" % (100 * np.median([x["up_frac"] for x in rs])),
            "%.0f°" % np.median([x["flex"] for x in rs]), "%.0f°" % np.median([x["twist"] for x in rs]),
            "%.0f°" % np.median([x["web"] for x in rs])))

    V = np.array([r["vec"] for r in rows])
    vids = np.array([r["video"] for r in rows])
    w, b = [], []
    for i in range(len(V)):
        for j in range(i + 1, len(V)):
            d = float(np.linalg.norm(V[i] - V[j]))
            (w if vids[i] == vids[j] else b).append(d)
    print("\n== 一致性（6 维向量：掌面3 + 腕屈伸 + 扭角 + 虎口）==")
    print("同视频 %.2f（n=%d）/ 不同视频 %.2f（n=%d）→ 比值 %.2f" % (
        np.median(w), len(w), np.median(b), len(b), np.median(w) / max(np.median(b), 1e-9)))
    print("（手指弯曲角是 0.93 = 等于没有视频级信息；越小越说明这几个量稳定）")

    print("\n== 反手 / 正手窗口：掌心朝上比例（库里标注）==")
    if os.path.exists(DB):
        c = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
        for r in rows:
            labs = c.execute("select t_sec, technique from labels where video_id=? and deleted_at is null",
                             (r["video_id"],)).fetchall()
            got = {"正手": [], "反手": []}
            for t_sec, tech in labs:
                s = SIDE.get(tech)
                if s is None:
                    continue
                fr = t_sec * r["fps"] - r["f0"]
                idx = np.where((r["frames"] >= fr - 0.45 * r["fps"]) &
                               (r["frames"] <= fr + 0.45 * r["fps"]))[0]
                if len(idx) < 5:
                    continue
                # 窗口内"掌心朝上"的帧比例（人体系 up>0.4）
                got[s].append(float((r["nb"][idx, 1] > 0.4).mean()))
            if got["正手"] or got["反手"]:
                print("%-22s 正手 %s | 反手 %s" % (
                    r["name"][8:],
                    ("%.0f%% (n=%d)" % (100 * np.median(got["正手"]), len(got["正手"]))) if got["正手"] else "—",
                    ("%.0f%% (n=%d)" % (100 * np.median(got["反手"]), len(got["反手"]))) if got["反手"] else "—"))
        c.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
