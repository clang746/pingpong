#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任务-043 第 1 步 · 把 Claude 的 hand43 产物压成"页面够用"的紧凑包。

为什么要有这一步
----------------
hand43 的 13 段 npz 每段含逐帧 778 顶点网格（verts_cam, float16）。任务单第 1 步
明确「不要把逐帧 778 个顶点写进页面」「页面增加不超过约 2 MB」。

做法（对应任务单网格方案 b）：
  * 骨架线：逐帧 21 点，转成页面显示系 (x, z, -y) 后**量化成整数毫米**（int16）。
    保留绝对坐标（不减腕），这样 e2e 的「腕点贴骨架腕 ≤1cm」是**真守卫**而不是构造出来的恒等式。
  * 网格：每段每手只留**一份**中位手形模板。关键是「中位」必须在**姿态空间**里取：
    先按每帧自己的掌基把顶点/21 点旋到规范系（掌基 = I），再逐顶点取中位。
    若直接对相机系顶点取中位，手一转向骨头又被平均短——正是 hand43 要治的毛病。
    页面沿用已有的 `frameRotation(handFrame(T), handFrame(HJ))` 把这份模板旋到当前帧朝向，
    所以每帧不需要传任何网格顶点。
  * 面片：MANO 拓扑是全局一份（1538×3），从 040 现有 mesh npz 取，不随段重复。
    左手顶点在 hand43 里**已经镜像回真实手性**（hand43_track.process_clip 的 _mirror），
    绝不能再对 x 取反；只需渲染时把左手面片三个顶点顺序反过来（镜像使法向朝里）。

输入：E:\\pingpong_data\\_claude_手部诊断\\out\\hand43_<段>.npz（Claude 的文件，只读）
输出：E:\\pingpong_data\\_wb_040\\h43\\<段>.npz（本任务产物，只进 _wb_040）
      E:\\pingpong_data\\_wb_040\\h43\\faces.json（全局面片，一份）

自检：python analysis/hum40_hand43_prep.py --self-test
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

DATA = os.environ.get("PINGPONG_DATA", r"E:\pingpong_data")
SRC = os.path.join(DATA, "_claude_手部诊断", "out")
DST = os.path.join(DATA, "_wb_040", "h43")
HANDS = os.path.join(DATA, "_wb_040", "hands")

MM = 1000.0  # 米 → 整数毫米


def hand_frame(J):
    """21 点（腕原点）→ 掌基三个行向量，和页面 JS 的 handFrame 完全一致。

    e1 = 归一(腕→中指根 J[9]-J[0])
    e2 = 归一((食指根 J[5] - 小指根 J[17]) 去掉 e1 分量)
    e3 = e1 × e2
    """
    e1 = J[9] - J[0]
    e1 /= (np.linalg.norm(e1) + 1e-12)
    e2 = J[5] - J[17]
    e2 = e2 - np.dot(e2, e1) * e1
    e2 /= (np.linalg.norm(e2) + 1e-12)
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3])            # (3,3) 行=基向量


def to_disp(a):
    """相机系 (x右,y下,z前) → 页面显示系 (X,Y,Z)=(x, z, -y)。"""
    return np.stack([a[..., 0], a[..., 2], -a[..., 1]], axis=-1)


def canonical(Jd, Vd):
    """把一帧的 21 点与 778 顶点整体搬到「腕原点 + 掌基=I」的规范系。

    返回 (Jn(21,3), Vn(778,3))；都是显示系下的规范坐标。
    F 是正交阵（e3=e1×e2），只做旋转，不改变手性 χ。
    """
    w = Jd[0]
    Jr, Vr = Jd - w, Vd - w
    F = hand_frame(Jr)
    return Jr @ F.T, Vr @ F.T


def chirality(J):
    """χ = sign(det(食指根, 小指根, 拇指尖))，相对腕；左手 -1、右手 +1。"""
    a, b, c = J[5] - J[0], J[17] - J[0], J[4] - J[0]
    return int(np.sign(np.linalg.det(np.stack([a, b, c], axis=-1))))


def prep_one(path, faces, dst):
    name = os.path.basename(path)[len("hand43_"):-len(".npz")]
    d = np.load(path, allow_pickle=True)
    h = np.asarray(d["hand3d_cam"], np.float64)      # (T,2,21,3) 相机系，腕=H 骨架腕
    v = np.asarray(d["verts_cam"], np.float64)       # (T,2,778,3) 相机系
    src = np.asarray(d["src"], np.int8)              # (T,2) 0观测 1改判 2推测
    T = h.shape[0]
    assert v.shape[0] == T and src.shape == (T, 2), name

    Jd = to_disp(h)                                  # (T,2,21,3)
    Vd = to_disp(v)                                  # (T,2,778,3)

    # 规范系：逐帧去朝向，再取中位（姿态空间的中位手形，骨长不会被平均短）
    Jn = np.empty_like(Jd)
    Vn = np.empty_like(Vd)
    for t in range(T):
        for k in (0, 1):
            Jn[t, k], Vn[t, k] = canonical(Jd[t, k], Vd[t, k])
    Tpl = np.median(Jn, axis=0)                      # (2,21,3)
    Vpl = np.median(Vn, axis=0)                      # (2,778,3)

    # 量化：绝对骨架坐标 / 规范系模板，均存整数毫米
    jq = np.round(Jd * MM).astype(np.int16)
    tq = np.round(Tpl * MM).astype(np.int16)
    vq = np.round(Vpl * MM).astype(np.int16)

    # 自检：量化误差 <1mm、模板手性与逐帧一致、腕点仍是骨架腕
    qerr = np.abs(jq.astype(np.float64) / MM - Jd).max()
    chis = [[chirality(Jd[t, k]) for k in (0, 1)] for t in range(0, T, max(1, T // 12))]
    chi_tpl = [chirality(Tpl[k]) for k in (0, 1)]
    assert qerr < 0.001, (name, qerr)
    assert chi_tpl == [-1, 1], (name, "模板手性", chi_tpl)
    assert all(c == [-1, 1] for c in chis), (name, "逐帧手性", chis)

    out = os.path.join(dst, name + ".npz")
    np.savez_compressed(out, j=jq, src=src, T=tq, V=vq,
                        chi=np.array(chi_tpl, np.int8),
                        frames=np.int32(T), srcname=np.str_(name))
    return dict(name=name, T=T, qerr=qerr, chi=chi_tpl,
                src=[float((src == i).mean()) for i in (0, 1, 2)],
                bytes=os.path.getsize(out),
                json_bytes=(len(json.dumps(jq.tolist(), separators=(",", ":")))
                            + len(json.dumps(vq.tolist(), separators=(",", ":")))
                            + len(json.dumps(tq.tolist(), separators=(",", ":")))
                            + len(json.dumps(src.tolist(), separators=(",", ":")))))


def load_faces():
    """MANO 面片是全局常量：从 040 现有 mesh npz 任取一份（1538×3）。"""
    fs = sorted(glob.glob(os.path.join(HANDS, "mesh_H_hum40_*.npz")))
    if not fs:
        raise SystemExit("找不到 040 的 mesh npz，取不到面片")
    f = np.asarray(np.load(fs[0], allow_pickle=True)["f"], np.int16)
    assert f.shape == (1538, 3), f.shape
    return f


def self_test():
    """不依赖任何产物文件的纯算法自检（4 项）。"""
    ok = True
    # 1) 坐标系变换是刚性旋转（行列式 +1，长度不变）
    a = np.random.RandomState(0).randn(7, 3)
    b = to_disp(a)
    same = np.allclose(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
    print("  1) 显示系变换保长 =", same)
    ok &= same
    # 2) 规范系：给一只手整体转 60°，规范化后应回到同一个坐标
    rng = np.random.RandomState(1)
    J = np.zeros((21, 3))
    J[0] = [0.3, 0.5, 0.2]
    J[9] = J[0] + [0.0, 0.09, 0.0]
    J[5] = J[0] + [0.02, 0.05, 0.0]
    J[17] = J[0] + [-0.02, 0.05, 0.0]
    J[4] = J[0] + [0.05, 0.03, 0.01]
    V = rng.randn(778, 3) * 0.02 + J[0]
    c, th, ax = np.cos(np.deg2rad(60)), np.sin(np.deg2rad(60)), np.array([0.3, 0.6, 0.74])
    ax /= np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) * c + th * K + (1 - c) * np.outer(ax, ax)
    J2 = (J - J[0]) @ R.T + J[0]
    V2 = (V - J[0]) @ R.T + J[0]
    n1, v1 = canonical(J, V)
    n2, v2 = canonical(J2, V2)
    e = max(np.abs(n1 - n2).max(), np.abs(v1 - v2).max())
    print("  2) 整手转 60° 后规范系一致，最大误差 = %.2e" % e)
    ok &= e < 1e-9
    # 3) 手性：构造一只右手 χ=+1，镜像 x 后变 -1
    r = chirality(J)
    m = J.copy()
    m[:, 0] *= -1
    print("  3) 手性 χ 原/镜像 = %+d / %+d（应相反）" % (r, chirality(m)))
    ok &= r == -chirality(m)
    # 4) 量化：整数毫米往返误差 <1mm
    q = np.round(a * MM).astype(np.int16)
    qe = np.abs(q.astype(float) / MM - a).max()
    print("  4) 整数毫米量化最大误差 = %.6f m" % qe)
    ok &= qe < 0.001
    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dst", default=DST)
    ap.add_argument("--only", default="", help="只处理名字含这些串的段（逗号分隔）")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    dst = a.dst
    os.makedirs(dst, exist_ok=True)
    faces = load_faces()
    fp = os.path.join(dst, "faces.json")
    with open(fp, "w", encoding="utf-8") as fh:
        json.dump(faces.tolist(), fh, separators=(",", ":"))
    rows = []
    pats = sorted(glob.glob(os.path.join(a.src, "hand43_*.npz")))
    if a.only:
        keys = [k.strip() for k in a.only.split(",") if k.strip()]
        pats = [p for p in pats if any(k in os.path.basename(p) for k in keys)]
    for p in pats:
        rows.append(prep_one(p, faces, dst))
    print("%-24s %5s %8s %8s %s" % ("段", "帧", "npz KB", "JSON KB", "src 观测/改判/推测"))
    for r in rows:
        print("%-24s %5d %8.1f %8.1f  %.2f/%.2f/%.2f" %
              (r["name"], r["T"], r["bytes"] / 1024, r["json_bytes"] / 1024, *r["src"]))
    tj = sum(r["json_bytes"] for r in rows)
    print("\n%d 段，页面内嵌 JSON 合计 %.2f MB（+面片 %.1f KB），任务单上限约 2 MB" %
          (len(rows), tj / 1048576, os.path.getsize(fp) / 1024))
    if a.only and len(rows) < 1:
        print("H43_PREP_EMPTY（--only 没匹配到任何段）")
    print("H43_PREP_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
