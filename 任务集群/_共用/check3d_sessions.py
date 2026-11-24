"""任务-011：把 4D-Humans 的 3D 关节放进球台坐标，做两项自检 + 2D/3D 角度对照。

输入：
  E:\\pingpong_data\\_wb_011\\session_pnp.json      —— 每个场次的焦距/R/t（session_pnp.py 生成）
  E:\\pingpong_data\\_wb_011\\clips\\<vid>_3d.npz    —— 服务器跑出来的 joints3d / cam_t
  E:\\pingpong_data\\_wb_011\\clips\\<vid>_kp.npz    —— 与片段逐帧对齐的 2D 关键点
输出：
  E:\\pingpong_data\\_wb_011\\check3d.json / check3d.csv

两套编号不一样，别混：
- **3D（HMR2 输出）= OpenPose BODY_25**：0 鼻 1 颈 2 右肩 3 右肘 4 右腕 5 左肩 6 左肘 7 左腕
  8 髋中 9 右髋 10 右膝 11 右踝 12 左髋 13 左膝 14 左踝 …… 21 左脚跟 24 右脚跟
- **2D（平台 RTMPose）= Halpe26**：0 鼻 5 左肩 6 右肩 7 左肘 8 右肘 9 左腕 10 右腕
  11 左髋 12 右髋 13 左膝 14 右膝 15 左踝 16 右踝 17 头 18 颈 19 骨盆
"""
import csv
import json
import os
import sys

import numpy as np

D = r"E:\pingpong_data\_wb_011"
TABLE_Z = 0.76          # 台面离地
L, W = 2.74, 1.525

BONES = {"上臂R": (2, 3), "前臂R": (3, 4), "上臂L": (5, 6), "前臂L": (6, 7),
         "大腿R": (9, 10), "小腿R": (10, 11), "大腿L": (12, 13), "小腿L": (13, 14)}


def angle_at(a, b, c):
    """b 处的夹角（度），支持批量。"""
    u = a - b
    w = c - b
    cos = (u * w).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def main():
    pnp = json.load(open(os.path.join(D, "session_pnp.json"), encoding="utf-8"))
    rows, detail = [], {}
    for sk, p in pnp.items():
        vid = p["video"]
        f3 = os.path.join(D, "clips", "%d_3d.npz" % vid)
        fk = os.path.join(D, "clips", "%d_kp.npz" % vid)
        if not (os.path.exists(f3) and os.path.exists(fk)):
            rows.append({"场次": sk, "视频": vid, "状态": "缺 3D 结果"})
            continue
        d3 = np.load(f3)
        J = d3["joints3d"].astype(np.float64)          # (N,44,3) 原图相机坐标
        t3 = d3["t"]
        R = np.array(p["R"], float)
        t = np.array(p["t"], float)
        X = ((J.reshape(-1, 3) - t) @ R).reshape(J.shape)   # 球台坐标
        kp = np.load(fk)
        kpts, scores = kp["kpts"], kp["scores"]

        foot = 0.5 * (X[:, 21] + X[:, 24])
        hgt = np.linalg.norm(X[:, 0] - foot, axis=1)
        bone = {}
        for name, (a, b) in BONES.items():
            Lb = np.linalg.norm(X[:, a] - X[:, b], axis=1)
            bone[name] = (float(np.median(Lb)), float(Lb.std() / max(np.median(Lb), 1e-6)))

        # 2D 角（Halpe26，像素） vs 3D 角（BODY_25，球台米），同一帧、同一个人
        # 右臂：2D 6-8-10 ／ 3D 2-3-4；左臂：2D 5-7-9 ／ 3D 5-6-7
        el2 = angle_at(kpts[:, 6], kpts[:, 8], kpts[:, 10])
        el3 = angle_at(X[:, 2], X[:, 3], X[:, 4])
        sh2 = angle_at(kpts[:, 18], kpts[:, 6], kpts[:, 8])
        sh3 = angle_at(X[:, 1], X[:, 2], X[:, 3])
        ok = (scores[:, 6] > 0.3) & (scores[:, 8] > 0.3) & (scores[:, 10] > 0.3)
        n = int(ok.sum())

        def stat(a, b):
            if n < 10:
                return None
            d = a[ok] - b[ok]
            return {"2d": round(float(np.median(a[ok])), 1), "3d": round(float(np.median(b[ok])), 1),
                    "diff": round(float(np.mean(np.abs(d))), 1),
                    "bias": round(float(np.median(d)), 1),
                    "corr": round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 2)}

        row = {
            "场次": sk, "视频": vid, "帧": len(J), "有效角帧": n,
            "相机高m": round(p["cam_z"], 2),
            "脚z中位": round(float(np.median(foot[:, 2])), 2),
            "脚z_5_95": "%.2f~%.2f" % tuple(np.percentile(foot[:, 2], [5, 95])),
            "离地中位cm": round(float(np.median(foot[:, 2]) + TABLE_Z) * 100, 1),
            "身高m": round(float(np.median(hgt)), 2),
            "骨长CV_max%": round(100 * max(v[1] for v in bone.values()), 2),
            "肘": stat(el2, el3), "肩": stat(sh2, sh3),
            "状态": "ok",
        }
        rows.append(row)
        detail[sk] = {"bone": {k: (round(v[0], 3), round(100 * v[1], 2)) for k, v in bone.items()},
                      "foot_z": foot[:, 2].round(3).tolist()[:200],
                      "elbow2d": np.round(el2, 1).tolist(), "elbow3d": np.round(el3, 1).tolist(),
                      "t": np.round(t3, 3).tolist()}

    json.dump({"rows": rows, "detail": detail},
              open(os.path.join(D, "check3d.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("%-28s %4s %6s %7s %8s %8s %6s %s" %
          ("场次", "帧", "相机高", "脚z中位", "离地cm", "骨长CV%", "身高", "肘 2D/3D/差/相关"))
    for r in rows:
        if r.get("状态") != "ok":
            print("%-28s %s" % (r["场次"], r.get("状态")))
            continue
        e = r["肘"]
        print("%-28s %5d %6.2f %7.2f %8.1f %8.2f %6.2f %s" %
              (r["场次"], r["帧"], r["相机高m"], r["脚z中位"], r["离地中位cm"], r["骨长CV_max%"], r["身高m"],
               "—" if not e else "%.0f/%.0f/%.1f/%.2f" % (e["2d"], e["3d"], e["diff"], e["corr"])))

    okr = [r for r in rows if r.get("状态") == "ok"]
    with open(os.path.join(D, "check3d.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["场次", "视频", "帧", "相机高m", "脚z中位", "脚z5-95", "离地中位cm", "身高m", "骨长CV_max%",
                    "肘2D", "肘3D", "肘平均差", "肘偏置", "肘相关", "肩2D", "肩3D", "肩平均差", "肩偏置", "肩相关"])
        for r in okr:
            e, s = r["肘"] or {}, r["肩"] or {}
            w.writerow([r["场次"], r["视频"], r["帧"], r["相机高m"], r["脚z中位"], r["脚z_5_95"],
                        r["离地中位cm"], r["身高m"], r["骨长CV_max%"],
                        e.get("2d", ""), e.get("3d", ""), e.get("diff", ""), e.get("bias", ""), e.get("corr", ""),
                        s.get("2d", ""), s.get("3d", ""), s.get("diff", ""), s.get("bias", ""), s.get("corr", "")])
    print("\n合计 %d 个场次跑通；写出 check3d.json / check3d.csv" % len(okr))


if __name__ == "__main__":
    main()
