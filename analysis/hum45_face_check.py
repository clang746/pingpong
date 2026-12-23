# -*- coding: utf-8 -*-
"""任务-045 第 2 步 · 用「组员标了的击球时刻」检验拍面朝向是否朝着球台。

**判定口径（看结果之前先写死，后面不改）**
1. 主指标 = **打球那一面落在「朝球台」的半球里**的比例（夹角 < 90°）。这是"有没有朝反/翻面"的
   粗检，**不是精度检验**：拉上旋盖拍、搓下旋开拍，正常击球夹角本来就可能 30–60°。
   所以**夹角中位只作参考、不当精度报**。
2. 正手类技术取拍面正手面法向 `+normal`，反手类取 `−normal`。
   **11-14 更正（用户 11-13：「这个人的手背不应该朝向对手，横板握拍才会在反手的时候朝向对手」）**：
   上面这条只对横板成立。传统直板正手、反手推挡都用红色正手面，所以**直板一律取 `+normal`**（握法读 racket45 npz 的 grip，
   即 grip_truth.json 里用户确认的）。直板横打（反手用背面）的人目前没有，有了再按人区分。
   旧口径的数字保留在 `ang_old` 一栏，方便对照。
2b. **11-14 发现：标注的 t_sec 多数是整秒**（v66/v70/v71/v72/v73 的标注 100% 是整秒，只有 v74 有小数），
   落在那一帧时手腕多半很慢、离最近的腕速峰 5–15 帧——它不是击球瞬间，只是"这一拍附近"。
   所以另加一栏 `ang_peak`：在标注 ±15 帧里取**手腕前向速度最大**的那一帧（最像在前挥击球的一帧）再量一次。
   这只是给检验挑帧，不是击球帧检测（那是组员的方向），挑出来的帧不写回任何地方。
3. 分技术类别报：攻/拉、搓、推/挡、发球；正手、反手分开。
4. 对照组：①整段一个固定朝向；②握法换直板（用 grip_pen/grip_shake 的 R 差旋转法向）；
   ③拍面随机朝向（每拍 200 个随机单位向量，理论上半球比例 50%）。
5. 标的拍太少（某段 <3 拍）就合到一起报。

数据（全部只读）：
  labels 表（video_id / t_sec / technique，deleted_at is null）
  E:\\pingpong_data\\_wb_011\\session_pnp.json（球台标定 R/t，球台平面 z=0）
  E:\\pingpong_data\\_wb_040\\npz\\H_hum40_<段>.npz（fps / frames / session_key）
  E:\\pingpong_data\\_claude_手部诊断\\racket\\racket45_<段>.npz（normal / hand3d_cam，Claude 产物只读）

用法：python analysis/hum45_face_check.py [--out 交接/任务-045-面朝球台.csv]
"""
import argparse
import glob
import json
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand43_prior as HP  # noqa: E402  只用它算"正前方"和手腕速度

DB = r"E:/pingpong_data/platform/pingpong.db"
PNP = r"E:/pingpong_data/_wb_011/session_pnp.json"
NPZ = r"E:/pingpong_data/_wb_040/npz"
RACK = r"E:/pingpong_data/_claude_手部诊断/racket"
GRIP = os.path.join(RACK, "grip_%s.json")

TECH_CLASS = {
    "正手攻球": ("攻/拉", "正手"), "正手弧圈": ("攻/拉", "正手"), "反手弧圈": ("攻/拉", "反手"),
    "反手弹击": ("攻/拉", "反手"), "正手快带": ("攻/拉", "正手"),
    "正手快搓": ("搓", "正手"), "反手搓球": ("搓", "反手"), "正手搓球": ("搓", "正手"),
    "反手推挡": ("推/挡", "反手"), "正手推挡": ("推/挡", "正手"), "反手拨球": ("推/挡", "反手"),
    "平击发球": ("发球", None), "下旋": ("发球", None), "侧上旋": ("发球", None),
    "侧下旋": ("发球", None), "不转": ("发球", None),
}


def load_pnp():
    return json.load(open(PNP, encoding="utf-8"))


def table_center_cam(entry):
    """球台中心（相机系）：把四角像素反投到球台平面再取平均。
    平面：table 系 z=0 → 相机系点 X = R@[x,y,0] + t，法向 = R[:,2]，过 t。"""
    R = np.asarray(entry["R"], float)
    t = np.asarray(entry["t"], float)
    W, H = entry["size"]
    f = float(entry["focal"])
    n = R[:, 2]
    d = -float(n @ t)
    cs = []
    for u, v in np.asarray(entry["corners"], float):
        ray = np.array([(u - W / 2.0) / f, (v - H / 2.0) / f, 1.0])
        lam = -d / float(n @ ray)
        cs.append(lam * ray)
    return np.mean(np.asarray(cs), 0), np.asarray(cs)


def grip_delta():
    """横板 → 直板 的法向旋转（右手约定）：R_pen @ R_shake^T。"""
    a = json.load(open(GRIP % "shake", encoding="utf-8"))
    b = json.load(open(GRIP % "pen", encoding="utf-8"))
    Rs = np.asarray(a["R"], float); Rp = np.asarray(b["R"], float)
    return Rp @ Rs.T


def angle(u, v):
    c = np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12), -1, 1)
    return float(np.degrees(np.arccos(c)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"E:\pingpong_data\_wb_045\face_check.csv")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pnp = load_pnp()
    dR = grip_delta()
    db = sqlite3.connect("file:%s?mode=ro" % DB, uri=True)
    rows = []
    for p in sorted(glob.glob(os.path.join(NPZ, "H_hum40_*.npz"))):
        name = os.path.basename(p)[:-4]
        d = np.load(p, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        fps = float(d["fps"]); f0 = int(d["frames"][0]); f1 = int(d["frames"][-1])
        vid = int(st["video_id"]); sk = st.get("session_key")
        if sk not in pnp:
            print("跳过（没有球台标定）", name, sk); continue
        cen, corners = table_center_cam(pnp[sk])
        rp = os.path.join(RACK, "racket45_%s.npz" % name)
        rk = np.load(rp, allow_pickle=True)
        normal = np.asarray(rk["normal"], float)
        wrist = np.asarray(rk["hand3d_cam"], float)[:, 0, :]
        grip = str(rk["grip"]) if "grip" in rk.files else "shake"
        v_fwd = HP.context(np.asarray(d["joints_cam"], float), fps, int(rk["hand"]), session_key=sk)["v_fwd"]
        labs = db.execute("select t_sec, technique from labels where video_id=? and deleted_at is null "
                          "order by t_sec", (vid,)).fetchall()
        hits = [(t, tech) for t, tech in labs if f0 <= t * fps <= f1]
        for t, tech in hits:
            fi = int(round(t * fps)) - f0
            lo, hi = max(0, fi - 2), min(len(normal) - 1, fi + 2)
            nmed = np.median(normal[lo:hi + 1], 0)
            nmed /= (np.linalg.norm(nmed) + 1e-12)
            w = np.median(wrist[lo:hi + 1], 0)
            todir = cen - w
            cls, side = TECH_CLASS.get(tech, (None, None))
            back_face = (side == "反手") and grip != "pen"          # 只有横板的反手才用反手面
            face = -nmed if back_face else nmed
            ang = angle(face, todir)
            ang_old = angle(nmed if side != "反手" else -nmed, todir)   # 旧口径：凡反手都取反手面
            # 标注 ±15 帧里手腕前向速度最大的那一帧
            lo2, hi2 = max(0, fi - 15), min(len(normal) - 1, fi + 15)
            pk = lo2 + int(np.argmax(v_fwd[lo2:hi2 + 1]))
            npk = np.median(normal[max(0, pk - 1):pk + 2], 0)
            npk /= (np.linalg.norm(npk) + 1e-12)
            ang_peak = angle(-npk if back_face else npk, cen - np.median(wrist[max(0, pk - 1):pk + 2], 0))
            # 对照 1：整段一个固定朝向（该段法向的中位）
            nfix = np.median(normal, 0); nfix /= (np.linalg.norm(nfix) + 1e-12)
            face_fix = -nfix if back_face else nfix
            # 对照 2：直板
            face_pen = dR @ face
            # 对照 3：随机（200 个）
            rng = np.random.default_rng(1000 + fi)
            rv = rng.normal(size=(200, 3))
            rv /= np.linalg.norm(rv, axis=1, keepdims=True)
            frac_rand = float((rv @ (todir / np.linalg.norm(todir)) > 0).mean())
            rows.append(dict(seg=name, video=vid, session=sk, t=float(t), frame=fi, tech=tech,
                             cls=cls or "未分类", side=side or "—", grip=grip, peak=pk, v_peak=float(v_fwd[pk]),
                             ang=ang, ang_old=ang_old, ang_peak=ang_peak,
                             ang_fix=angle(face_fix, todir), ang_pen=angle(face_pen, todir),
                             rand_half=frac_rand))
    import csv
    keys = ["seg", "video", "session", "t", "frame", "tech", "cls", "side", "grip", "peak", "v_peak",
            "ang", "ang_old", "ang_peak", "ang_fix", "ang_pen", "rand_half"]
    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    # ---- 报表 ----
    def frac_ok(v, key="ang"):
        v = [r[key] for r in v]
        return float(np.mean(np.asarray(v) < 90)) if v else float("nan")
    def med(v, key="ang"):
        v = [r[key] for r in v]
        return float(np.median(v)) if v else float("nan")
    print("| 分组 | 拍数 | 夹角中位(°) | 朝球台半球比例 | 前挥峰那一帧 | 旧口径 | 固定朝向 | 握法换一种 | 随机 |")
    print("|---|---|---|---|---|---|---|---|---|")
    groups = [("全部", rows), ("直板（一律红面）", [r for r in rows if r["grip"] == "pen"]),
              ("横板", [r for r in rows if r["grip"] != "pen"])]
    for side in ("正手", "反手"):
        groups.append(("%s（全部技术）" % side, [r for r in rows if r["side"] == side]))
    for cls in ("攻/拉", "搓", "推/挡", "发球"):
        groups.append((cls, [r for r in rows if r["cls"] == cls]))
    for side in ("正手", "反手"):
        for cls in ("攻/拉", "搓", "推/挡"):
            g = [r for r in rows if r["side"] == side and r["cls"] == cls]
            if g:
                groups.append(("%s·%s" % (side, cls), g))
    for label, g in groups:
        if not g:
            continue
        print("| %s | %d | %.1f | %.0f%% | %.0f%% | %.0f%% | %.0f%% | %.0f%% | %.0f%% |" % (
            label, len(g), med(g), 100 * frac_ok(g), 100 * frac_ok(g, "ang_peak"), 100 * frac_ok(g, "ang_old"),
            100 * frac_ok(g, "ang_fix"), 100 * frac_ok(g, "ang_pen"), 100 * float(np.mean([r["rand_half"] for r in g]))))
    # 正反手系统差
    fh = [r["ang"] for r in rows if r["side"] == "正手"]
    bh = [r["ang"] for r in rows if r["side"] == "反手"]
    if fh and bh:
        print("\n正手 vs 反手 夹角中位差：%.1f°（正手 %.1f，反手 %.1f）——"
              "若系统性差一截，说明横板在手里转拍，记下来给下一版「每拍一个转拍角」。" % (
                  float(np.median(bh) - np.median(fh)), float(np.median(fh)), float(np.median(bh))))
    print("\n共 %d 拍，%d 段（CSV: %s）" % (len(rows), len({r["seg"] for r in rows}), a.out))
    print("提醒：只有 %d 拍，而且标注时刻多为整秒、不是击球瞬间；这是粗检（朝没朝反），不是精度。" % len(rows))


if __name__ == "__main__":
    main()
