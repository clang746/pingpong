# -*- coding: utf-8 -*-
"""任务-058 续单 · 第一次考试（小样五段）：身体 + 手 + 拍子。

口径（任务单第 3、4 条 + 055 假设表第三版）：
- 时间：标注 t_sec（标注播放器起点）→ 源帧 = round(t_sec × 源fps) → 模型帧 i = 源帧 − start。
  五段都是 30.000 fps，时间表无警告，所以 i = round(t_sec*30) − start。
- 坐标：相机系 C（x右/y下/z前）；标定 056 给 p_C = R p_W + t，故 p_W = Rᵀ(p_C − t)。
  单位法向/单位速度在 W 里与 ẑ_W=[0,0,1] 求角。
- 拍面：n_C = R0[i] @ R_rh[:,2]（053 口径：逐段 R_rh 的第三列，不是标准手）。
- 拍心速度：c = 手骨追踪点 + R0 @ o_rh，中心差分；腕速用 hand3d_cam 腕点差分。
- α = arcsin(n_W·ẑ)，β = arcsin(v̂_W·ẑ)，γ = β − α（度）。
- 判据（假设表第三版）：弧圈类 γ>0 典型 +60~70°；搓/削类 α>0、γ<0（**只考符号**）；
  **攻球/推挡没有定量实测、也没有物理必然的符号**——只能报数值，不判对错。
- 分母全保留：覆盖 / 人号 / 手的观测状态 / 握法确定性 / 判据适用性。

用法：python rv58_exam.py --who 五段 --out /gemini/data-1/wb058/exam_small.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

DATA = "/gemini/data-1/wb058"
LINK = "/gemini/data-1/wb058_link"
LABELS = "/gemini/code/zoo/rv58_labels.csv"
TB = os.path.join(DATA, "timebase_fast.json")
H_DIR = os.path.join(DATA, "f")
H43 = os.path.join(DATA, "hand43")
RK = os.path.join(LINK, "_claude_手部诊断", "racket")
PNP = "/gemini/code/zoo/rv58_pnp.json"
FIVE = ["18", "86", "50", "40", "9"]

# 假设表第三版：类别 → 判据
JUDGE = {
    "弧圈": dict(kind="spin", rule="γ>0 典型 +60~70°（物理必然）", alpha=None),
    "拉": dict(kind="spin", rule="γ>0", alpha=None),
    "搓": dict(kind="chop", rule="α>0 且 γ<0（只考符号）", alpha="+"),
    "快搓": dict(kind="chop", rule="α>0 且 γ<0（只考符号）", alpha="+"),
    "摆短": dict(kind="chop", rule="α>0（只考符号）", alpha="+"),
    "劈长": dict(kind="chop", rule="α>0（只考符号）", alpha="+"),
    "削": dict(kind="chop", rule="α>0（只考符号）", alpha="+"),
    "攻球": dict(kind="flat", rule="平击 β≈α；无定量实测，不判对错", alpha=None),
    "推挡": dict(kind="flat", rule="平击 β≈α；无定量实测，不判对错", alpha=None),
    "拨球": dict(kind="flat", rule="平击；无定量实测，不判对错", alpha=None),
    "弹击": dict(kind="flat", rule="平击；无定量实测，不判对错", alpha=None),
}


def judge_of(tech):
    t = (tech or "").strip()
    if t in JUDGE:
        return JUDGE[t]
    for k, v in JUDGE.items():
        if k in t:
            return v
    return dict(kind="unknown", rule="无对应判据", alpha=None)


def load_seg(vid):
    """返回 H/hand43/racket 三份 + 标定。"""
    import glob
    h = glob.glob(os.path.join(H_DIR, "H_hum40_v%s_*.npz" % vid))
    a = glob.glob(os.path.join(H43, "hand43_H_hum40_v%s_*.npz" % vid))
    r = glob.glob(os.path.join(RK, "racket45_H_hum40_v%s_*.npz" % vid))
    if not (h and a and r):
        return None
    Hd = np.load(h[0], allow_pickle=True)
    Ad = np.load(a[0], allow_pickle=True)
    Rd = np.load(r[0], allow_pickle=True)
    st = json.loads(str(Hd["settings"]))
    pnp = json.load(open(PNP, encoding="utf-8"))
    sk = st.get("session_key")
    p = pnp.get(sk)
    return dict(H=Hd, A=Ad, R=Rd, st=st, p=p, name=os.path.basename(h[0])[8:-4])


def unit(a):
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.maximum(n, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DATA, "exam_small.json"))
    ap.add_argument("--vids", default=",".join(FIVE))
    a = ap.parse_args()
    tb = json.load(open(TB, encoding="utf-8"))
    rows = [r for r in csv.DictReader(open(LABELS, encoding="utf-8-sig"))
            if r["video_id"] in set(a.vids.split(","))]
    out = dict(segs={}, hits=[], summary={})
    for vid in a.vids.split(","):
        S = load_seg(vid)
        if S is None:
            out["segs"][vid] = dict(why="缺 H/hand43/racket 产物")
            continue
        Hd, Ad, Rd, st, p = S["H"], S["A"], S["R"], S["st"], S["p"]
        Xc = np.asarray(Hd["joints_cam"], np.float64)
        T = len(Xc)
        start = int(st.get("start", 0))
        fps = float(tb["v%s" % vid]["src_fps"])
        R = np.asarray(p["R"], np.float64)
        tW = np.asarray(p["t"], np.float64).reshape(3)
        R0 = np.asarray(Ad["mano_R0"], np.float64)                      # (T,2,3,3)
        state = np.asarray(Ad["state"])
        conf = np.asarray(Ad["conf"])
        dom = int(np.asarray(Ad["dom"])) if "dom" in Ad.files else 0
        pm = json.load(open("/gemini/code/zoo/rv58_person_map.json", encoding="utf-8"))
        gen_track = {c["video_id"]: c["target_track"] for c in pm["clips"]}.get(vid, -1)
        R_rh = np.asarray(Rd["R_rh"], np.float64)
        o_rh = np.asarray(Rd["o_rh"], np.float64)
        h3 = np.asarray(Rd["hand3d_cam"], np.float64)
        grip_auto = str(Rd["grip_auto"]) if "grip_auto" in Rd.files else "?"
        twist = float(Rd["twist_med"]) if "twist_med" in Rd.files else float("nan")
        zhat = np.array([0.0, 0.0, 1.0])
        # 逐帧拍面法向（世界系）
        nC = np.einsum("tij,j->ti", R0[:, dom], R_rh[:, 2])
        nW = nC @ R.T
        # 拍心：手骨追踪点 + 手朝向 @ o_rh（都在相机系）
        # ⚠ HaMeR 的 hand3d_cam 是**腕原点相对坐标**（run_hamer 里 rel = j - j[0]），
        # 所以位置必须用 H 档的腕关节（COCO17：左 9 / 右 10），不能拿 h3[:,0]（恒≈0）。
        wC = Xc[:, [9, 10][dom]]                                          # H 档腕点，相机系，米
        cC = wC + np.einsum("tij,j->ti", R0[:, dom], o_rh)                # 拍心 = 腕 + 手朝向@固定偏移
        vc = np.zeros_like(cC)
        vc[1:-1] = (cC[2:] - cC[:-2]) * (fps / 2.0)
        vc[0], vc[-1] = vc[1], vc[-2]
        vw = np.zeros_like(wC)
        vw[1:-1] = (wC[2:] - wC[:-2]) * (fps / 2.0)
        vw[0], vw[-1] = vw[1], vw[-2]
        n_hits = 0
        for r in rows:
            if r["video_id"] != vid:
                continue
            try:
                tau = float(r["t_sec"])
            except Exception:
                continue
            if abs(tau) < 1e-9:
                continue
            whole = abs(tau - round(tau)) < 1e-6
            src = int(round(tau * fps))
            i = src - start
            rec = dict(vid=int(vid), t_sec=tau, whole_second=whole, src_frame=src, model_i=i,
                       technique=r.get("technique", ""), quality=r.get("quality", ""),
                       label_track=r.get("track_id", ""), kind=r.get("kind", ""))
            rec["in_range"] = bool(0 <= i < T)
            lt = str(r.get("track_id", "")).strip()
            rec["gen_track"] = gen_track
            rec["track_match"] = (lt in ("", "None", "nan")) or (int(float(lt)) == int(gen_track))
            if not rec["in_range"]:
                rec["why"] = "超出覆盖（模型帧 %d 不在 0..%d）" % (i, T - 1)
                out["hits"].append(rec)
                continue
            stt = int(state[i, dom]); cf = float(conf[i, dom]); inf = bool(np.asarray(Ad["inferred"])[i, dom])
            rec.update(state=stt, conf=round(cf, 3), inferred=inf,
                       hand_obs=("真观测" if stt == 0 and cf >= 0.5 and not inf else
                                 ("推测" if inf or stt == 4 else "改判")),
                       long_gap=bool(np.asarray(Ad["long_gap"])[i, dom]) if "long_gap" in Ad.files else False)
            n = nW[i]
            v = vc[i]
            sp = float(np.linalg.norm(v))
            vv = vw[i]
            spw = float(np.linalg.norm(vv))
            rec["alpha"] = round(float(np.degrees(np.arcsin(np.clip(n @ zhat, -1, 1)))), 1)
            rec["beta"] = (round(float(np.degrees(np.arcsin(np.clip(unit(v) @ zhat, -1, 1)))), 1)
                           if sp > 0.05 else None)
            rec["gamma"] = (round(rec["beta"] - rec["alpha"], 1) if rec["beta"] is not None else None)
            rec["v_racket"] = round(sp, 2)
            rec["wrist_speed"] = round(spw, 2)
            rec["beta_wrist"] = (round(float(np.degrees(np.arcsin(np.clip(unit(vv) @ zhat, -1, 1)))), 1)
                                 if spw > 0.05 else None)
            j = judge_of(r.get("technique", ""))
            rec["judge"] = j["rule"]
            rec["judge_kind"] = j["kind"]
            rec["alpha_expect"] = j["alpha"]
            # 能判对错的条件：判据要求符号 + 有拍面 + 速度够
            if j["alpha"] and sp > 0.05:
                rec["verdict"] = ("对" if rec["alpha"] > 0 else "错")
            elif j["kind"] == "spin" and rec["beta"] is not None:
                rec["verdict"] = ("对" if rec["gamma"] > 0 else "错")
            else:
                rec["verdict"] = "不判（该技术无符号约束）"
            rec["grip_auto"] = grip_auto
            rec["twist_med"] = None if not np.isfinite(twist) else round(twist, 1)
            out["hits"].append(rec)
            n_hits += 1
        out["segs"][vid] = dict(name=S["name"], T=T, start=start, fps=fps,
                                focal=float(p["focal"]), dom=dom, grip_auto=grip_auto,
                                twist_med=None if not np.isfinite(twist) else round(twist, 1),
                                n_hits=n_hits)
        print("v%-4s T=%-5d 命中 %d 拍  握法=%s" % (vid, T, n_hits, grip_auto), flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写", a.out, "共", len(out["hits"]), "条候选")


if __name__ == "__main__":
    main()
