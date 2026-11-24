# -*- coding: utf-8 -*-
"""任务-053 · 逐帧探针：打印某一段某几帧的「击球面·上 / ·前」，用来复现"搓球盖拍"和验收规则 6。

和 exam.py 同口径：a_face 取 常识/face_ref.json（固定存档，不跟着被考的东西变）；
正手技术用红色正手面、横板反手技术用反手面（sign = −1，同 exam.py 的 BACK）。

用法（Pose2SimGPU）：
  python analysis/hum53_probe.py --seg v72_0_367 --tech 正手快搓 --f0 110 --f1 135 \
      --cfg '{"know_on": false}'
多个做法并排：
  python analysis/hum53_probe.py --seg v72_0_367 --tech 正手快搓 --f0 110 --f1 135 --multi
"""
import argparse
import json
import os
import sys
from paths import DATA_ROOT

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np                                        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.environ.get("H53_AN", HERE)                       # 默认用工作副本；P0 复现可指主目录
sys.path.insert(0, AN)
import hand43_mano as HM                                  # noqa: E402
import hand43_track as HT                                 # noqa: E402
import hand43_prior as HP                                 # noqa: E402

COMMON = DATA_ROOT + "/_claude_手部诊断\常识"
BACK = {"反手弧圈", "反手弹击", "反手搓球", "反手推挡", "反手拨球"}


def face_ref():
    return json.load(open(os.path.join(COMMON, "face_ref.json"), encoding="utf-8"))


def run_one(mano, name, tech, cfg_upd, fr):
    cfg = dict(HT.CFG)
    cfg.update(cfg_upd)
    c = HT.process_clip(mano, name, cfg=cfg)
    k = c["dom"] if c["dom"] is not None else 1
    r = c["res"][k]
    st = json.loads(str(np.load(os.path.join(HT.H_DIR, name + ".npz"), allow_pickle=True)["settings"]))
    ctx = HP.context(c["X"], c["fps"], k, session_key=st.get("session_key"))
    grip = fr[name]["grip"]
    a_face = np.asarray(fr[name]["a_face"], float)
    if grip == "pen" and cfg.get("know_pen_roll_deg"):
        a_face = HM.exp_so3(np.asarray(fr[name]["y_axis"], float) * np.radians(cfg["know_pen_roll_deg"])) @ a_face
    nrm = np.einsum("tij,j->ti", r["R0"], a_face)
    s = -1.0 if (grip != "pen" and tech in BACK) else 1.0
    up = s * (nrm @ ctx["up"])
    fwd = s * (nrm @ ctx["fwd"])
    play, lead, _ = HP.rule_gates(ctx, cfg)
    up_h = None
    if r.get("W_hyp") is not None:
        E = mano.E_rest
        a_E = E.T @ HP.unit(np.asarray(fr[name]["a_face"], float))
        n_h = np.einsum("tij,thjk,k->thi", r["F"], np.where(np.isfinite(r["W_hyp"]), r["W_hyp"], 0.0), a_E)
        up_h = s * (n_h @ ctx["up"])                                # (T,5) 各假设的击球面·上
    # 现行 racket45 拟合的拍面（页面/重算后的拍子）；和考卷快照 face_ref 可能不同
    up_npz = None
    rp = os.path.join(DATA_ROOT + "/_claude_手部诊断\racket", "racket45_" + name + ".npz")
    if os.path.exists(rp):
        a2 = np.asarray(np.load(rp, allow_pickle=True)["R_rh"], float)[:, 2]
        up_npz = s * (np.einsum("tij,j->ti", r["R0"], HP.unit(a2)) @ ctx["up"])
    return dict(up=up, fwd=fwd, state=r["state"], src=r["src"], unclear=r["unclear"], conf=r["conf"],
                inferred=r["inferred"], play=play, lead=lead, up_h=up_h, rc=r.get("know_rc"), up_npz=up_npz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--tech", default="")
    ap.add_argument("--f0", type=int, default=0)
    ap.add_argument("--f1", type=int, default=-1)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--multi", action="store_true")
    ap.add_argument("--an", default="")
    a = ap.parse_args()
    if a.an:
        sys.path.insert(0, a.an)
    name = a.seg if a.seg.startswith("H_hum40_") else "H_hum40_" + a.seg
    fr = face_ref()
    mano = HM.Mano()
    print("analysis 目录：", AN, flush=True)
    print("段 %s  技术 %s  握法 %s" % (a.seg, a.tech or "—", fr[name]["grip"]), flush=True)
    af_ref = np.asarray(fr[name]["a_face"], float)
    af_trk = HT.face_axis(mano, fr[name]["grip"], 0.0)
    print("红色面法向：考卷(face_ref) 与跟踪(face_axis) 相差 %.1f°" % np.degrees(
        np.arccos(np.clip(float(HP.unit(af_ref) @ HP.unit(af_trk)), -1, 1))), flush=True)
    if a.multi:
        variants = [("不用常识", {"know_on": False}), ("现在", {}),
                    ("去flip_extra", {"know_flip_extra": 0.0}), ("know_w_inf=0", {"know_w_inf": 0.0}),
                    ("规则6", {"know_tech_on": True})]
    else:
        variants = [("cfg", json.loads(a.cfg))]
    T = len(np.load(os.path.join(HT.H_DIR, name + ".npz"), allow_pickle=True)["joints_cam"])
    f1 = T - 1 if a.f1 < 0 else a.f1
    for label, cf in variants:
        o = run_one(mano, name, a.tech, cf, fr)
        up = o["up"]
        print("\n== %s ==" % label, flush=True)
        print("  帧: " + " ".join("%5d" % t for t in range(a.f0, f1 + 1)))
        print("  up: " + " ".join("%+5.2f" % up[t] for t in range(a.f0, f1 + 1)))
        print("  fwd:" + " ".join("%+5.2f" % o["fwd"][t] for t in range(a.f0, f1 + 1)))
        print("  st: " + " ".join("%5d" % o["state"][t] for t in range(a.f0, f1 + 1)))
        print("  un: " + " ".join("%+5.2f" % o["unclear"][t] for t in range(a.f0, f1 + 1)))
        print("  pl: " + " ".join("%+5.2f" % o["play"][t] for t in range(a.f0, f1 + 1)))
        print("  ld: " + " ".join("%+5.2f" % o["lead"][t] for t in range(a.f0, f1 + 1)))
        if o.get("up_h") is not None:
            for i in range(o["up_h"].shape[1]):
                print("  h%d: " % i + " ".join("%+5.2f" % o["up_h"][t, i] for t in range(a.f0, f1 + 1)))
            rc = o.get("rc")
            if rc is not None:
                for i in range(rc.shape[1]):
                    print("  c%d: " % i + " ".join("%5.1f" % rc[t, i] for t in range(a.f0, f1 + 1)))
        print("  面·上 中位 %+.2f  最大 %+.2f  最小 %+.2f  正帧 %d/%d" % (
            np.median(up[a.f0:f1 + 1]), np.max(up[a.f0:f1 + 1]), np.min(up[a.f0:f1 + 1]),
            int((up[a.f0:f1 + 1] > 0).sum()), f1 - a.f0 + 1))
        if o.get("up_npz") is not None:
            un = o["up_npz"]
            print("  面·上(现行rack45拍面) 中位 %+.2f  正帧 %d/%d" % (
                np.median(un[a.f0:f1 + 1]), int((un[a.f0:f1 + 1] > 0).sum()), f1 - a.f0 + 1))


if __name__ == "__main__":
    main()
