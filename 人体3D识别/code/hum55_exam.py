# -*- coding: utf-8 -*-
"""任务-055 第 3 步：在现有 13 段上用逐拍标注检验模型（不改模型）。

口径（负责人 11-19 定稿）：
- 标注时刻直接当击球时刻；不往前后找速度峰。整秒标注单列一档。
- 只用逐拍标注（kind ∈ {逐拍, 平台逐拍}），只读快照 labels_20261118.csv。
- α = arcsin(n·up)、β = arcsin(v̂·up)、γ = β − α；n 是击球面法向，v 用拍面中心速度（racket45 center 差分），
  同时报腕速版本（ctx v_wr）做对比。横板反手 s=−1。
- 判据只考符号：搓球 α>0 且 γ<0；弧圈 γ>0；推挡/攻球/发球只报数不判错。
- 每段的人：hand43 dom 与标注 track_id 核对；13 段是单人段，track_id 空/0 的单列一档。
- 两种拍面口径并报：racket45 逐段拍面（页面那块拍子，主口径）+ 考卷 face_ref 快照（对照）。

用法（Pose2SimGPU）：
  python analysis/hum55_exam.py
输出：<DATA_ROOT>//_wb_055/exam055.json + 交接/任务-055-考试明细.csv
"""
import csv
import glob
import json
import os
import sys
from paths import DATA_ROOT

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hand43_prior as HP

DATA = DATA_ROOT
H_DIR = os.path.join(DATA, "_claude_手部诊断", "out")
R_DIR = os.path.join(DATA, "_claude_手部诊断", "racket")
M2_DIR = os.path.join(DATA, "_wb_032", "npz")
COMMON = os.path.join(DATA, "_claude_手部诊断", "常识")
LABELS = os.path.join(DATA, "_labels_snapshot", "labels_20261118.csv")
OUT = os.path.join(DATA, "_wb_055", "exam055.json")
OUT_CSV = os.path.join(HERE, "..", "交接", "任务-055-考试明细.csv")

BACK = {"反手弧圈", "反手弹击", "反手搓球", "反手推挡", "反手拨球"}
CHOP = {"正手快搓", "反手搓球", "下旋", "侧下旋", "削球"}
LOOP = {"正手弧圈", "反手弧圈", "正手前冲弧圈", "正手高吊弧圈", "侧上旋", "上旋"}

# 13 段的段名（有 hand43 + racket45 的）
SEGS = sorted(os.path.basename(p)[:-4].replace("hand43_", "")
              for p in glob.glob(os.path.join(H_DIR, "hand43_H_hum40_v*.npz")))


def unit(v):
    return HP.unit(v)


def load_labels():
    rows = list(csv.DictReader(open(LABELS, encoding="utf-8-sig")))
    by = {}
    for r in rows:
        if r["kind"] not in ("逐拍", "平台逐拍"):
            continue
        vid = int(r["video_id"])
        by.setdefault(vid, []).append(r)
    return by


def seg_of(name):
    """H_hum40_v66_0_274 -> (vid=66, name)"""
    import re
    m = re.search(r"_v(\d+)_(\d+)_(\d+)", name)
    if not m:
        raise ValueError("无法从段名取视频号: " + name)
    return int(m.group(1))


def m2_path(name):
    """找同段骨架 npz：_wb_032/npz/*_v66_0_274*.npz"""
    # name 可能是 hand43_H_hum40_v66_0_274，取 v66_0_274 部分
    import re
    m = re.search(r"(v\d+_\d+_\d+)", name)
    tail = m.group(1) if m else name
    pats = [os.path.join(M2_DIR, "*_" + tail + ".npz"),
            os.path.join(M2_DIR, "*" + tail + "*.npz")]
    for pat in pats:
        fs = sorted(glob.glob(pat))
        fs = [f for f in fs if "wrist" not in os.path.basename(f)]
        hum = [f for f in fs if "hum32" in os.path.basename(f)]
        if hum:
            fs = hum
        if fs:
            return fs[0]
    return None


def main():
    fr = json.load(open(os.path.join(COMMON, "face_ref.json"), encoding="utf-8"))
    by_vid = load_labels()
    print("13 段:", len(SEGS), "段；逐拍标注视频:", len(by_vid), flush=True)
    out = []
    for name in SEGS:
        vid = seg_of(name)
        labs = by_vid.get(vid, [])
        if not labs:
            continue
        hd = np.load(os.path.join(H_DIR, "hand43_" + name + ".npz"), allow_pickle=True)
        R0 = np.asarray(hd["mano_R0"], np.float64)         # (T,2,3,3) 右手约定
        dom = int(hd["dom"])
        state = np.asarray(hd["state"])
        conf = np.asarray(hd["conf"])
        src = np.asarray(hd["src"])
        T = len(R0)
        # 骨架 -> ctx
        mp = m2_path(name)
        if not mp:
            print("  !! 缺骨架", name, flush=True)
            continue
        m2 = np.load(mp, allow_pickle=True)
        X = np.asarray(m2["joints_cam"], np.float64)
        fps = float(m2["fps"]) if "fps" in m2 else 30.0
        settings = json.loads(str(m2["settings"]))
        ctx = HP.context(X, fps, dom, session_key=settings.get("session_key"))
        up, fwd = ctx["up"], ctx["fwd"]
        grip = fr[name]["grip"]
        a_face = np.asarray(fr[name]["a_face"], float)     # 考卷快照红面法向（手解剖系）
        # 两种拍面法向（相机系）
        n_track = np.einsum("tij,j->ti", R0[:, dom], a_face)  # 跟踪手姿态 + 快照面轴
        rp = os.path.join(R_DIR, "racket45_" + name + ".npz")
        if os.path.exists(rp):
            rd = np.load(rp, allow_pickle=True)
            n_rack = np.asarray(rd["normal"], np.float64)    # 逐段拟合拍面（相机系）
            c_rack = np.asarray(rd["center"], np.float64)
            vc = np.zeros_like(c_rack)
            vc[1:-1] = (c_rack[2:] - c_rack[:-2]) * (fps / 2.0)
            vc[0], vc[-1] = vc[1], vc[-2]
        else:
            n_rack, vc = n_track, ctx["v_wr"]
        for r in labs:
            # 快照只有 t_sec；照 hum53_tech_labels.py 的口径：frame = round(t_sec*fps) - start
            vf = int(round(float(r["t_sec"]) * fps))
            import re as _re
            mm = _re.search(r"_v\d+_(\d+)_\d+", name)
            start = int(mm.group(1)) if mm else 0
            f = vf - start
            if f < 0 or f >= T:
                continue
            tech = r["technique"]
            s = -1.0 if (grip != "pen" and tech in BACK) else 1.0
            # 标注帧 ±1 取中位，稳一点（仍以标注时刻为中心，不找峰）
            lo, hi = max(0, f - 1), min(T, f + 2)
            vals = {}
            for key, n, v in (("rack", n_rack, vc), ("track", n_track, ctx["v_wr"])):
                nn = unit(np.median(s * n[lo:hi], axis=0))
                vv = np.median(v[lo:hi], axis=0)
                vh = unit(vv) if np.linalg.norm(vv) > 1e-9 else np.zeros(3)
                alpha = float(np.degrees(np.arcsin(np.clip(nn @ up, -1, 1))))
                beta = float(np.degrees(np.arcsin(np.clip(vh @ up, -1, 1))))
                vals[key] = dict(alpha=alpha, beta=beta, gamma=beta - alpha,
                                 speed=float(np.linalg.norm(vv)), up=float(nn @ up), fwd=float(nn @ fwd))
            whole_sec = abs(float(r["t_sec"]) - int(float(r["t_sec"]))) < 1e-9
            if tech in CHOP:
                cls, expect = "搓球", "α>0 且 γ<0"
                ok_rack = vals["rack"]["alpha"] > 0 and vals["rack"]["gamma"] < 0
                ok_track = vals["track"]["alpha"] > 0 and vals["track"]["gamma"] < 0
            elif tech in LOOP:
                cls, expect = "弧圈", "γ>0"
                ok_rack = vals["rack"]["gamma"] > 0
                ok_track = vals["track"]["gamma"] > 0
            else:
                cls, expect = "其它(只报数)", "不判"
                ok_rack = ok_track = None
            out.append(dict(seg=name[8:], vid=vid, frame=f, t_sec=float(r["t_sec"]),
                            whole_sec=whole_sec, kind=r["kind"], tech=tech, cls=cls, grip=grip,
                            track_id=r["track_id"], expect=expect, dom=dom,
                            state=int(state[f, dom]), conf=float(conf[f, dom]), src=int(src[f, dom]),
                            ok_rack=ok_rack, ok_track=ok_track, **{"v_" + k: v for k, v in vals.items()}))
        print("  %s 完成：%d 拍" % (name[8:], len(labs)), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(dict(note="第3步逐拍考试；标注时刻=击球时刻；只考符号", segs=SEGS, hits=out),
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["段", "视频", "帧", "t_sec", "整秒档", "技术", "类", "握法", "期望", "拍面口径α", "拍面口径β", "拍面口径γ",
                    "拍面口径速度m/s", "手口径α", "手口径β", "手口径γ", "符合(拍面)", "符合(手)", "状态", "置信", "src"])
        for h in out:
            a, b = h["v_rack"], h["v_track"]
            w.writerow([h["seg"], h["vid"], h["frame"], h["t_sec"], "整秒" if h["whole_sec"] else "非整秒",
                        h["tech"], h["cls"], h["grip"], h["expect"],
                        "%.1f" % a["alpha"], "%.1f" % a["beta"], "%.1f" % a["gamma"], "%.2f" % a["speed"],
                        "%.1f" % b["alpha"], "%.1f" % b["beta"], "%.1f" % b["gamma"],
                        "" if h["ok_rack"] is None else ("对" if h["ok_rack"] else "错"),
                        "" if h["ok_track"] is None else ("对" if h["ok_track"] else "错"),
                        h["state"], "%.2f" % h["conf"], h["src"]])
    print("\n写了", OUT, "和", OUT_CSV, flush=True)
    return out


if __name__ == "__main__":
    main()
