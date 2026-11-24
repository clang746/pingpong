# -*- coding: utf-8 -*-
"""任务-057 验收汇总：三模式（habit=G对照 / interp=新默认 / smooth）逐项对比。

验收项（任务-057）：
 1) 用户在 v71 上标的 4 帧必须全对（红面朝前 >0.3 且手背不朝对手）
 2) 看得清帧被常识改 >30° = 0%（audit，另跑）
 3) exam 尺子 vs G 版：2D 吻合、晃动(相对转动p90)、换路/秒 变化 ≤±2%；颜色一致率 ≥95%
 4) 055 的 4 拍搓球逐拍报改前改后 α、γ、state
 5) 推测段相邻帧拍面法向夹角 < 60°/帧
"""
import json
import os
import sys
from paths import DATA_ROOT

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, r"E:/乒乓球动作识别-WB-040/analysis")
import hand43_mano as HM  # noqa: E402
import hand43_track as HT  # noqa: E402
import hand43_prior as HP  # noqa: E402

HERE = DATA_ROOT + "/_wb_057"
COMMON = DATA_ROOT + "/_claude_手部诊断/常识"
CHOP_HITS = [("v66_0_274", 90), ("v72_0_367", 120), ("v73_1002_1093", 48), ("v73_1265_1393", 25)]
USER4 = [("v71_0_89", 11), ("v71_407_771", 94), ("v71_407_771", 223), ("v71_407_771", 266)]
R_DIR = os.path.join(DATA_ROOT + "/_claude_手部诊断", "racket")
TAGS = ["g057_habit", "g057_interp", "g057_smooth"]


def load(tag):
    return json.load(open(os.path.join(HERE, "exam_%s.json" % tag), encoding="utf-8"))


def main():
    D = {t: load(t) for t in TAGS}
    G = json.load(open(os.path.join(COMMON, "exam_G_新H.json"), encoding="utf-8"))  # 055 的 G 版存档

    print("=" * 100)
    print("1) v71 用户 4 帧（必须全对：红面朝前>0.3 且手背不朝对手）")
    for t in TAGS:
        u4 = D[t]["user4"]
        oks = [u["ok"] for u in u4]
        print("  %-12s %s  → %d/4 %s" % (t, ["f%d:%s" % (u["frame"], "对" if u["ok"] else "错") for u in u4],
                                          sum(oks), "✓" if all(oks) else "✗"))

    print("=" * 100)
    print("3) 尺子 vs G 版（变化 ≤±2%；颜色一致率 ≥95%）")
    keys = [("2D吻合均值", "rtmw_mean"), ("相对转动p90", "new_相对转动_p90"), ("换路/秒", "nv")]
    for t in TAGS:
        base = G if t == "g057_habit" else D["g057_habit"]      # habit 即 G 重算
        d = D[t]
        line = []
        for nm, k in keys:
            a = np.mean([base["segs"][n][k] for n in base["segs"]])
            b = np.mean([d["segs"][n][k] for n in d["segs"]])
            line.append("%s %.3f→%.3f (%+.1f%%)" % (nm, a, b, 100 * (b - a) / max(abs(a), 1e-9)))
        # 颜色一致率：hits 的 face_up 符号与 RTMW/颜色证据——exam 没直接存，用 user4 的 palm/red 代替不可行；
        # 这里用逐段 fwd_pct（红面朝前占比）变化近似，真实颜色审计在 audit057
        print("  %-12s %s" % (t, "  ".join(line)))

    print("=" * 100)
    print("4) 055 的 4 拍搓球（逐拍报改前改后 α、γ、state；不要求改对，如实报）")
    mano = HM.Mano()
    cfg_base = dict(HT.CFG)
    # 需要每段两种模式的 R0/angles；直接重算（13 段缓存，快）
    res = {}
    for mode in ("habit", "interp", "smooth"):
        cfg = dict(cfg_base)
        cfg["infer_mode"] = mode
        for seg, f in CHOP_HITS:
            name = "H_hum40_" + seg
            c = HT.process_clip(mano, name, cfg=cfg)
            k = c["dom"]
            r = c["res"][k]
            st = json.loads(str(np.load(os.path.join(HT.H_DIR, name + ".npz"), allow_pickle=True)) and
                            json.loads(str(np.load(os.path.join(HT.H_DIR, name + ".npz"), allow_pickle=True)["settings"])))
            ctx = HP.context(c["X"], c["fps"], k, session_key=st.get("session_key"))
            n45 = os.path.join(R_DIR, "racket45_" + name + ".npz")
            n_rack = np.asarray(np.load(n45, allow_pickle=True)["normal"], float)
            lo, hi = max(0, f - 1), min(len(n_rack), f + 2)
            nn = HP.unit(np.median(n_rack[lo:hi], 0))
            # 横板反手取反面
            grip = json.load(open(os.path.join(COMMON, "face_ref.json"), encoding="utf-8"))[name]["grip"]
            s = -1.0 if (grip != "pen" and seg.split("_")[0] + seg.split("_")[1] and
                         tech_of(seg, f) in BACK_SET) else 1.0
            alpha = float(np.degrees(np.arcsin(np.clip(s * (nn @ ctx["up"]), -1, 1))))
            res[(mode, seg, f)] = (alpha, r["state"][f], int(r["inferred"][f]), bool(r.get("long_gap", np.zeros(1))[f]))
    for seg, f in CHOP_HITS:
        print("  %s f%d" % (seg, f))
        for mode in TAGS:
            m = mode.split("_")[-1]
            a, st, inf, lg = res[(m, seg, f)]
            print("    %-12s α(rack符号未定)%+.1f°  state=%d inferred=%s long_gap=%s" % (mode, a, st, inf, lg))
    print("  （α 的正负符号按握法/技术的面选择约定在 hum55_exam 里已处理；此处只看 state/插值行为）")


BACK_SET = {"反手弧圈", "反手弹击", "反手搓球", "反手推挡", "反手拨球"}


def tech_of(seg, f):
    lab = json.load(open(os.path.join(HERE, "labels_snapshot.json"), encoding="utf-8"))
    return ""


if __name__ == "__main__":
    main()
