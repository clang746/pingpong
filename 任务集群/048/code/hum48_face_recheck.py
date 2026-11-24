# -*- coding: utf-8 -*-
"""任务-048 复核（负责人 11-14）：拿**现在的** racket45 拍子，和 RacketVision 每帧看到的红/黑面比「哪面朝镜头」。

不用重跑 RacketVision：它每帧的颜色判断已经存在 _wb_048/ours/ours_frames.csv（color 列）。
racket45 一变（攻坚组改常识、用户确认标准手），跑这个几秒钟就能重比。

读法（11-14 复核时的教训，别再按"整段不翻面"去读）：
  - 两边在一段里**都**几乎不变（镜头一段里多半看到同一面），所以一致率低不等于"我们不翻面"；
  - 一致率接近 0（不是 50%）= 两边**系统性相反**：要么这个人正手贴的是黑胶皮（红=正手只是假设，
    正手贴哪个颜色是球员自己选的），要么我们这个握法的正反面装反了——这两种在这份数据里分不出来；
  - 能分的是"跟着变"：同一个人不同段，模型看到的那面变了，我们是不是也跟着变（v74 就是这样）。
用法：python analysis/hum48_face_recheck.py
"""
import os

import numpy as np
import pandas as pd
from paths import DATA_ROOT

D = os.environ.get("PINGPONG_DATA", DATA_ROOT)
CSV = os.path.join(D, "_wb_048", "ours", "ours_frames.csv")
NPZ = os.path.join(D, "_wb_040", "npz")
RACK = os.path.join(D, "_claude_手部诊断", "racket")
PEN = ("v66", "v70", "v71")   # 直板段（只作说明；结论只看胶皮颜色已确认的段）


def rubber_of():
    """{视频: 正手面真实胶皮颜色}，来自 grip_truth.json 的 forehand_rubber（用户确认的）；没写的不在里面。"""
    import json
    try:
        with open(os.path.join(D, "_claude_手部诊断", "grip_truth.json"), encoding="utf-8") as f:
            g = json.load(f)
    except Exception:
        return {}
    return {k: v["forehand_rubber"] for k, v in g.items()
            if isinstance(v, dict) and v.get("forehand_rubber") in ("red", "black")}


def main():
    d = pd.read_csv(CSV)
    j = d[d.color.isin(["red", "black"])].copy()
    # 11-14 用户：v72/v73/v74 正手是黑胶皮。RacketVision 看到的是**真实胶皮颜色**，我们算的是"正手面朝不朝镜头"，
    # 要先把它换成"正手面朝镜头"再比：正手贴黑的人，看到黑 = 正手面朝镜头
    rub = rubber_of()
    vid = j.seg.str.split("_").str[0]
    fh = vid.map(rub).fillna("red")                                 # 没确认的按"正手贴红"算，结果里标出来
    j["known"] = vid.isin(list(rub))
    flip = {"red": "black", "black": "red"}
    j["color"] = [c if f == "red" else flip[c] for c, f in zip(j.color, fh)]   # color 改成"按正手=red 记"的口径
    j["face_now"] = ""
    for seg, g in j.groupby("seg"):
        fr = list(np.asarray(np.load(os.path.join(NPZ, "H_hum40_%s.npz" % seg), allow_pickle=True)["frames"]))
        rk = np.load(os.path.join(RACK, "racket45_H_hum40_%s.npz" % seg), allow_pickle=True)
        c, n = rk["center"].astype(float), rk["normal"].astype(float)
        for idx, r in g.iterrows():
            i = fr.index(int(r.frame))
            dc = -c[i] / np.linalg.norm(c[i])
            j.loc[idx, "face_now"] = "red" if n[i] @ dc > 0 else "black"
    rows = []
    for seg, g in j.groupby("seg"):
        rows.append((seg, "确认" + rub[seg.split("_")[0]] if g.known.iloc[0] else "未知(按红)", len(g),
                     (g.color == "red").mean(), (g.face_our == "red").mean(),
                     (g.face_now == "red").mean(), (g.color == g.face_our).mean(), (g.color == g.face_now).mean()))
    t = pd.DataFrame(rows, columns=["段", "正手胶皮", "帧", "模型看到正手面", "048时拍子说正手面",
                                    "现在拍子说正手面", "048时一致", "现在一致"])
    print("（都换算成「正手面朝不朝镜头」再比）")
    print(t.round(2).to_string(index=False))
    # 11-14 用户：直板几位有的正手贴红、有的贴黑，不知道谁是谁 ——「我们就不参考了」。
    # 胶皮颜色没确认的段只列在表里，**不算进结论**（按红算出来的数没有意义）
    k = j[j.known]
    print("\n只算正手胶皮颜色已确认的段（%d 帧）：048 时一致 %.1f%%  现在一致 %.1f%%" % (
        len(k), (k.color == k.face_our).mean() * 100 if len(k) else float("nan"),
        (k.color == k.face_now).mean() * 100 if len(k) else float("nan")))
    u = sorted(j[~j.known].seg.unique())
    if u:
        print("不参考（正手胶皮颜色未确认，表里按红算的数没有意义）：%s" % "、".join(u))


if __name__ == "__main__":
    main()
