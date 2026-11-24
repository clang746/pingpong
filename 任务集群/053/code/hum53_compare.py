# -*- coding: utf-8 -*-
"""任务-053 验收：并排打印 G_新H 与 H_规则6 的用户 4 帧、hits、逐段指标差值。"""
import json
import sys
from paths import DATA_ROOT

HERE = DATA_ROOT + "/_claude_手部诊断/常识"
A = json.load(open(HERE + "/exam_G_新H.json", encoding="utf-8"))
B = json.load(open(HERE + "/exam_H_规则6.json", encoding="utf-8"))


def main():
    print("== 用户 4 帧 ==")
    for a, b in zip(A["user4"], B["user4"]):
        print("  %-12s 第%3d帧 | 红面·前 %+.2f → %+.2f | 红面·上 %+.2f → %+.2f | %s → %s | state %d → %d" % (
            a["seg"], a["frame"], a["red_fwd"], b["red_fwd"], a["red_up"], b["red_up"],
            "对" if a["ok"] else "错", "对" if b["ok"] else "错", a["state"], b["state"]))
    print("  全对：G %s / H %s（%d/%d）" % (all(x["ok"] for x in A["user4"]), all(x["ok"] for x in B["user4"]),
                                        sum(x["ok"] for x in B["user4"]), len(B["user4"])))

    print("\n== hits（击球帧那一拍的面）==")
    print("  %-14s %-8s %4s %4s | %6s %6s | %6s %6s | %s" % ("段", "技术", "标注", "击球", "面·上G", "面·上H", "面·前G", "面·前H", "类别"))
    for a, b in zip(A["hits"], B["hits"]):
        print("  %-14s %-8s %4d %4d | %+6.2f %+6.2f | %+6.2f %+6.2f | %s" % (
            a["seg"], a["tech"], a["frame"], a["peak"], a["face_up"], b["face_up"], a["face_fwd"], b["face_fwd"],
            "搓/下旋" if any(k in a["tech"] for k in ("搓", "摆短", "劈长", "削", "下旋")) else
            ("上旋类" if any(k in a["tech"] for k in ("弧圈", "拉", "上旋")) else "其它")))

    print("\n== 逐段（G → H，只列变了 0.5% 以上的）==")
    ks = ("acc_med", "acc_p90", "rtmw_mean", "nv", "swing", "over_pct", "fwd_pct", "back_pct", "up_pct")
    for n in A["segs"]:
        if n not in B["segs"]:
            continue
        S, T = A["segs"][n], B["segs"][n]
        d = []
        for k in ks:
            if S.get(k) is None or T.get(k) is None:
                continue
            if S[k] != 0 and abs(T[k] - S[k]) > abs(S[k]) * 0.005:
                d.append("%s %.3f→%.3f" % (k, S[k], T[k]))
        if d:
            print("  %-14s %s" % (n[8:], " | ".join(d)))
    print("\n推测帧：%s → %s" % (
        sum(s["st"][4] for s in A["segs"].values()), sum(s["st"][4] for s in B["segs"].values())))
    print("推测帧逐段变化：")
    for n in A["segs"]:
        if A["segs"][n]["st"][4] != B["segs"][n]["st"][4]:
            print("  %-14s %d → %d" % (n[8:], A["segs"][n]["st"][4], B["segs"][n]["st"][4]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
