# -*- coding: utf-8 -*-
"""认证闸门的自测:没学会的技术必须输出"不确定",不许吐最大类。

2026-09-21 实测:模型对任何一拍都答"反手推挡",另外四个类召回 0%。
这个测试盯的就是那条线 —— 拿**已知是正手攻球**的那几拍,
输出必须是"不确定 + 素材不够",不能是"反手推挡"。

    python analysis/test_technique_cert.py
"""
import glob
import os
import sys
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import technique_cert as TC  # noqa: E402
import stroke_technique as ST  # noqa: E402

_ok = True


def chk(c, msg):
    global _ok
    print(("  [过] " if c else "  [失败] ") + msg)
    _ok = _ok and bool(c)


def main():
    print("1) 认证清单(从库和认证数据实时算)")
    tab = TC.table()
    if not tab:
        print("  还没有认证数据,先跑 analysis/retrain_with_labels.py")
        return 1
    certified = [s for s, st in tab.items() if st["认证"]]
    for s, st in sorted(tab.items(), key=lambda kv: -(kv[1]["拍数"] or 0)):
        print("     %-22s %s" % (s, "可以答(阈值 %.2f)" % st["阈值"]
                                 if st["认证"] else st["原因"]))
    chk(len(certified) >= 1, "至少有一个技术认证过(否则模型等于完全不能用)")
    chk("backhand_push_block" in certified or not certified,
        "认证过的里面有反手推挡(现在唯一学得会的)")

    print("\n2) 没认证的类:概率再高也不许答")
    not_cert = [s for s, st in tab.items() if not st["认证"]]
    if not_cert:
        s0 = not_cert[0]
        d = TC.decide(s0, 0.999)
        print("     %s 给 0.999 的把握 -> %s(%s)" % (s0, d["cn"], d["原因"]))
        chk(not d["答了"], "没认证的类,0.999 也不答")
        chk(d["cn"] == "不确定", "对外显示就是「不确定」")
        chk("场次" in d["原因"] or "学会" in d["原因"] or "准" in d["原因"],
            "原因说清是素材不够还是没学会")
        chk("要 8 个" in d["原因"] or "需要 8" in d["原因"]
            or "%d" % TC.targets()[0] in d["原因"],
            "带上还差几个场次(和缺口报告同一套数字)")

    print("\n3) 认证过的类:把握不够也不答")
    if certified:
        c0 = certified[0]
        th = tab[c0]["阈值"]
        d_lo = TC.decide(c0, max(0.0, th - 0.2))
        d_hi = TC.decide(c0, min(1.0, th + 0.01))
        print("     %s 把握 %.2f -> %s;把握 %.2f -> %s"
              % (c0, th - 0.2, d_lo["cn"], th + 0.01, d_hi["cn"]))
        chk(not d_lo["答了"] and "没把握" in d_lo["原因"], "低于阈值:不确定(没把握)")
        chk(d_hi["答了"], "高于阈值:给确定答案")

    print("\n4) 真视频上跑一遍:已知是正手攻球的那几拍,不许被说成反手推挡")
    vd = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "..", "pingpong_data")
    import paths as P
    d = os.path.join(P.REFERENCE_ANALYSIS, "forehand_drive",
                     "ball_trajectory__back__001_ae077c")
    ac = glob.glob(os.path.join(glob.escape(d), "*_angles.csv"))
    if not ac:
        print("     (找不到测试素材 %s,跳过这一项)" % d)
    else:
        bc = glob.glob(os.path.join(glob.escape(d), "*_ball.csv"))
        got, tally = ST._from_model(ac[0], bc[0] if bc else None, None)
        print("     这段共 %d 拍;去向:%s" % (len(got), tally))
        said = [r for r in got.values() if r["sure"]]
        cert_now = {s for s, st in tab.items() if st["认证"]}
        bad = [r for r in said if r["tech"] not in cert_now]
        chk(not bad, "没有任何一拍被确定地说成未认证的技术(%d 拍越界)" % len(bad))
        # **这段是正手攻球的视频**,模型却对每一拍都想说"反手推挡" ——
        # 闸门之前这就是界面上会显示的东西。现在它一拍都答不出去。
        wants = {}
        for r in got.values():
            wants[r["tech"]] = wants.get(r["tech"], 0) + 1
        print("     模型本来想说:%s" % wants)
        chk(not said, "这段正手攻球的视频上,一拍都没被确定地说成别的技术")
        unsure = [r for r in got.values() if not r["sure"]]
        chk(unsure and all(r.get("why") for r in unsure),
            "每一条没答的都带了原因(共 %d 条)" % len(unsure))
        chk(all(r["cn"] == "不确定" for r in unsure), "对外显示都是「不确定」")
        print("     例:模型本想说 %s,实际输出「%s」—— %s"
              % (unsure[0]["tech"], unsure[0]["cn"], unsure[0]["why"]))

    print("\n全部通过" if _ok else "\n有失败项")
    return 0 if _ok else 1


if __name__ == "__main__":
    sys.exit(main())
