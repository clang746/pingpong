# -*- coding: utf-8 -*-
"""身份旁证 + 目录命名 + 重复判定的自测 —— 都是踩过的坑,别再踩回去。

覆盖三件事(2026-09-20 任务 13A/13B):
  ① 同名不同片的两段视频,新目录名不能再撞;老目录名不许改
  ② 旁证要认得出"跟本人对得上 / 跟同名的另一段对不上 / 源文件不在了"
  ③ 重复判定只管分组:只有**指纹证实**是同一份字节,才允许丢掉副本的标注

不跑 GPU、不碰真目录(临时目录里做),用盘上真素材当输入。

    python analysis/test_video_identity.py
"""
import os
import shutil
import sys
import tempfile

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
import batch_reference as BR  # noqa: E402
import video_identity as VI  # noqa: E402
import video_dedup as VD  # noqa: E402

# 盘上这两段同名不同片的素材,是这套机制存在的理由本身
A = os.path.join(P.DATASET, "backhand_push_block", "ball_trajectory__back__001.mp4")
B = os.path.join(P.DATASET, "forehand_drive", "ball_trajectory__back__001.mp4")

_ok = True


def chk(cond, msg):
    global _ok
    print(("  [过] " if cond else "  [失败] ") + msg)
    _ok = _ok and bool(cond)


def main():
    if not (os.path.exists(A) and os.path.exists(B)):
        print("测试素材不在(%s / %s),跳过。" % (A, B))
        return 0
    tmp = tempfile.mkdtemp(prefix="身份自测_")
    try:
        print("1) 同名不同片,新目录名不再撞")
        na, oa = BR.out_name(tmp, A)
        nb, ob = BR.out_name(tmp, B)
        chk(na != nb, "两段同名视频拿到不同目录名(%s / %s)" % (na, nb))
        chk(not oa and not ob, "都被当成新目录")
        chk(na.startswith(BR.ascii_safe(os.path.basename(A)) + "_c"),
            "新名字 = 老安全名 + _c内容指纹")

        print("2) 老目录保持原名、id 不改")
        os.makedirs(os.path.join(tmp, BR.ascii_safe(os.path.basename(A))))
        n2, o2 = BR.out_name(tmp, A)
        chk(o2 and n2 == BR.ascii_safe(os.path.basename(A)),
            "已存在的老目录仍用老名字: " + n2)

        print("3) 旁证:写得出、读得回、对得上")
        d = os.path.join(tmp, "x")
        fp = VI.write_sidecar(d, A, {"相对路径": os.path.basename(A)})
        back = VI.read_sidecar(d)
        chk(back and back["前8MB哈希"] == fp["前8MB哈希"], "写进去的和读出来的一致")
        chk(VI.check_dir(d, A)[0] == "ok", "跟本人比:ok")
        v, notes = VI.check_dir(d, B)
        chk(v == "对不上", "跟同名的另一段比:对不上")
        chk(any("大小" in x for x in notes), "说明里点出大小不同")

        print("4) 源文件没了就老实说,不去猜别的文件")
        gone = os.path.join(tmp, "gone.mp4")
        shutil.copy(A, gone)
        d2 = os.path.join(tmp, "y")
        VI.write_sidecar(d2, gone)
        os.remove(gone)
        chk(VI.check_dir(d2, gone)[0] == "源文件不在", "结论是『源文件不在』")

        print("5) 按名字兜底找到的源文件,标『内容存疑』")
        chk(VI.write_sidecar(os.path.join(tmp, "z"), A, None,
                             VI.BY_NAME)["内容存疑"] is True,
            "unlabeled 兜底 -> 内容存疑=True")
        chk(VI.write_sidecar(os.path.join(tmp, "w"), A, None,
                             VI.BY_PATH)["内容存疑"] is False,
            "原路径 -> 内容存疑=False")

        print("6) 目录名里带 [ ] 也不出事(glob 的字符集陷阱)")
        dq = os.path.join(tmp, "有[括号]的目录")
        VI.write_sidecar(dq, A)
        chk(VI.check_dir(dq, A)[0] == "ok", "带方括号的目录照样读得回")

        print("7) 重复判定只管分组,不许拿它删数据")
        # 盘上真实的一组同名不同片:两边都有可信指纹,必须**不同组**
        ga = VD.group_of_dir("backhand_push_block", "ball_trajectory__back__001_ae077c")
        gb = VD.group_of_dir("forehand_drive", "ball_trajectory__back__001_ae077c")
        chk(ga != gb, "同名不同片分到不同组(%s vs %s)" % (ga, gb))
        chk(not VD.confirmed_duplicate("backhand_push_block",
                                       "ball_trajectory__back__001_ae077c")
            and not VD.confirmed_duplicate("forehand_drive",
                                           "ball_trajectory__back__001_ae077c"),
            "两边都不是『指纹证实的副本』,标注都得留着")
        # 2026-09-20 被指纹证伪的那两组,不许再并在一起
        for x, y in (("ball_trajectory__front_side__002_976086",
                      "ball_trajectory__front_side__003_40ad43"),
                     ("ball_trajectory__side__001_7f2f27",
                      "ball_trajectory__side__005_1c6707")):
            chk(VD.canonical_id(x) != y,
                "被证伪的那组不再合并: %s ↛ %s" % (x, y))
        # 判不了的那几组:保守合并,但两边都不该被当成"可以丢"的副本
        unknown = [k for k, v in (VD._cache().get("why") or {}).items()
                   if "判不了" in v]
        bad = [k for k in unknown
               if VD.confirmed_duplicate(*k.split("/", 1))]
        chk(not bad, "判不了的 %d 个目录,没有一个被当成可丢的副本" % len(unknown))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n全部通过" if _ok else "\n有失败项")
    return 0 if _ok else 1


if __name__ == "__main__":
    sys.exit(main())
