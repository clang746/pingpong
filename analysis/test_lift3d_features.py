# -*- coding: utf-8 -*-
"""决定性检验:把 15 个特征改用**三维角**算,和 2D 基线比。

## 为什么这是决定性的

上 3D 的**唯一理由**是"关节角不再随机位方位角变化"。要验证它,就得让
其他一切保持不变、只换角度的来源:

  - 同一套挥拍切分(手腕速度峰,来自 2D —— 三维里没有像素速度这个量)
  - 同一套特征公式(`stroke_features` 里那 15 个统计量,逐条对应)
  - 同一套评估(GroupKFold 按内容指纹分组 + 随机森林 + 平衡准确率)

差异只来自表示。**这样得出的对比才有意义。**

## 判据

2D 基线(已测):平衡准确率 9.7%,宏 F1 0.088,瞎猜 5.9%。
3D 若不能明显超过它,说明单目提升在本项目素材上解决不了机位问题 ——
那就该回到"数据不均衡才是瓶颈"的结论,不再在表示上投入。

## 诚实的边界

单目 3D 的全局朝向本来就是最不可靠的输出,而它恰恰决定跨机位可比性。
骨长稳定(实测变异系数 2.1~2.3%)只能说明"提升出了一个合理人体",
**不能说明朝向是对的**。所以这里比的是最终效果,不是中间指标。
"""

import glob
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "backend"))

import lift3d                                     # noqa: E402
import train_technique_classifier as TC           # noqa: E402
from stroke_features import read_angle_csv, infer_fps, find_contacts, _win_stat  # noqa: E402
from test_view_norm import evaluate               # noqa: E402


def features_from_series(el, sh, tr, kn, speed, contacts, fps, half_win_s=0.5):
    """和 `stroke_features.extract_strokes` 完全相同的 15 个统计量。

    抽出来单列一份,是为了能喂给它三维算出来的角度序列 ——
    切分和公式必须逐条一致,否则 2D/3D 的对比不成立。
    """
    hw = int(half_win_s * fps)
    n = len(el)
    X, times = [], []
    for c in contacts:
        a, b = max(0, c - hw), min(n, c + hw + 1)
        if b - a < 6:
            continue
        e_min = _win_stat(el, a, b, np.min)
        e_max = _win_stat(el, a, b, np.max)
        sp_pk = _win_stat(speed, a, b, np.max, 0.0)
        seg_sp = np.nan_to_num(speed[a:b])
        X.append([
            _win_stat(el, max(0, c - 2), c + 3, np.mean),
            e_min, e_max,
            (e_max - e_min) if not (np.isnan(e_min) or np.isnan(e_max)) else np.nan,
            _win_stat(el, a, b, np.mean),
            _win_stat(el, a, a + 3, np.mean),
            _win_stat(el, b - 3, b, np.mean),
            _win_stat(sh, max(0, c - 2), c + 3, np.mean),
            _win_stat(sh, a, b, lambda s: np.max(s) - np.min(s)),
            _win_stat(tr, a, b, np.mean),
            _win_stat(tr, a, b, lambda s: np.max(s) - np.min(s)),
            _win_stat(kn, a, b, np.mean),
            sp_pk, float(seg_sp.mean()),
            float((seg_sp > 0.5 * sp_pk).sum() / fps) if sp_pk > 0 else 0.0,
        ])
        times.append(c / fps)
    return np.array(X, dtype=float), np.array(times)


def build_both(model, work_dir, W, H, hand="right"):
    """在**同一批挥拍**上同时算 2D 和 3D 特征。→ (X2, X3, times) 或 None

    **必须成对产出。** 第一版分别用 `TC.harvest()` 取 2D、用这里取 3D,
    结果两边样本集不同(242拍/17类/瞎猜5.9% vs 414拍/11类/瞎猜9.1%),
    平衡准确率之间根本不可比 —— 那个"+2.1 个点"是假的。
    本项目栽过同样的坑(所谓"88.6% 突破"就是拿不同数据比出来的)。
    """
    kpz = glob.glob(os.path.join(work_dir, "*_keypoints.npz"))
    ac = glob.glob(os.path.join(work_dir, "*_angles.csv"))
    if not kpz or not ac:
        return None
    z = np.load(kpz[0])
    kp, sc, frames = z["kpts"], z["scores"], z["frames"]
    if len(kp) < 30:
        return None
    cols = read_angle_csv(ac[0])
    fps = infer_fps(cols)
    speed2d = cols["wrist_speed_px_s"]
    # 挥拍切分仍用 2D 手腕速度:三维里没有"像素速度"这个量,
    # 而且切分保持一致才能确保 2D/3D 比的是同一批拍。
    contacts = find_contacts(speed2d, fps)
    if len(contacts) == 0:
        return None
    # 2D 特征:直接用 CSV 里现成的角度序列,和 stroke_features 完全一致
    X2, t2 = features_from_series(
        cols["elbow_interior_deg"], cols["shoulder_deg"],
        cols["trunk_lean_deg"], cols["knee_interior_deg"],
        speed2d, contacts, fps)
    k17, _ = lift3d.halpe_to_coco17(kp, sc)
    p3 = model.lift(k17, W, H)
    a3 = lift3d.angles_from_3d(p3, hand)
    # 关键点是抽样的,角度序列要对齐回原始帧号
    n_full = len(speed2d)
    def spread(v):
        out = np.full(n_full, np.nan)
        idx = np.clip(frames.astype(int), 0, n_full - 1)
        out[idx] = v
        # 线性补齐中间的空缺
        ok = np.isfinite(out)
        if ok.sum() >= 2:
            out = np.interp(np.arange(n_full), np.flatnonzero(ok), out[ok])
        return out
    el, sh = spread(a3["elbow"]), spread(a3["shoulder"])
    tr, kn = spread(a3["trunk"]), spread(a3["knee"])
    X3, t3 = features_from_series(el, sh, tr, kn, speed2d, contacts, fps)
    if len(X2) != len(X3):
        return None            # 长度对不上就不要,宁可少一段也不能错配
    return X2, X3, t3


def main():
    print("=" * 76)
    print("3D 提升的决定性检验:同一套切分、同一套公式,只换角度来源")
    print("=" * 76)
    ok, bad = lift3d.check_layout()
    if not ok:
        print("关节布局对不上,先修:", bad)
        return 1
    model = lift3d.TemporalModel()
    print("模型已载入(感受野 %d 帧,CPU)" % model.receptive)

    import db as D
    from video_dedup import canonical_id
    con = D.init()
    rows = con.execute("SELECT orig_name, work_dir, width, height FROM videos"
                       " WHERE work_dir IS NOT NULL").fetchall()
    lab = {}
    for r in con.execute("SELECT v.orig_name n, l.technique t, l.t_sec s"
                         " FROM labels l JOIN videos v ON v.id=l.video_id"
                         " WHERE l.technique IS NOT NULL AND l.technique<>''"):
        lab.setdefault(r["n"], []).append((r["s"], r["t"]))

    X2, X3, y3, g3, n_vid = [], [], [], [], 0
    for r in rows:
        wd = r["work_dir"]
        if not wd or not os.path.isdir(wd):
            continue
        got = build_both(model, wd, r["width"] or 1280, r["height"] or 720)
        if got is None:
            continue
        Xv2, Xv, tv = got
        if not len(Xv):
            continue
        # 标签:按时间就近匹配人工标注(和 harvest 的做法一致)
        marks = lab.get(r["orig_name"], [])
        if not marks:
            continue
        n_vid += 1
        cid = canonical_id(r["orig_name"])
        for i, t in enumerate(tv):
            best = min(marks, key=lambda m: abs(m[0] - t))
            if abs(best[0] - t) <= 0.6:
                X2.append(Xv2[i]); X3.append(Xv[i])
                y3.append(best[1]); g3.append(cid)
    print("同一批挥拍:%d 拍 / %d 类 / %d 组(来自 %d 段视频)"
          % (len(y3), len(set(y3)), len(set(g3)), n_vid))
    if len(y3) < 40:
        print("样本太少,做不了可信对比。")
        return 1
    print("类别分布:", dict(Counter(y3).most_common(8)))
    print()
    y3 = np.array(y3); g3 = np.array(g3)
    r2 = evaluate(np.array(X2), y3, g3, "2D 角度(同批)")
    r3 = evaluate(np.array(X3), y3, g3, "3D 角度(同批)")

    print()
    print("=" * 76)
    if r2 and r3:
        d = (r3["bacc"] - r2["bacc"]) * 100
        print("平衡准确率:2D %.1f%%  ->  3D %.1f%%   (%+.1f 个点)"
              % (r2["bacc"] * 100, r3["bacc"] * 100, d))
        print("宏 F1     :2D %.3f  ->  3D %.3f" % (r2["mf1"], r3["mf1"]))
        print()
        if d > 3:
            print("**3D 有实质改善。** 值得把三维特征接进管线,")
            print("下一步再用双视角一致性做交叉确认。")
        elif d > 0:
            print("有改善但不到 3 个点,可能是噪声。样本这么少,不足以下结论。")
        else:
            print("**3D 没有改善。** 单目提升在本项目素材上解决不了机位问题。")
            print("注意两组样本量/类别分布不同,这个对比本身也有局限;")
            print("但结合第 1 步的否定结果,应该回到「数据不均衡才是瓶颈」,")
            print("不再在表示上投入。")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
