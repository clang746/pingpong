# -*- coding: utf-8 -*-
"""每一拍是什么技术 —— 分技术评价的入口。

## 两个来源,人工优先

    人工标注   标注台里工作人员逐拍标的,当成真值(conf=1.0)
    分类器     没有人工标注时用模型推断,**只采纳模型自己有把握的那些**

优先人工不是"稳妥起见",是因为两者精度差着数量级:模型跨视频准确率
69%(5 类),而人工标注是这个项目最贵的资产。有人标过还去用模型,
等于把真值扔了换一个 69% 的猜测。

## 门槛现在是**逐类**的,而且先问"这个类够不够格答"

2026-09-21 起,这一层先过 `technique_cert`:一个技术要有足够场次、足够拍数、
留出评估里召回过线、并且存在能让精确率 ≥90% 的阈值,才允许给确定答案。
**实测当前只有「反手推挡」过线**,其余一律输出"不确定"并说明是
"模型没把握"还是"素材不够(现在 N 个场次,要 8 个)"。

下面这段是老口径(单一全局门槛),留着说明"为什么界面经常说认不出"。

## 门槛用模型包里的推荐值,**不许为了让界面好看而调低**

模型包里 `recommended_conf` = 0.95,是按"每个技术自信判错 ≤10%"反推的。
实测(80 个视频 3523 拍)这个门槛下只有 5.5% 的拍能表态:

    门槛 0.50 -> 表态 87%      门槛 0.80 -> 表态 24%
    门槛 0.60 -> 表态 69%      门槛 0.90 -> 表态 10%
    门槛 0.70 -> 表态 46%      门槛 0.95 -> 表态 5.5%

界面上因此经常是"还认不出你的技术种类"。**这是对的。**
调低门槛能让卡片立刻长出来,但长出来的是编的 —— 不设门槛时
94% 的拍会被判成同一个类(反手推挡,训练集里 350/582 是它),
每个用户都会看到"你练的是反手推挡",不管他练的是什么。

## 分类器变强之后不用改这里

调用方拿到的每一拍都带 `source` 和 `conf`,聚合层只按这两个字段决定
采不采纳。模型换代后表态率自然上升,卡片自然变多,**这一层不用动**。
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from technique_taxonomy import to_slug, SLUG2CN, NOT_A_STROKE  # noqa: E402

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "technique_clf.joblib")

# 人工标注的时刻是"标注者按暂停的那一下",和自动检出的触球帧对不齐很正常。
# 这个窗口内取最近的一拍;超出就当这条标注没有对应的拍(不硬塞)。
HUMAN_TOL_S = 0.6

_BUNDLE = [None]


def bundle():
    """模型包(缓存)。→ dict 或 None(没装/加载失败)

    加载失败返回 None 而不是抛异常:分技术是**加分项**,
    模型缺席时成长记录的其他部分照常出得来 —— 不能因为它挂掉整个页面。
    """
    if _BUNDLE[0] is None:
        try:
            import joblib
            _BUNDLE[0] = joblib.load(MODEL_PATH)
        except Exception:
            _BUNDLE[0] = {}
    return _BUNDLE[0] or None


def model_info():
    """给界面用的模型自述。→ {classes, conf, cv} 或 None"""
    b = bundle()
    if not b:
        return None
    return {"classes": [SLUG2CN.get(c, c) for c in b.get("classes", [])],
            "conf": float(b.get("recommended_conf", 0.95)),
            "cv": float(b.get("cv_accuracy") or 0)}


def _from_human(frames, fps, human):
    """人工标注 → {帧: 记录}。human: [(t_sec, 技术名)]"""
    out = {}
    if not human or not len(frames):
        return out
    fr = np.asarray(frames, float)
    for t, cn in human:
        if cn is None or str(cn).strip() in NOT_A_STROKE:
            continue
        slug = to_slug(str(cn).strip())
        if not slug:
            continue
        try:
            t = float(t)
        except (TypeError, ValueError):
            continue
        d = np.abs(fr / fps - t)
        k = int(np.argmin(d))
        if d[k] > HUMAN_TOL_S:
            continue
        out[int(fr[k])] = {"tech": slug, "cn": SLUG2CN.get(slug, slug),
                           "conf": 1.0, "source": "human", "sure": True}
    return out


def _from_model(angles_csv, ball_csv, fps):
    """分类器 → {帧: 记录}。**能不能算数由 technique_cert 说了算。**

    以前这里只比一个全局门槛(模型包里的 recommended_conf)。那挡不住
    真正的问题:一个**根本没学会**的技术,只要模型碰巧给了高概率,
    照样会被当成确定答案输出。2026-09-21 实测四个类召回 0%,而模型对
    任何一拍都答"反手推挡" —— 那不是准确率低,是它在假装会。

    现在每一拍走 `technique_cert.decide()`:类没认证过一律不答,
    认证过的还要过**这个类自己的**阈值(按 90% 精确率反推的)。
    """
    b = bundle()
    if not b:
        return {}, None
    import technique_cert as TC
    from stroke_features import extract_strokes, impute
    try:
        X, times, fps2 = extract_strokes(angles_csv, ball_csv)
    except Exception:
        return {}, None
    if len(X) == 0:
        return {}, None
    classes = b["classes"]
    Xi, _ = impute(X, b["medians"])
    proba = b["model"].predict_proba(Xi)
    out, tally = {}, {"答了": 0, "没把握": 0, "素材不够": 0}
    for k in range(len(X)):
        p = proba[k]
        j = int(np.argmax(p))
        slug, conf = classes[j], float(p[j])
        d = TC.decide(slug, conf)
        tally[d["档"]] = tally.get(d["档"], 0) + 1
        frame = int(round(times[k] * (fps or fps2)))
        out[frame] = {"tech": (d["tech"] or slug),
                      "cn": d["cn"],
                      "conf": round(conf, 3), "source": "classifier",
                      "sure": d["答了"],
                      # 没答时,**为什么**没答要一路带到界面:
                      # "素材不够"要引人去标缺口素材,"没把握"只是等模型变强
                      "why": d["原因"], "档": d["档"]}
    TC.log_batch(os.path.basename(angles_csv), tally)
    return out, tally


def resolve(angles_csv, frames, fps, ball_csv=None, human=None):
    """每一拍是什么技术。→ ({帧: 记录}, 说明)

    frames 是调用方(growth_metrics.stroke_table)检出的触球帧,
    **以它为准** —— 两边各自检一遍触球会得到对不上的两套拍号,
    分技术的统计就会挂到错误的拍上。

    记录里的字段:
        tech/cn   技术代号和中文名
        conf      置信度(人工标注恒为 1.0)
        source    'human' / 'classifier'
        sure      够不够格进统计。人工恒 True;模型看是否过推荐门槛。
    """
    info = {"human": 0, "model": 0, "sure": 0, "thr": None, "弃答": {}}
    got = _from_human(frames, fps, human)
    info["human"] = len(got)
    m, tally = _from_model(angles_csv, ball_csv, fps)
    info["弃答"] = tally or {}
    for f, rec in m.items():
        if f in got:            # 人工标过的拍不被模型覆盖
            continue
        # 模型给的帧号可能和 frames 差一两帧(两边取整口径不同),
        # 就近吸附到调用方的帧上,吸不上就丢掉 —— 宁可少一拍,
        # 也不要凭空造一个不在 stroke_table 里的拍号。
        if f not in frames:
            near = min(frames, key=lambda x: abs(x - f)) if len(frames) else None
            if near is None or abs(near - f) > max(1, int(0.10 * fps)):
                continue
            f = near
            if f in got:
                continue
        got[f] = rec
        info["model"] += 1
    info["sure"] = sum(1 for r in got.values() if r["sure"])
    return got, info
