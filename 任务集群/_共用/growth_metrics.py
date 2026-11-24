# -*- coding: utf-8 -*-
"""用户成长记录:从一段视频的姿态数据里算出五个可比的量。

## 为什么是这五个,以及为什么**不**用技术分类

技术分类器目前平衡准确率还是个位数(21 类里 10 类零样本,554 条标注里
346 条是反手推挡)。拿它去告诉用户"你的正手弧圈进步了",那是编的。

所以第一版只用**直接从姿态测出来**的量 —— 每一个都不需要知道
"这一拍是什么技术"就能算,而且都能对用户解释清楚:

    每分钟挥拍次数    训练密度
    腕速中位/90分位   发力水平
    胯速中位          有没有用上身体(不是只有手在动)
    挥拍间隔变异系数  节奏稳不稳
    肘角活动范围      动作幅度

## **所有速度必须按躯干长归一化**

`wrist_speed_px_s` 是**像素速度**。同一个人离镜头近,像素速度就高 ——
不归一化的话,"这周机位摆得近了"会被算成"发力进步了",
而用户看到的是"你最近状态上升",完全是假的。

这和项目里 `shot_split.swing_stats` 是同一个口径(除以躯干长),
两边的数值可以互相印证。

**但归一化只解决了一部分,别当它已经根治。** 11 个视频实测:

    躯干长(机位距离的代理)        43 ~ 349 像素,差 8 倍
    和躯干长的相关性  原始 0.43 -> 归一化后 0.33

方向对,但**残留相关仍然明显**。原因分不开:这批视频的内容本身也不同
(近景对打 vs 远景多球,动作强度本来有别),躯干长和真实差异混在一起,
用现有素材没法区分。

→ 实际影响:**同一个用户、同一个机位**的纵向比较是可靠的(机位不变,
残留项也不变);跨用户横向比较不可靠。所以成长记录只做**用户自己和
自己比**,不做排名。等有了"同一个人换机位拍同一组动作"的样本再重标定。

## 跨技术平均会制造假波动 —— 所以要记技术构成

正手弧圈的腕速本来就高于反手搓球。用户这周多拍了几段搓球,
平均腕速就掉了 —— **动作没退步,只是拍的内容变了**。

这一层解决不了(单个视频里也可能混着多种技术),但**周聚合那一层必须
把技术构成一起存下来**,构成变了就不报"水平变化"。见 `weekly_aggregate`。
"""

import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from technique_taxonomy import SLUG2CN  # noqa: E402

# 指标名 -> (给用户看的名字, 单位说明)。集中放一份,前端和总结提示词都用它,
# 免得三个地方各写一遍再改不同步。
METRIC_CN = {
    "swings_per_min": ("每分钟挥拍", "次/分钟"),
    "wrist_speed_med": ("挥拍速度(中位)", "躯干长/秒"),
    "wrist_speed_p90": ("挥拍速度(最快那些)", "躯干长/秒"),
    "hip_speed_med": ("重心移动", "躯干长/秒"),
    "rhythm_cv": ("节奏稳定性", "越小越稳"),
    "elbow_rom": ("手臂动作幅度", "度"),
    "recover_s": ("还原速度", "秒,越小越快"),
    "contact_spread": ("击球点一致", "越小越固定"),
    "repeat_sim": ("动作重复性", "越大越像"),
}


def _torso_len(cols):
    """躯干长(像素)。所有速度都除以它,好让不同机位距离的视频可比。"""
    dx = np.asarray(cols["shoulder_x"], float) - np.asarray(cols["hip_x"], float)
    dy = np.asarray(cols["shoulder_y"], float) - np.asarray(cols["hip_y"], float)
    d = np.hypot(dx, dy)
    d = d[np.isfinite(d) & (d > 1)]
    return float(np.median(d)) if len(d) >= 10 else None


def _hip_speed_series(cols, torso, fps):
    """髋中点的逐帧速度(已按躯干长归一化)。发力顺序要用它找峰值。"""
    hip = np.column_stack([np.asarray(cols["hip_x"], float),
                           np.asarray(cols["hip_y"], float)])
    v = np.linalg.norm(np.diff(hip, axis=0), axis=1) / torso * fps
    v = np.concatenate([[np.nan], v])          # 对齐长度
    v[~np.isfinite(v)] = np.nan
    v[v > 40] = np.nan                         # 跟丢跳人造出的假位移
    return v


def _smooth(v, k):
    """滑动平均。找峰值前要平滑 —— 原始速度序列锯齿很多,
    不平滑的话"峰值时刻"会落在噪声尖上,发力顺序全是随机数。"""
    k = max(3, int(k) | 1)
    x = np.asarray(v, float).copy()
    ok = np.isfinite(x)
    if ok.sum() < k:
        return x
    x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    ker = np.ones(k) / k
    return np.convolve(x, ker, mode="same")


def stroke_table(cols, contacts, fps, torso):
    """每一拍量一次,后面所有汇总都从这张表出。→ [每拍一个 dict]

    **公式只写一份。** 视频级统计和分技术统计如果各写一遍,
    改了一处忘了另一处,用户看到的"整体"和"分技术"就对不上 ——
    而且对不上的时候没人看得出是哪边算错了。

    每行的字段:
        i/frame/t       第几拍 / 触球帧 / 触球秒(分技术时要按帧对齐)
        peak            这一拍的腕速峰值(已按躯干长归一化)
        elbow_rom       这一拍窗口内肘角的活动范围
        elbow_contact   触球瞬间的肘角 —— 口径和 classify_strokes 的
                        特征 0 一致,规范性评判比的是同一个量
        recover_s       峰值后降到 30% 用了多久
        cx/cy           触球时手腕相对髋中点的位置(归一化)
        shape           速度曲线形状(去均值),比"动作重复性"用
    """
    raw = np.asarray(cols["wrist_speed_px_s"], float)
    el = np.asarray(cols["elbow_interior_deg"], float)
    hx = np.asarray(cols["hip_x"], float)
    hy = np.asarray(cols["hip_y"], float)
    # 手腕坐标不是每份角度表都有(老版本的产出就没有)。缺了只影响
    # "击球点一致"这一个指标,**不能因此把整段视频判成没数据** ——
    # 其余五个指标照样算得出来。
    wx = np.asarray(cols["wrist_x"], float) if "wrist_x" in cols else None
    wy = np.asarray(cols["wrist_y"], float) if "wrist_y" in cols else None
    n = len(raw)
    ws = _smooth(raw / torso, max(3, fps * 0.10))
    hw = max(3, int(0.30 * fps))      # 运动学窗口:触球前后各 0.3 秒
    pw = max(2, int(0.25 * fps))      # 峰值/肘角窗口

    rows = []
    for i, c in enumerate(contacts):
        c = int(c)
        r = {"i": i, "frame": c, "t": round(c / fps, 3),
             "peak": None, "elbow_rom": None, "elbow_contact": None,
             "recover_s": None, "cx": None, "cy": None, "shape": None}

        a, b = max(0, c - pw), min(n, c + pw + 1)
        seg = raw[a:b]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            r["peak"] = float(seg.max()) / torso
        seg_e = el[a:b]
        seg_e = seg_e[np.isfinite(seg_e)]
        if len(seg_e) >= 4:
            r["elbow_rom"] = float(seg_e.max() - seg_e.min())
        seg_c = el[max(0, c - 2):c + 3]
        seg_c = seg_c[np.isfinite(seg_c)]
        if len(seg_c):
            r["elbow_contact"] = float(seg_c.mean())

        # 还原速度:腕速峰值之后,降到峰值 30% 以下用多久
        a2, b2 = max(0, c - hw), min(n, c + 2 * hw + 1)
        s2 = ws[a2:b2]
        if len(s2) >= 8 and np.isfinite(s2).any():
            pk = int(np.nanargmax(s2))
            after = s2[pk:]
            idx = np.flatnonzero(np.isfinite(after) & (after < 0.30 * s2[pk]))
            if len(idx):
                r["recover_s"] = float(idx[0] / fps)

        # 击球点:触球时手腕相对髋中点的位置
        if c < n and wx is not None and wy is not None:
            dx, dy = wx[c] - hx[c], wy[c] - hy[c]
            if np.isfinite(dx) and np.isfinite(dy):
                r["cx"], r["cy"] = float(dx / torso), float(dy / torso)

        # 速度曲线形状。窗口伸出视频边界的拍给不出完整形状,留 None,
        # **不要补零** —— 补出来的平段会让相关系数虚高。
        a3, b3 = c - hw, c + hw + 1
        if a3 >= 0 and b3 <= n:
            sg = ws[a3:b3]
            if np.isfinite(sg).all():
                r["shape"] = sg - sg.mean()
        rows.append(r)
    return rows


def _agg(rows):
    """一组拍 → 指标。视频级传全表,技术级传该技术的子集。

    每个指标各有各的最少拍数。**算不出来的键就不出现,不要填 0** ——
    0 会被当成"表现很差"参与后面的周平均。
    """
    out = {}
    peaks = [r["peak"] for r in rows if r["peak"] is not None]
    if len(peaks) >= 3:
        out["wrist_speed_med"] = round(float(np.median(peaks)), 3)
        out["wrist_speed_p90"] = round(float(np.percentile(peaks, 90)), 3)
    roms = [r["elbow_rom"] for r in rows if r["elbow_rom"] is not None]
    if len(roms) >= 3:
        out["elbow_rom"] = round(float(np.median(roms)), 1)
    recs = [r["recover_s"] for r in rows if r["recover_s"] is not None]
    if len(recs) >= 3:
        out["recover_s"] = round(float(np.median(recs)), 3)
    pts = [(r["cx"], r["cy"]) for r in rows if r["cx"] is not None]
    if len(pts) >= 4:
        p = np.array(pts, float)
        out["contact_spread"] = round(
            float(np.median(np.linalg.norm(p - p.mean(0), axis=1))), 3)

    # "相邻两拍"必须在**视频里也相邻**(拍号差 1)。
    # 分技术之后这条尤其要紧:同一技术的两拍中间可能隔着好几拍别的技术,
    # 把它们当"相邻"去比节奏和重复性,量到的是别的东西。
    idx = {r["i"]: r for r in rows}
    sims, gaps = [], []
    for r in rows:
        nxt = idx.get(r["i"] + 1)
        if nxt is None:
            continue
        g = nxt["t"] - r["t"]
        if 0.1 < g < 10:
            gaps.append(g)
        u, v = r["shape"], nxt["shape"]
        if u is None or v is None or len(u) != len(v):
            continue
        d = np.linalg.norm(u) * np.linalg.norm(v)
        if d > 1e-9:
            sims.append(float(np.dot(u, v) / d))
    if len(sims) >= 3:
        out["repeat_sim"] = round(float(np.median(sims)), 3)
    if len(gaps) >= 3 and np.mean(gaps) > 0:
        out["rhythm_cv"] = round(float(np.std(gaps) / np.mean(gaps)), 3)
    return out


# 发力顺序(胯先动还是手先动)—— **已彻底放弃,不要再试。**
#
# 乒乓球发力是腿->腰->手的链条,胯的速度峰值应该早于手腕峰值,
# 只有手在动 = 没用上身体。想法没问题,是**测不到**。
#
# 第一轮 165 个视频 1458 拍,用髋中点平移测,扫了 5 档平滑
# (0/0.03/0.06/0.10/0.15 秒):正值占比 50/51/51/50/50%,绝对值中位恒为
# 0.133 秒 —— 和平滑强度无关,说明是随机数。判断是"测错对象":
# 转体时髋中点几乎不动,是左右髋点在绕轴转,平移速度找不到转体峰值。
#
# 第二轮从 *_keypoints.npz 取左右髋/左右肩坐标,换四个物理上更对的量,
# 60 个视频 2084 拍:
#
#     髋线角速度       正值占比 46%   中位 0.000
#     髋线长变化率     正值占比 48%   中位 0.000
#     肩线角速度       正值占比 43%   中位 0.000
#     X-factor(肩-髋)  正值占比 43%   中位 0.000
#
# 四个**全部低于 50%** —— 不但没有"胯先动",反而略偏"手先动"。
# 加上第一轮,五个测量对象全军覆没。
#
# 根因是**时间分辨率不够**:真实动力链时差 30~80 毫秒,30fps 下才 1~2 帧,
# 而姿态估计本身的关键点抖动就有 1~2 帧量级 —— 信号淹在测量噪声里。
# 这和单目 3D 提升失败是同一类物理限制,换测量对象救不了,
# 要么上高帧率摄像,要么上 IMU。


def kinematics(cols, contacts, fps, torso):
    """三个不依赖技术分类的运动学量。→ {} 里放算得出来的那些

    **这三个都不需要知道"这一拍是什么技术"** —— 分技术的评价另有一套
    (见 by_technique),那套受分类器表态率限制,常常给不出结果;
    这三个任何视频都算得出来,是成长记录的底盘。

      还原速度    击球后多久回到低速(准备下一板)。慢 = 跟不上节奏。
      击球点一致  每次触球时手腕相对髋部的位置有多散。散 = 击球点不固定。
      动作重复性  相邻两拍的**速度曲线形状**有多像。多球训练里应该很像。

    动作重复性的第一版比的是 x/y 轨迹,实测 25 分位是 -0.319 ——
    **四分之一的样本负相关**,那是噪声不是动作差异。1100+ 对相邻拍上比过:

        比 x/y 轨迹(不滑动)   中位 0.677  25分位 -0.319  >0.5 占 57%
        比 x/y 轨迹(滑动对齐) 中位 0.778  25分位 -0.035  >0.5 占 62%
        **比速度曲线形状**    中位 0.773  25分位  0.569  >0.5 占 80%

    速度是**标量**,不受左右手、身体朝向、机位左右翻转的影响;
    而 x/y 轨迹换个方向打就整个反过来,相关系数直接变负 —— 动作其实一样。
    """
    if len(contacts) < 3 or len(cols["wrist_speed_px_s"]) < 30:
        return {}
    a = _agg(stroke_table(cols, contacts, fps, torso))
    return {k: a[k] for k in ("recover_s", "contact_spread", "repeat_sim")
            if k in a}


def video_metrics(work_dir):
    """→ {指标: 值} 或 None(数据不全)。

    只读已经算好的 `*_angles.csv`,不重跑姿态 —— 那是 worker 的活,
    这里做的是**汇总**,必须便宜到能随时重算。
    """
    r = video_report(work_dir)
    return r["metrics"] if r else None


def _prepare(work_dir):
    """读角度表,备好后面都要用的东西。→ (cols, fps, torso, contacts, dur_s, csv路径)
    或 None(数据不全/太短/几乎没挥拍)。
    """
    import stroke_features as SF

    ac = glob.glob(os.path.join(work_dir or "", "*_angles.csv"))
    if not ac:
        return None
    cols = SF.read_angle_csv(ac[0])
    need = ("wrist_speed_px_s", "elbow_interior_deg",
            "shoulder_x", "shoulder_y", "hip_x", "hip_y")
    if any(k not in cols for k in need):
        return None
    fps = SF.infer_fps(cols)
    if not fps or fps < 5:
        return None
    torso = _torso_len(cols)
    if not torso:
        return None
    speed = np.asarray(cols["wrist_speed_px_s"], float)
    contacts = SF.find_contacts(speed, fps)
    dur_s = len(speed) / fps
    if dur_s < 5 or len(contacts) < 3:
        # 太短或几乎没挥拍:这段视频给不出有意义的统计,
        # **返回 None 而不是返回 0** —— 0 会被当成"表现很差"参与平均。
        return None
    return cols, fps, torso, contacts, dur_s, ac[0]


def video_report(work_dir, human=None, ball_csv=None, view=None):
    """一个视频的全部成长数据。→ {'metrics':…, 'techniques':…, 'tech_info':…}
    或 None(数据不全)。

    `metrics`    整段的统计,不分技术 —— 任何视频都算得出来,是底盘。
    `techniques` 分技术的统计,**常常是空的**(见 tech_info)。

    human: [(t_sec, 技术中文名)],工作人员在标注台标的。有它就用它,
           模型只补没标过的拍 —— 人工是真值,模型跨视频准确率才 69%。
    view:  机位(侧面/后方/…),来自 videos.view_hint。**规范性评判必须要它**,
           缺了就不判(见 _form_check:机位比技术更能解释触球肘角)。
    """
    prep = _prepare(work_dir)
    if not prep:
        return None
    cols, fps, torso, contacts, dur_s, angles_csv = prep

    rows = stroke_table(cols, contacts, fps, torso)
    m = _agg(rows)
    if "wrist_speed_med" not in m:
        return None          # 连峰值都凑不够 3 拍,这段没有可汇总的东西

    # 重心移动:髋中点的逐帧位移(归一化)。这个量不是"每拍一个",
    # 是整段连续算的,所以不进 stroke_table。
    hip = np.column_stack([np.asarray(cols["hip_x"], float),
                           np.asarray(cols["hip_y"], float)])
    hd = np.linalg.norm(np.diff(hip, axis=0), axis=1) / torso * fps
    hd = hd[np.isfinite(hd)]
    hd = hd[hd < 40]          # 跟丢跳人会造出巨大假位移,掐掉
    m["hip_speed_med"] = (round(float(np.median(hd)), 3)
                          if len(hd) >= 10 else None)
    m["swings_per_min"] = round(len(contacts) * 60.0 / dur_s, 2)
    m["_n_swings"] = len(contacts)
    m["_dur_s"] = round(dur_s, 1)
    for k in ("hip_speed_med", "rhythm_cv", "elbow_rom"):
        m.setdefault(k, None)

    techs, info = by_technique(rows, angles_csv, fps, human, ball_csv, view)
    return {"metrics": m, "techniques": techs, "tech_info": info}


# 分技术统计的最少拍数。低于这个数的技术**列出来但不给指标** ——
# 3 拍的中位数不叫中位数,给了用户就会当成"我的正手拉球水平",
# 而它可能只是三次失误。
MIN_TECH_STROKES = 5

# 分技术卡片上显示哪些指标。**没有 swings_per_min 和 hip_speed_med** ——
# 那两个是整段的量(每分钟多少拍、重心移动多少),拆到单个技术上没有意义:
# "正手弧圈每分钟 12 拍"说的是这段视频里正手占比多少,不是这个技术的水平。
TECH_METRICS = ["wrist_speed_med", "elbow_rom", "recover_s",
                "contact_spread", "repeat_sim", "rhythm_cv"]
TECH_COLS_ORDER = TECH_METRICS      # 数据库列名和这里同名,顺序也一致


def _form_check(slug, elbows, view=None):
    """规范性:触球肘角和该技术基准比。→ {…}(不判时带 reason)

    ## 没有机位信息就**不判**,这不是保守,是这个量测不了

    实测(48 个有人工标注的视频,文件名里带机位):

        同一技术换机位   反手推挡  后方 34.6  前侧 47.7  正侧 119.0  差 84.4 度
                         正手攻球  后方 35.5  前侧 94.6              差 59.2 度
        同一机位换技术   后方      反手推挡 34.6  正手攻球 35.5      差 0.8 度
                         前侧      反手推挡 47.7  正手攻球 94.6      差 46.9 度

    **机位比技术更能解释这个角度。** 后方机位下正手和反手只差 0.8 度 ——
    这个量在那个机位上根本分不出技术;而同一个反手推挡换机位能差 84 度。
    不知道机位就去比基准,判出来的"偏屈 78 度"量到的是摄像机摆在哪,
    和用户的动作没关系。(video 6 就是这么被判的:后方机位的正手攻球,
    对上"未标视角"的基准,凭空得到 -78.2 度。)

    这和"像素速度不归一化"是同一类错:把拍摄条件当成水平变化报给用户。

    `videos.view_hint` 目前全库 222 条**都是 None**,所以这一项现在一律
    不判,界面照实说"还不能判,需要知道机位"。等机位标上了自动就有了 ——
    这里不用改。
    """
    if not elbows or len(elbows) < 3:
        return {"reason": "拍数太少"}
    if not view:
        return {"reason": "需要知道机位视角"}
    try:
        import classify_strokes as CS
    except Exception:
        return {"reason": "评判模块不可用"}
    # **必须传 view**:load_baseline(tech, None) 会去自动挑一个视角的基准,
    # 那正是上面说的坑。指定了 view 而该视角没基准时它返回 None,不判,对的。
    b = CS.load_baseline(slug, view)
    if not b:
        return {"reason": "这个技术在 %s 机位还没有可用基准" % view}
    mean, std, n_b, desc = b
    med = float(np.median(elbows))
    dev = med - mean
    tol = CS.effective_tol(std)
    return {"elbow_med": round(med, 1), "baseline": round(float(mean), 1),
            "dev": round(dev, 1), "tol": round(float(tol), 1),
            "n_baseline": int(n_b), "src": desc,
            # 容差跟着基准的离散度走,不是固定 15 度 —— 基准本身 σ=18 度时,
            # 17 度的偏差还在正常波动里,判成"缺陷"是冤枉人。
            "ok": bool(abs(dev) <= tol),
            "dir": "偏屈" if dev < 0 else "偏伸"}


def _form_stability(elbows):
    """动作稳定性:这一段里同一技术的触球肘角有多稳。→ 度 或 None

    **这个量不需要知道机位** —— 一段视频里机位是固定的,所以段内的离散度
    量的是"你每次触球的手臂形态一不一致",不是摄像机摆在哪。
    这是在没有机位标注之前唯一能诚实给出的"动作规范"类信息:
    比不了"标不标准",但比得了"稳不稳定"。

    注意它只在**同一段视频内**可比;跨机位比大小仍然不可靠
    (不同机位对同一个角度范围的压缩程度不同)。
    """
    if not elbows or len(elbows) < 4:
        return None
    return round(float(np.std(np.asarray(elbows, float))), 1)


def by_technique(rows, angles_csv, fps, human=None, ball_csv=None, view=None):
    """按技术分组汇总。→ ({slug: {…}}, {统计说明})

    **只采纳"靠得住"的拍**:人工标注,或模型过了它自己的推荐门槛。
    不要为了让卡片长出来而放宽门槛 —— 不设门槛时 94% 的拍会被判成
    同一个类(反手推挡,训练集里 350/582 是它),每个用户都会看到
    "你练的是反手推挡",不管他练的是什么。详见 stroke_technique 的模块说明。
    """
    import stroke_technique as ST

    frames = [r["frame"] for r in rows]
    try:
        labels, info = ST.resolve(angles_csv, frames, fps,
                                  ball_csv=ball_csv, human=human)
    except Exception:
        labels, info = {}, {"human": 0, "model": 0, "sure": 0, "thr": None}

    groups = {}
    for r in rows:
        lb = labels.get(r["frame"])
        if not lb or not lb["sure"]:
            continue
        groups.setdefault(lb["tech"], []).append((r, lb))

    out, thin = {}, {}
    for slug, items in groups.items():
        sub = [r for r, _ in items]
        cn = items[0][1]["cn"]
        if len(sub) < MIN_TECH_STROKES:
            thin[slug] = {"cn": cn, "n": len(sub)}
            continue
        srcs = {lb["source"] for _, lb in items}
        d = _agg(sub)
        d["_cn"] = cn
        d["_n"] = len(sub)
        d["_source"] = srcs.pop() if len(srcs) == 1 else "mixed"
        d["_conf"] = round(float(np.mean([lb["conf"] for _, lb in items])), 3)
        elbows = [r["elbow_contact"] for r in sub if r["elbow_contact"] is not None]
        d["_form"] = _form_check(slug, elbows, view)
        d["_form_sd"] = _form_stability(elbows)
        out[slug] = d

    info = dict(info)
    info["n_strokes"] = len(rows)
    info["n_used"] = sum(d["_n"] for d in out.values())
    info["thin"] = thin
    return out, info


# 雷达图的五个轴。**不是六个** —— 腕速中位和腕速90分位实测相关 0.83
# (165 个视频),放两个等于把"发力"这一项画两遍,形状凭空鼓出一块。
# 其余五项两两相关都在 0.60 以下,可以共存。
#
# 每项配 (显示名, 是否越小越好, 一句人话)。
# **"越小越好"必须标出来**:节奏变异系数是越小越稳,不翻转的话
# 雷达图"越靠外越好"的直觉会完全读反。
RADAR = [
    ("wrist_speed_med", "发力", False, "手挥得多快 —— 力量测不到,这是最接近的代理量"),
    ("hip_speed_med", "用身体", False, "有没有靠腰腿发力,不是只有手在动"),
    ("elbow_rom", "动作幅度", False, "手臂展开的范围"),
    ("rhythm_cv", "节奏稳", True, "每一拍之间的间隔齐不齐"),
    ("swings_per_min", "练习密度", False, "单位时间打了多少拍"),
]

_REF_CACHE = [None]


def reference():
    """参照分布(各指标的分位数)。→ {指标: {p10..p90}} 或 {}

    来自 165 个已分析视频。**它是"素材分布"不是"水平基准"** ——
    界面上必须说成"在已有素材中的位置",不能说成"你的水平"。
    跨用户比较不可靠:实测归一化只把机位距离的影响从 0.43 降到 0.33。
    """
    if _REF_CACHE[0] is None:
        import json
        fp = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "growth_reference.json")
        try:
            with open(fp, encoding="utf-8") as f:
                _REF_CACHE[0] = json.load(f)
        except Exception:
            _REF_CACHE[0] = {}
    return _REF_CACHE[0]


def to_score(key, value):
    """把一个指标折成 0~100 分。→ 分数 或 None

    ## 分数就是百分位:60 分 = 比平台素材里 60% 的片段好

    第一版是 p10~p90 之间**线性**缩放。看着合理,实际会骗人 ——
    这几个指标的分布都右偏,比如还原速度 p10 0.167 / p50 0.216 / p90 0.366,
    中位数离 p10 比离 p90 近得多,于是**一个不好不坏的用户在这一项上得 75 分**。
    雷达图上就鼓出一大块,用户以为自己这项很强。

    改成按五个分位点(p10/p25/p50/p75/p90)分段插值:中位数正好 50 分,
    分数可以直接读成"超过百分之多少的素材"。两端各按最近一段的斜率外推,
    好让特别快/特别慢的人不会一起挤在 10 分和 90 分上。

    **越小越好的项在这里翻转**,让"靠外 = 更好"在整张图上一致。
    """
    ref = reference().get(key)
    if not ref or value is None:
        return None
    xs = [ref[k] for k in ("p10", "p25", "p50", "p75", "p90")]
    ys = [10.0, 25.0, 50.0, 75.0, 90.0]
    if not all(b > a for a, b in zip(xs, xs[1:])):
        return None          # 分位点没有严格递增说明这个指标的素材太集中
    # 两端补一个外推点,不然超出 p90 的值全被压成 90 分,
    # "很快"和"极快"看起来一样。
    xs = [xs[0] - (xs[1] - xs[0])] + xs + [xs[-1] + (xs[-1] - xs[-2])]
    ys = [0.0] + ys + [100.0]
    s = float(np.interp(float(value), xs, ys))
    if SMALLER_BETTER.get(key, False):
        s = 100.0 - s
    return round(max(0.0, min(100.0, s)), 1)


# 分技术卡片上的六条。和雷达图的五个轴**故意不一样**:
# 每分钟挥拍、重心移动是整段的量,拆到单个技术上没有意义
# ("正手弧圈每分钟 12 拍"说的是这段视频里正手占多少,不是这个技术的水平);
# 反过来,还原速度/击球点/重复性分技术看才有意义 ——
# 搓球和拉球的还原时间本来就不一样,混在一起平均等于两个都没说。
TECH_AXES = [
    ("wrist_speed_med", "发力", False, "手挥得多快 —— 力量测不到,这是最接近的代理量"),
    ("elbow_rom", "动作幅度", False, "手臂展开的范围"),
    ("recover_s", "还原快", True, "打完多久回到低速,准备下一板"),
    ("contact_spread", "击球点固定", True, "每次触球的位置散不散"),
    ("repeat_sim", "动作重复性", False, "相邻两拍的发力曲线像不像"),
    ("rhythm_cv", "节奏稳", True, "每一拍之间的间隔齐不齐"),
]

# "越小越好"的总表。**必须只有一份** —— 雷达图和分技术卡片各维护一份的话,
# 同一个指标在两处一处翻转一处不翻转,用户会看到自相矛盾的两张图,
# 而且两边都"看起来对"。
SMALLER_BETTER = {k: sb for k, _, sb, _ in RADAR}
SMALLER_BETTER.update({k: sb for k, _, sb, _ in TECH_AXES})


def technique_summary(rows):
    """某个用户所有视频的分技术行 → 每个技术一张卡。

    rows: growth_technique 表里的行。
    → [{tech, cn, n_strokes, n_videos, source, conf, axes, form_sd, form_note, weeks}]
      按拍数从多到少排 —— 先给用户看他练得最多的那个。

    **按拍数加权平均,不是按视频平均。** 一个 80 拍的视频和一个 6 拍的视频
    对"这个技术什么水平"的证据量差一个数量级,等权平均等于让那 6 拍
    和 80 拍说一样多的话。

    **全时段合并,不分周。** 分技术的数据本来就稀疏(模型只在有把握时表态),
    再按周切开每格只剩一两拍,画出来的"趋势"全是噪声。
    等数据够了再分周 —— 那时这个函数加个参数就行,存的是逐视频的行。
    """
    by = {}
    for r in rows:
        r = dict(r)
        t = r.get("technique")
        n = int(r.get("n_strokes") or 0)
        if not t or n <= 0:
            continue
        b = by.setdefault(t, {"n": 0, "vids": 0, "srcs": set(), "weeks": {},
                              "conf": [], "vals": {}, "sd": [], "notes": []})
        b["n"] += n
        b["vids"] += 1
        b["srcs"].add(r.get("source") or "?")
        wk = r.get("week")
        if wk:
            b["weeks"][wk] = b["weeks"].get(wk, 0) + n
        if r.get("conf_mean") is not None:
            b["conf"].append((float(r["conf_mean"]), n))
        for k in TECH_COLS_ORDER:
            v = r.get(k)
            if v is not None:
                b["vals"].setdefault(k, []).append((float(v), n))
        if r.get("form_sd") is not None:
            b["sd"].append((float(r["form_sd"]), n))
        if r.get("form_note"):
            b["notes"].append(r["form_note"])

    def wmean(pairs):
        if not pairs:
            return None
        v = np.array([p[0] for p in pairs], float)
        w = np.array([p[1] for p in pairs], float)
        return float((v * w).sum() / w.sum()) if w.sum() > 0 else None

    out = []
    for t, b in by.items():
        axes = []
        for key, name, sb, hint in TECH_AXES:
            v = wmean(b["vals"].get(key))
            axes.append({"key": key, "name": name, "hint": hint,
                         "smaller_better": sb,
                         "raw": None if v is None else round(v, 3),
                         "score": to_score(key, v)})
        srcs = b["srcs"] - {"?"}
        out.append({
            "tech": t, "cn": SLUG2CN.get(t, t),
            "n_strokes": b["n"], "n_videos": b["vids"],
            "source": (srcs.pop() if len(srcs) == 1 else "mixed") if srcs else "?",
            "conf": (round(wmean(b["conf"]), 3) if b["conf"] else None),
            "axes": axes,
            "form_sd": (round(wmean(b["sd"]), 1) if b["sd"] else None),
            # 判不了规范性的原因照实带上来,界面上要说,不能静静地没有这一项
            "form_note": (max(set(b["notes"]), key=b["notes"].count)
                          if b["notes"] else None),
            "weeks": b["weeks"],
        })
    out.sort(key=lambda d: -d["n_strokes"])
    return out


def radar(week_bucket):
    """一周的数据 → 雷达图用的五个轴。→ [{key,名字,分数,原值,说明}]"""
    out = []
    for key, name, smaller_better, hint in RADAR:
        v = week_bucket.get(key)
        out.append({"key": key, "name": name, "score": to_score(key, v),
                    "raw": v, "hint": hint,
                    "smaller_better": smaller_better})
    return out


def week_key(ts):
    """把上传时间归到"周"。→ 'YYYY-Www'(ISO 周),用户已确认一周一个点。

    用 ISO 周而不是"最近7天":ISO 周的边界固定,同一段数据不管什么时候
    重算都落在同一个桶里。"最近7天"每天算出来的分组都不一样,
    昨天的结论今天就复现不出来。
    """
    import datetime as dt
    if isinstance(ts, str):
        ts = ts.strip().replace("T", " ")[:19]
        for f in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                ts = dt.datetime.strptime(ts, f)
                break
            except ValueError:
                continue
        if isinstance(ts, str):
            return None
    y, w, _ = ts.isocalendar()
    return "%04d-W%02d" % (y, w)


def weekly_aggregate(rows):
    """把逐视频指标按周汇总。rows: [{'week':..., 'metrics':{...}, 'techs':{...}}]

    → {周: {指标: 均值, '_n': 视频数, '_swings': 总拍数, '_techs': {技术: 条数}}}

    **两件事必须一起存下来,否则这个时间线会骗人:**

      `_n`     这周有几个视频。1 个视频的均值和 10 个的可信度天差地别,
               n 太小时前端不画趋势,只显示"数据不足"。
      `_techs` 这周的技术构成。正手弧圈的腕速本就高于反手搓球,
               构成一变平均值就变 —— **那不是水平变化**。
               构成变了就不能报"最近有波动"。
    """
    out = {}
    for r in rows:
        wk = r.get("week")
        m = r.get("metrics") or {}
        if not wk or not m:
            continue
        b = out.setdefault(wk, {"_vals": {}, "_n": 0, "_swings": 0, "_techs": {}})
        b["_n"] += 1
        # 拍数在两个来源里叫法不同:video_metrics() 返回 '_n_swings',
        # 而从 growth_metrics 表读出来的行是列名 'n_swings'。
        # 两个都认 —— 只认一个的话,从数据库读的路径会静默算出"拍数 0",
        # 而其他字段都正常,很难发现。
        b["_swings"] += int(m.get("_n_swings") or m.get("n_swings") or 0)
        for k in METRIC_CN:
            v = m.get(k)
            if v is not None:
                b["_vals"].setdefault(k, []).append(float(v))
        for t, c in (r.get("techs") or {}).items():
            b["_techs"][t] = b["_techs"].get(t, 0) + int(c)
    for wk, b in out.items():
        vals = b.pop("_vals")
        for k, arr in vals.items():
            b[k] = round(float(np.mean(arr)), 3)
    return out
