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


def kinematics(cols, contacts, fps, torso):
    """四个不依赖技术分类的指标。→ {} 里放算得出来的那些

    **这四个都不需要知道"这一拍是什么技术"** —— 分类器现在平衡准确率
    只有 61.7%(正手/反手二分类,21 类更差),依赖它的指标都会带着
    4/10 的错误率。这四个是直接从运动学量出来的,不经过分类。

      发力顺序    胯先动还是手先动。乒乓球发力是腿->腰->手的链条,
                  胯的速度峰值应该**早于**手腕峰值。只有手在动 = 没用上身体。
      还原速度    击球后多久回到低速(准备下一板)。慢 = 跟不上节奏。
      击球点一致  每次触球时手腕相对髋部的位置有多散。散 = 击球点不固定。
      动作重复性  相邻两拍的手腕轨迹有多像。多球训练里应该很像。
    """
    out = {}
    n = len(cols["wrist_speed_px_s"])
    if len(contacts) < 3 or n < 30:
        return out
    ws = _smooth(np.asarray(cols["wrist_speed_px_s"], float) / torso,
                 max(3, fps * 0.10))
    hs = _smooth(_hip_speed_series(cols, torso, fps), max(3, fps * 0.10))
    hw = max(3, int(0.30 * fps))          # 触球前后各 0.3 秒

    # 1) 发力顺序 —— **已停用,实测是噪声。**
    #
    # 165 个视频、1458 拍,扫了 5 档平滑强度(0 / 0.03 / 0.06 / 0.10 / 0.15 秒):
    #
    #     正值占比    50% 51% 51% 50% 50%     <- 胯先动/手先动各一半,抛硬币
    #     绝对值中位  全部 0.133 秒            <- 和平滑无关,说明是随机的
    #
    # 不是平滑抹平了效应,是**这个测法抓不到动力链**。
    # 根因:hip_x/hip_y 是髋中点的**平移**,而动力链靠的是**转胯** ——
    # 转体时髋中点几乎不动,是左右髋点在绕轴转。用平移速度找不到转体峰值。
    #
    # **换了四个测量对象仍然是噪声,这条已彻底放弃,不要再试。**
    # 从 *_keypoints.npz 取左右髋/左右肩坐标,60 个视频 2084 拍:
    #
    #     髋线角速度      正值占比 46%   中位 0.000
    #     髋线长变化率    正值占比 48%   中位 0.000
    #     肩线角速度      正值占比 43%   中位 0.000
    #     X-factor(肩-髋) 正值占比 43%   中位 0.000
    #
    # 四个全部低于 50% —— 不但没有"胯先动",反而略偏"手先动"。
    #
    # 根因是**时间分辨率不够**:真实动力链时差 30~80 毫秒,30fps 下才 1~2 帧,
    # 而姿态估计本身的关键点抖动就有 1~2 帧量级 —— 信号淹在测量噪声里。
    # 这和单目 3D 提升失败是同一类限制,换测量对象救不了,
    # 要么上高帧率摄像,要么上 IMU。
    lags = []
    if False:      # 停用,保留代码以便接上左右髋坐标后复活
        for c in contacts:
            a, b = max(0, c - hw), min(n, c + hw + 1)
            if b - a < 8:
                continue
            w_seg, h_seg = ws[a:b], hs[a:b]
            if not np.isfinite(w_seg).any() or not np.isfinite(h_seg).any():
                continue
            lag = (int(np.nanargmax(w_seg)) - int(np.nanargmax(h_seg))) / fps
            if abs(lag) < 0.6:
                lags.append(lag)
        if len(lags) >= 3:
            out["chain_lag"] = round(float(np.median(lags)), 3)

    # 2) 还原速度:腕速峰值之后,降到峰值 30% 以下用多久
    recs = []
    for c in contacts:
        a, b = max(0, c - hw), min(n, c + 2 * hw + 1)
        seg = ws[a:b]
        if len(seg) < 8 or not np.isfinite(seg).any():
            continue
        pk = int(np.nanargmax(seg))
        thr = 0.30 * seg[pk]
        after = seg[pk:]
        idx = np.flatnonzero(np.isfinite(after) & (after < thr))
        if len(idx):
            recs.append(idx[0] / fps)
    if len(recs) >= 3:
        out["recover_s"] = round(float(np.median(recs)), 3)

    # 3) 击球点一致性:触球时手腕相对髋中点的位置,取散布(越小越一致)
    wx = np.asarray(cols["wrist_x"], float); wy = np.asarray(cols["wrist_y"], float)
    hx = np.asarray(cols["hip_x"], float); hy = np.asarray(cols["hip_y"], float)
    pts = []
    for c in contacts:
        if c >= n:
            continue
        dx, dy = wx[c] - hx[c], wy[c] - hy[c]
        if np.isfinite(dx) and np.isfinite(dy):
            pts.append((dx / torso, dy / torso))
    if len(pts) >= 4:
        p = np.array(pts)
        # 到重心的平均距离 —— 比分别看 x/y 的标准差更直观
        out["contact_spread"] = round(
            float(np.median(np.linalg.norm(p - p.mean(0), axis=1))), 3)

    # 4) 动作重复性:相邻两拍的**速度曲线形状**有多像。
    #
    # 第一版比的是 x/y 轨迹,实测四分位数是 -0.319 —— **四分之一的样本
    # 负相关**,那是噪声不是动作差异。三种做法在 1100+ 对相邻拍上比过:
    #
    #     比 x/y 轨迹(不滑动)   中位 0.677  25分位 -0.319  >0.5 占 57%
    #     比 x/y 轨迹(滑动对齐) 中位 0.778  25分位 -0.035  >0.5 占 62%
    #     **比速度曲线形状**    中位 0.773  25分位  0.569  >0.5 占 80%
    #
    # 速度是**标量**,不受左右手、身体朝向、机位左右翻转的影响;
    # 而 x/y 轨迹换个方向打就整个反过来,相关系数直接变负 ——
    # 动作其实一模一样。所以比速度形状。
    segs = []
    for c in contacts:
        a, b = c - hw, c + hw + 1
        if a < 0 or b > n:
            continue
        seg = ws[a:b]
        if np.isfinite(seg).all():
            segs.append(seg - seg.mean())
    sims = []
    for i in range(len(segs) - 1):
        u, v = segs[i], segs[i + 1]
        if len(u) != len(v):
            continue
        d = np.linalg.norm(u) * np.linalg.norm(v)
        if d > 1e-9:
            sims.append(float(np.dot(u, v) / d))
    if len(sims) >= 3:
        out["repeat_sim"] = round(float(np.median(sims)), 3)
    return out


def video_metrics(work_dir):
    """→ {指标: 值} 或 None(数据不全)。

    只读已经算好的 `*_angles.csv`,不重跑姿态 —— 那是 worker 的活,
    这里做的是**汇总**,必须便宜到能随时重算。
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

    # 1) 训练密度
    swings_per_min = len(contacts) * 60.0 / dur_s

    # 2) 发力:每一拍的速度峰值(已归一化),取中位和 90 分位
    hw = max(2, int(0.25 * fps))
    peaks = []
    for c in contacts:
        a, b = max(0, c - hw), min(len(speed), c + hw + 1)
        seg = speed[a:b]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            peaks.append(float(seg.max()) / torso)
    if len(peaks) < 3:
        return None

    # 3) 重心移动:髋中点的逐帧位移(归一化)
    hip = np.column_stack([np.asarray(cols["hip_x"], float),
                           np.asarray(cols["hip_y"], float)])
    hd = np.linalg.norm(np.diff(hip, axis=0), axis=1) / torso * fps
    hd = hd[np.isfinite(hd)]
    hd = hd[hd < 40]          # 跟丢跳人会造出巨大假位移,掐掉
    hip_med = float(np.median(hd)) if len(hd) >= 10 else float("nan")

    # 4) 节奏:相邻挥拍间隔的变异系数(标准差/均值),越小越稳
    gaps = np.diff(np.asarray(contacts, float)) / fps
    gaps = gaps[(gaps > 0.1) & (gaps < 10)]
    rhythm_cv = (float(np.std(gaps) / np.mean(gaps))
                 if len(gaps) >= 3 and np.mean(gaps) > 0 else float("nan"))

    # 5) 动作幅度:每一拍窗口内肘角的活动范围,取中位
    el = np.asarray(cols["elbow_interior_deg"], float)
    roms = []
    for c in contacts:
        a, b = max(0, c - hw), min(len(el), c + hw + 1)
        seg = el[a:b]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= 4:
            roms.append(float(seg.max() - seg.min()))
    elbow_rom = float(np.median(roms)) if len(roms) >= 3 else float("nan")

    out = {
        "swings_per_min": round(swings_per_min, 2),
        "wrist_speed_med": round(float(np.median(peaks)), 3),
        "wrist_speed_p90": round(float(np.percentile(peaks, 90)), 3),
        "hip_speed_med": round(hip_med, 3) if np.isfinite(hip_med) else None,
        "rhythm_cv": round(rhythm_cv, 3) if np.isfinite(rhythm_cv) else None,
        "elbow_rom": round(elbow_rom, 1) if np.isfinite(elbow_rom) else None,
        "_n_swings": len(contacts),
        "_dur_s": round(dur_s, 1),
    }
    # 四个不依赖技术分类的运动学量。算不出来的键就不出现,
    # **不要填 0** —— 0 会被当成"表现很差"参与平均。
    out.update(kinematics(cols, contacts, fps, torso))
    return out


# 雷达图的五个轴。**不是六个** —— 腕速中位和腕速90分位实测相关 0.83
# (165 个视频),放两个等于把"发力"这一项画两遍,形状凭空鼓出一块。
# 其余五项两两相关都在 0.60 以下,可以共存。
#
# 每项配 (显示名, 是否越小越好, 一句人话)。
# **"越小越好"必须标出来**:节奏变异系数是越小越稳,不翻转的话
# 雷达图"越靠外越好"的直觉会完全读反。
RADAR = [
    ("wrist_speed_med", "发力", False, "挥拍时手的速度"),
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
    """把一个指标折成 0~100。→ 分数 或 None

    用分位数做刻度而不是 min-max:min-max 会被一两个极端值压扁
    (腕速 90 分位 12.29 而中位才 4.07,线性缩放的话大多数人都挤在左边)。

    **越小越好的项在这里翻转**,让"靠外 = 更好"在整张图上一致。
    """
    ref = reference().get(key)
    if not ref or value is None:
        return None
    lo, hi = ref["p10"], ref["p90"]
    if hi <= lo:
        return None
    s = 100.0 * (float(value) - lo) / (hi - lo)
    smaller_better = next((sb for k, _, sb, _ in RADAR if k == key), False)
    if smaller_better:
        s = 100.0 - s
    return round(max(0.0, min(100.0, s)), 1)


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
