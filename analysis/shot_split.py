# -*- coding: utf-8 -*-
"""把一段剪辑过的视频切成"镜头"(shot),并挑出真正有人打球的那些。

## 为什么需要它

用户看完爬下来的样片后指出:「他并不是一个镜头里一直是人在打球,中间有很多
剪辑,有人物出来解说和对话」,并提出「没有挥拍的地方直接剪切掉」。

这同时解决了质检里一个查不出来的问题:`intake.camera_motion` 取帧间位移的
**中位数**,剪辑片子里大部分采样对落在同一镜头内,跨切点的被中位数抹掉 ——
合成的硬切视频测出 0.006%,和完美固定机位一模一样。

一旦按镜头切开,每个镜头内部再测位移,中位数就恢复了意义。

## 之前失败在哪(记下来免得再犯)

第一版想用"小图相关系数"判断整段视频是不是剪辑过的,拿**相隔数秒**的采样帧
两两比。结果分不开:

    ball_trajectory(固定机位)  相关中位 0.87
    students__003(固定机位)    相关中位 0.14   <- 比带剪辑的还低
    网上带剪辑的               相关中位 0.21~0.44

因为几秒内人物移动很大,小图相关性被人物主导。

**正确做法是比相邻帧**:剪辑是一帧之内的突变,人再快也做不到。
代价是要密集解码,但只解到 64x36 灰度,一段 5 分钟的片子几十秒就跑完。
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_io import open_video

# 相邻帧的归一化差异超过这个值 = 切点。
# 由合成对照标定:硬切 ~1.2,同镜头内人物快速运动 ~0.1 以下。
CUT_DIFF = 0.45

# 短于这个秒数的镜头直接丢掉:太短的片段里凑不出一个完整挥拍,
# 而且多半是转场、特效或闪回。
MIN_SHOT_S = 2.0

# 解码步长。1 = 每帧都看(最准);2 = 隔帧,快一倍,仍能抓到硬切。
DECODE_STRIDE = 2

SMALL = (64, 36)


def _small_gray(fr):
    g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), SMALL).astype(np.float32)
    return g / 255.0


def frame_diffs(path, stride=DECODE_STRIDE, max_frames=None):
    """逐帧(按 stride)算相邻帧差异。→ (差异数组, 对应帧号, fps, 总帧数)"""
    cap = open_video(path)
    if not cap.isOpened():
        return None, None, 0, 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    diffs, at = [], []
    prev = None
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % stride == 0:
            ok, fr = cap.retrieve()
            if ok:
                g = _small_gray(fr)
                if prev is not None:
                    # 平均绝对差。除以自身动态范围,避免整体明暗变化被当成切点。
                    d = float(np.abs(g - prev).mean())
                    rng = max(0.05, float(max(g.std(), prev.std())))
                    diffs.append(d / rng)
                    at.append(i)
                prev = g
        i += 1
        if max_frames and i >= max_frames:
            break
    cap.release()
    return np.asarray(diffs), np.asarray(at), fps, total


def detect_shots(path, cut_diff=CUT_DIFF, min_shot_s=MIN_SHOT_S):
    """→ [(起始帧, 结束帧), ...]。整段是一个镜头时返回一个区间。"""
    diffs, at, fps, total = frame_diffs(path)
    if diffs is None or not len(diffs):
        return [], 0.0, 0
    cuts = [int(at[k]) for k in np.where(diffs > cut_diff)[0]]
    bounds = [0] + cuts + [total]
    shots = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if (b - a) / fps >= min_shot_s:
            shots.append((a, b))
    return shots, fps, total


def describe(path):
    """给人看的一行摘要。"""
    shots, fps, total = detect_shots(path)
    if not shots:
        return "读不出或全是碎片"
    dur = total / fps if fps else 0
    kept = sum(b - a for a, b in shots) / fps if fps else 0
    return ("总长 %.0fs;切成 %d 个镜头,留下 %.0fs (%.0f%%)"
            % (dur, len(shots), kept, 100 * kept / dur if dur else 0))


# --- 第二步:每个镜头里到底有没有人在打球 ------------------------------------
# 光切开还不够。用户说的「有人物出来解说和对话」也是有人的镜头,
# 但那种镜头里的人不挥拍,留着只会污染数据。

# 人在画面里的高度占比。解说镜头通常是半身特写(占比很大),
# 打球镜头是全身(占比中等),完全没人则接近 0。
PERSON_MIN_H = 0.25     # 低于此:人太小,关键点测不准
# **已废弃,不再用来丢弃。** 原来假设"人占画面大 = 在解说",实测是错的:
#
#     好素材 人高中位 63%,超过 80% 的帧占 18%
#     坏素材 人高中位 66%,超过 80% 的帧占 12%
#     门槛 0.80: 误伤好素材 18%,拦住坏素材 12%
#     门槛 0.90: 误伤好素材 12%,拦住坏素材  5%
#     门槛 0.95: 误伤好素材  4%,拦住坏素材  2%
#
# 任何门槛下都**伤好素材多于拦坏素材**(约 2:1)。原因:讲解片常是中景
# (中位 64~69%),而近景实拍对打能到 90%。在 OfDJZjwTLlg 上它丢掉了
# 94 秒真发球对打 —— 人工看过,球在飞、对面在接,和它放行的段是同一机位、
# 同样两个人、同样在打,只因为量出来的人高越了线。
# 讲解片的真正特征是**不挥拍**,那由腕速门槛管(实测 5/5 判对)。
# **已停用,不参与任何判定。** 「人占画面大=在解说」。实测任何门槛都伤好素材多于拦坏素材约 2:1
#   (好素材人高中位 63%,坏素材 66%);近景实拍对打能到 90%,讲解片常是中景。
# 保留常量只为文档追溯,详见 项目现状.md。
PERSON_MAX_H = 0.80     # 仅作记录,不参与丢弃
PERSON_MIN_FRAMES = 0.6

# 画面里至少要有第二个人。**纯讲解片是一个人对镜头讲,真对打至少两个人。**
# 实测 10 个样本(>=2 人的帧占比):
#
#     好素材            87% ~ 100%
#     讲解片 eL0BF7sp2-8   0%      (100% 的帧只有一个人)
#     讲解片 6z2i0V0n6ow   0%
#     讲解片 hs6lq7lPPOo   0%
#     讲解片 rLrnvlDBmTs  83%      <- 这条抓不住,靠腕速判据
#     画中画 o6RWbZFB0oE  97%      <- 这条抓不住,靠腕速判据
#
# 三个纯讲解片 0% vs 好素材 87~100%,完全不重叠。门槛取 30%,离两边都远。
#
# **注意方向**:之前试过按"人数上限"过滤(以为好素材人少),结论相反 ——
# 好素材人**更多**(观众、邻桌、教练),那条会毁掉最好的素材。这里管的是下限。
# **已停用,不参与任何判定。** 「必须有第二个人」。误杀单人对回弹板练习(182s)和单人孩子多球(53s)——
#   单人对发球机/回弹板/教练在画面外是**正常训练形式**。
# 保留常量只为文档追溯,详见 项目现状.md。
TWO_PERSON_MIN_RATE = 0.30  # 至少这么多比例的抽样帧里要有人


def _make_model(device="cpu"):
    """加载轻量姿态模型。device='cuda' 时先注册 CUDA DLL ——
    不注册 onnxruntime 会**静默回退 CPU 且不报错**(见 worker._pose_model)。
    """
    if device == "cuda":
        try:
            import gpu_run
            gpu_run.register_cuda_dlls()
            import onnxruntime as ort
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                print("  [警告] 没有 CUDA provider,回退 CPU", flush=True)
                device = "cpu"
        except Exception as e:
            print("  [警告] CUDA 准备失败,回退 CPU:%s" % str(e)[:80], flush=True)
            device = "cpu"
    from rtmlib import BodyWithFeet
    return BodyWithFeet(mode="lightweight", backend="onnxruntime", device=device)


def score_shots(path, shots, per_shot=5, device="cpu", strict=True):
    """给每个镜头打分。→ [{start,end,secs,person_rate,person_h,motion,keep,why}]

    用轻量模型只做人体检测,不跑完整姿态 —— 姿态贵得多,
    要等筛完镜头再对留下来的跑。
    """
    model = _make_model(device)
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    for (a, b) in shots:
        idx = np.linspace(a, max(a, b - 1), per_shot).astype(int)
        hs, n_ok, n_two = [], 0, 0
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if not ok:
                continue
            kp, sc = model(fr)
            if kp is None or len(kp) == 0:
                continue
            # 数一下画面里有几个"够大的"人 —— 太小的是背景路人,不算
            n_big = 0
            for jj in range(len(kp)):
                pp = kp[jj][sc[jj] > 0.3]
                if len(pp) >= 5 and                         (pp[:, 1].max() - pp[:, 1].min()) / fr.shape[0] >= PERSON_MIN_H:
                    n_big += 1
            if n_big >= 2:
                n_two += 1
            # 取置信度最高的那个人
            j = int(np.argmax([np.nanmean(s) for s in sc]))
            pts, ss = kp[j], sc[j]
            good = pts[ss > 0.3]
            if len(good) < 6:
                continue
            n_ok += 1
            hs.append((good[:, 1].max() - good[:, 1].min()) / fr.shape[0])
        rate = n_ok / len(idx)
        two_rate = n_two / len(idx)
        h = float(np.median(hs)) if hs else 0.0
        why = ""
        keep = True
        if rate < PERSON_MIN_FRAMES:
            keep, why = False, "大部分帧里没人"
        elif h < PERSON_MIN_H:
            keep, why = False, "人太小(占画面 %.0f%%),关键点测不准" % (h * 100)
        # **「必须有第二个人」已停用。** 它误杀了两个好素材:
        # NpiQ5YIebaE(单人对回弹板练习 182s)、88o3uqbhxiY(单人孩子做多球drill)。
        # **单人练习是正常训练形式**(对发球机、回弹板、教练在画面外),
        # 用户也明确指出"用户上传的视频只有一个人怎么办"。
        # "一个人=在讲解"是代理特征,不成立;该测的是有没有在真的击球。
        # 不再因为"人占画面大"丢弃 —— 见 PERSON_MAX_H 处的实测数据
        out.append({"start": a, "end": b, "secs": (b - a) / fps,
                    "person_rate": rate, "person_h": h,
                    "two_rate": two_rate, "keep": keep, "why": why})
    cap.release()
    return out


# --- 第二步之二:这个镜头里的人是**真在击球**,还是只是边说边晃拍 -------------
# 用户实测反馈:「1:00 到 1:30 这个男性一直在说话和摇晃拍子,没有真正击球,
# 但是没有被砍掉,你应该让程序判断是否有真正击球」。
#
# 只看"有没有人、人多大"不够 —— 解说镜头里也有人,而且也在挥拍。
# 实测下来最能分开的是**挥拍节奏**(每秒有几个手腕速度峰):
#
#     反例 说话+晃拍(用户指出)   峰/秒 0.12   腕速中位 0.37
#     反例 同片另两段            峰/秒 0.14 / 0.00
#     正例 ball_trajectory       峰/秒 1.06   腕速中位 1.55
#     正例 students__016         峰/秒 0.53   腕速中位 0.71
#     正例 同片真打球那段          峰/秒 1.56   腕速中位 1.95
#
# 说话时手是在动,但**没有反复的加速-减速**;真打球是一板接一板的节奏。
SWING_PEAKS_PER_S = 0.30    # 低于此:大约 3 秒都凑不出一板,不是在打球
# 腕速门槛。**在 7 个片子上逐窗口扫描定的**(2026-09-02),
# 同时报好素材保留率和坏素材剔除率 —— 只看一边一定会骗自己:
#
#   素材                  类型   0.55   1.00   1.20   1.40   1.60
#   讲解片 rLrnvlDBmTs     坏     70%    45%    37%    27%    20%
#   讲解片 eL0BF7sp2-8     坏     50%    33%     0%     0%     0%
#   女子多球              好    100%   100%   100%   100%   100%
#   专业多球              好    100%   100%   100%    95%    90%
#   两人对打              好    100%   100%   100%    90%    80%
#   教学片                中     87%    82%    78%    76%    76%
#   少儿集体课            坏     94%    94%    94%    89%    83%
#
# **1.20 砍到了真对打,已降回 1.00。** 人工核对 OfDJZjwTLlg 的中间带
# (腕速 0.9~1.4 的窗口):306/311/316/342/347/352 秒全是两人在实际回合 ——
# 球拍举起、击球姿态、对面在接,和腕速 2.x 的段是同一类内容,
# 只是这段是慢一点的落点练习,腕速自然低。
# 真正的间歇(0.1~0.5)长这样:近处那位根本不在画面里,只剩对面一人拿着球站着。
#
# 降到 1.00 会让讲解片的窗口通过率回升(rLrnvlDBmTs 37%->45%,
# eL0BF7sp2-8 0%->33%),所以**同时加了"必须有第二个人"**来补 ——
# 两个判据依据不同(一个看动作快慢,一个看画面里几个人),才有互补价值。
SWING_SPEED_MIN = 1.00      # 手腕速度中位(每秒多少个躯干长)

_LW, _RW, _LS, _RS, _LH, _RH = 9, 10, 5, 6, 11, 12


def _person_center(pts, sc):
    g = pts[sc > 0.3]
    return g.mean(axis=0) if len(g) >= 5 else None


# 采样密度:每秒取多少个姿态样本。**按时间定,不按帧数定。**
# 原来写死 stride=2,于是 60fps 的视频每秒采 30 个点、30fps 的只采 15 个 ——
# 同样的分析,高帧率视频白花一倍钱。一拍动作约 0.3~0.5 秒,每秒 15 个点足够。
#
# 实测(5 个片子,前 60 秒):
#     专业多球 50fps  stride 2->3   板/秒 +2%   腕速 -2%   73s->50s
#     女子多球 60fps  stride 2->4   板/秒 -6%   腕速 -2%   85s->43s
#     少儿课   29fps  stride 2->4   板/秒 -6%   腕速 -2%   35s->19s
#
# **腕速(真正当门槛用的那个)很稳,±6% 以内;板/秒不稳,能飘到 -35%。**
# 峰值检测对采样密度敏感,中位速度不敏感 —— 所以门槛靠腕速是对的,
# 而 SWING_PEAKS_PER_S 只当粗筛(0.30 很低,飘 35% 也很少越线)。
SAMPLES_PER_S = 15.0


def stride_for(fps):
    """按目标采样密度算 stride。至少 2,免得低帧率视频退化成逐帧。"""
    return max(2, int(round((fps or 30.0) / SAMPLES_PER_S)))


def swing_stats(path, a, b, model, stride=None, want_series=False):
    """一个镜头里的挥拍节奏。→ {peaks_per_s, speed_med} 或 None。

    **必须稳定跟同一个人**:每帧独立取"置信度最高的人",画面里有教练/陪练/
    旁观者时会在人之间跳,实测测出"腕速 106 个躯干长每秒"这种不可能的值。
    做法:第一帧取骨架跨度最大的,之后每帧取离上一帧最近的。
    """
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if stride is None:
        stride = stride_for(fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(a))
    P, S, prev_c = [], [], None
    F = []                      # 每个样本对应的真实帧号
    i = int(a)
    while i < int(b):
        ok, fr = cap.read()
        if not ok:
            break
        if (i - a) % stride == 0:
            kp, sc = model(fr)
            if kp is not None and len(kp):
                cand = [(j, _person_center(kp[j], sc[j])) for j in range(len(kp))]
                cand = [(j, c) for j, c in cand if c is not None]
                if cand:
                    if prev_c is None:
                        j = max(cand, key=lambda t: np.ptp(
                            kp[t[0]][sc[t[0]] > 0.3], axis=0).max())[0]
                    else:
                        j = min(cand, key=lambda t: np.linalg.norm(t[1] - prev_c))[0]
                    P.append(kp[j]); S.append(sc[j]); F.append(i)
                    prev_c = dict(cand)[j]
        i += 1
    cap.release()
    if len(P) < 20:
        return (None, None, None, None, None) if want_series else None
    P = np.array(P); S = np.array(S)
    torso = np.nanmedian(np.linalg.norm(
        (P[:, _LS] + P[:, _RS]) / 2 - (P[:, _LH] + P[:, _RH]) / 2, axis=1))
    if not torso or np.isnan(torso) or torso < 1:
        return (None, None, None, None, None) if want_series else None
    w = _RW if np.nanmean(S[:, _RW]) >= np.nanmean(S[:, _LW]) else _LW
    wp = P[:, w].astype(float).copy()
    wp[S[:, w] < 0.3] = np.nan
    dt = stride / fps
    d = np.linalg.norm(np.diff(wp, axis=0), axis=1) / torso / dt
    # 顺带算**胯速**(髋中点位移)。用户的观察:讲解的人脚和胯几乎不动,
    # 只有手在比划;真正击球是全身动作(重心转移、转胯、步伐)。
    # 复用同一批已经跑好的姿态,不额外花钱。
    hp = ((P[:, _LH] + P[:, _RH]) / 2).astype(float).copy()
    hp[np.minimum(S[:, _LH], S[:, _RH]) < 0.3] = np.nan
    dh = np.linalg.norm(np.diff(hp, axis=0), axis=1) / torso / dt
    if want_series:
        # 返回 (统计, 速度序列, dt, 每个速度值对应的帧号)。
        # **必须带帧号**:样本只在检测到人时才追加,漏检一帧序列就短一格,
        # 用 `k -> a + k*stride` 反推帧号是错的 —— 第一版这么写,
        # 结果细分整段失效(少儿课 63s/2段 变回 85s/1段)。
        # d[k] 是样本 k 到 k+1 之间的速度,记在起点帧上。
        return (_stats_from_series(d, dt), d, dt,
                np.asarray(F[:-1], dtype=int), dh)
    return _stats_from_series(d, dt)


def _stats_from_series(d, dt, hip=None):
    """从腕速序列算挥拍统计。→ {peaks_per_s, speed_med} 或 None

    单独抽出来,是为了让**整段**和**段内每个窗口**共用同一份速度序列:
    姿态估计是这里最贵的一步,算两遍会让 condense 慢一倍
    (实测一个视频 803 秒,其中一半是重复的姿态推理)。
    """
    from scipy.signal import find_peaks
    d = np.asarray(d, dtype=float)
    v = d[np.isfinite(d)]
    v = v[v < 40]           # 40 个躯干长/秒以上必是跟丢,剔除
    if len(v) < 15:
        return None
    pk, _ = find_peaks(v, height=max(2.0, np.percentile(v, 80)),
                       distance=max(1, int(0.35 / dt)))
    out = {"peaks_per_s": len(pk) / (len(v) * dt),
           "speed_med": float(np.median(v))}
    if hip is not None:
        hv = np.asarray(hip, dtype=float)
        hv = hv[np.isfinite(hv)]
        hv = hv[hv < 40]
        out["hip_med"] = float(np.median(hv)) if len(hv) >= 8 else 0.0
    else:
        out["hip_med"] = 0.0
    return out


# --- 判据之三点五:看见球在飞 = 肯定有效(充分条件,只加不减) ------------------
#
# **这是球判据的正确用法。** 前三版都拿它做**否定**(没球就丢),
# 每次都被"机位远看不见球"打败 —— 女子多球全片检不到球,
# 是分辨率的物理限制(球只有两三个像素,小于 8 平方像素的检测门槛),
# 不是那段没在打。
#
# 改成做**肯定**:只要看见球真的飞过一次,这段就一定是有效对打;
# 检不到球时**什么都不说**,回退到挥拍判据。
# 这样只会增加召回,绝不会减少。
#
# 怎么算"飞":静止杂物(备用球盆、墙上插座)会被三帧差分反复检出但**不动**;
# 飞行的球在连续几帧里朝一个方向移动。所以要求连上 >=4 帧、
# 总路径 >=45 像素、且净位移/路径长度 >=0.65(排除原地抖动)。
#
# **链长要 >=6 帧。** 第一版取 4,画中画教学片的**动画图形**(滑入的字幕条、
# 红框、台标)也能连成 4~5 帧的直线,被误当成球 —— 那片子因此从
# 废弃变成留 125 秒。可视化对比一看就明白:
#
#     画中画(误检)   链长全是 4~5 帧,面积 8~91,  亮度 162~199
#     真对打         链长有 11/23/23 帧,面积 152~434,亮度 210~219
#
# 真球飞跨球台要很多帧,动画图形只滑一下。提到 6 帧后误检清零。
#
# 13 个片段扫描(事件/秒,链长>=6):
#     好素材  1.29 1.19 0.00(女子多球) 1.25 1.15 1.11
#     坏素材  0.00 0.00 0.15 0.05 0.00 0.20 0.95(少儿课站着)
#
# 门槛 1.0:**肯定 5/6 好段,误判 0/7 坏段**。
# 女子多球那个 0.00 是机位太远球只有两三个像素,预期之内 —— 不否定它,
# 回退挥拍判据。
# **余量不厚**(好段最低 1.11,坏段最高 0.95),新素材上要复查。
# **胯在动 = 肯定在打**(和球飞判据同构,只加不减)。
# 用户的观察:「一个人在讲解时会站着不动,尤其是脚和腰部动作不会太明显,
# 手可能会动」。现有挥拍判据只测手腕,所以讲解者比划就能过。
#
# 窗口级实测(16 个人工确认过的窗口,胯速=髋中点位移/躯干长/秒):
#     在打  0.08 0.11 0.35 0.46 0.60 0.63 0.77 2.03
#     在讲  0.10 0.11 0.14 0.16 0.22 0.24 0.29 0.30
#
# 门槛 0.40:**在打 5/8 确认,在讲 0/8 误判**。讲解窗口最高才 0.30。
# 只做肯定不做否定 —— 在打里也有 0.08/0.11 的(那两窗腕速同样很低,
# 多半我选的窗口本身就是停顿),按低胯速去否定会误杀。
#
# **整片级量没用**:整片中位数好坏完全重叠(好 0.15~2.04 / 坏 0.15~1.01),
# 因为讲解片里也有示范动作、好素材里也有停顿。必须按窗口量。
HIP_MOVE_CONFIRM = 0.40
BALL_FLIGHT_CONFIRM = 1.0
_FLIGHT_MIN_LEN = 6          # 至少连上几帧
_FLIGHT_MIN_TRAVEL = 45.0    # 总路径长度(像素,960 宽)
_FLIGHT_MIN_STRAIGHT = 0.65  # 净位移/路径长度
_FLIGHT_LINK_GATE = 90.0     # 帧间最大关联距离


# 整片级:**全片一次都没检到球在飞 = 这不是训练素材**。
#
# 教练做示范动作时,姿态上和真打球一模一样(确实是标准挥拍,只是没球),
# 腕速、胯速都过 —— 光看人的动作分不开。唯一能区分的是球。
# 但球判据在机位远时检不到,所以不能逐窗要求有球;
# 改成看整片有没有出现过球。
#
# ## 门槛从 0.70 降到 0.05:原来的标定是样本不足造成的假象
#
# 17 个样本时看着有个干净缺口(好素材最低 0.88 / 坏素材最高 0.63),
# 就定了 0.70。**扩到 24 个样本后两组完全重叠**:
#
#     好素材  0.51 0.51 0.76 0.88 0.88 1.13 1.13 1.26 1.38 1.88 1.89 2.39 2.51
#     坏素材  0.00 0.00 0.50 0.50 0.51 0.63 1.01 1.13 1.51 1.64 6.81
#                        ~~~~~~~~~~ 0.50~1.64 重叠
#
# 门槛 0.70 会误杀 2 个好素材(cgdeQllLahE 连续单人练习、
# Y4UyPjd5Rjg 254 秒多球训练,都是 0.51)。零误杀的最高门槛是 0.50,
# 但那时只拦得住 2 个坏素材 —— 就是那两个 0.00 的。
#
# **所以这条判据的真实能力只有"整片一次都没检到球",其余全是噪声。**
# 门槛取 0.05,只否决这一种情况。
#
# 教训:**样本从 17 扩到 24 就让"干净的缺口"消失了。**
# 缺口越干净越要怀疑是样本不够 —— 尤其当两组各只有十来个的时候。
BALL_ANY_MIN = 0.05


def ball_ever_seen(path, n_win=12, win_s=8.0):
    """→ 全片窗口里球飞率的最大值。读不出返回一个大数,不误杀。"""
    cap = open_video(path)
    if not cap.isOpened():
        return 999.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    dur = total / fps
    if dur < win_s * 2:
        return 999.0        # 太短,采不出有意义的分布,不判
    best = 0.0
    for t0 in np.linspace(0, max(0.0, dur - win_s - 1), n_win):
        best = max(best, ball_flight_rate(path, float(t0), float(t0) + win_s))
    return best


def ball_flight_rate(path, t0, t1, max_frames=600):
    """→ 每秒检出多少次"球在飞"。检不到返回 0.0(表示"不知道",不是"没有")。"""
    import ball_tracker as BT
    cap = open_video(path)
    if not cap.isOpened():
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
    n = min(max_frames, int((t1 - t0) * fps))
    buf, per_frame = [], []
    for _ in range(max(0, n)):
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        if w > 960:
            g = cv2.resize(g, (960, int(h * 960 / w)))
        buf.append(g)
        if len(buf) > 3:
            buf.pop(0)
        if len(buf) == 3:
            per_frame.append([(c[0], c[1]) for c in
                              BT.detect_candidates(buf[0], buf[1], buf[2])])
    cap.release()
    if len(per_frame) < _FLIGHT_MIN_LEN + 2:
        return 0.0
    chains, done = [], []
    for pts in per_frame:
        used = [False] * len(pts)
        alive = []
        for ch in chains:
            lx, ly = ch[-1]
            best, bd = -1, _FLIGHT_LINK_GATE
            for j, (x, y) in enumerate(pts):
                if used[j]:
                    continue
                d = ((x - lx) ** 2 + (y - ly) ** 2) ** 0.5
                if d < bd:
                    best, bd = j, d
            if best >= 0:
                used[best] = True
                ch.append(pts[best])
                alive.append(ch)
            else:
                done.append(ch)
        for j, pt in enumerate(pts):
            if not used[j]:
                alive.append([pt])
        chains = alive
    done.extend(chains)
    n_ev = 0
    for ch in done:
        if len(ch) < _FLIGHT_MIN_LEN:
            continue
        arr = np.array(ch, dtype=float)
        path_len = float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum())
        net = float(np.linalg.norm(arr[-1] - arr[0]))
        if (path_len >= _FLIGHT_MIN_TRAVEL
                and net / max(path_len, 1e-6) >= _FLIGHT_MIN_STRAIGHT):
            n_ev += 1
    return n_ev / max(len(per_frame) / fps, 1e-6)


# --- 判据之五:整片常驻讲解字幕 -------------------------------------------
# 讲解片每帧底部都压着整行讲解字幕("So remember, against backspin..."、
# "Let me demonstrate: get down, drive up")。好素材也偶有字幕
# ("EXERCISE #2"、"WHOOPS!"、片尾赞助),但那是**偶发**,不是每帧都有。
#
# 量「底部 22% 条带里 Canny 边缘密度 > 0.06 的帧占比」。回归集 11 个样本:
#
#     好素材    5% 10% 20% 25%
#     坏素材   10% 10% 15% 20% 45% 65% 95%
#
# 门槛 40%:抓住 3 个讲解片(45%/65%/95%),误杀 0 个好素材(最高 25%)。
# 其中 65% 那个就是本来漏网 234 秒的 rLrnvlDBmTs。
#
# **余量不厚,而且好样本只有 4 个** —— 所以:
#   1. 只在 strict(网上爬的素材)模式下用;
#   2. **用户上传绝不用** —— 用户的视频完全可能自带字幕,
#      而他的素材丢错了找不回来。
# **已停用,不参与任何判定。** 「整帧字幕=教学片」。误杀教练解说学员动作的片子——画面里是**真实击球**。
# 保留常量只为文档追溯,详见 项目现状.md。
SUBTITLE_FRAME_RATE_MAX = 0.40
_SUB_BAND = 0.78      # 从画面高度的这个比例往下算"底部条带"
_SUB_EDGE_MIN = 0.06  # 条带里 Canny 边缘密度超过这个值算"这一帧有字幕"


def subtitle_rate(path, n=20):
    """→ 有常驻字幕的帧占比。读不出返回 0.0(不误杀)。"""
    cap = open_video(path)
    if not cap.isOpened():
        return 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return 0.0
    idx = np.linspace(0, max(0, total - 2), n).astype(int)
    hits = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        if w > 640:
            fr = cv2.resize(fr, (640, int(h * 640 / w)))
            h, w = fr.shape[:2]
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        band = g[int(h * _SUB_BAND):, :]
        dens = float(cv2.Canny(band, 80, 200).mean()) / 255.0
        hits.append(1.0 if dens > _SUB_EDGE_MIN else 0.0)
    cap.release()
    return float(np.mean(hits)) if hits else 0.0


# --- 判据之四:这片子是不是渲染/动画,不是实拍 -------------------------------
# 抽查发现的全新失败模式:队列里有一个视频是 **3D 动画** ——
# 线框网格人物、黑底网格背景,标着 ADVANCED/BEGINNER。
# 它比讲解片更有害:动作是理想化的动画,不是真人技术,拿去训练会污染模型。
# 而且现有判据一个都拦不住 —— 动画人物有挥拍、有球、动作还特别标准。
#
# 判据:**梯度恰好为零的像素占比**。真实摄像有传感器噪声,大片区域不可能
# 梯度精确为 0;渲染画面的纯色背景可以。13 个样本实测:
#
#     3D 动画(2 个)     55.0% / 55.4%    饱和度 0.0
#     实拍(11 个)       5.3% ~ 17.8%     饱和度 30~142
#                       间隔 37 个点
#
# 两个信号都干净分离,门槛取中间(35%),离两边都远。
# 实拍样本里包括暗场地、有模糊黑边的竖屏片 —— 这些最容易误伤,都没超过 18%。
# ## 门槛从 0.35 提到 0.50(2026-09-03):纯色背景的实拍会被误判
#
# 原标定:动画 55.0/55.4% vs 实拍 5.3~17.8%,间隔 37 个点,看着毫无争议。
# **那 11 个实拍样本里没有纯色背景的** —— 扩到 24 个样本后立刻翻车:
#
#     cgdeQllLahE(好素材,整面纯绿墙)  零梯度 41%  -> 被判成渲染,整片废弃
#
# 纯色墙面本身就没有梯度,和渲染画面在这个指标上无法区分。
#
#     好素材  5 6 7 7 10 11 11 12 12 13 13 15 **41**
#     坏素材  8 10 12 14 14 14 16 17 17 20 **55**
#
# 41% 是好素材里的孤例,55% 是唯一的动画。门槛取 50%,两边各留 9~14 个点。
# 代价:拦不住零梯度低于 50% 的动画 —— 但目前样本里没有这种。
ANIM_ZERO_GRAD_MAX = 0.50


def zero_grad_frac(path, n=16):
    """→ 零梯度像素占比(**只返回原始量,不含判定**)。

    **不要在这里比门槛。** 这个函数会被 clip_cache 缓存,
    而缓存存的是返回值 —— 如果把布尔判定也返回,改了门槛之后
    缓存会原封不动吐回旧判定,门槛等于没改。
    实测踩过:ANIM_ZERO_GRAD_MAX 从 0.35 提到 0.50 后,
    cgdeQllLahE 仍然 0 秒被杀,因为缓存里存着旧门槛算出的 True。
    """
    cap = open_video(path)
    if not cap.isOpened():
        return 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return 0.0
    idx = np.linspace(0, max(0, total - 2), n).astype(int)
    fr0 = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        if w > 640:
            fr = cv2.resize(fr, (640, int(h * 640 / w)))
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        fr0.append(float(((np.abs(gx) + np.abs(gy)) == 0).mean()))
    cap.release()
    return float(np.median(fr0)) if fr0 else 0.0


# --- 判据之三:这一段里球在不在来回打 ---------------------------------------
# 用户反馈"还是有一些视频的剪辑不到位,该剪掉的没有剪掉",并提出用球运动做判据。
#
# **注意历史**:球轨迹在本项目被判过无效(死路 #6),但那次做的是**逐拍过滤**
# ("这一拍是不是真挥拍"),真拍保留率只有 67%、纯度零提升。
# 这里的问题粗得多:一段十几秒里有没有持续的球运动。即使一半的帧检不到球,
# 只要整段球斑持续存在就够判 —— 容错高得多,不能拿上次的结论否掉这次。
#
# 实测(同一片子的不同段):
#     说话+晃拍(用户指出)   每帧球斑中位 0.0
#     真打球 70~101s        1.0
#     真打球 148~164s       2.0
#     ball_trajectory       6.0
#     students__016        23.0
# "有球斑的帧占比"分不开(0.48 vs 0.63,噪声也会产生球斑),
# **中位数**才行:真打球时球斑是持续存在的,说话时大部分帧一个都没有。
# 只用来挡"画面里压根没球"的时段(讲解/空挥/片头片尾)。
# **它挡不住"有球但没在打"** —— 杂物多的场地这个量会饱和。
# 那种情况靠挥拍判据 + 细粒度切分来管,不要试图调这个门槛去解决。
# **已停用,不参与任何判定。** 「每帧球斑中位数」。杂物多的场地会饱和(少儿课全片 6~9,站着不动也 9.0);
#   而且在一个视频上标定就上线,换片立刻错杀 32 段好素材。
# 保留常量只为文档追溯,详见 项目现状.md。
BALL_MEDIAN_MIN = 1.0


def ball_activity(path, t0=None, t1=None, max_frames=600, chunks=3):
    """→ {帧数, 有球斑的帧占比, 每帧球斑中位} 或 None。

    ## 这个判据能干什么、不能干什么(实测,别再重复试)

    **能**:识别"画面里压根没有球"的时段 —— 讲解、空挥、片头片尾。
    实测用户指出的那段说话晃拍中位 0.0,而真打球 1.0~2.0。

    **不能**:在杂物多的场地区分"在打"和"站着"。实测一段少儿集体课
    全片中位 6~9(门槛才 1.0),孩子排队站着不动的时段也是 9.0。
    把检测结果画到帧上看得很清楚,红圈落在桌上那**一盆备用球**、
    墙上的**插座**、教练**手臂边缘**,而真正在打的球一个没圈中。

    ## 试过用轨迹替代计数,更差,别再走这条路

    想法是:真打球=一个球快速移动,杂物=一堆斑点几乎不动,
    所以改用 `track_ball`(按运动学签名筛 tracklet)。实测结果**两头都错**:

        女子多球(最好的素材)   有球帧占比  0%   → 会被整段丢掉
        少儿集体课站着不动     有球帧占比 50%   → 照样留下

    原因:好素材里球太快、时隐时现,tracklet 长度不够 5 帧被淘汰
    (放宽速度门槛到 1.0 仍是 0%,说明是太**短**不是太**慢**);
    而杂物斑点多,反而容易被虚假串联成长轨迹。
    **计数版虽然宽松,但从不误伤好素材;轨迹版会毁掉最好的素材。**

    ## 内存

    三帧差分只要相邻三帧,用长度 3 的滚动缓冲,不攒整段
    (第一版攒 600 帧 ~300MB,和 worker 并发时直接 OOM)。
    窗口铺开在整段上,不能只看开头。
    """
    import ball_tracker as BT
    cap = open_video(path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    a = int((t0 or 0) * fps)
    b = min(int(t1 * fps) if t1 else n, a + max_frames)
    span = max(0, b - a)
    if span <= max_frames:
        windows = [(a, b)]
    else:
        per = max(3, max_frames // chunks)
        step = (span - per) / float(chunks - 1)
        windows = [(a + int(i * step), a + int(i * step) + per)
                   for i in range(chunks)]
    cnt = []
    n_read = 0
    for wa, wb in windows:
        cap.set(cv2.CAP_PROP_POS_FRAMES, wa)
        buf = []
        for _ in range(wb - wa):
            ok, fr = cap.read()
            if not ok:
                break
            n_read += 1
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            h, w = g.shape
            if w > 960:      # 统一到 960 宽,球的像素尺寸才对得上参数
                g = cv2.resize(g, (960, int(h * 960 / w)))
            buf.append(g)
            if len(buf) > 3:
                buf.pop(0)
            if len(buf) == 3:
                cnt.append(len(BT.detect_candidates(buf[0], buf[1], buf[2])))
    cap.release()
    if n_read < 5 or not cnt:
        return None
    cnt = np.asarray(cnt)
    return {"帧数": n_read,
            "有球斑的帧占比": float((cnt > 0).mean()),
            "每帧球斑中位": float(np.median(cnt))}


# --- 第四步:整段视频值不值得留 ----------------------------------------------
# 用户要求:「我们可以检测一段视频是否需要被过多剪辑成碎片化片段,
# 这样的应该直接废弃提出素材库」。
#
# 道理很直接:剪得稀碎的片子,每段只有两三秒,凑不出连贯的几板,
# 而且每次切换都可能换了人、换了机位 —— 留着弊大于利。
# 我们要的是"同一个人、同一个机位、连着打十几板"这样的整段。
# 用户早先定过规矩:**不设时长门槛** —— 有没有用取决于里面有没有完整挥拍,
# 不是秒数(当时实测:现有素材 7% 不到 5 秒、24% 不到 15 秒)。
# 所以这里段长门槛只取"够装下两板"的下限,不拿它当质量判据。
# 实测反例:一个教学片有 5 段真在打球(峰/秒 1.09~1.50),但每段 2.5~4.7 秒,
# 用 6 秒门槛会把它们全砍掉 —— 那不是碎片,那是真数据。
MIN_SEG_S = 3.0
# "碎不碎"改用**可用总时长**判,而不是靠单段长短:
# 一堆两三秒的片段如果加起来足够多,依然是有用的素材。
MIN_TOTAL_S = 25.0     # 单个机位的可用素材总时长下限
MIN_LONGEST_S = 6.0    # 但至少要有一段撑得住,全是 3 秒碎片说明剪得太狠


def verdict(kept, total_s):
    """整段视频收不收。→ (收不收, 原因, 统计)"""
    segs = sorted((x["secs"] for x in kept), reverse=True)
    usable = [x for x in segs if x >= MIN_SEG_S]
    st = {"段数": len(segs), "有效段数": len(usable),
          "有效总时长": sum(usable), "最长段": segs[0] if segs else 0.0,
          "平均段长": (sum(usable) / len(usable)) if usable else 0.0,
          "利用率": (sum(usable) / total_s) if total_s else 0.0}
    if not usable:
        return False, "没有一段连续 %.0f 秒以上的可用素材" % MIN_SEG_S, st
    if st["最长段"] < MIN_LONGEST_S:
        return False, ("最长的一段才 %.0f 秒,太碎" % st["最长段"]), st
    if st["有效总时长"] < MIN_TOTAL_S:
        return False, ("有效素材只有 %.0f 秒,太少" % st["有效总时长"]), st
    return True, "", st


# --- 第四步之二:按机位分组 --------------------------------------------------
# **不能把留下来的镜头一股脑接成一个视频。** 实测样片:9 个保留镜头来自
# 6 个不同机位(其中 4 个镜头背景相关 0.93~0.96,是同一机位;其余各自独立)。
# 合成一个再打上同一个 session_key,等于人为制造"一个场次混了 6 个机位" ——
# 而"技术与场次共线"正是本项目一路失败的根因。
#
# 所以:同机位的接成一个视频(一个场次),不同机位分开出。
SAME_CAMERA_CORR = 0.60


def group_by_camera(path, kept):
    """把保留的镜头按机位分组。→ [[镜头...], [镜头...]]

    用每个镜头开头的一帧作背景指纹。同一机位下背景(球台、地面、墙)几乎不变,
    换机位则骤降。人物差异在 48x27 的小图上影响有限 —— 实测同机位 0.93+,
    不同机位 0.06~0.43。
    """
    if len(kept) <= 1:
        return [list(kept)]
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sigs = []
    for x in kept:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(x["start"] + fps))
        ok, fr = cap.read()
        if not ok:
            sigs.append(None)
            continue
        g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (48, 27)).astype(np.float32)
        sigs.append((g - g.mean()) / (g.std() + 1e-6))
    cap.release()
    groups, used = [], set()
    for i in range(len(kept)):
        if i in used or sigs[i] is None:
            continue
        g = [i]; used.add(i)
        for j in range(i + 1, len(kept)):
            if j in used or sigs[j] is None:
                continue
            if float((sigs[i] * sigs[j]).mean()) > SAME_CAMERA_CORR:
                g.append(j); used.add(j)
        groups.append([kept[k] for k in g])
    return groups


# --- 第三步:把留下来的镜头接成一个视频 --------------------------------------
def render(path, kept, fps, out_path, crf=20):
    """把保留的镜头拼成**一个**视频。用户要的是"仍然还是一个视频,
    只是没有无用的地方",不是一堆碎片文件。

    必须重新编码,不能用 -c copy:切点不在关键帧上时,copy 会把边界
    对齐到最近的关键帧,导致实际剪出来的范围和算出来的不一致。
    """
    import subprocess, tempfile, shutil
    if not kept:
        return None, "没有可保留的镜头"
    tmp = tempfile.mkdtemp(prefix="shotcut_")
    parts = []
    try:
        for k, seg in enumerate(kept):
            a, b = seg["start"], seg["end"]
            frag = os.path.join(tmp, "p%03d.mp4" % k)
            r = subprocess.run(
                ["ffmpeg", "-y", "-ss", "%.3f" % (a / fps),
                 "-i", path, "-t", "%.3f" % ((b - a) / fps),
                 "-an",                      # 丢掉声音:分析用不上,还省一半时间
                 "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
                 "-pix_fmt", "yuv420p", frag],
                capture_output=True)
            if r.returncode == 0 and os.path.exists(frag):
                parts.append(frag)
        if not parts:
            return None, "所有片段都切失败了"
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w", encoding="utf-8") as f:
            for q in parts:
                f.write("file '%s'\n" % q.replace("\\", "/"))
        r = subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0",
                            "-i", lst, "-c", "copy", out_path],
                           capture_output=True)
        if r.returncode != 0 or not os.path.exists(out_path):
            return None, "拼接失败:" + r.stderr.decode("utf-8", "replace")[-160:]
        return out_path, None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# 段内细分:一个长镜头里往往**打一阵、停一阵**,整段只给一个结论就会
# 要么把停顿一起留下,要么把这一整段丢掉。实测一段少儿集体课:
#     0~ 5s 在打   板/秒 1.41  腕速 2.39
#    15~20s 站着   板/秒 0.40  腕速 0.52
#    25~30s 在打   板/秒 1.41  腕速 2.18
#    35~40s 站着   板/秒 0.31  腕速 0.46
# **按 5 秒窗口看,挥拍判据本来就分得开** —— 分不开的是整段判定这个粒度。
# 所以超过 REFINE_MIN_S 的段再按窗口细分一次,只留通过的连续子段。
REFINE_MIN_S = 12.0      # 短段不细分:一来本来就短,二来省算力
REFINE_WIN_S = 5.0       # 和实测出分辨力的粒度一致


def refine_segment(path, a, b, fps, series=None, dt=None, sframes=None,
                   hip=None):
    """把 [a,b) 帧按窗口细分,只留挥拍达标的连续子段。→ [(起,止)] 帧号

    只用挥拍判据,不用球判据 —— 球判据在杂物多的场地会饱和(见
    `ball_activity` 文档),拿它做细粒度判定只会加噪声。

    **复用调用方已经算好的腕速序列**(`series`),不重跑姿态估计。
    第一版每个窗口各调一次 `swing_stats`,等于把整段的姿态推理又做一遍,
    实测让单个视频的 condense 从约 400 秒涨到 803 秒。
    切片按 `sframes`(每个速度值对应的真实帧号)来做,不按下标推算 ——
    姿态漏检会让序列比采样帧数短,推算出来的帧号是错的。
    """
    dur = (b - a) / float(fps)
    if (dur < REFINE_MIN_S or series is None or dt is None
            or sframes is None or len(sframes) != len(series)):
        return [(a, b)]
    step = int(REFINE_WIN_S * fps)
    ok_wins = []
    t = a
    while t < b:
        t2 = min(b, t + step)
        if (t2 - t) / float(fps) < 1.5:      # 尾巴太短,并进上一个窗口判定
            if ok_wins and ok_wins[-1][1] == t:
                ok_wins[-1] = (ok_wins[-1][0], t2)
            break
        sel = (sframes >= t) & (sframes < t2)
        hsel = hip[sel] if (hip is not None and len(hip) == len(series)) else None
        st = _stats_from_series(series[sel], dt, hsel) if sel.any() else None
        good = (st and st["peaks_per_s"] >= SWING_PEAKS_PER_S
                and st["speed_med"] >= SWING_SPEED_MIN)
        # **两个"只加不减"的肯定判据**,依据各不相同:
        #   胯在动 = 全身在发力,不是站着比划(用户的观察)
        #   球在飞 = 画面里真有回合
        if not good and st and st.get("hip_med", 0.0) >= HIP_MOVE_CONFIRM:
            good = True
        if not good:
            good = ball_flight_rate(path, t / float(fps),
                                    t2 / float(fps)) >= BALL_FLIGHT_CONFIRM
        if good:
            # 和上一个通过的窗口相邻就接起来
            if ok_wins and ok_wins[-1][1] == t:
                ok_wins[-1] = (ok_wins[-1][0], t2)
            else:
                ok_wins.append((t, t2))
        t = t2
    # 太短的子段不要:凑不出连贯的几板
    return [(x, y) for x, y in ok_wins if (y - x) / float(fps) >= MIN_SEG_S]


def condense(path, out_prefix, device="cpu", verbose=True, strict=True):
    """切镜头 -> 只留真在击球的 -> **按机位分组** -> 每组出一个视频。

    返回 [(输出路径, 统计), ...]。同一机位的接成一个文件(= 一个拍摄场次),
    不同机位分开 —— 混在一起会毁掉分组评估。

    ## strict 的意义:网上素材和用户上传要用不同的严格度

    `strict=True`(网上爬的):可以宁可错杀。素材是免费的、可再爬的,
    留下一段垃圾的代价 = 标注人员白花时间;丢掉一段好的代价 ≈ 0。

    `strict=False`(用户自己上传的):**丢错了找不回来**。用户拍的
    是自己的练习,没有第二份。所以只做明显、可靠的剔除。

    目前唯一按此区分的是「必须有第二个人」那条:
    它是在网上爬的素材上标定的(纯讲解片都是一个人对镜头讲),
    但**用户完全可能一个人练球** —— 对发球机、教练在画面外、
    自己架手机拍单人多球。用严格模式会把这些全拒掉。
    """
    # **先验元数据能不能读。** 这不是判据,是保护。
    #
    # 实测代价:一个文件让 process_pending 在**同一个文件上磨了 10 小时**,
    # 后面 36 个原片全排队等着,而且不报任何错。
    #
    # 根因是那几个 .webm 是 **yt-dlp 分离下载残留的纯音频文件,没有视频流**
    # (不是 webm 解码支持问题 —— 别往那个方向查)。OpenCV 对它们
    # 帧数返回 -1、帧率返回 1.0,管线里所有按"总帧数/帧率"算的循环
    # 就都以为视频只有 1 fps,每一层都按错误的时间尺度空转。
    #
    # 那批文件已由别的会话识别并清理。这里留下的是**通用保护**:
    # 元数据不可信就立刻判废并说明,不要带着垃圾数值往下跑 ——
    # 后面每一层都会基于错误的 fps 做无意义计算,而且全程不报错,
    # 表现是"CPU 满负荷但永远不结束",比崩溃难查得多。
    cap = open_video(path)
    ok_meta = cap.isOpened()
    n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) if ok_meta else -1
    fps_meta = cap.get(cv2.CAP_PROP_FPS) if ok_meta else 0.0
    cap.release()
    if not ok_meta or n_frames <= 0 or fps_meta < 5.0:
        return [], ("读不出视频元数据(帧数 %.0f,帧率 %.1f) —— "
                    "多半不是真视频(比如只有音频流的下载残留)"
                    % (n_frames, fps_meta))

    # 先做整片级的一票否决 —— 便宜(几秒),否掉就不用跑后面上千秒的姿态估计
    z = zero_grad_frac(path)          # 只拿原始量,门槛在这里比(见函数文档)
    if z >= ANIM_ZERO_GRAD_MAX:
        return [], "是渲染/动画不是实拍(零梯度像素 %.0f%%)" % (100 * z)
    if strict:
        # 全片一次都没见过球在飞 -> 是空挥示范/讲解,不是训练素材。
        # **只在严格模式下用**:用户自己拍的可能机位刁钻,宁可放过。
        bmax = ball_ever_seen(path)
        if bmax < BALL_ANY_MIN:
            return [], ("整片没见过球在飞(最大 %.2f 次/秒),"
                        "是空挥示范不是训练素材" % bmax)
    # **字幕判据已停用。** 它误杀了 SuHCQLyoaQ8 —— 教练解说学员动作,
    # 每帧都有字幕,但画面里是**真实击球**。"有字幕=教学片"是代理特征,不成立。
    # 该测的是**人有没有在真的击球**,那由挥拍/球飞/胯动三条管。
    # subtitle_rate() 保留,只作诊断用。
    shots, fps, total = detect_shots(path)
    if not shots:
        return [], "切不出镜头"
    scored = score_shots(path, shots, device=device, strict=strict)
    model = _make_model(device)
    for x in scored:
        if not x["keep"]:
            continue
        st, ser, dt_, sfr, hip_ = swing_stats(path, x["start"], x["end"], model,
                                             want_series=True)
        x["_ser"], x["_dt"], x["_sfr"], x["_hip"] = ser, dt_, sfr, hip_
        x["peaks_per_s"] = st["peaks_per_s"] if st else 0.0
        x["speed_med"] = st["speed_med"] if st else 0.0
        # **长段不做整段判定,直接交给段内细分。**
        # 长镜头里对打和讲解交替时,整段平均值毫无意义 —— 实测一个
        # 235 秒的镜头:里面有真对打,但被讲解部分稀释后整段腕速只有 0.61,
        # 整段一判就全丢了(而 refine_segment 只对"整段已通过"的段生效,
        # 根本没机会跑)。**顺序错了:该先按窗口判,而不是先按整段判。**
        # 短段仍用整段判定:窗口切不出几个,整段值就是最好的估计。
        long_seg = x["secs"] >= REFINE_MIN_S
        if not st:
            x["keep"] = False
            x["why"] = "跟不到人,算不出挥拍"
            continue
        if not long_seg and (st["peaks_per_s"] < SWING_PEAKS_PER_S
                             or st["speed_med"] < SWING_SPEED_MIN):
            # 挥拍不达标,但**看见球在飞就足以肯定**这段有效。
            # 只加不减:检不到球时不做任何判断,该丢还是丢。
            if st.get("hip_med", 0.0) >= HIP_MOVE_CONFIRM:
                continue          # 胯在动,肯定它
            fr_ = ball_flight_rate(path, x["start"] / fps, x["end"] / fps)
            x["flight"] = fr_
            if fr_ < BALL_FLIGHT_CONFIRM:
                x["keep"] = False
                x["why"] = ("没有真正击球(每秒 %.2f 板,腕速 %.2f,"
                            "也没看到球在飞 %.2f/秒)"
                            % (x["peaks_per_s"], x["speed_med"], fr_))
                continue
        # 这里原来调 `ball_activity` 把球斑中位记进 x["ball_med"],
        # 但那个值**从没被任何地方读过** —— 每个视频白花约 48 秒(占 5%)。
        # 已删。函数本身保留:`inspect_condensed.py` 诊断时会直接调它。
        # 球判据现在的正确用法见 `ball_flight_rate`(看见球在飞=肯定有效)
        # 和 `ball_ever_seen`(整片没见过球=不是训练素材)。
    kept = [x for x in scored if x["keep"] and x["secs"] >= MIN_SEG_S]
    # 段内细分:长镜头里"打一阵停一阵"的停顿部分在这里被剔掉
    refined = []
    for x in kept:
        subs = refine_segment(path, x["start"], x["end"], fps,
                              x.get("_ser"), x.get("_dt"), x.get("_sfr"),
                              x.get("_hip"))
        for (sa, sb) in subs:
            y = dict(x)
            y.pop("_ser", None)          # 大数组别跟着往下传
            y.pop("_sfr", None)
            y.pop("_hip", None)
            y["start"], y["end"] = sa, sb
            y["secs"] = (sb - sa) / float(fps)
            refined.append(y)
    if verbose and len(refined) != len(kept):
        print("  段内细分:%d 段 -> %d 段(剔掉段内停顿)"
              % (len(kept), len(refined)), flush=True)
    kept = refined
    if not kept:
        return [], "没有一段连续 %.0f 秒以上真在击球的素材" % MIN_SEG_S

    groups = group_by_camera(path, kept)
    if verbose:
        print("  %d 个镜头 -> 留 %d 个 -> 归为 %d 个机位"
              % (len(shots), len(kept), len(groups)), flush=True)
    outs = []
    for gi, g in enumerate(groups, 1):
        ok, why, st = verdict(g, total / fps if fps else 0)
        if not ok:
            if verbose:
                print("     机位%d 废弃:%s" % (gi, why), flush=True)
            continue
        dst = "%s_cam%d.mp4" % (out_prefix, gi)
        p, err = render(path, g, fps, dst)
        if p:
            outs.append((p, st))
            if verbose:
                print("     机位%d 留用 %.0fs (%d 段) -> %s"
                      % (gi, st["有效总时长"], st["有效段数"], os.path.basename(p)), flush=True)
        elif verbose:
            print("     机位%d 输出失败:%s" % (gi, err), flush=True)
    if not outs:
        return [], "每个机位的素材都太碎或太少"
    return outs, None



if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    for p in sys.argv[1:]:
        print("%-40s %s" % (os.path.basename(p)[:40], describe(p)))
