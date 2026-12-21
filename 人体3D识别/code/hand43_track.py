# -*- coding: utf-8 -*-
"""hand43 · 手的整段跟踪：三个自由度的腕朝向 + 低维手指，全程在姿态参数空间里做。

输入（都已存在，不需要服务器、不需要新数据）：
  - 逐帧手部 21 点（HaMeR 原始输出，腕原点）：<DATA_ROOT>/_wb_040\\_hamer_result\\hamer_<段>.npz
  - H 档骨架（相机系 17 点）：<DATA_ROOT>/_wb_040\\npz\\<段>.npz
输出：<DATA_ROOT>/_claude_手部诊断\\out\\hand43_<段>.npz + 指标.csv（不覆盖 040 的任何文件）

思路（对应 2026-11-10 诊断出的四个毛病）：
  1. 逐帧 21 点 → 解析 IK → 「整手朝向 R0 + 15 个手指关节局部旋转」。此后只在这个空间里做统计，
     所以输出永远是一只骨长正确的手（治"模板骨头被平均短"）。
  2. 用上臂、前臂搭一个**前臂解剖坐标系**（前臂轴 u、肘屈伸轴 a、第三轴 c），把手的朝向写成相对前臂的
     三个解剖角：前臂旋前/旋后（绕 u）、腕屈/伸、桡/尺偏。三个都跟踪（治"只对齐了一个方向、手掌朝哪不管"）。
  3. 小手上逐帧模型常把手翻面。每帧列出 5 个假设：原样 / 深度镜像（倾斜方向反了）/ 绕手长轴翻 180°
     （掌背认反）/ 两者都翻 / 不信这一帧（用前臂中立位）。用解剖限位 + 前后帧连续做动态规划（Viterbi）
     选一条最合理的路径（治"乱摆"）。
  4. 选出来的相对旋转做带置信度的稳健平滑（Huber + 二阶差分）；置信度 = 手在画面里的大小 × 运动模糊。
     手大而清楚的帧基本照原样保留，手小而糊的帧多信前后帧——**不是一刀切冻结**（治"固定死不动"）。
     11-13 加：平滑强度再按"这一段观测实际有多吵"定（从数据里估噪声），且只在手臂没在甩的时候按噪声压——
     动力链：手腕快速转动只在手臂挥拍时出现（治"有些场次手像硬连在手腕上一样晃来晃去"）。
  5. 手指：握拍手整段一个握姿（置信度加权的稳健中位，在局部旋转空间里取）；非握拍手只保留 3 个主成分随时间
     缓慢变化（张开↔握拢这一类），其余取中位。

左手一律先镜像成右手处理，算完镜像回去。

用法：
  python analysis/hand43_track.py --self-test
  python analysis/hand43_track.py                # 跑 13 段，写 out/ 和 指标.csv
  python analysis/hand43_track.py --one H_hum40_v66_0_274
  可选：--raw-dir <逐帧手部结果目录>  --h-dir <H 档 npz 目录>  --out-dir <输出目录>
        （换了更好的逐帧模型/裁剪方式后，只要按同样格式存 hamer_<段>.npz 就能直接重跑）
"""
import csv
import glob
import json
import os
import sys
from paths import DATA_ROOT

# 11-13 实测：这台机器上多线程 OpenBLAS 解 365×365 方程要 0.5 秒（单线程 3 毫秒），一段长视频平滑一遍 20 秒都耗在这。
# 必须在第一次 import numpy 之前设；别的脚本先 import 了 numpy 就不起作用（那就自己在命令行设 OPENBLAS_NUM_THREADS=1）。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand43_mano as HM  # noqa: E402
import hand43_prior as HP  # noqa: E402
from hand43_mano import unit, exp_so3, log_so3, rot_between  # noqa: E402

DATA = os.environ.get("PINGPONG_DATA", DATA_ROOT)
SRC = os.path.join(DATA, "_wb_040")
H_DIR = os.path.join(SRC, "npz")                       # H 档骨架
RAW_DIR = os.path.join(SRC, "_hamer_result")           # 逐帧手部 21 点（hamer_<段>.npz：joints/meta）
OUT = os.path.join(DATA, "_claude_手部诊断", "out")


def _arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10

CFG = dict(
    # 解剖限位（度）——只用来否决"人做不到的姿态"，不用来判方向（方向靠前后帧）。
    # 来源（已核）：Lendner 2019（Hand 14(3):352，306 只健康腕）屈 74±13、伸 67±14、桡偏 29±11、尺偏 39±12；
    # CDC Soucie 2011 旋前 77-82、旋后 85-91。取均值 + 约 1.5-2 个标准差，给个体差异留余量。
    # 零位按 ISB（Wu 2005 §4.2.2）：屈肘 90°、拇指指向肩（掌心法向 ∥ 肘屈伸轴）。
    lim_twist=(-95.0, 100.0),     # 旋前(−) / 旋后(+)
    lim_flex=(-90.0, 95.0),       # 背伸(−) / 掌屈(+)
    lim_dev=(-60.0, 45.0),        # 尺偏(−) / 桡偏(+)；屈伸与偏斜合成椭圆限位（角上不放宽）
    lim_soft=15.0,
    twist_off_rel=0.35,           # 肘角 sin 低于它（肘几乎伸直）就不判旋前旋后限位：此时肩旋和前臂旋分不开
    # Viterbi
    vit_sigma_lim=15.0,           # 超出限位多少度算"1 个单位代价"
    vit_sigma_v=35.0,             # 静止时：相邻帧相对转动多少度算"1 个单位代价"
    vit_sigma_k=1.5,              # 动起来时 σ 再加 k × 前臂自身的角速度（°/帧）——前臂在甩，手也在甩
    # 文献（已核）：反手拉腕伸峰值 993-1117°/s（Bańkosz 2018）、球拍伸 1253±380°/s（Xia 2020）
    # → 30fps 下 33-45°/帧，前挥只有 3-4.5 帧。所以 σ、平滑、离群门限都必须随速度放宽，否则会把真动作抹掉。
    vit_cap=9.0,                  # 转动代价封顶（真快动作不能被无限惩罚）
    vit_bias=(0.0, 0.3, 0.6, 0.9),  # 原样 / 深度镜像 / 翻面 / 都翻 的固定偏置（略偏向原样）
    vit_prior=(1.0, 3.0),         # "不信这一帧"的代价 = a + b×置信度
    # 平滑
    smooth_lam=3.0,               # 静止时的二阶差分权重
    lam_speed=4.0,                # 前臂角速度（°/帧）到这个数时平滑权重降到 1/2；合成快挥拍上扫过：4→峰值保留 88-98%，8→73-79%，不随速度变→只剩 46-50%
    huber_deg=20.0,               # 静止时的离群门限
    huber_k=1.0,                  # 门限再加 k × 前臂角速度（°/帧）
    prior_mu=0.002,               # 向中立位的极弱回拉（只在完全没观测时起作用）
    # 11-13 按"这一段观测实际有多吵"定平滑强度（经验贝叶斯）：用选中路径的二阶差分在 ±noise_win 帧里估噪声 σ（每轴，度），
    # σ 比 noise_ref_deg 大多少，数据权重就按 (ref/σ)² 降多少（= 平滑加强多少）。清楚的段（v70 σ≈1-2°）不受影响，
    # 吵的段（v74_0_113 σ≈18°）手臂没在甩时平滑约强 20 倍。依据：RTMW（独立 2D 手点）对照里，一刀切加强平滑只在吵的段
    # 让手和 RTMW 对得更准，在清楚的段反而略差——所以按段、按帧定。
    # 11-13 扫过 ref 4/6/8 × 门控 4/6/8（6 段真视频 + 合成 3 个种子）：不开 → 手相对角加速度中位 7.6/4.6/4.1/3.3（v71_0_89、v71_407、
    # v74_0_113、v72_0_367），快挥峰值保留 84%；ref4 门4 → 5.4/2.9/2.5/2.1、峰值 78%；ref4 门6 → 4.6/2.5/2.2/2.0 但峰值 73%（贴线）；
    # 不门控 ref6 → 3.6/2.6/2.2/2.4 但峰值 67%（不及格）。RTMW 2D 吻合度各档都一样（均值 0.309 vs 0.312）：去掉的不是画面上看得见的真动作。
    # ★ 同日第二轮（用户看了页面：「动作特征被磨掉了不少，看不出是在挥拍发力了」）：上面这档把转折点从 95% 压到 88%、
    #   挥拍时转速 15.8→12.7°/帧——用户说对了。改成门控 2 + 钉转折点（anchor_*，见下），转折点 103%、转速 14.6。
    noise_ref_deg=4.0,            # 噪声 σ 在这以下照旧（v70 σ≈1-2°、v66 σ≈4°）
    noise_win=15,
    noise_gate=2.0,               # 动力链：手臂在甩（前臂角速度 ≥ 这个数 °/帧）的那几帧不按噪声加平滑——真挥拍时手腕本来就转得快，
                                  # 只在手臂没怎么动的时候压"手自己在晃"。门控用的前臂角速度先按 σ=om_smooth 帧平滑，免得骨架抖被当成在甩
    om_smooth=1.5,
    # 保极值（11-13 用户要求）：平滑只去抖，不把甩到最远的那一下往回收。见 extrema_anchors()。
    # 13 段实测（转折点保留 / 手相对角加速度中位 / 挥拍时转速 °/帧 / 和 RTMW 2D 手点误差均值）：
    #   旧（不按噪声、不钉）95% / 3.2 / 15.8 / 0.312；按噪声压（门控 4）88% / 2.3 / 12.7 / 0.309——把转折点往回收了，用户看出来了；
    #   钉转折点 + 门控 2（现用）103% / 3.2 / 14.6 / 0.319。代价：RTMW 误差略升 2%（钉住的极值里有一部分是检测本身的误差）。
    #   试过不行的：三阶差分（罚加加速度）更抖；不按噪声只钉点抖动 4.3；用户定"真实性优先"，所以取这一档。
    smooth_order=2,
    anchor_on=True,
    anchor_w=50.0,                # 锚点权重（数据权重 ≤1）：基本钉死
    anchor_lam_light=0.3,         # 找转折点用的轻平滑
    anchor_k=3.0,                 # 显著度 ≥ k × 本地噪声 σ
    anchor_min_deg=8.0,           # 且 ≥ 这么多度
    anchor_min_width=3,           # 顶上至少停 3 帧（单帧乱跳钉不上）
    anchor_win=8,
    anchor_min_noise=2.0,
    anchor_obs_only=True,         # 只在有真实检测的帧上钉（见 extrema_anchors 里 11-14 的说明）
    anchor_fit=3,                 # 锚点值：原始观测 ±anchor_fit 帧的加权二次拟合（±2 时合成快挥幅度多甩 25%，±3 降到 15%）
    flip_trust=0.6,               # 被判成翻面/镜像的帧，数据权重打折
    # 置信度
    hand_len_m=0.19,
    size_px=(20.0, 80.0),         # 手 ≤20px 置信度≈0，≥80px 置信度=1
    exposure=0.5,                 # 曝光时间占帧间隔的比例（不知道，取中间值）
    blur_frac=0.25,               # 模糊长度达到手长的 25% 时置信度减半
    # 模糊按"指尖速度"估：腕的像素速度 + 前臂角速度 × 手长（腕不动、手在甩的反手拧拉也算糊）
    # 手指
    free_pcs=3,
    free_lam=30.0,
    grip_shrink=10.0,             # 握姿向"高清段握姿先验"收缩的等效帧数
    dom_stiff=10.0,               # 握拍手的手指平滑强度倍数（握着拍，手指基本不动）
    dom_ratio=1.25,               # 两只手腕速 RMS 之比超过它才敢说谁是握拍手，否则两只手一视同仁
    # ---- 乒乓球常识 + 生物力学（hand43_prior.py）。用户 11-13：「手被挡住了需要根据常识和生物力学来进行最大程度的推测」
    # 只给握拍手用；know_on=False 时和原来逐位相同。
    know_on=True,
    know_grip="truth",            # 握法从哪来："truth" = grip_truth.json 里用户确认的（没有就当不知道）；"none" = 一律当不知道（两面取其一，查循环论证用）
    # ★用户 11-15：「手部拍的清晰的话手部模型的识别就是挺准确的，我们需要猜的一般是手部被挡住的帧」
    #   「不能过度修正，应该以真实还原为主」。所以常识**只在看不清的帧上起作用**，看得清的帧完全跟检测走。
    # "看得清" = 手够大、不糊（conf）而且检测自己稳（原始识别前后帧不乱跳）。conf 只由骨架算、看不见遮挡——
    #   用户标的 4 帧 conf 都有 0.79-0.88，检测却是错的；它们的共同点是那一带检测在乱跳（噪声 σ 6-17°）。
    #   11-15 实测（改之前）：检测很稳（σ<3°）的 370 帧只有 2% 被常识改了 30° 以上，σ>12° 的 443 帧有 50%；
    #   但按 conf 分，最高一档（≥0.85，981 帧）仍有 17% 被改——所以门控必须看"稳不稳"，不能只看 conf。
    know_clear_noise=4.0,         # 原始识别的噪声 σ 在这以下算"稳"（和 noise_ref_deg 同一个数）；清晰度 q = conf × min(1, (这个数/σ)²)
    know_clear_hi=0.75,           # q ≥ 它：看得清，常识权重 0
    know_clear_lo=0.45,           # q ≤ 它：看不清，常识全开；中间线性过渡
    know_w_rule=1.0,              # 规则代价进选路的权重（选路里 1 个单位 ≈ 超限 15° ≈ 相邻帧转 35°）
    know_w_unclear=1.0,           # 观测越不可信，常识越重：权重 ×(1 + 这个数 ×(1 − 置信度))
    know_back_margin=-0.15,       # 规则 2（击球面不朝后）：击球面法向·正前方 低于它开始罚——准备姿势拍面侧着（≈0）不罚
    know_back_scale=0.45,         #   完全朝后（−1）≈ 3.6 个单位
    know_lead_v0=0.5,             # 规则 3（迎球面）的前挥门控：手腕前向速度（米/秒）从 v0 到 v1 线性拉满。
    know_lead_v1=1.5,             #   骨架腕速被平滑压过（13 段前挥峰只有 1-3 米/秒），所以门槛定得低
    know_lead_margin=-0.3,        #   击球面法向·运动方向 低于它开始罚。11-15 从 +0.1 放宽到 −0.3：搓球时拍面仰着朝上、拍子往前下方送，
                                  #   法向和拍子运动方向的夹角本来就可以超过 90°（球自己在往拍面上撞），原来的 +0.1 会把搓球拍面往竖直拉。
                                  #   用户 11-15：「这是一个搓球，本来就是应该朝上的，甚至比模型拟合的还要夸张一点」。只拦"明显用背面追球"。
    know_lead_scale=0.5,          #   完全背着（−1）≈ 2 个单位
    know_face_on=False,           # 规则 3b（前挥时击球面朝向对面）11-15 关掉：它不是物理上的必然——搓球拍面朝上、往前切球拍面侧着都是真动作
                                  #   （用户 11-15：v72 前挥拍面侧着「是往前切球导致的，是正常的」）。硬规则只留物理上不可能的：
                                  #   握法决定的击球面、击球面朝后、明显用背面追球。"拍面该多仰多压"以后按技术给软区间，现在不猜。
    know_face_margin=0.3,         #   （关着；留着参数方便以后按技术开）
    know_face_scale=0.35,
    know_pen_twist_lo=0.0,        # 规则 5（直板习惯性旋后）：旋后角低于它（开始旋前）才罚
    know_pen_twist_scale=40.0,    #   旋前 40° = 1 个单位，旋前 62°（v71_0_89 认翻时的样子）≈ 2.4
    know_swing_distrust=0.3,      # 前挥击球那几帧少信检测：这几帧手被拍子挡、又糊，"不信这一帧、按常识推"的代价按前挥门控最多打 7 折。
                                  # 11-14 扫过 0 / 0.3 / 0.6：0 时用户指出的发球帧（v71_407 第 223 帧，被挡住）修不对；0.3 和 0.6 都能修对，
                                  # 其余指标几乎不变（直板推测帧 18% / 19% / 21%）——取够用的最小值，免得挥拍时过多用推的顶替检测。
    know_flip_extra=1.5,          # 开了常识后，"翻面/都翻"两个假设的固定偏置再加这么多。依据（11-14 实测，RTMW 独立 2D 手点）：
                                  # 干净段 97-100% 的帧是"原样/深度镜像"比"翻面/都翻"更吻合画面（吵的段 62-92%）——翻面会把拇指侧换边，画面上对不上；
                                  # 而原样和深度镜像在画面上分不出来（2D 误差 0.29 对 0.31），这一对才该由常识来定。不加的话常识会在镜像和翻面之间随便挑
                                  # （v71_0_89 挑了 28 帧翻面，和 2D 手点的误差从 0.30 涨到 0.51）。
    know_play_face=0.2,           # 规则 4：身体朝向·正前方 低于它（转身、走动）就不管
    # 试验（11-14，默认关）："哪一面朝镜头"的证据。任务-048 用 RacketVision 认出每帧镜头看到的是红面还是黑面；知道这个人
    # 正手面贴的是什么颜色（grip_truth.json 的 forehand_rubber，用户确认），就得到"这一帧正手面朝不朝镜头"——
    # 这正好是画面上能直接看到、又恰好能分辨"深度镜像"的证据（镜像会把朝镜头的那一面换掉）。
    # 球拍检测是组员的方向，要不要正式接进来由用户定；这里只留离线试验的入口。
    # ★更正（11-14）：提交 63bf646 的说明里写"直板一致率 不用常识 42.6% → 线上 83.3%"，那是按"直板击球面都是红胶皮"算的；
    #   用户随后说直板那几位"有的是正手红胶皮，有的是黑胶皮，我们就不参考了"——这个数不能当证据，已撤回。
    #   只有胶皮颜色确认过的段（v72-74，正手黑胶皮）能用：横板 96.2% → 97.2%。直板对不对仍以用户在 v71 标的 4 帧为准。
    know_color_dir="",            # 证据目录：<目录>/<段名>.npy，(T,) int8：+1 正手面朝镜头 / −1 反手面朝镜头 / 0 不知道。空 = 不用
    know_w_color=1.5,             # 和证据相反的假设加多少代价（完全相反 ≈ 4 × 这个数）
    know_pen_roll_deg=0.0,        # 试验开关：直板的红面在标准直板手里绕拍柄"立起来"多少度（0 = 用户调整台存档原样）。
                                  # 11-14 量到：立起来 45-60° 时 5 段直板（3 个人）红面明显朝前的帧 42% → 86-89%，已标的反手推挡拍面
                                  # 变成竖直朝前——说明标准直板手里拍面贴手掌贴得太平。**标准手是用户的，要改请用户在调整台里调**；
                                  # 这个开关只用来在用户改之前量"改了会怎样"，以及给选路用的击球面方向做同样的修正。
    know_hab_min=15,              # "平时的握拍姿态"至少要这么多可信帧，否则用握法默认值
    know_hab_conf=0.5,
    know_comfort=(40.0, 30.0, 20.0),   # 推姿态时离"平时姿态"多远算 1 个单位（旋前旋后 / 屈伸 / 桡尺偏，度）
    know_w_inf=0.15,              # 推出来的姿态当弱观测交给平滑的权重（真观测 ≤1）
    # ---- 规则 6：按组员逐拍标的技术定击球面（任务-053 加的）
    #   **用户 11-18 定：默认关掉（False）**——标注只当考卷、不当规则（CLAUDE.md「标注是考卷不是规则」）。
    #   "这一拍的拍面该仰还是该压"应该由模型自己从画面/物理判，不能靠人标的动作名喂进去；
    #   规则 6 只在做"技术定拍面"的对照实验时用 cfg 临时打开，生产一律关。
    #   窗口表见 analysis/hum53_tech_labels.py（从只读快照导出），tech_windows() 在 hand43_prior。
    know_tech_on=False,
    know_tech_labels=os.path.join(DATA, "_wb_053", "tech_labels.json"),
    know_tech_search=15,          # 标注 ±15 帧里前向腕速最大的那一帧当击球帧（组员标的时刻多为整秒，同 exam.py 的 hits）
    know_tech_win=5,              # 击球帧 ±5 帧是这一拍的窗口
    know_tech_margin=0.30,        # 搓球类：击球面·上 低于它开始罚。0.30 ≈ 拍面至少抬起 17.5°（搓球实际开拍 20-45°）。
                                  #   先试过 0.05：拍面只"差一点点"（v66 −0.12、v73_1265 −0.15）时罚分只有 0.3-0.5，
                                  #   压不过"少信检测、按常识推"的代价，那两拍仍停在盖着；0.30 才把三处搓球稳定翻正。
    know_tech_scale=0.30,         #   完全盖着（−1）≈ 19 个单位，足以盖过 know_flip_extra=1.5（只在窗口里）
    know_tech_up_hi=0.5,          # 上旋类：击球面·上 高于它开始罚（不能仰得像搓球）
    know_tech_up_scale=0.30,      #   仰到 0.8 ≈ 1 个单位（够拦住"拍面朝上来一个上旋球"，不硬压正常弧圈）
    dom_lam_mult=1.0,             # 握拍手额外平滑倍数。11-13 在 v66 上试过：×2/×3 只把帧间转动 p90 从 17° 降到 15°/14°，却让快挥拍峰值保留从 88% 掉到 80%/76%——抖动主要来自观测（直板拍面挡住手掌），不是平滑不够，所以不开
)

E_Y = np.array([0.0, 1.0, 0.0])


# ---------------------------------------------------------------- 前臂解剖坐标系
def forearm_frames(sh, el, wr, win=3):
    """右臂约定。返回 F (T,3,3) 列=(a 肘轴/外侧, u 前臂轴, c)，rel (T,) = sin(肘角) 可靠度。

    中立位（肘屈、拇指朝上）时手的 (手背向, 纵向, 拇指向) 正好等于 (a, u, c)。
    肘接近伸直时 a 定不准：对 a 做按可靠度加权的时间平滑，再对 u 正交化。
    """
    u = unit(wr - el)
    b = unit(sh - el)
    cr = np.cross(u, b)
    s = np.linalg.norm(cr, axis=1)
    a_raw = cr / np.maximum(s[:, None], 1e-9)
    T = len(u)
    a = np.zeros((T, 3))
    for t in range(T):
        lo, hi = max(0, t - win), min(T, t + win + 1)
        k = np.exp(-0.5 * ((np.arange(lo, hi) - t) / max(win / 2.0, 1e-6)) ** 2)
        wgt = k * s[lo:hi] ** 2
        v = (a_raw[lo:hi] * wgt[:, None]).sum(0)
        a[t] = v
    # 整段都接近伸直的极端情况：用前一帧的 a
    for t in range(T):
        if np.linalg.norm(a[t]) < 1e-6:
            a[t] = a[t - 1] if t > 0 else np.array([1.0, 0, 0])
    a = unit(a - (a * u).sum(1, keepdims=True) * u)
    c = np.cross(a, u)
    F = np.stack([a, u, c], axis=2)
    return F, s


# ---------------------------------------------------------------- 腕的三个解剖角
def _rot_y(deg):
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def wrist_angles(W):
    """相对旋转 W（手相对前臂）→ (旋前旋后 φ, 屈伸 f, 桡尺偏 d)，单位度。

    W = R_y(φ) · S：先在前臂上绕前臂轴转 φ（旋前/旋后发生在前臂），再在转过的坐标系里摆动 S（腕）。
    """
    W = np.asarray(W, np.float64)
    # 四元数的 (w, y) 分量给出绕 y 的扭转
    qw = 0.5 * np.sqrt(max(1.0 + W[0, 0] + W[1, 1] + W[2, 2], 1e-12))
    qy = (W[0, 2] - W[2, 0]) / (4.0 * qw)
    if qw < 1e-4:                                    # 接近 180° 的旋转，用数值稳定的办法
        rv = log_so3(W)
        th = np.linalg.norm(rv)
        qw, qy = np.cos(th / 2.0), np.sin(th / 2.0) * (rv[1] / max(th, 1e-12))
    phi = np.degrees(2.0 * np.arctan2(qy, qw))
    phi = (phi + 180.0) % 360.0 - 180.0
    S = _rot_y(-phi) @ W
    s = S[:, 1]
    f = np.degrees(np.arctan2(-s[0], s[1]))
    d = np.degrees(np.arcsin(np.clip(s[2], -1.0, 1.0)))
    return np.array([phi, f, d])


def wrist_compose(phi, f, d):
    fr, dr = np.radians(f), np.radians(d)
    s = np.array([-np.sin(fr) * np.cos(dr), np.cos(fr) * np.cos(dr), np.sin(dr)])
    return _rot_y(phi) @ rot_between(E_Y, s)


def twist_gate(rel, cfg=CFG):
    """旋前旋后限位的可信度：肘越直越不可信，sin(肘角) < twist_off_rel 时为 0。"""
    r0 = cfg["twist_off_rel"]
    return float(np.clip((rel - r0) / r0, 0.0, 1.0))


def limit_excess(ang, rel=1.0, cfg=CFG):
    """超出限位多少度：[旋前旋后, 腕摆动（屈伸×偏斜的椭圆）, 0]。"""
    out = np.zeros(3)
    lo, hi = cfg["lim_twist"]
    out[0] = max(lo - ang[0], 0.0, ang[0] - hi) * twist_gate(rel, cfg)
    f, d = ang[1], ang[2]
    Fl = cfg["lim_flex"][1] if f >= 0 else -cfg["lim_flex"][0]
    Dl = cfg["lim_dev"][1] if d >= 0 else -cfg["lim_dev"][0]
    r = np.hypot(f / Fl, d / Dl)
    if r > 1.0:
        out[1] = (r - 1.0) * np.hypot(f, d) / r      # 沿径向超出的度数
    return out


def soft_clamp(ang, rel=1.0, cfg=CFG):
    out = np.array(ang, np.float64)
    soft = cfg["lim_soft"]
    for i, key in enumerate(("lim_twist", "lim_flex", "lim_dev")):
        if i == 0 and twist_gate(rel, cfg) <= 0.0:
            continue                                  # 肘几乎伸直：旋前零位本身不可信，不夹
        lo, hi = cfg[key]
        x = out[i]
        if x > hi:
            out[i] = hi + soft * np.tanh((x - hi) / soft)
        elif x < lo:
            out[i] = lo - soft * np.tanh((lo - x) / soft)
    return out


def geo_deg(A, B):
    return float(np.degrees(np.linalg.norm(log_so3(A.T @ B))))


# ---------------------------------------------------------------- 稳健平滑（Whittaker + Huber IRLS）
_DIFF = {2: (1.0, -2.0, 1.0), 3: (-1.0, 3.0, -3.0, 1.0)}


def robust_smooth(Y, w, lam, huber, mu=0.0, x0=None, iters=8, order=2, anchors=None, w_anchor=0.0,
                  soft=None, w_soft=None):
    """Y (T,D) 观测（缺测行 w=0），w (T,) 数据权重。最小化
       Σ w_t ρ_t(|x_t−y_t|) + Σ lam_t |Δ^order x_t|² + mu Σ|x_t−x0|² + w_anchor Σ_锚点 (x_td − a_td)²。
       lam、huber 可以是标量，也可以逐帧给（快动作处小一点、宽一点）。
       order=2 罚加速度（老做法：会把峰往中间压）；order=3 罚加加速度（最小加加速度 = 人随意运动的经典模型，
       Flash & Hogan 1985；局部是抛物线的峰不受罚，所以同样去抖、峰被压得少）。
       anchors (T,D)：每一维单独的"必须经过"的点（NaN = 没有），不参与 Huber 降权。
       soft (T,D) + w_soft (T,)：按常识推出来的姿态（NaN = 没有）。它是先验不是测量，也不参与 Huber 降权/剔除——
       11-14 踩过：把它当普通弱观测时，连续十几帧都靠推的地方（v74_0_113 第 13-28 帧）被 IRLS 当离群点全扔了，
       曲线顺着边上一两帧检测的走势甩到 ±110°。"""
    Y = np.asarray(Y, np.float64)
    T, D = Y.shape
    w = np.asarray(w, np.float64).copy()
    w[~np.isfinite(Y).all(1)] = 0.0
    Yz = np.where(np.isfinite(Y), Y, 0.0)
    if x0 is None:
        x0 = np.zeros(D)
    k = len(_DIFF[order])
    if T < k:
        m = w.sum()
        return np.tile((Yz * w[:, None]).sum(0) / m if m > 0 else x0, (T, 1))
    Dm = np.zeros((T - k + 1, T))
    for i in range(T - k + 1):
        Dm[i, i:i + k] = _DIFF[order]
    lam_all = np.broadcast_to(np.asarray(lam, np.float64), (T,))
    lam_v = lam_all[(k - 1) // 2:(k - 1) // 2 + T - k + 1]                 # 差分以中间帧为准
    huber = np.broadcast_to(np.asarray(huber, np.float64), (T,))
    P = Dm.T @ (lam_v[:, None] * Dm) + mu * np.eye(T)
    if anchors is not None and w_anchor > 0:
        anchors = np.asarray(anchors, np.float64)
        wa = np.where(np.isfinite(anchors), w_anchor, 0.0)                 # (T,D)
        az = np.where(np.isfinite(anchors), anchors, 0.0)
    else:
        wa = None
    if soft is not None and w_soft is not None and np.isfinite(soft).any():
        soft = np.asarray(soft, np.float64)
        ws = np.where(np.isfinite(soft), np.asarray(w_soft, np.float64)[:, None], 0.0)
        if wa is None:
            wa, az = np.zeros((T, D)), np.zeros((T, D))
        ws = np.where(wa > 0, 0.0, ws)                                     # 已经钉了转折点的地方不叠加
        az = np.where(ws > 0, np.where(np.isfinite(soft), soft, 0.0), az)
        wa = wa + ws
    r = np.ones(T)
    X = None
    for it in range(iters):
        wd = w * r
        if wa is None:
            A = np.diag(wd) + P
            X = np.linalg.solve(A, wd[:, None] * Yz + mu * x0[None, :])
        else:
            X = np.zeros((T, D))
            for d in range(D):                                             # 锚点逐维不同，逐维解
                A = np.diag(wd + wa[:, d]) + P
                X[:, d] = np.linalg.solve(A, wd * Yz[:, d] + mu * x0[d] + wa[:, d] * az[:, d])
        res = np.linalg.norm(X - Yz, axis=1)
        r_new = np.where(res > huber, huber / np.maximum(res, 1e-12), 1.0)
        if it >= 2:
            r_new = np.where(res > 3.0 * huber, 0.0, r_new)      # 离得太远的直接不信（先 Huber 两轮站稳再剔）
        if np.abs(r_new - r).max() < 1e-3:
            break
        r = r_new
    return X


def extrema_anchors(Y, w, noise_deg, huber, cfg=None):
    """用户 11-13：「不要将最大值和最小值都往中间压，手臂往外伸的时候最外侧不要往回收，就能保留突出去的发力感」。
    找"真的转折点"（甩到最远、转回来的那一帧），把它钉住，平滑只在转折点之间去抖。
    逐维（相对前臂的旋转向量三维，约等于 屈伸/旋前旋后/偏斜）：
      1. 先很轻地稳健平滑一遍（只去单帧跳点），在上面找局部最大/最小；
      2. 算"显著度"：往两边各看 anchor_win 帧，峰比两边最低处都高出多少；要 ≥ anchor_k × 本地噪声 σ 且 ≥ anchor_min_deg；
      3. 算"宽度"：离峰半个显著度以内的连续帧数要 ≥ anchor_min_width——真转折点速度过零、会在顶上停留几帧，
         单帧乱跳（认错翻面）只有 1 帧宽，钉不上；
      4. 锚点值 = 原始观测在 ±2 帧里的加权二次拟合在这一帧的值（不用平滑后的值——那已经被压过了）。
    返回 (T,D) 锚点（NaN = 不钉）。"""
    cfg = cfg or CFG
    Y = np.asarray(Y, np.float64)
    T, D = Y.shape
    A = np.full((T, D), np.nan)
    if T < 5:
        return A
    xl = robust_smooth(Y, w, cfg["anchor_lam_light"], huber)
    sig = np.radians(np.maximum(np.asarray(noise_deg, np.float64), cfg["anchor_min_noise"]))
    sig = np.broadcast_to(sig, (T,))
    win = cfg["anchor_win"]
    ok = np.isfinite(Y).all(1) & (np.asarray(w) > 0)
    # 11-14 修：只在有真实检测的帧上钉。原来没检测的空档里也会钉——空档中间的曲线是轻平滑外推出来的，凸起处被当成
    # "真转折点"、用外推值钉死（v74_0_113 第 13-28 帧整段没检测，中间被钉在 ±110° 人做不到的角度上）。
    obs_only = cfg.get("anchor_obs_only", True)
    for d in range(D):
        for sgn in (1.0, -1.0):
            v = sgn * xl[:, d]
            for t in range(1, T - 1):
                if not (v[t] >= v[t - 1] and v[t] > v[t + 1]):
                    continue
                if obs_only and not ok[t]:
                    continue
                lo, hi = max(0, t - win), min(T, t + win + 1)
                prom = min(v[t] - v[lo:t].min(), v[t] - v[t + 1:hi].min())
                if prom < max(cfg["anchor_k"] * sig[t], np.radians(cfg["anchor_min_deg"])):
                    continue
                half = v[t] - prom / 2.0
                n, i = 1, t - 1
                while i >= 0 and v[i] >= half:
                    n, i = n + 1, i - 1
                i = t + 1
                while i < T and v[i] >= half:
                    n, i = n + 1, i + 1
                if n < cfg["anchor_min_width"]:
                    continue
                hf = cfg.get("anchor_fit", 2)
                idx = [j for j in range(t - hf, t + hf + 1) if 0 <= j < T and ok[j]]
                if len(idx) >= 4:
                    s = np.array(idx, np.float64) - t
                    G = np.stack([np.ones_like(s), s, s * s], 1)
                    ww = np.asarray(w, np.float64)[idx]
                    coef = np.linalg.lstsq(G * np.sqrt(ww)[:, None], Y[idx, d] * np.sqrt(ww), rcond=None)[0]
                    A[t, d] = coef[0]
                else:
                    A[t, d] = xl[t, d]
    return A


def gauss_smooth(x, sig):
    """沿时间（第 0 维）做高斯平滑，两端按实际覆盖的权重归一。"""
    x = np.asarray(x, np.float64)
    T = len(x)
    if sig <= 0 or T < 3:
        return x.copy()
    r = int(np.ceil(3 * sig))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    out = np.zeros_like(x)
    for t in range(T):
        lo, hi = max(0, t - r), min(T, t + r + 1)
        kk = k[lo - t + r:hi - t + r]
        out[t] = np.tensordot(kk, x[lo:hi], axes=(0, 0)) / kk.sum()
    return out


def local_noise_deg(Y, win=15):
    """Y (T,3) 旋转向量（弧度，缺测 NaN）。用二阶差分在 ±win 帧里估白噪声 σ（每轴，度）：
    白噪声的二阶差分每轴方差 = 6σ²，三轴平方和的中位 ≈ 6σ²×2.366（χ²₃ 中位）。用中位是为了不让几帧真挥拍把噪声估大。
    估不出来的帧用整段中位补；整段都估不出来就返回 0（=不调整）。"""
    T = len(Y)
    e = np.full(T, np.nan)
    if T >= 3:
        d = Y[:-2] - 2.0 * Y[1:-1] + Y[2:]
        ok = np.isfinite(d).all(1)
        e[1:-1][ok] = (d[ok] ** 2).sum(1)
    s = np.full(T, np.nan)
    for t in range(T):
        w = e[max(0, t - win):t + win + 1]
        w = w[np.isfinite(w)]
        if len(w) >= 5:
            s[t] = np.degrees(np.sqrt(np.median(w) / (6.0 * 2.366)))
    if np.isfinite(s).any():
        s[~np.isfinite(s)] = np.nanmedian(s)
    else:
        s[:] = 0.0
    return s


def raw_noise_deg(W0, valid, win=15):
    """原始识别（没经过任何改判）自己有多跳：相邻帧相对转动的差分，在 ±win 帧里取中位估噪声 σ（每轴，度）。
    和 local_noise_deg 同一个公式（白噪声的二阶差分每轴方差 6σ²），只是用相对转动来算，不怕旋转向量在 180° 附近绕回。
    估不出来的帧（附近检测太少）用整段中位补；整段都估不出来就当很跳（返回一个大数）——没有检测就谈不上看得清。"""
    T = len(W0)
    inc = np.full((T, 3), np.nan)
    for t in range(T - 1):
        if valid[t] and valid[t + 1]:
            inc[t] = log_so3(W0[t].T @ W0[t + 1])
    e = np.full(T, np.nan)
    for t in range(1, T - 1):
        if np.isfinite(inc[t - 1]).all() and np.isfinite(inc[t]).all():
            e[t] = ((inc[t] - inc[t - 1]) ** 2).sum()
    s = np.full(T, np.nan)
    for t in range(T):
        w = e[max(0, t - win):t + win + 1]
        w = w[np.isfinite(w)]
        if len(w) >= 5:
            s[t] = np.degrees(np.sqrt(np.median(w) / (6.0 * 2.366)))
    if np.isfinite(s).any():
        s[~np.isfinite(s)] = np.nanmedian(s)
    else:
        s[:] = 999.0
    return s


def weighted_median(X, w):
    """逐列加权中位数。X (N,D)，w (N,)。"""
    X = np.asarray(X, np.float64)
    w = np.asarray(w, np.float64)
    out = np.zeros(X.shape[1])
    for d in range(X.shape[1]):
        o = np.argsort(X[:, d])
        cw = np.cumsum(w[o])
        out[d] = X[o, d][min(np.searchsorted(cw, 0.5 * cw[-1]), len(o) - 1)]
    return out


# ---------------------------------------------------------------- 单只手（右手约定）
def _viterbi(un, Wh, sig_v, cap):
    """5 个假设的动态规划：un (T,5) 每帧每个假设自己的代价（≥1e9 = 不可用），转移代价 = (相邻帧相对转角/σ)²，封顶 cap。"""
    T = len(un)
    INF = 1e9
    cost = un[0].copy()
    back = np.zeros((T, 5), int)
    for t in range(1, T):
        new = np.full(5, INF)
        for j in range(5):
            if un[t, j] >= INF:
                continue
            best, bi = INF, 0
            for i in range(5):
                if cost[i] >= INF:
                    continue
                dd = geo_deg(Wh[t - 1, i], Wh[t, j])
                c = cost[i] + min((dd / sig_v[t]) ** 2, cap)
                if c < best:
                    best, bi = c, i
            new[j] = best + un[t, j]
            back[t, j] = bi
        cost = new
    state = np.zeros(T, int)
    state[-1] = int(np.argmin(cost))
    for t in range(T - 1, 0, -1):
        state[t - 1] = back[t, state[t]]
    return state, float(cost.min())


def track_hand(mano, arm, J, focal, fps=30.0, is_dom=True, grip_prior=None, cfg=CFG, know=None):
    """arm (T,3,3)=肩/肘/腕（相机系，右臂约定）；J (T,21,3) 逐帧手部点（腕原点，可含 NaN）。
    know：乒乓球常识要用的东西（只给握拍手）= dict(ctx=hand43_prior.context() 的结果, grip="pen"/"shake"/None,
          a_face=红色正手面法向在手模板系里的单位向量, rpb=是否直板横打)；None 或 cfg["know_on"]=False 时不用常识。

    返回 dict：R0 (T,3,3) 整手朝向（模板→相机）、theta (T,45)、scale、angles (T,3) 最终解剖角、
    angles_obs (T,3)、state (T,)、conf (T,)、W_obs/W_fin 等。
    """
    T = len(arm)
    sh, el, wr = arm[:, 0], arm[:, 1], arm[:, 2]
    F, rel = forearm_frames(sh, el, wr)
    E = mano.E_rest
    P_ref = np.eye(3) - 2.0 * np.outer(mano.n_rest, mano.n_rest)      # 掌面反射（模板里）
    R_B = exp_so3(mano.p_rest * np.pi)                                 # 绕手长轴翻 180°

    # ---- 前臂自身的角速度（°/帧）：动作快不快的"不依赖手部检测"的指标
    def _omega(Fx):
        o = np.zeros(T)
        if T > 1:
            dd = np.array([geo_deg(Fx[t], Fx[t + 1]) for t in range(T - 1)])
            o[1:] = dd
            o[0] = dd[0]
            o = np.maximum(o, np.r_[o[1:], o[-1]])              # 取前后两段里大的那个
        return o
    om = _omega(F)
    # 门控用的"手臂在不在甩"：先滤掉骨架的帧间抖动再算（只用于按噪声加平滑的门控，别处仍用 om）
    if cfg.get("om_smooth", 0) > 0 and T > 2:
        gs = lambda x: gauss_smooth(x, cfg["om_smooth"])  # noqa: E731
        om_g = _omega(forearm_frames(gs(sh), gs(el), gs(wr))[0])
    else:
        om_g = om

    # ---- 置信度：手在画面里多大 × 糊不糊（模糊按指尖速度：腕的像素速度 + 前臂转动 × 手长）
    z = np.maximum(wr[:, 2], 0.3)
    hand_px = focal * cfg["hand_len_m"] / z
    v = np.zeros(T)
    if T > 1:
        img = wr[:, :2] / z[:, None] * focal
        d = np.linalg.norm(np.diff(img, axis=0), axis=1)
        v[1:] = d
        v[0] = d[0]
        v = np.maximum(v, np.r_[v[1:], v[-1]])
    v = v + np.radians(om) * hand_px
    blur_px = cfg["exposure"] * v
    lo, hi = cfg["size_px"]
    w_size = np.clip((hand_px - lo) / (hi - lo), 0.03, 1.0)
    w_blur = 1.0 / (1.0 + (blur_px / (cfg["blur_frac"] * hand_px)) ** 2)
    conf = w_size * w_blur

    # ---- 逐帧 IK + 5 个假设
    valid = np.isfinite(J).all(axis=(1, 2))
    theta = np.full((T, 45), np.nan)
    scales = np.full(T, np.nan)
    Wh = np.full((T, 5, 3, 3), np.nan)
    Wh[:, 4] = np.eye(3)                                               # 假设 4：中立位（不信这一帧）
    ang_h = np.full((T, 5, 3), np.nan)
    ang_h[:, 4] = 0.0
    for t in np.where(valid)[0]:
        Rs, s = mano.ik(J[t])
        theta[t] = mano.theta_of(Rs)
        scales[t] = s
        r = unit(wr[t])                                                # 这只手的视线方向
        Rray = rot_between(np.array([0.0, 0.0, 1.0]), r)               # 裁剪图坐标 → 相机坐标的透视修正
        Rc = Rray @ Rs[0]
        M_ref = np.eye(3) - 2.0 * np.outer(r, r)                       # 过视线垂面的反射
        Ra = M_ref @ Rc @ P_ref                                        # 深度镜像（两次反射 = 一个合法旋转）
        cands = (Rc, Ra, Rc @ R_B, Ra @ R_B)
        for i, Rk in enumerate(cands):
            Wk = F[t].T @ Rk @ E
            Wh[t, i] = Wk
            ang_h[t, i] = wrist_angles(Wk)

    # ---- 乒乓球常识：每个假设"多不像在打球"（hand43_prior.rule_cost）。观测越不可信，这一项越重
    kn = know if (know is not None and cfg.get("know_on")) else None
    rc = np.zeros((T, 5))
    w_know = np.zeros(T)
    a_E = None
    if kn is not None:
        a_E = E.T @ unit(np.asarray(kn["a_face"], np.float64))
        # 看不清的程度 unclear ∈ [0,1]：看得清的帧（手够大、不糊、原始识别自己稳）= 0，常识不起作用
        # （先算它：规则 6 要用它做门控）
        sig_raw = raw_noise_deg(Wh[:, 0], valid, cfg.get("noise_win", 15))
        q_clear = conf * np.minimum(1.0, (cfg["know_clear_noise"] / np.maximum(sig_raw, 1e-6)) ** 2)
        q_clear[~valid] = 0.0
        unclear = np.clip((cfg["know_clear_hi"] - q_clear) / (cfg["know_clear_hi"] - cfg["know_clear_lo"]), 0.0, 1.0)
        tech = HP.tech_windows(kn["tech"], kn["ctx"], kn.get("grip"), cfg) if kn.get("tech") else None
        a_E6 = E.T @ unit(np.asarray(kn["a_face_tech"], np.float64)) if kn.get("a_face_tech") is not None else None
        n_h = np.einsum("tij,thjk,k->thi", F, np.where(np.isfinite(Wh[:, :4]), Wh[:, :4], 0.0), a_E)
        n_h6 = np.einsum("tij,thjk,k->thi", F, np.where(np.isfinite(Wh[:, :4]), Wh[:, :4], 0.0), a_E6) \
            if a_E6 is not None else None
        rc[:, :4] = HP.rule_cost(n_h, kn["ctx"], kn.get("grip"), cfg, rpb=kn.get("rpb", False),
                                 twist=np.where(np.isfinite(ang_h[:, :4, 0]), ang_h[:, :4, 0], 0.0),
                                 tech=tech, unclear=unclear, n6=n_h6)
        w_know = cfg["know_w_rule"] * (1.0 + cfg["know_w_unclear"] * (1.0 - conf)) * unclear
        _play, _lead, _ = HP.rule_gates(kn["ctx"], cfg)
        distrust = 1.0 - cfg["know_swing_distrust"] * _play * _lead * unclear
    else:
        distrust = np.ones(T)
        unclear = np.zeros(T)
        tech = None
    # ---- "哪一面朝镜头"的证据（试验，默认没有）
    col = np.zeros((T, 5))
    cam_face = kn.get("cam_face") if kn is not None else None
    tocam = -unit(wr)                                                  # 相机在原点：从手指向相机

    def _color_cost(n):                                                # n (T,K,3) → (T,K)
        x = np.einsum("tki,ti->tk", n, tocam) * cam_face[:, None]      # >0 = 和证据一致
        return np.where(cam_face[:, None] != 0, np.minimum((np.clip(0.2 - x, 0.0, None) / 0.5) ** 2, 4.0), 0.0)
    if cam_face is not None:
        cam_face = np.asarray(cam_face, np.float64)
        col[:, :4] = _color_cost(n_h)

    # ---- Viterbi：在 5 个假设里选一条最合理的路径（转动容忍度随前臂速度放宽）
    sig_v = cfg["vit_sigma_v"] + cfg["vit_sigma_k"] * om
    INF = 1e9
    ex_h = np.zeros((T, 4))
    for t in np.where(valid)[0]:
        for i in range(4):
            ex_h[t, i] = np.linalg.norm(limit_excess(ang_h[t, i], rel[t], cfg))

    def _unary():
        un = np.full((T, 5), INF)
        un[:, 4] = (cfg["vit_prior"][0] + cfg["vit_prior"][1] * conf) * distrust + w_know * rc[:, 4] \
            + cfg.get("know_w_color", 0.0) * col[:, 4]
        for t in np.where(valid)[0]:
            for i in range(4):
                un[t, i] = (ex_h[t, i] / cfg["vit_sigma_lim"]) ** 2 + cfg["vit_bias"][i] + w_know[t] * rc[t, i]
                if kn is not None and i >= 2:
                    un[t, i] += cfg["know_flip_extra"] * unclear[t]
                if cam_face is not None:
                    un[t, i] += cfg.get("know_w_color", 0.0) * col[t, i]
        return un

    state_base = None
    if kn is not None:
        # 先按"不用常识"选一遍，只给后面的手指统计用（见"手指"一节）：常识只管朝向，不碰手指。
        un0 = np.full((T, 5), INF)
        un0[:, 4] = cfg["vit_prior"][0] + cfg["vit_prior"][1] * conf
        for t in np.where(valid)[0]:
            for i in range(4):
                un0[t, i] = (ex_h[t, i] / cfg["vit_sigma_lim"]) ** 2 + cfg["vit_bias"][i]
        state_base, _ = _viterbi(un0, Wh, sig_v, cfg["vit_cap"])
    state, path_cost = _viterbi(_unary(), Wh, sig_v, cfg["vit_cap"])
    hab, hab_src = None, ""
    if kn is not None:
        # 第二遍：检测一个都信不过的帧，不再用"前臂中立位"顶替，换成"按常识推出来的姿态"（见 hand43_prior.infer_pose）
        tr = valid & (state < 4) & (conf >= cfg["know_hab_conf"])
        for t in np.where(tr)[0]:
            if rc[t, state[t]] >= 0.1 or ex_h[t, state[t]] > 0.0:
                tr[t] = False
        hab, hab_src = HP.habit_angles(np.array([ang_h[t, state[t]] for t in np.where(tr)[0]]).reshape(-1, 3),
                                       conf[tr], kn.get("grip"), cfg)
        W_inf, ang_inf, c_inf = HP.infer_pose(F, rel, kn["ctx"], a_E, hab, kn.get("grip"), cfg,
                                              wrist_compose, limit_excess, rpb=kn.get("rpb", False),
                                              tech=tech, unclear=unclear, a_E6=a_E6)
        Wh[:, 4], ang_h[:, 4], rc[:, 4] = W_inf, ang_inf, c_inf
        if cam_face is not None:
            col[:, 4] = _color_cost(np.einsum("tij,tjk,k->ti", F, W_inf, a_E)[:, None, :])[:, 0]
        state, path_cost = _viterbi(_unary(), Wh, sig_v, cfg["vit_cap"])

    # ---- 稳健平滑（在"手相对前臂"的旋转上做；前臂怎么动都不算手在抖）
    Y = np.full((T, 3), np.nan)
    wd = np.zeros(T)
    for t in range(T):
        if state[t] == 4:
            continue
        rv = log_so3(Wh[t, state[t]])
        if np.degrees(np.linalg.norm(rv)) > 150.0:
            continue
        Y[t] = rv
        wd[t] = conf[t] * (1.0 if state[t] == 0 else cfg["flip_trust"])
    noise = local_noise_deg(Y, cfg.get("noise_win", 15))          # 噪声、转折点都只看真观测（推出来的帧不算）
    wd_raw = wd.copy()
    if cfg.get("noise_ref_deg"):
        damp = np.minimum(1.0, (cfg["noise_ref_deg"] / np.maximum(noise, 1e-6)) ** 2)
        if cfg.get("noise_gate"):
            q = 1.0 / (1.0 + (om_g / cfg["noise_gate"]) ** 2)          # 手臂越在甩，越不按噪声压
            damp = damp ** q
        wd = wd * damp
    lam0 = cfg["smooth_lam"] * (cfg["dom_lam_mult"] if is_dom else 1.0)
    lam_t = lam0 / (1.0 + (om / cfg["lam_speed"]) ** 2)                       # 越快越不平滑
    hub_t = np.radians(cfg["huber_deg"] + cfg["huber_k"] * om)              # 越快离群门限越宽
    anchors = extrema_anchors(Y, wd_raw, noise, hub_t, cfg) if cfg.get("anchor_on") else None
    inferred = np.zeros(T, bool)
    soft, w_soft = None, None
    infer_mode = cfg.get("infer_mode", "interp")            # 057：habit=旧（按平时姿态推）| interp=时间插值 | smooth=纯平滑连
    long_gap = np.zeros(T, bool)
    if kn is not None:
        # "不信这一帧"的帧的姿态来源（057 改法）：
        #   habit  —— 旧：把按常识推出来的姿态当弱先验（055 考试证明搓球等少见动作会被推成盖拍）；
        #   interp —— 新默认：不再用"平时姿态"。R_FH 由前后最近的可信观测帧在旋转空间里按时间插值
        #             （"拍面不会突变"，用户 11-18）；一侧没有可信帧就不外推、保持最近可信帧；
        #             缺口 > interp_gap_warn_s 秒的帧标 long_gap（可信度低，页面上可区分）；
        #   smooth —— soft 全空，只靠 robust_smooth 的平滑项把缺口连过去。
        # habit_angles / infer_pose 保留算（Wh[:,4] 还参与第二遍选路的第 5 假设代价），但**不再决定推测帧的姿态**。
        soft = np.full((T, 3), np.nan)
        w_soft = np.zeros(T)
        if infer_mode == "habit":
            for t in np.where(state == 4)[0]:
                soft[t] = log_so3(Wh[t, 4])
                w_soft[t] = cfg["know_w_inf"]
                inferred[t] = True
        elif infer_mode == "interp":
            good = np.where((state != 4) & valid
                            & (np.abs([np.linalg.norm(log_so3(Wh[t, state[t]])) for t in range(T)]) <= 150.0)
                            & (unclear <= cfg.get("interp_unclear_max", 0.5)))[0]
            gap_warn = int(round(fps * cfg.get("interp_gap_warn_s", 1.0)))
            for t in np.where(state == 4)[0]:
                inferred[t] = True
                left = good[good < t]
                right = good[good > t]
                if len(left) and len(right):
                    p0, p1 = left[-1], right[0]
                    w = (t - p0) / float(p1 - p0)
                    soft[t] = (1.0 - w) * log_so3(Wh[p0, state[p0]]) + w * log_so3(Wh[p1, state[p1]])
                    if p1 - p0 > gap_warn:
                        long_gap[t] = True
                    w_soft[t] = cfg["know_w_inf"] * (0.5 if long_gap[t] else 1.0)
                elif len(left) or len(right):                       # 一侧没有：保持最近可信帧，不外推
                    p = left[-1] if len(left) else right[0]
                    soft[t] = log_so3(Wh[p, state[p]])
                    long_gap[t] = True
                    w_soft[t] = cfg["know_w_inf"] * 0.5
        else:                                               # smooth：soft 全空，只靠平滑项连过去
            for t in np.where(state == 4)[0]:
                inferred[t] = True
    Xs = robust_smooth(Y, wd, lam_t, hub_t, mu=cfg["prior_mu"], order=cfg.get("smooth_order", 2),
                       anchors=anchors, w_anchor=cfg.get("anchor_w", 0.0), soft=soft, w_soft=w_soft)
    ang_fin = np.zeros((T, 3))
    W_fin = np.zeros((T, 3, 3))
    R0 = np.zeros((T, 3, 3))
    for t in range(T):
        a = soft_clamp(wrist_angles(exp_so3(Xs[t])), rel[t], cfg)
        ang_fin[t] = a
        W_fin[t] = wrist_compose(*a)
        R0[t] = F[t] @ W_fin[t] @ E.T

    # ---- 手指（在局部旋转空间里统计）
    # 手指的统计权重按"不用常识时的选路"算（11-14）：常识改的是整只手朝哪，手指怎么弯和它无关；
    # 不隔开的话，选路一变、握拍手形中位跟着挪 1-5°，横板重新装拍子时食指尖会滑出拍面边缘（v72_459_550：0.97 → 1.03）。
    st_f = state if state_base is None else state_base
    wf = conf ** 2 * np.where(st_f == 0, 1.0, np.where(st_f == 4, 0.1, 0.5))
    wf[~valid] = 0.0
    th_fin = np.tile(mano.hands_mean, (T, 1))
    n_eff = float(wf.sum())
    th_med = weighted_median(theta[valid], wf[valid]) if valid.any() and n_eff > 1e-6 else mano.hands_mean.copy()
    Z = np.full((T, 45), np.nan)
    Z[valid] = mano.pca_of(theta[valid])
    z_med = mano.pca_of(th_med)
    if is_dom and grip_prior is not None:                       # 握拍手：向"高清段握姿"收一点
        zp = mano.pca_of(np.asarray(grip_prior, np.float64))
        k = cfg["grip_shrink"]
        z_med = (n_eff * z_med + k * zp) / (n_eff + k)
    K = cfg["free_pcs"]
    lam = cfg["free_lam"] * (cfg["dom_stiff"] if is_dom else 1.0)
    zs = robust_smooth(Z[:, :K], wf, lam, 1.0, mu=0.02, x0=z_med[:K])
    Zf = np.tile(z_med, (T, 1))
    Zf[:, :K] = zs
    th_fin = mano.theta_of_pca(Zf)

    sc = np.nanmedian(scales[valid & (conf > np.nanmedian(conf[valid]))]) if valid.any() else 1.0
    sc = float(np.clip(sc if np.isfinite(sc) else 1.0, 0.88, 1.15))
    # 每帧来源：0 观测（原样且清楚）/ 1 改判（镜像或翻面后采用）/ 2 推测（不信这一帧或太糊，靠前后帧补）
    src = np.where((state == 0) & (conf >= 0.5), 0, np.where((state >= 1) & (state <= 3) & (conf >= 0.5), 1, 2))
    src[~valid] = 2
    know_cost = np.array([w_know[t] * rc[t, state[t]] for t in range(T)])
    return dict(unclear=unclear, path_cost=path_cost, know_cost=know_cost, know_rc=rc, know_w=w_know, inferred=inferred, habit=hab, habit_src=hab_src,
                long_gap=long_gap, infer_mode=infer_mode,
                src=src, om=om, noise=noise, anchors=anchors, R0=R0, theta=th_fin, theta_raw=theta, scale=sc, angles=ang_fin, angles_obs=ang_h[:, 0],
                state=state, conf=conf, valid=valid, F=F, rel=rel, W_hyp=Wh, W_fin=W_fin, hand_px=hand_px,
                theta_med=th_med, n_eff=n_eff)


# ---------------------------------------------------------------- 一段（两只手）
def _mirror(x):
    y = np.array(x, np.float64)
    y[..., 0] *= -1.0
    return y


def load_clip(name):
    H = np.load(os.path.join(H_DIR, name + ".npz"), allow_pickle=True)
    st = json.loads(str(H["settings"]))
    X = H["joints_cam"].astype(np.float64)
    T = X.shape[0]
    rr = np.load(os.path.join(RAW_DIR, "hamer_%s.npz" % name), allow_pickle=True)
    raw = np.full((T, 2, 21, 3), np.nan)
    for j, m in zip(rr["joints"], rr["meta"]):
        raw[m["i"], m["k"]] = j
    dom = st.get("W", {}).get("dom_arm")
    return X, raw, float(st["focal"]), float(H["fps"]), {"右": 1, "左": 0}.get(dom), st


GRIP_TRUTH = os.path.join(DATA, "_claude_手部诊断", "grip_truth.json")


def grip_truth():
    """每个视频的持拍手/握法（用户确认的写在这个文件里）。没有文件就返回空。"""
    try:
        with open(GRIP_TRUTH, encoding="utf-8") as f:
            return {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    except Exception:
        return {}


_TECH_LABELS = (None, {})


def load_tech_labels(path):
    """组员逐拍技术标注（analysis/hum53_tech_labels.py 导出的表）→ {段名: [{frame, tech}, ...]}。找不到就当没有（不启用规则 6）。"""
    global _TECH_LABELS
    if _TECH_LABELS[0] != path:
        try:
            with open(path, encoding="utf-8") as f:
                _TECH_LABELS = (path, json.load(f))
        except Exception:
            _TECH_LABELS = (path, {})
    return _TECH_LABELS[1]


def dom_by_speed(X, fps, ratio=1.25):
    """谁是握拍手：腕速 RMS 大的那只；差距不到 ratio 倍就返回 None（不硬判）。
    040 的 W.dom_arm 实测会来回变（同一段两次读到的不一样），这里不用它。"""
    sp = []
    for wr in (L_WR, R_WR):
        v = np.linalg.norm(np.diff(X[:, wr], axis=0), axis=1) * fps
        v = v[v < 12.0]                                         # 超过 12 m/s 的是锁错人的脏帧
        sp.append(float(np.sqrt((v ** 2).mean())) if len(v) else 0.0)
    if min(sp) < 1e-6 or max(sp) / min(sp) < ratio:
        return None
    return int(np.argmax(sp))


_FACE_AXIS = {}


def face_axis(mano, grip, roll_deg=0.0):
    """红色正手面法向在手模板系里的单位向量。用户在握拍调整台调好并确认的标准手（直板 / 横板）上拍子的朝向；
    没有已确认的标准手（横板没确认时每段的装法在 racket45 里才拟合，这里还没有）：用掌心法向近似。"""
    key = (grip, float(roll_deg))
    if key not in _FACE_AXIS:
        a = np.asarray(mano.n_rest, np.float64)
        if grip in ("pen", "shake"):
            try:
                import racket45_tuner as RT
                tuned = RT.load_tuned(grip, mano)
                if tuned is not None:
                    Rr = np.asarray(tuned[1], np.float64)
                    a = Rr[:, 2]
                    if grip == "pen":
                        a = exp_so3(Rr[:, 1] * np.radians(roll_deg)) @ a        # 试验开关：绕拍柄轴（柄→拍头）立起来
            except Exception:
                pass
        _FACE_AXIS[key] = unit(a)
    return _FACE_AXIS[key]


_RACKET_FACE = {}


def racket_face(name):
    """这一段拍子的红色正手面（在手模板系里的单位向量）：取 racket45 逐段拟合的 R_rh[:,2]——就是页面上那块拍子的面。
    规则 6（按技术定拍面）必须用这块面：标准手的拍面装法和逐段的实际装法差到 25-55°（横板 4 段实测），
    用标准手会把"拍面朝上"算到别的方向去。没有 racket45 结果（新段还没装拍）就返回 None，退回标准手。"""
    if name not in _RACKET_FACE:
        p = os.path.join(DATA, "_claude_手部诊断", "racket", "racket45_" + name + ".npz")
        try:
            _RACKET_FACE[name] = unit(np.asarray(np.load(p, allow_pickle=True)["R_rh"], np.float64)[:, 2])
        except Exception:
            _RACKET_FACE[name] = None
    return _RACKET_FACE[name]


def process_clip(mano, name, grip_prior=None, cfg=CFG):
    X, raw, focal, fps, _dom040, st = load_clip(name)
    dom = dom_by_speed(X, fps, cfg["dom_ratio"])
    gtab = grip_truth()
    gt = gtab.get(name[8:]) or gtab.get("v%s" % st.get("video_id"))     # 按段写的优先（如 "v71_0_89"），再看整个视频
    if gt and gt.get("hand") in ("left", "right"):                # 有确认的持拍手就用它
        dom = 0 if gt["hand"] == "left" else 1
    T = X.shape[0]
    know = None
    if cfg.get("know_on") and dom is not None:
        kg = cfg.get("know_grip", "truth")
        grip = (gt or {}).get("grip") if kg == "truth" else (kg[6:] if kg.startswith("force:") else None)
        know = dict(ctx=HP.context(X, fps, dom, session_key=st.get("session_key")), grip=grip,
                    rpb=bool((gt or {}).get("rpb", False)),
                    a_face=face_axis(mano, grip, cfg.get("know_pen_roll_deg", 0.0)))
        if cfg.get("know_color_dir"):
            cp = os.path.join(cfg["know_color_dir"], name + ".npy")
            if os.path.exists(cp):
                cf = np.load(cp)
                if len(cf) == T:
                    know["cam_face"] = cf
        if cfg.get("know_tech_on"):                            # 规则 6：组员逐拍标的技术（没有就不启用）
            got = load_tech_labels(cfg.get("know_tech_labels") or "").get(name)
            if got:
                know["tech"] = got
                know["a_face_tech"] = racket_face(name)
    res = {}
    j_cam = np.zeros((T, 2, 21, 3), np.float32)
    v_cam = np.zeros((T, 2, 778, 3), np.float32)
    for k in (0, 1):
        idx = (L_SH, L_EL, L_WR) if k == 0 else (R_SH, R_EL, R_WR)
        arm = X[:, idx]
        J = raw[:, k]
        if k == 0:
            arm, J = _mirror(arm), _mirror(J)
        r = track_hand(mano, arm, J, focal, fps, is_dom=(k == dom), grip_prior=grip_prior, cfg=cfg,
                       know=(know if k == dom else None))
        for t in range(T):
            v, j = mano.forward(mano.Rs_of(r["R0"][t], r["theta"][t]), scale=r["scale"], verts=True)
            v, j = v + arm[t, 2], j + arm[t, 2]
            if k == 0:
                v, j = _mirror(v), _mirror(j)
            v_cam[t, k], j_cam[t, k] = v, j
        res[k] = r
    return dict(name=name, X=X, raw=raw, focal=focal, fps=fps, dom=dom, res=res, j_cam=j_cam, v_cam=v_cam, know=know)


# ---------------------------------------------------------------- 指标
def _ang(a, b):
    return np.degrees(np.arccos(np.clip((unit(a) * unit(b)).sum(-1), -1, 1)))


def _palm_n(J, k):
    n = unit(np.cross(J[..., 5, :] - J[..., 0, :], J[..., 17, :] - J[..., 0, :]))
    return n if k == 1 else -n


def metrics(clip, cfg=CFG):
    rows = []
    X, raw = clip["X"], clip["raw"]
    for k, side in ((0, "左"), (1, "右")):
        r = clip["res"][k]
        valid, st, conf = r["valid"], r["state"], r["conf"]
        n_raw = _palm_n(raw[:, k], k)
        n_new = _palm_n(clip["j_cam"][:, k].astype(np.float64), k)
        both = valid[1:] & valid[:-1]
        j_raw = _ang(n_raw[1:], n_raw[:-1])[both]
        # 前臂自己的转动要扣掉才算"手相对前臂抖不抖"：用相对旋转的帧间角
        Wr = r["W_hyp"][:, 0]
        rel_raw = np.array([geo_deg(Wr[t], Wr[t + 1]) for t in range(len(Wr) - 1) if valid[t] and valid[t + 1]])
        Wn = r["W_fin"]
        rel_new = np.array([geo_deg(Wn[t], Wn[t + 1]) for t in range(len(Wn) - 1)])
        ex_raw = np.array([np.linalg.norm(limit_excess(r["angles_obs"][t], r["rel"][t], cfg)) for t in np.where(valid)[0]])
        ex_new = np.array([np.linalg.norm(limit_excess(r["angles"][t], r["rel"][t], cfg)) for t in range(len(st))])
        hi = valid & (conf > 0.6) & (st == 0)
        fid = _ang(n_raw[hi], n_new[hi]) if hi.any() else np.array([np.nan])
        a = r["angles"]
        rows.append(dict(
            seg=clip["name"][8:], hand=side, role=("未判" if clip["dom"] is None else ("握拍" if k == clip["dom"] else "非握拍")), T=len(st),
            hand_px=int(np.median(r["hand_px"])), conf_med=round(float(np.median(conf)), 2),
            st_原样=int((st == 0).sum()), st_深度镜像=int((st == 1).sum()), st_翻面=int((st == 2).sum()),
            st_都翻=int((st == 3).sum()), st_不信=int((st == 4).sum()),
            观测占比=round(float((r["src"] == 0).mean()), 2), 改判占比=round(float((r["src"] == 1).mean()), 2),
            raw_相对抖动_med=round(float(np.median(rel_raw)), 1) if len(rel_raw) else np.nan,
            raw_相对抖动_p90=round(float(np.percentile(rel_raw, 90)), 1) if len(rel_raw) else np.nan,
            new_相对转动_med=round(float(np.median(rel_new)), 1), new_相对转动_p90=round(float(np.percentile(rel_new, 90)), 1),
            new_相对转动_max=round(float(rel_new.max()), 1),
            raw_超限帧pct=round(float((ex_raw > 15).mean() * 100), 0) if len(ex_raw) else np.nan,
            new_超限帧pct=round(float((ex_new > 15).mean() * 100), 0),
            高置信帧数=int(hi.sum()), 高置信帧_新旧掌心夹角_med=round(float(np.nanmedian(fid)), 1),
            旋前旋后_p5=round(float(np.percentile(a[:, 0], 5)), 0), 旋前旋后_p95=round(float(np.percentile(a[:, 0], 95)), 0),
            屈伸_p5=round(float(np.percentile(a[:, 1], 5)), 0), 屈伸_p95=round(float(np.percentile(a[:, 1], 95)), 0),
            桡尺偏_p5=round(float(np.percentile(a[:, 2], 5)), 0), 桡尺偏_p95=round(float(np.percentile(a[:, 2], 95)), 0),
            scale=round(r["scale"], 3), n_eff=round(r["n_eff"], 1)))
    return rows


def save_clip(clip):
    os.makedirs(OUT, exist_ok=True)
    r0, r1 = clip["res"][0], clip["res"][1]
    np.savez_compressed(
        os.path.join(OUT, "hand43_%s.npz" % clip["name"]),
        hand3d_cam=clip["j_cam"], verts_cam=clip["v_cam"].astype(np.float16),
        mano_R0=np.stack([r0["R0"], r1["R0"]], 1).astype(np.float32),            # 右手约定（左手是镜像后的）
        mano_theta=np.stack([r0["theta"], r1["theta"]], 1).astype(np.float32),
        mano_scale=np.array([r0["scale"], r1["scale"]], np.float32),
        angles=np.stack([r0["angles"], r1["angles"]], 1).astype(np.float32),     # 旋前旋后/屈伸/桡尺偏（度）
        state=np.stack([r0["state"], r1["state"]], 1).astype(np.int8),           # 0 原样 1 深度镜像 2 翻面 3 都翻 4 不信
        conf=np.stack([r0["conf"], r1["conf"]], 1).astype(np.float32),
        src=np.stack([r0["src"], r1["src"]], 1).astype(np.int8),               # 0 观测 1 改判 2 推测
        inferred=np.stack([r0["inferred"], r1["inferred"]], 1),                  # 这一帧的手是按乒乓球常识推出来的（握拍手才有）
        know_cost=np.stack([r0["know_cost"], r1["know_cost"]], 1).astype(np.float32),   # 选中的假设还剩多少"不像在打球"
        know=np.str_(json.dumps(dict(on=bool(clip.get("know") is not None),
                                     grip=(clip["know"] or {}).get("grip") if clip.get("know") else None,
                                     has_table=bool(clip["know"]["ctx"].get("has_table")) if clip.get("know") else None,
                                     habit=[round(float(x), 1) for x in clip["res"][clip["dom"]]["habit"]]
                                     if clip.get("know") and clip["res"][clip["dom"]].get("habit") is not None else None,
                                     habit_src=clip["res"][clip["dom"]].get("habit_src", "") if clip.get("know") else ""),
                                ensure_ascii=False)),
        dom=np.int8(-1 if clip["dom"] is None else clip["dom"]), note=np.str_("hand43：姿态空间跟踪；左手=镜像右手；mano_R0/theta 为右手约定"))


def main():
    global H_DIR, RAW_DIR, OUT
    H_DIR, RAW_DIR, OUT = _arg("--h-dir", H_DIR), _arg("--raw-dir", RAW_DIR), _arg("--out-dir", OUT)
    mano = HM.Mano()
    names = sorted(os.path.basename(p)[6:-4] for p in glob.glob(os.path.join(RAW_DIR, "hamer_H_*.npz")))
    if "--one" in sys.argv:
        names = [sys.argv[sys.argv.index("--one") + 1]]
    # 第一遍：不带握姿先验，找出"握拍手最清楚"的段，取它们的握姿当先验（高清段教低清段）
    first = {}
    for n in names:
        first[n] = process_clip(mano, n, grip_prior=None)
    cand = sorted(((c["res"][c["dom"]]["n_eff"], n) for n, c in first.items() if c["dom"] is not None), reverse=True)
    top = [n for ne, n in cand[:3] if ne > 20]
    grip_prior = None
    if top:
        ths = np.stack([first[n]["res"][first[n]["dom"]]["theta_med"] for n in top])
        ws = np.array([first[n]["res"][first[n]["dom"]]["n_eff"] for n in top])
        grip_prior = (ths * ws[:, None]).sum(0) / ws.sum()
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "_grip_prior.json"), "w", encoding="utf-8") as f:
            json.dump({"from": top, "theta": [round(float(x), 5) for x in grip_prior]}, f, ensure_ascii=False)
        print("握姿先验取自：%s" % "、".join(top))
    rows = []
    for n in names:
        clip = process_clip(mano, n, grip_prior=grip_prior)
        save_clip(clip)
        rows += metrics(clip)
        print("  %s 完成" % n, flush=True)
    keys = list(rows[0].keys())
    # --one 单段补算写旁边文件，不覆盖全量 hand43_指标.csv
    _csv = "hand43_指标_one.csv" if "--one" in sys.argv else "hand43_指标.csv"
    with open(os.path.join(os.path.dirname(OUT), _csv), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    A = lambda k: np.array([r[k] for r in rows], float)
    print("\n共 %d 条手轨。相对前臂的帧间转动：原始 中位 %.1f° / p90 %.1f° → 新 中位 %.1f° / p90 %.1f°"
          % (len(rows), np.nanmedian(A("raw_相对抖动_med")), np.nanmedian(A("raw_相对抖动_p90")),
             np.median(A("new_相对转动_med")), np.median(A("new_相对转动_p90"))))
    print("解剖超限帧：原始 %.0f%% → 新 %.0f%%；高置信帧新旧掌心夹角中位 %.1f°"
          % (np.nanmean(A("raw_超限帧pct")), np.mean(A("new_超限帧pct")), np.nanmedian(A("高置信帧_新旧掌心夹角_med"))))
    return 0


# ---------------------------------------------------------------- 自检
def _self_test():
    ok = True
    rng = np.random.default_rng(43)
    mano = HM.Mano()

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print("  [%s] %s %s" % ("PASS" if cond else "FAIL", name, detail))

    # 1 解剖角 ↔ 旋转 往返
    e = []
    for _ in range(500):
        a = np.array([rng.uniform(-170, 170), rng.uniform(-85, 85), rng.uniform(-60, 60)])
        e.append(np.abs(wrist_angles(wrist_compose(*a)) - a).max())
    check("解剖角↔旋转往返", max(e) < 1e-6, "最大误差 %.1e°" % max(e))

    # 2 右臂解剖正确性：人面对相机，上臂下垂、前臂朝前（朝相机），相机系 x右 y下 z前
    S = np.array([0.0, 0.0, 3.0]); El = S + [0, 0.3, 0]; Wr = El + [0, 0, -0.25]
    arm = np.tile(np.stack([S, El, Wr]), (5, 1, 1))
    F, rel = forearm_frames(arm[:, 0], arm[:, 1], arm[:, 2])
    a, u, c = F[0][:, 0], F[0][:, 1], F[0][:, 2]
    check("肘轴指向身体外侧（人的右手边=相机的 −x）", np.allclose(a, [-1, 0, 0], atol=1e-9))
    check("第三轴朝上（相机 −y）", np.allclose(c, [0, -1, 0], atol=1e-9))

    def hand_R(palm_normal, fingers, thumb):
        """给定掌心法向/手指方向/拇指方向（相机系），造整手朝向 R0。"""
        G = np.stack([-unit(palm_normal), unit(fingers), unit(thumb)], 1)
        return G @ mano.E_rest.T

    cases = {
        "中立（拇指朝上，掌心朝内）": (hand_R([1, 0, 0], [0, 0, -1], [0, -1, 0]), (0, 0, 0)),
        "旋前 90°（掌心朝下）": (hand_R([0, 1, 0], [0, 0, -1], [1, 0, 0]), (-90, 0, 0)),
        "旋后 90°（掌心朝上）": (hand_R([0, -1, 0], [0, 0, -1], [-1, 0, 0]), (90, 0, 0)),
        "掌屈 30°（手指向掌心侧=人的左边偏）": (hand_R([np.cos(np.radians(30)), 0, np.sin(np.radians(30))],
                                           [np.sin(np.radians(30)), 0, -np.cos(np.radians(30))], [0, -1, 0]), (0, 30, 0)),
        "桡偏 20°（手指向拇指侧=上偏）": (hand_R([1, 0, 0], [0, -np.sin(np.radians(20)), -np.cos(np.radians(20))],
                                       [0, -np.cos(np.radians(20)), np.sin(np.radians(20))]), (0, 0, 20)),
    }
    for nm, (R, want) in cases.items():
        got = wrist_angles(F[0].T @ R @ mano.E_rest)
        check("解剖角：" + nm, np.abs(got - np.array(want)).max() < 1e-6, "得到 (%.1f, %.1f, %.1f)" % tuple(got))

    # 3 深度镜像假设：掌面内的点在弱透视下投影不变
    R = exp_so3(rng.normal(size=3))
    r = unit(np.array([0.2, -0.1, 1.0]))
    Mref = np.eye(3) - 2 * np.outer(r, r)
    Pref = np.eye(3) - 2 * np.outer(mano.n_rest, mano.n_rest)
    Ra = Mref @ R @ Pref
    pts = [mano.p_rest * 0.09, mano.q_rest * 0.04, mano.p_rest * 0.05 - mano.q_rest * 0.03]
    ex = unit(np.cross(r, [0, 1, 0])); ey = np.cross(r, ex)
    d = max(np.hypot((R @ p - Ra @ p) @ ex, (R @ p - Ra @ p) @ ey) for p in pts)
    check("深度镜像假设是合法旋转且掌面点投影不变", abs(np.linalg.det(Ra) - 1) < 1e-9 and d < 1e-12, "投影差 %.1e" % d)

    # 4 端到端合成：已知真值的一段挥拍，观测里加噪声+随机翻面+缺帧，看能不能找回来
    T = 150
    tt = np.arange(T) / 30.0
    sh = np.tile(np.array([-0.2, -0.3, 3.0]), (T, 1))
    ang_el = np.radians(80 + 25 * np.sin(2 * np.pi * 0.8 * tt))
    yaw = np.radians(20 * np.sin(2 * np.pi * 0.8 * tt + 0.5))
    el = sh + np.array([0.02, 0.29, 0.0])
    fdir = np.stack([np.sin(yaw) * np.sin(ang_el), -np.cos(ang_el), -np.cos(yaw) * np.sin(ang_el)], 1)
    wr = el + 0.25 * unit(fdir)
    arm = np.stack([sh, el, wr], 1)
    F, rel = forearm_frames(sh, el, wr)
    gt_ang = np.stack([-20 + 50 * np.sin(2 * np.pi * 0.8 * tt), 10 * np.sin(2 * np.pi * 0.8 * tt + 1.0) - 10,
                       -10 + 8 * np.sin(2 * np.pi * 0.8 * tt + 2.0)], 1)
    th_gt = mano.theta_of_pca(np.r_[1.5, -0.5, 0.3, np.zeros(42)])
    J = np.zeros((T, 21, 3))
    flips = rng.random(T) < 0.25
    miss = rng.random(T) < 0.10
    R_B = exp_so3(mano.p_rest * np.pi)
    for t in range(T):
        R0 = F[t] @ wrist_compose(*gt_ang[t]) @ mano.E_rest.T
        Rray = rot_between(np.array([0.0, 0.0, 1.0]), unit(wr[t]))
        Rcrop = Rray.T @ R0                                            # 模型看到的是"裁剪图坐标"里的朝向
        Rcrop = Rcrop @ exp_so3(rng.normal(size=3) * np.radians(6))    # 6° 噪声
        if flips[t]:
            Rcrop = Rcrop @ R_B                                        # 掌背认反
        th = th_gt + rng.normal(size=45) * 0.15
        _, j = mano.forward(mano.Rs_of(Rcrop, th))
        J[t] = j + rng.normal(size=(21, 3)) * 0.002
    J[miss] = np.nan
    out = track_hand(mano, arm, J, focal=1100.0, is_dom=True)
    err = np.array([geo_deg(wrist_compose(*gt_ang[t]), out["W_fin"][t]) for t in range(T)])
    raw_err = np.array([geo_deg(wrist_compose(*gt_ang[t]), out["W_hyp"][t, 0]) for t in range(T) if not miss[t]])
    check("合成挥拍：25% 翻面 + 10% 缺帧 + 6° 噪声 → 朝向误差中位 < 6°", np.median(err) < 6.0,
          "原始 中位 %.1f° / p90 %.1f° → 跟踪后 中位 %.1f° / p90 %.1f° / 最大 %.1f°"
          % (np.median(raw_err), np.percentile(raw_err, 90), np.median(err), np.percentile(err, 90), err.max()))
    fl = flips & ~miss
    check("合成挥拍：翻面帧被识别出来的比例 > 90%", (out["state"][fl] != 0).mean() > 0.9,
          "%.0f%%（%d/%d）；没翻的帧被误判 %.0f%%" % ((out["state"][fl] != 0).mean() * 100, (out["state"][fl] != 0).sum(), fl.sum(),
                                           (out["state"][~flips & ~miss] != 0).mean() * 100))
    amp_gt = np.percentile(gt_ang[:, 0], 95) - np.percentile(gt_ang[:, 0], 5)
    amp = np.percentile(out["angles"][:, 0], 95) - np.percentile(out["angles"][:, 0], 5)
    check("合成挥拍：旋前旋后幅度保留 > 85%（不能把真动作抹平）", amp / amp_gt > 0.85, "真值 %.0f° → 跟踪 %.0f°（%.0f%%）" % (amp_gt, amp, amp / amp_gt * 100))
    cfg0 = dict(CFG); cfg0["grip_shrink"] = 0.0
    out0 = track_hand(mano, arm, J, focal=1100.0, is_dom=True, cfg=cfg0)
    _, jg = mano.forward(mano.Rs_of(np.eye(3), th_gt))
    _, je = mano.forward(mano.Rs_of(np.eye(3), out0["theta"][0]))
    gerr = np.linalg.norm(jg - je, axis=1).max() * 1000
    check("合成挥拍：握姿关节位置最大误差 < 8 mm（每帧手指噪声约 9°）", gerr < 8.0, "%.1f mm" % gerr)
    # 骨长：输出的手骨长必须和 MANO 一致
    _, j = mano.forward(mano.Rs_of(out["R0"][10], out["theta"][10]), scale=out["scale"])
    _, j_ref = mano.forward(np.stack([np.eye(3)] * 16), scale=out["scale"])
    bl = lambda q: np.array([np.linalg.norm(q[b] - q[a]) for a, b in HM.BONES_OP if b not in (4, 8, 12, 16, 20)])
    check("输出的手骨长 = MANO 骨长", np.abs(bl(j) - bl(j_ref)).max() < 1e-9)

    # 4b 快挥拍（按文献速度）：反手拧拉 3-4 帧内伸腕约 40°、旋后约 15°，前臂同时在甩；
    #    翻面成串出现在快的那几帧（糊的时候最容易翻），手臂关节也带 2 cm 噪声
    T = 120
    tt = np.arange(T)
    sh = np.tile(np.array([0.15, -0.35, 2.6]), (T, 1))
    gt = np.zeros((T, 3))
    elbow_deg = np.full(T, 100.0)
    fast = np.zeros(T, bool)
    for t0 in (20, 55, 90):                                   # 三拍
        prep = (tt >= t0 - 12) & (tt < t0)                    # 引拍：慢慢屈腕、旋前
        gt[prep, 1] += 35.0 * (tt[prep] - (t0 - 12)) / 12.0
        gt[prep, 0] += -20.0 * (tt[prep] - (t0 - 12)) / 12.0
        sw = (tt >= t0) & (tt < t0 + 4)                       # 前挥 4 帧：余弦加速
        ph = (tt[sw] - t0 + 1) / 4.0
        prof = 0.5 - 0.5 * np.cos(np.pi * ph)
        gt[sw, 1] += 35.0 - 75.0 * prof                       # 掌屈 35 → 背伸 40（共 75°）
        gt[sw, 0] += -20.0 + 35.0 * prof                      # 旋前 20 → 旋后 15
        elbow_deg[sw] = 100.0 + 50.0 * prof                   # 肘伸 50°
        fast[sw] = True
        rec = (tt >= t0 + 4) & (tt < t0 + 14)                 # 随挥后慢慢回中立
        ph2 = (tt[rec] - (t0 + 4)) / 10.0
        gt[rec, 1] += -40.0 * (1 - ph2)
        gt[rec, 0] += 15.0 * (1 - ph2)
        elbow_deg[rec] = 150.0 - 50.0 * ph2
    el = sh + np.array([0.05, 0.28, 0.02])
    ang_e = np.radians(elbow_deg)
    up = unit(sh - el)
    fdir = -np.cos(ang_e)[:, None] * up + np.sin(ang_e)[:, None] * np.array([0.0, 0.0, -1.0])
    wr = el + 0.25 * unit(fdir)
    arm_true = np.stack([sh, el, wr], 1)
    F_true, _ = forearm_frames(sh, el, wr)
    arm_obs = arm_true + rng.normal(size=arm_true.shape) * 0.02
    arm_obs[:, 0] = arm_true[:, 0]
    J = np.zeros((T, 21, 3))
    burst = fast.copy()
    burst[np.where(fast)[0][::4] + 4] = True                  # 前挥后一帧也常翻
    flips2 = burst & (rng.random(T) < 0.6)
    for t in range(T):
        R0 = F_true[t] @ wrist_compose(*gt[t]) @ mano.E_rest.T
        Rcrop = rot_between(np.array([0.0, 0.0, 1.0]), unit(wr[t])).T @ R0 @ exp_so3(rng.normal(size=3) * np.radians(8))
        if flips2[t]:
            Rcrop = Rcrop @ R_B
        _, j = mano.forward(mano.Rs_of(Rcrop, th_gt))
        J[t] = j
    out = track_hand(mano, arm_obs, J, focal=1100.0, is_dom=True)
    W_gt = np.stack([wrist_compose(*gt[t]) for t in range(T)])
    Rg = np.stack([F_true[t] @ W_gt[t] for t in range(T)])            # 真值：手在相机里的朝向
    Re = np.stack([out["R0"][t] @ mano.E_rest for t in range(T)])
    err = np.array([geo_deg(Rg[t], Re[t]) for t in range(T)])
    stroke = fast | np.r_[False, fast[:-1]]
    v_gt = np.array([geo_deg(W_gt[t], W_gt[t + 1]) for t in range(T - 1)])
    v_es = np.array([geo_deg(out["W_fin"][t], out["W_fin"][t + 1]) for t in range(T - 1)])
    keep = []
    for t0 in (20, 55, 90):
        win = slice(t0 - 1, t0 + 5)
        keep.append(v_es[win].max() / v_gt[win].max())
    amp_gt = np.ptp(gt[:, 1])
    amp_es = np.ptp(out["angles"][:, 1])
    check("快挥拍（3-4 帧伸腕 75°、翻面成串、手臂带 2cm 噪声）→ 整体朝向误差中位 < 10°", np.median(err) < 10.0,
          "中位 %.1f° / p90 %.1f°；前挥那几帧中位 %.1f°" % (np.median(err), np.percentile(err, 90), np.median(err[stroke])))
    check("快挥拍：前挥最快那一帧的腕转速保留 > 70%（真动作不能被抹平）", min(keep) > 0.70,
          "三拍分别 %s；真值峰 %.0f°/帧" % ("、".join("%.0f%%" % (k * 100) for k in keep), v_gt.max()))
    check("快挥拍：屈伸幅度保留 > 85%，也不多甩（< 125%）", 0.85 < amp_es / amp_gt < 1.25, "真值 %.0f° → 跟踪 %.0f°" % (amp_gt, amp_es))
    fl2 = flips2
    check("快挥拍：成串翻面被识别 > 80%", (out["state"][fl2] != 0).mean() > 0.8 if fl2.any() else True,
          "%d/%d" % ((out["state"][fl2] != 0).sum(), fl2.sum()))

    # 5 平滑器：阶跃离群点不带偏结果、缺测能补
    y = np.sin(np.linspace(0, 6, 120))[:, None] * 0.5
    yo = y.copy(); yo[30] += 2.0; yo[70:80] = np.nan
    xs = robust_smooth(yo, np.ones(120), 3.0, 0.3)
    check("稳健平滑：离群点 + 缺测", np.abs(xs - y).max() < 0.08, "最大偏差 %.3f" % np.abs(xs - y).max())

    # 6 保极值（用户 11-13：「不要将最大值和最小值都往中间压」）：强平滑下，钉住转折点的幅度保得住，不钉的被压
    T = 150
    tt = np.arange(T)
    y = (0.6 * np.sin(2 * np.pi * tt / 30.0))[:, None] * np.array([[1.0, 0.3, 0.0]])     # 幅度 34°，周期 1 秒
    yo = y + rng.normal(size=y.shape) * 0.06                                             # 每轴 3.4° 噪声
    nz = np.full(T, np.degrees(0.06))
    hub = np.full(T, np.radians(20.0))
    plain = robust_smooth(yo, np.ones(T), 30.0, hub)
    anc = extrema_anchors(yo, np.ones(T), nz, hub)
    pinned = robust_smooth(yo, np.ones(T), 30.0, hub, anchors=anc, w_anchor=CFG["anchor_w"])
    amp = lambda a: np.percentile(a[:, 0], 98) - np.percentile(a[:, 0], 2)
    check("保极值：强平滑下钉转折点幅度保留 ≥ 95%、不钉的明显被压",
          amp(pinned) / amp(y) >= 0.95 and amp(plain) / amp(y) < amp(pinned) / amp(y) - 0.05,
          "钉 %.0f%% / 不钉 %.0f%%；钉了 %d 个点" % (amp(pinned) / amp(y) * 100, amp(plain) / amp(y) * 100, np.isfinite(anc[:, 0]).sum()))
    spike = y.copy(); spike[75, 0] += 0.8                                                # 单帧乱跳 46°
    anc2 = extrema_anchors(spike, np.ones(T), np.full(T, 2.0), hub)
    check("保极值：单帧乱跳钉不上（顶上要停 ≥3 帧）", not np.isfinite(anc2[74:77, 0]).any(), "")
    # 7 乒乓球常识（hand43_prior）。合成一个直板：手心朝上偏前（旋后 80°），整段检测都被"深度镜像"了——
    #   画面上分不出来、前后帧又连贯。前臂横在镜头前（和视线近乎垂直），这时镜像出来的姿态是"旋前 80°、手心朝下"，
    #   **也在解剖限位里**，光靠限位救不回来，原来的选路只能一路错到底（v71 就是这样）。
    T = 120
    tt = np.arange(T) / 30.0
    sh = np.tile(np.array([-0.2, -0.3, 3.0]), (T, 1))
    ang_el = np.radians(90 + 10 * np.sin(2 * np.pi * 0.7 * tt))
    yaw = np.radians(80 + 8 * np.sin(2 * np.pi * 0.7 * tt + 0.5))
    el = sh + np.array([0.02, 0.29, 0.0])
    fdir = np.stack([np.sin(yaw) * np.sin(ang_el), -np.cos(ang_el), -np.cos(yaw) * np.sin(ang_el)], 1)
    wr = el + 0.25 * unit(fdir)
    arm = np.stack([sh, el, wr], 1)
    F, rel = forearm_frames(sh, el, wr)
    gt_ang = np.stack([80 + 8 * np.sin(2 * np.pi * 0.7 * tt), 0 + 8 * np.sin(2 * np.pi * 0.7 * tt + 1.0),
                       -15 + 4 * np.sin(2 * np.pi * 0.7 * tt + 2.0)], 1)
    W_gt = np.stack([wrist_compose(*a) for a in gt_ang])
    a_face = unit(mano.n_rest)
    n_gt = np.einsum("tij,tjk,k->ti", F, W_gt, mano.E_rest.T @ a_face)
    up = np.array([0.0, -1.0, 0.0])
    fwd = n_gt.mean(0)
    fwd = unit(fwd - np.dot(fwd, up) * up)                   # 把"正前方"定在真值拍面的水平朝向上
    ctx = dict(fwd=fwd, up=up, v_wr=np.zeros((T, 3)), v_fwd=np.zeros(T), facing_table=np.ones(T))
    th_gt = mano.theta_of_pca(np.r_[1.5, -0.5, 0.3, np.zeros(42)])
    P_ref = np.eye(3) - 2.0 * np.outer(mano.n_rest, mano.n_rest)

    def synth(mirror, nz=12.0):
        """nz：逐帧识别噪声（度/轴）。12° = 看不清（v71 的水平）；1.5° = 看得清（v70 的水平）。"""
        Jx = np.zeros((T, 21, 3))
        for t in range(T):
            R0 = F[t] @ W_gt[t] @ mano.E_rest.T
            r = unit(wr[t])
            if mirror[t]:
                R0 = (np.eye(3) - 2.0 * np.outer(r, r)) @ R0 @ P_ref
            Rcrop = rot_between(np.array([0.0, 0.0, 1.0]), r).T @ R0 @ exp_so3(rng.normal(size=3) * np.radians(nz))
            _, j = mano.forward(mano.Rs_of(Rcrop, th_gt))
            Jx[t] = j
        return Jx

    def errs(o):
        return np.array([geo_deg(W_gt[t], o["W_fin"][t]) for t in range(T)])

    def face_fwd(o):
        return np.einsum("tij,j->ti", o["R0"], a_face) @ fwd

    J_m = synth(np.ones(T, bool))
    kn = dict(ctx=ctx, grip="pen", a_face=a_face)
    o_off = track_hand(mano, arm, J_m, focal=1100.0, is_dom=True)
    o_on = track_hand(mano, arm, J_m, focal=1100.0, is_dom=True, know=kn)
    check("常识·直板整段被深度镜像：不用常识时一路错到底（这道题确实复现了 v71 的毛病）", np.median(errs(o_off)) > 60.0,
          "不用常识 误差中位 %.0f°、红面朝前 %.0f%% 的帧、旋后中位 %+.0f°（真值 +80°）"
          % (np.median(errs(o_off)), (face_fwd(o_off) > 0).mean() * 100, np.median(o_off["angles"][:, 0])))
    check("常识·看不清（识别乱跳 12°）+ 直板整段被深度镜像：用常识后找回来（误差中位 < 12°、红面朝前 > 95% 的帧）",
          np.median(errs(o_on)) < 12.0 and (face_fwd(o_on) > 0).mean() > 0.95,
          "误差中位 %.1f° / p90 %.1f°；红面朝前 %.0f%%；改判成深度镜像 %d/%d 帧；判为看不清的帧 %.0f%%"
          % (np.median(errs(o_on)), np.percentile(errs(o_on), 90), (face_fwd(o_on) > 0).mean() * 100, (o_on["state"] == 1).sum(), T,
             (o_on["unclear"] == 1).mean() * 100))
    J_c = synth(np.zeros(T, bool), 1.5)
    c_off = track_hand(mano, arm, J_c, focal=1100.0, is_dom=True)
    c_on = track_hand(mano, arm, J_c, focal=1100.0, is_dom=True, know=kn)
    dmax = max(geo_deg(c_off["W_fin"][t], c_on["W_fin"][t]) for t in range(T))
    check("常识·看得清、检测本来就对：不乱改（全部帧保持原样、结果相差 < 1°）", (c_on["state"] == 0).all() and dmax < 1.0,
          "原样 %d/%d 帧，最大相差 %.2f°" % ((c_on["state"] == 0).sum(), T, dmax))
    # 用户 11-15：「手部拍的清晰的话手部模型的识别就是挺准确的，我们需要猜的一般是手部被挡住的帧」「不能过度修正」——
    # 看得清（手大、不糊、识别稳）的帧，哪怕识别出来的样子违反常识，常识也不动它。
    J_cm = synth(np.ones(T, bool), 1.5)
    m_off = track_hand(mano, arm, J_cm, focal=1100.0, is_dom=True)
    m_on = track_hand(mano, arm, J_cm, focal=1100.0, is_dom=True, know=kn)
    dmax2 = max(geo_deg(m_off["W_fin"][t], m_on["W_fin"][t]) for t in range(T))
    check("常识·看得清的帧完全跟检测走：识别很稳时，就算它不合常识也不改（常识权重 0、结果和不用常识相差 < 1°）",
          (m_on["unclear"] == 0).all() and float(np.abs(m_on["know_w"]).max()) == 0.0 and dmax2 < 1.0,
          "判为看得清的帧 %.0f%%，常识权重最大 %.2f，最大相差 %.2f°" % ((m_on["unclear"] == 0).mean() * 100, float(np.abs(m_on["know_w"]).max()), dmax2))
    half = np.zeros(T, bool)
    half[40:80] = True                                       # 中间 40 帧镜像：两头是对的，中间一段错
    o_half = track_hand(mano, arm, synth(half), focal=1100.0, is_dom=True, know=kn)
    check("常识·看不清 + 中间一段被镜像：这一段找回来、两头不受牵连（全程误差 p90 < 20°）", np.percentile(errs(o_half), 90) < 20.0,
          "误差中位 %.1f° / p90 %.1f° / 最大 %.1f°" % (np.median(errs(o_half)), np.percentile(errs(o_half), 90), errs(o_half).max()))
    J_g = J_c.copy()
    J_g[50:75] = np.nan                                      # 25 帧完全没有检测（被挡住）
    g_on = track_hand(mano, arm, J_g, focal=1100.0, is_dom=True, know=kn)
    g_off = track_hand(mano, arm, J_g, focal=1100.0, is_dom=True)
    e_on, e_off = errs(g_on)[50:75], errs(g_off)[50:75]
    check("常识·25 帧完全看不见：按常识推出来的手仍朝前、不甩飞（红面朝前、误差中位 < 25°、不超限）",
          (face_fwd(g_on)[50:75] > 0).all() and np.median(e_on) < 25.0
          and max(np.linalg.norm(limit_excess(g_on["angles"][t], rel[t])) for t in range(50, 75)) < 15.0,
          "看不见的 25 帧：误差中位 %.1f°（不用常识 %.1f°）；这 25 帧都标成推测 = %s"
          % (np.median(e_on), np.median(e_off), bool(g_on["inferred"][50:75].all() and (g_on["src"][50:75] == 2).all())))
    # 规则本身
    cfgk = CFG
    nn = np.array([[fwd, -fwd, np.cross(fwd, up)]])            # 朝前 / 朝后 / 侧着
    c1 = dict(fwd=fwd, up=up, v_wr=np.zeros((1, 3)), v_fwd=np.zeros(1), facing_table=np.ones(1))
    c2 = dict(fwd=fwd, up=up, v_wr=fwd[None] * 2.0, v_fwd=np.array([2.0]), facing_table=np.ones(1))
    c3 = dict(c2, facing_table=np.array([-0.5]))
    rp = HP.rule_cost(nn, c1, "pen", cfgk)[0]
    rs = HP.rule_cost(nn, c1, "shake", cfgk)[0]
    rf = HP.rule_cost(nn, c2, "pen", cfgk)[0]
    check("规则·直板：红面朝前不罚、朝后重罚、准备姿势侧着不罚", rp[0] == 0 and rp[1] > 3.0 and rp[2] == 0, "朝前 %.1f / 朝后 %.1f / 侧着 %.1f" % tuple(rp))
    check("规则·横板或握法不知道：正手面朝后也说得通（反手用反手面），不罚", rs[0] == 0 and rs[1] == 0, "朝前 %.1f / 朝后 %.1f" % (rs[0], rs[1]))
    check("规则·前挥时：用背面追球重罚；拍面侧着不罚（往前切球是真动作，用户 11-15）", rf[0] == 0 and rf[1] > 3.0 and rf[2] == 0,
          "朝前 %.1f / 朝后 %.1f / 侧着 %.1f" % tuple(rf))
    # 搓球：拍面仰着朝上（法向 = 前 0.3 + 上 0.95），拍子往前下方送（前 0.9、下 0.4）——是真动作，一点都不能罚
    n_chop = unit(0.3 * fwd + 0.95 * up)
    v_chop = (0.9 * fwd - 0.4 * up) * 2.0
    c_chop = dict(fwd=fwd, up=up, v_wr=v_chop[None], v_fwd=np.array([float(v_chop @ fwd)]), facing_table=np.ones(1))
    rc_chop = HP.rule_cost(n_chop[None, None, :], c_chop, "pen", cfgk)[0, 0]
    check("规则·搓球（拍面朝上、拍子往前下方送）不罚（用户 11-15：「本来就是应该朝上的」）", rc_chop == 0, "代价 %.2f" % rc_chop)
    # 规则 6（任务-053）：按组员逐拍标的技术定击球面
    T6 = 40
    f6 = np.exp(-((np.arange(T6) - 20) / 2.0) ** 2)                # 前向腕速在第 20 帧最大 = 击球帧
    c6 = dict(fwd=fwd, up=up, v_wr=np.zeros((T6, 3)), v_fwd=f6, facing_table=np.ones(T6), T=T6)
    tw6 = HP.tech_windows([dict(frame=14, tech="正手快搓")], c6, "shake", cfgk)
    tw6u = HP.tech_windows([dict(frame=14, tech="正手弧圈")], c6, "shake", cfgk)
    tw6x = HP.tech_windows([dict(frame=14, tech="正手攻球")], c6, "shake", cfgk)
    n_up6 = unit(0.2 * fwd + 0.95 * up)[None, None, :]
    n_dn6 = unit(0.2 * fwd - 0.95 * up)[None, None, :]
    r6_up = HP.rule_cost(n_up6, c6, "shake", cfgk, tech=tw6, unclear=np.ones(T6))[:, 0]
    r6_dn = HP.rule_cost(n_dn6, c6, "shake", cfgk, tech=tw6, unclear=np.ones(T6))[:, 0]
    r6_cl = HP.rule_cost(n_dn6, c6, "shake", cfgk, tech=tw6, unclear=np.zeros(T6))[:, 0]
    check("规则·规则6 搓球：击球帧 ±5 帧里仰着不罚、盖着重罚；看得清的帧、窗口外都不管",
          tw6["n"] == 1 and r6_up[20] == 0 and r6_dn[20] > 3.0 and r6_cl.max() == 0
          and max(r6_dn[0], r6_dn[39]) == 0,
          "仰着 %.1f / 盖着 %.1f / 看得清最大 %.1f / 窗口外 %.1f"
          % (r6_up[20], r6_dn[20], r6_cl.max(), max(r6_dn[0], r6_dn[39])))
    r6u_up = HP.rule_cost(n_up6, c6, "shake", cfgk, tech=tw6u, unclear=np.ones(T6))[:, 0]
    r6u_dn = HP.rule_cost(n_dn6, c6, "shake", cfgk, tech=tw6u, unclear=np.ones(T6))[:, 0]
    check("规则·规则6 上旋：仰得像搓球要罚、压着不罚；攻球不加（不猜）",
          r6u_dn[20] == 0 and r6u_up[20] > 0.5 and tw6x["n"] == 0,
          "仰着 %.2f / 压着 %.2f" % (r6u_up[20], r6u_dn[20]))
    check("规则·转身没面朝球台时不管", HP.rule_cost(nn, c3, "pen", cfgk)[0].max() == 0)
    tw = HP.rule_cost(nn[:, :1], c1, "pen", cfgk, twist=np.array([[-60.0]]))[0, 0]
    tw2 = HP.rule_cost(nn[:, :1], c1, "shake", cfgk, twist=np.array([[-60.0]]))[0, 0]
    check("规则·直板习惯性旋后：旋前 60° 要罚（> 2），横板不管", tw > 2.0 and tw2 == 0, "直板 %.1f / 横板 %.1f" % (tw, tw2))
    # 左手：把骨架左右镜像、当成左手持拍，语境向量（右手约定）应和原来右手持拍的一样
    Xs = rng.normal(size=(40, 17, 3)) * 0.05 + np.array([0.0, 0.0, 3.0])
    Xs[:, L_SH] += [0.2, -0.4, 0]; Xs[:, R_SH] += [-0.2, -0.4, 0]; Xs[:, 11] += [0.1, 0.1, 0]; Xs[:, 12] += [-0.1, 0.1, 0]
    Xs[:, 0] += [0, -0.7, 0]
    Xs[:, R_WR] += np.linspace(0, 1, 40)[:, None] * np.array([0.1, -0.2, -0.6])
    Xm = Xs.copy(); Xm[..., 0] *= -1.0
    for a_, b_ in ((L_SH, R_SH), (L_EL, R_EL), (L_WR, R_WR), (11, 12)):
        Xm[:, [a_, b_]] = Xm[:, [b_, a_]]
    cr, cl = HP.context(Xs, 30.0, 1), HP.context(Xm, 30.0, 0)
    dctx = max(np.abs(np.asarray(cr[k]) - np.asarray(cl[k])).max() for k in ("fwd", "up", "v_wr", "v_fwd", "facing_table", "side"))
    check("语境·左手持拍 = 右手持拍的镜像（右手约定下向量相同）", dctx < 1e-9, "最大差 %.1e" % dctx)
    # 平滑器的两个回归点（11-14 踩过）
    T = 60
    Yg = np.full((T, 3), np.nan)
    Yg[:10] = np.array([0.3, 0.0, 0.0]); Yg[50:] = np.array([0.3, 0.0, 0.0])
    Yg[50, 0], Yg[51, 0], Yg[52, 0] = 1.6, 1.2, 0.8           # 空档边上有一个陡坡（20°/帧）
    wg = np.where(np.isfinite(Yg).all(1), 1.0, 0.0)
    soft = np.full((T, 3), np.nan); soft[10:50] = np.array([0.35, 0.0, 0.0])
    hubg = np.full(T, np.radians(20.0))
    xs_soft = robust_smooth(Yg, wg, 3.0, hubg, soft=soft, w_soft=np.where(np.isfinite(soft).all(1), 0.15, 0.0))
    check("平滑·推出来的姿态不被当离群点扔掉（40 帧空档中段贴着它，偏差 < 6°）",
          np.degrees(np.abs(xs_soft[20:40, 0] - 0.35).max()) < 6.0, "最大偏差 %.1f°" % np.degrees(np.abs(xs_soft[20:40, 0] - 0.35).max()))
    ancg = extrema_anchors(Yg, wg, np.full(T, 2.0), hubg)
    check("保极值·没有检测的空档里不钉转折点", not np.isfinite(ancg[10:50]).any(), "空档里钉了 %d 个" % np.isfinite(ancg[10:50]).sum())
    print("自检 %s" % ("全部通过" if ok else "有失败"))
    return 0 if ok else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(_self_test())
    sys.exit(main())
