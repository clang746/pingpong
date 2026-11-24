# -*- coding: utf-8 -*-
"""hand43 · 乒乓球常识 + 生物力学：握拍手看不清的时候，按"打球的人只能怎么拿拍子"把手的朝向推出来。

用户 11-13：「我们由于手被挡住了需要根据常识和生物力学来进行最大程度的推测」「一条常识是不够的」。
击球那几帧手被拍子挡住、又糊又小——逐帧检测在"深度镜像"（倾斜方向反了，画面上分不出来）和"掌背认反"之间乱选，
前后帧连续只能保证"错得连贯"（v71 整段手心朝下、红色正手面背对对手）。这里补上检测给不了的那一半信息。

只用身体骨架 + 球台标定 + 握法（都不看手部检测），分三层：

一、打球语境 context()
    up 竖直向上 / fwd 正前方（球台长轴，从这名球员这一端指向对面）/ 持拍手腕速度 / 身体朝向 / 站位。
    没有球台标定时退化：up = 画面向上，fwd = 身体朝向的中位（只用于"前挥"的判断）。

二、规则代价 rule_cost()：给定一个候选的击球面法向，量它"多不像在打球"。
    规则 1 握法定击球面：传统直板正反手都用红色正手面（手背不朝对手）；横板正手用正手面、反手用反手面。
            握法不知道或横板：两面各算一遍取小的那个（不偷用标签）。
    规则 2 击球面不朝后：击球面法向·fwd 不该明显为负。准备姿势时拍面可以侧着（实测 v66 方位角中位 −76°），所以只罚朝后。
    规则 3 迎球面：前挥（手腕明显往前走）时，不可能明显用拍子的背面去追球。
            实测：干净的直板段 v70_193 前挥帧 100% 满足；认翻的 v71_0_89 只有 15%。这条不依赖球台、不依赖击球帧标注。
            11-15 放宽：只拦"明显背着"（法向·运动方向 < −0.3）。搓球时拍面仰着朝上、拍子往前下方送，夹角本来就能超过 90°。
            原来还有一条"前挥时击球面要朝向对面"（规则 3b），11-15 关掉了：搓球拍面朝上、往前切球拍面侧着都是真动作
            （用户：「这是一个搓球，本来就是应该朝上的，甚至比模型拟合的还要夸张一点」「那个角度是往前切球导致的，是正常的」）。
            教训：我把"多数击球拍面朝前"当成了"所有击球拍面都得朝前"。硬规则只能写物理上不可能的事；
            "这种技术拍面该多仰多压"是按技术分的软知识（用户：「没有人会拍面朝上来一个上旋球」），要有技术标签才能用，现在不猜。
    规则 4 只在"面朝球台站着"时用（转身捡球、走动时不管）。
    规则 5 直板习惯性旋后：传统直板握法前臂常年偏旋后（手心朝内上/朝前），不会长时间手心朝下。
            依据：李浩 2009（二手引用）传统直板推挡前臂明显旋后；本项目干净的直板段旋后角 5% 分位 +15°（v70_526）、+67°（v70_193）。
            只对用户确认是直板的人用；旋前超过 0° 才开始罚（正手拉球会旋前一些，留了余量）。
    规则 6 按技术定击球面（任务-053；用户 11-18「我看到 v720367 搓球拍面是盖着的」「没有人会拍面朝上来一个上旋球」）：
            只用组员**逐拍**标了技术的拍（`t_sec` 正好 0.00 的起点/整段标注、`label_provenance` 里的「整段」都不算一拍），
            标注 ±15 帧里前向腕速最大的那一帧当击球帧（和 exam.py 的 hits 同口径），击球帧 ±5 帧为窗口。
            窗口内、而且是这一帧看不清时（× unclear）：
              搓球/快搓/摆短/劈长/削球/下旋 → 击球面·上 > 0（越盖罚得越重）；
              弧圈/拉/上旋 → 击球面·上 < 0.5（不能仰得像搓球）；
              攻球/推挡/挡/拨/其它 → 不加（拍形范围宽，不猜）。
            击球面口径同 exam.py：直板一律红色正手面；横板正手用正手面、反手用反手面。
            和规则 1–5 一样只在检测给的 0–3 号朝向里挑，推测姿态（状态 4）也要满足它；窗口外、看得清的帧一律不动。
            为什么需要它：v72_0_367 第 117–130 帧检测 σ≈20° 全被判看不清，常识按"这个人平时攻球多"推出盖拍（−0.68）；
            拍子颜色和 2D 手点在这几帧都判不了（颜色全看不清；2D 这一小段"不用常识"只略好 0.393 对 0.412），
            只有"这一拍是快搓"能定性。而 know_flip_extra 不能去：干净段 97–100% 的帧翻面和画面手点对不上。
    力度（用户 11-15：「手部拍的清晰的话手部模型的识别就是挺准确的，我们需要猜的一般是手部被挡住的帧」）：
            看得清的帧（手够大、不糊、原始识别自己稳）常识权重为 0，完全跟检测走；只有看不清的帧才用常识。
            见 hand43_track.CFG 的 know_clear_*。

三、按常识推姿态 infer_pose()：检测一个都信不过的帧，不再用"前臂中立位"顶替，而是在解剖限位里找一个
    "离这个人平时的握拍姿态最近、又满足上面规则"的腕姿态（旋前旋后 × 屈伸 × 桡尺偏的小网格），当成弱观测交给平滑。
    "平时的握拍姿态"从这一段里看得清、且不违反规则的帧取（稳健中位）；不够就用握法的默认值。

没做到的（如实写）：
  - 正反手靠骨架分不出来（手腕相对躯干的侧偏、横向挥动方向，在已标的 25 拍上正反手完全重叠），
    所以横板的规则 1 只能"两面取其一"，约束力弱；直板才是规则真正起作用的地方。
  - 击球瞬间的拍面倾角只在**组员逐拍标了技术**的那几拍上用（规则 6）：没标技术的拍、以及"这一拍该多仰多压"的
    具体角度不猜——只有"打下旋拍面必须仰着 / 打上旋不能仰得像搓球"这两条物理上说得死的约束。
    组员标的时刻多为整秒，离速度峰 5-15 帧，所以击球帧一律按"标注 ±15 帧里前向腕速最大"重定，不直接用标注时刻。
  - 直板横打（反手用背面）默认不考虑；grip_truth.json 里写 "rpb": true 的人按"两面取其一"处理。
"""
import json
import os

import numpy as np
from paths import DATA_ROOT

DATA = os.environ.get("PINGPONG_DATA", DATA_ROOT)
PNP = os.path.join(DATA, "_wb_011", "session_pnp.json")
TABLE_L, TABLE_W = 2.74, 1.525
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12

# 握法的默认"平时姿态"（旋前旋后, 屈伸, 桡尺偏；度）。只在这一段凑不出足够的可信帧时用。
# 直板：习惯性旋后（李浩 2009 二手引用：传统直板推挡前臂明显旋后；本项目实测 v66 +37、v70 +72）。横板/不知道：中立偏旋前。
HABIT_DEFAULT = {"pen": (45.0, 0.0, 0.0), "shake": (-10.0, 0.0, -10.0), None: (0.0, 0.0, 0.0)}

_pnp_cache = None


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def pnp_all():
    global _pnp_cache
    if _pnp_cache is None:
        try:
            with open(PNP, encoding="utf-8") as f:
                _pnp_cache = json.load(f)
        except Exception:
            _pnp_cache = {}
    return _pnp_cache


def _gauss(x, sig):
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


# ---------------------------------------------------------------- 一、打球语境
def table_frame(entry, X):
    """球台标定（session_pnp.json 的一项）+ 骨架 → up / fwd / right（相机系单位向量）和球台中心。"""
    R = np.asarray(entry["R"], np.float64)
    t = np.asarray(entry["t"], np.float64)
    pel = np.nanmedian(0.5 * (X[:, L_HIP] + X[:, R_HIP]), 0)
    head = np.nanmedian(X[:, 0], 0)
    up = R[:, 2].copy()
    if np.dot(head - pel, up) < 0:
        up = -up
    long01 = bool(entry.get("long01", True))
    e_long = R[:, 0] if long01 else R[:, 1]
    # 球台在台面坐标里（实测四角）：(0,0) (e1,0) (e1,h·e2) (0,h·e2)，e1 沿 R 第 0 列、e2 沿第 1 列，h = handed
    e1, e2 = (TABLE_L, TABLE_W) if long01 else (TABLE_W, TABLE_L)
    cen = t + R[:, 0] * (e1 / 2.0) + float(entry.get("handed", -1.0)) * R[:, 1] * (e2 / 2.0)
    fwd = e_long if np.dot(cen - pel, e_long) > 0 else -e_long
    fwd = unit(fwd - np.dot(fwd, up) * up)
    return dict(up=up, fwd=fwd, right=np.cross(fwd, up), center=cen, has_table=True,
                dist_to_end=float(np.dot(cen - pel, fwd) - TABLE_L / 2.0))


def context(X, fps, hand, session_key=None, entry=None):
    """X (T,17,3) 相机系骨架；hand 持拍手 0 左 / 1 右。返回的向量都是**右手约定**（hand=0 时 x 取反，
    和 hand43_track 里把左手镜像成右手处理一致）。"""
    X = np.asarray(X, np.float64)
    T = len(X)
    if entry is None and session_key is not None:
        entry = pnp_all().get(session_key)
    br = X[:, R_SH] - X[:, L_SH]
    if entry is not None:
        tf = table_frame(entry, X)
        up = tf["up"]
    else:
        up = np.array([0.0, -1.0, 0.0])                       # 相机 y 朝下
        tf = dict(up=up, has_table=False, center=None, dist_to_end=float("nan"))
    br = unit(br - (br @ up)[:, None] * up)
    br = unit(_gauss(br, 2.0))
    face = np.cross(up, br)                                    # 身体朝向（水平）
    if entry is None:
        f0 = unit(np.nanmedian(face, 0))
        tf.update(fwd=f0, right=np.cross(f0, up))
    fwd = tf["fwd"]
    wr = X[:, R_WR if hand == 1 else L_WR]
    ws = _gauss(wr, 1.0)
    v = np.zeros((T, 3))
    if T > 2:
        v[1:-1] = (ws[2:] - ws[:-2]) * (fps / 2.0)
        v[0], v[-1] = v[1], v[-2]
    msh = 0.5 * (X[:, L_SH] + X[:, R_SH])
    out = dict(tf)
    out.update(T=T, fps=fps, hand=hand, v_wr=v, speed=np.linalg.norm(v, axis=1), v_fwd=v @ fwd, v_up=v @ up,
               facing_table=face @ fwd, side=np.einsum("ti,ti->t", wr - msh, br) * (1.0 if hand == 1 else -1.0))
    if hand == 0:                                             # 镜像成右手约定
        for k in ("up", "fwd", "right", "v_wr"):
            a = np.array(out[k], np.float64)
            a[..., 0] *= -1.0
            out[k] = a
    return out


# ---------------------------------------------------------------- 二、规则代价
def faces_of(grip, rpb=False):
    """握法 → 可能的击球面（相对红色正手面法向的符号）。"""
    if grip == "pen" and not rpb:
        return (1.0,)
    return (1.0, -1.0)


def rule_gates(ctx, cfg):
    """逐帧：是不是在打球站位 play (T,)、前挥门控 lead (T,)、手腕运动方向 vhat (T,3)。"""
    play = np.clip((ctx["facing_table"] - cfg["know_play_face"]) / 0.2, 0.0, 1.0)
    lead = np.clip((ctx["v_fwd"] - cfg["know_lead_v0"]) / (cfg["know_lead_v1"] - cfg["know_lead_v0"]), 0.0, 1.0)
    return play, lead, unit(ctx["v_wr"])


# ---------------------------------------------------------------- 规则 6：按技术定击球面
TECH_DOWN = ("搓", "摆短", "劈长", "削")          # 打下旋：拍面必须仰着
TECH_UP = ("弧圈", "拉", "上旋")                  # 打上旋：不能仰得像搓球


def tech_kind(tech):
    """技术名 → 规则 6 类别：1 = 打下旋（面·上 > 0）/ 2 = 打上旋（面·上 < 0.5）/ 0 = 不加（不猜）。
    「攻球、推挡、挡、拨、发球、扣杀、其它」都归 0：拍形范围宽，没有物理必然。"""
    t = str(tech or "")
    if any(k in t for k in TECH_DOWN) or "下旋" in t:
        return 1
    if any(k in t for k in TECH_UP):
        return 2
    return 0


def tech_windows(items, ctx, grip, cfg):
    """组员逐拍标的技术 → 逐帧数组：w(T,) 窗口权重 / s(T,) 击球面符号 / kind(T,) 类别。
    击球帧 = 标注 ±know_tech_search 帧里前向腕速最大的那一帧（同 exam.py 的 hits），窗口 = 击球帧 ±know_tech_win。
    s：直板一律红色正手面（+1）；横板正手 +1、反手 −1（同 exam.py）。"""
    T = int(ctx["T"])
    w = np.zeros(T)
    s = np.ones(T)
    kind = np.zeros(T, int)
    v = np.asarray(ctx["v_fwd"], np.float64)
    n = 0
    for it in items or []:
        k = tech_kind(it.get("tech"))
        if k == 0:
            continue
        fi = int(it["frame"])
        lo, hi = max(0, fi - cfg["know_tech_search"]), min(T, fi + cfg["know_tech_search"] + 1)
        if hi <= lo:
            continue
        pk = lo + int(np.argmax(v[lo:hi]))
        w0, w1 = max(0, pk - cfg["know_tech_win"]), min(T, pk + cfg["know_tech_win"] + 1)
        sg = -1.0 if (grip != "pen" and str(it.get("tech", "")).startswith("反手")) else 1.0
        w[w0:w1] = 1.0
        s[w0:w1] = sg
        kind[w0:w1] = k
        n += 1
    return dict(w=w, s=s, kind=kind, n=n)


def rule_cost(n, ctx, grip, cfg, rpb=False, parts=False, twist=None, tech=None, unclear=None, n6=None):
    """n (T,H,3)：每帧 H 个候选的红色正手面法向（相机系，右手约定）。返回 (T,H) 代价（0 = 完全说得通）。
    twist (T,H) 或 (H,)：候选的前臂旋前(−)/旋后(+) 角（度），给了才算规则 5。
    tech：tech_windows() 的结果，给了才算规则 6；unclear (T,)：看不清程度，规则 6 乘它（看得清的帧为 0）。
    n6 (T,H,3)：规则 6 用的击球面法向（这一段拍子实际装法的拍面）。不给就用 n（标准手）。"""
    n = np.asarray(n, np.float64)
    play, lead, vhat = rule_gates(ctx, cfg)
    nf = n @ ctx["fwd"]                                        # (T,H)
    nv = np.einsum("thi,ti->th", n, vhat)
    cs = []
    for s in faces_of(grip, rpb):
        ca = (np.clip(cfg["know_back_margin"] - s * nf, 0.0, None) / cfg["know_back_scale"]) ** 2
        cb = lead[:, None] * (np.clip(cfg["know_lead_margin"] - s * nv, 0.0, None) / cfg["know_lead_scale"]) ** 2
        cf = lead[:, None] * (np.clip(cfg["know_face_margin"] - s * nf, 0.0, None) / cfg["know_face_scale"]) ** 2 \
            if cfg.get("know_face_on") else 0.0
        cs.append(ca + cb + cf)
    cs = np.stack(cs, 0)
    c = cs.min(0)          # 两面取其一。11-14：先用过"软最小"（−log 平均），一面完全说得通时也白带 0.69 的底，
    #                        而且会偏向"两面都凑合"（拍面侧着）的假设——是个假偏好，改成直接取小的那个
    if grip == "pen" and not rpb and twist is not None:        # 规则 5：直板习惯性旋后
        c = c + (np.clip(cfg["know_pen_twist_lo"] - np.asarray(twist, np.float64), 0.0, None) / cfg["know_pen_twist_scale"]) ** 2
    if tech is not None and int(tech.get("n", 0)) > 0:          # 规则 6：按技术定击球面
        up = (n if n6 is None else n6) @ ctx["up"]                  # (T,H) 击球面法向·上（这一段拍子的拍面）
        sg = np.asarray(tech["s"], np.float64)[:, None]
        kk = np.asarray(tech["kind"])[:, None]
        c_down = (np.clip(cfg["know_tech_margin"] - sg * up, 0.0, None) / cfg["know_tech_scale"]) ** 2
        c_up = (np.clip(sg * up - cfg["know_tech_up_hi"], 0.0, None) / cfg["know_tech_up_scale"]) ** 2
        c6 = np.where(kk == 1, c_down, np.where(kk == 2, c_up, 0.0)) * np.asarray(tech["w"], np.float64)[:, None]
        if unclear is not None:
            c6 = c6 * np.asarray(unclear, np.float64)[:, None]      # 只在看不清的帧起作用
        c = c + c6
    c = c * play[:, None]
    if parts:
        return c, dict(nf=nf, nv=nv, play=play, lead=lead)
    return c


# ---------------------------------------------------------------- 三、按常识推姿态
def habit_angles(ang, w, grip, cfg):
    """这一段里"平时的握拍姿态"：ang (N,3) 可信帧的解剖角，w (N,) 权重。不够就用握法默认值。返回 (角, 来源说明)。"""
    if len(ang) >= cfg["know_hab_min"] and float(np.sum(w)) > 1e-6:
        out = np.zeros(3)
        for d in range(3):
            o = np.argsort(ang[:, d])
            cw = np.cumsum(np.asarray(w, np.float64)[o])
            out[d] = ang[o, d][min(np.searchsorted(cw, 0.5 * cw[-1]), len(o) - 1)]
        return out, "本段 %d 个可信帧的中位" % len(ang)
    return np.array(HABIT_DEFAULT.get(grip, HABIT_DEFAULT[None]), np.float64), "握法默认值（可信帧不够）"


def infer_pose(F, rel, ctx, a_E, hab, grip, cfg, compose, excess, rpb=False, tech=None, unclear=None, a_E6=None):
    """每一帧：在解剖限位里找"离平时姿态最近、又满足规则"的腕姿态。
    F (T,3,3) 前臂坐标系；a_E (3,) 红色面法向在手的解剖坐标系里；hab (3,) 平时姿态（度）。
    a_E6 (3,)：规则 6 用的击球面（这一段拍子的拍面）在手解剖系里；不给就用 a_E。
    compose(phi,f,d) → 相对旋转；excess(ang, rel) → 超限度数（3,）。
    返回 W_inf (T,3,3)、ang_inf (T,3)、cost (T,)（推出来的姿态自己的规则代价）。"""
    T = len(F)
    g_phi = np.arange(-90.0, 100.1, 10.0)
    g_f = hab[1] + np.array([-30.0, -15.0, 0.0, 15.0, 30.0])
    g_d = hab[2] + np.array([-15.0, 0.0, 15.0])
    G = np.array([(p, f, d) for p in g_phi for f in g_f for d in g_d])
    Wg = np.stack([compose(*g) for g in G])                    # (G,3,3)
    ng = Wg @ a_E                                              # (G,3) 手解剖系里的法向 → 前臂系
    sc = cfg["know_comfort"]
    comfort = ((G[:, 0] - hab[0]) / sc[0]) ** 2 + ((G[:, 1] - hab[1]) / sc[1]) ** 2 + ((G[:, 2] - hab[2]) / sc[2]) ** 2
    n_cam = np.einsum("tij,gj->tgi", F, ng)                    # (T,G,3)
    n6_cam = np.einsum("tij,gj->tgi", F, Wg @ a_E6) if a_E6 is not None else None
    rc = rule_cost(n_cam, ctx, grip, cfg, rpb=rpb, twist=G[None, :, 0], tech=tech, unclear=unclear, n6=n6_cam)   # (T,G)
    lim = np.zeros((T, len(G)))
    for gi, g in enumerate(G):                                  # 限位只和肘直不直有关：按 rel 的两档算
        e_hi = np.linalg.norm(excess(g, 1.0, cfg))
        e_lo = np.linalg.norm(excess(g, 0.0, cfg))
        lim[:, gi] = np.where(rel >= cfg["twist_off_rel"] * 1.5, e_hi, e_lo)
    tot = cfg["know_w_rule"] * rc + comfort[None, :] + (lim / cfg["vit_sigma_lim"]) ** 2
    idx = np.argmin(tot, axis=1)
    ang = _gauss(G[idx], 1.5)                                   # 轻轻抹一下网格的台阶
    W = np.stack([compose(*a) for a in ang])
    n_fin = np.einsum("tij,tj->ti", F, W @ a_E)[:, None, :]
    n6_fin = np.einsum("tij,tj->ti", F, W @ a_E6)[:, None, :] if a_E6 is not None else None
    return W, ang, rule_cost(n_fin, ctx, grip, cfg, rpb=rpb, twist=ang[:, None, 0], tech=tech,
                             unclear=unclear, n6=n6_fin)[:, 0]
