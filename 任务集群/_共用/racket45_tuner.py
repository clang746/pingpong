# -*- coding: utf-8 -*-
r"""racket45 · 握拍调整台：让用户自己调"标准直板手 / 标准横板手"（用户 11-13：「你觉得不好调就想一个方法让我来调」）。

生成一个本机网页 <DATA_ROOT>/_claude_手部诊断\握拍调整台\index.html（登记在核对台，id=p045g）：
  - 只有一只 3D 的 MANO 手 + 一只拍子，**没有任何视频画面**；鼠标拖动旋转/缩放；
  - 滑块：拍子相对手的位置和朝向（6 个），每根手指每个关节（4×4 + 拇指 5 = 21 个，按解剖范围限位）；
  - 实时读数：三指尖离拍背多远、在不在拍面上，拇指/食指离正手面多远，虎口离拍柄多远，穿模的地方标红；
  - 每动一下自动存进核对台（判断_自动保存.json），不用导出。
手的形状在网页里用和 hand43_mano.Mano.forward 完全一样的算法算（关节旋转 → 骨架 → 线性蒙皮 + 姿态修正），
所以网页上调出来的手 = 程序里用的手。手的参数化和 racket45_canon.theta_from_params 一样。

MANO 只许非商业使用、不许外传：网页里的模型数据只落在本机数据目录，不进 git、不上传。

用法：python analysis/racket45_tuner.py          # 生成/更新网页（不会覆盖用户已经调好的存档）
      python analysis/racket45_tuner.py --show   # 打印用户存档换算出来的读数（Python 端复核）
"""
import base64
import io
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand43_mano as HM  # noqa: E402
import racket45_grip as RG  # noqa: E402

OUT_DIR = os.path.join(RG.DATA, "_claude_手部诊断", "握拍调整台")
SAVE = os.path.join(OUT_DIR, "判断_自动保存.json")
PAGE_ID = "p045g"


def _b64(a, dt):
    return base64.b64encode(np.ascontiguousarray(np.asarray(a), dt).tobytes()).decode("ascii")


FINGER_ORDER = ("idx", "mid", "rng", "lit")


def finger_roll_axes(mano):
    """四指各自的长轴（指根→第二节，静止手系）：手指绕它转＝"侧过来"。"""
    import racket45_canon as RC
    from hand43_mano import unit
    return {nm: unit(mano.rest[RC.FINGERS[nm][1]] - mano.rest[RC.FINGERS[nm][0]]) for nm in FINGER_ORDER}


def theta_ext(mano, q):
    """解剖参数 → MANO theta。前 21 个同 racket45_canon.theta_from_params；第 22-25 个（可选）＝食/中/无名/小指在指根
    绕自身长轴转的角度（度）。11-14 用户发了自己手的照片：握直板时整个手掌弯起来，中指是侧着贴住拍面的——
    原来每根手指只能弯和左右张，侧不过来。MANO 的手掌是一整块不能弯，只能靠指根转来近似掌弓。"""
    import racket45_canon as RC
    q = np.asarray(q, np.float64)
    if len(q) <= 21 or not np.any(q[21:25]):
        return RC.theta_from_params(mano, q[:21], RC._axes(mano))
    ax = RC._axes(mano)
    rax = finger_roll_axes(mano)
    Rs = [np.eye(3)] * 16
    k = 0
    for f, nm in enumerate(FINGER_ORDER):
        j1, j2, j3, _ = RC.FINGERS[nm]
        abd, mcp, pip, dip = np.radians(q[k:k + 4])
        k += 4
        fl = ax[nm]["flex"]
        # 先弯、再整体绕指根长轴转（11-14 用户：「掌指关节弯没有随着指头转动方向一起变化，还是往下弯的」）
        Rs[j1] = HM.exp_so3(ax[nm]["abd"] * abd) @ HM.exp_so3(rax[nm] * np.radians(q[21 + f])) @ HM.exp_so3(fl * mcp)
        Rs[j2] = HM.exp_so3(fl * pip)
        Rs[j3] = HM.exp_so3(fl * dip)
    cf, ca, cr, mcp, ip = np.radians(q[16:21])
    t = ax["thb"]
    Rs[13] = HM.exp_so3(t["abd"] * ca) @ HM.exp_so3(t["flex"] * cf) @ HM.exp_so3(t["roll"] * cr)
    Rs[14] = HM.exp_so3(t["flex"] * mcp)
    Rs[15] = HM.exp_so3(t["flex"] * ip)
    return mano.theta_of(np.stack(Rs))


PALM_RAYS = (("lit", 7, (7, 8, 9), 25), ("rng", 10, (10, 11, 12), 26))   # 名、指根(MCP)关节、整条手指的关节、q 下标
CMC_FRAC = 0.25                       # 掌骨根转轴放在"腕 → 指根"的 1/4 处（大致是腕掌关节）


def _smooth(a, b, x):
    t = np.clip((np.asarray(x, np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def palm_rays(mano):
    """掌弓：小指、无名指的掌骨根转轴（转心 c、转轴 axis＝该指的屈曲轴）和手掌顶点跟着转的比例 s（0-1，平滑过渡，不开裂）。
    坐标是 MANO 原始静止系（还没减腕点），和 Mano.forward 内部一致。
    s ＝ 沿掌骨方向（转心 → 指根）的过渡 × 横向（小指侧 / 无名指那一条）的过渡：
      沿掌骨：转心处 0，到半根掌骨处 1；横向：以相邻两指指根的中线为界，±4 mm 平滑过渡。"""
    import racket45_canon as RC
    ax = RC._axes(mano)
    J, V = mano.J_rest, mano.v_template
    side_dir = -np.asarray(mano.q_rest)                            # 指向小指侧
    u = (V - J[0]) @ side_dir
    uj = lambda j: float((J[j] - J[0]) @ side_dir)  # noqa: E731
    b45 = 0.5 * (uj(10) + uj(7))                                   # 无名指 / 小指 分界
    b34 = 0.5 * (uj(4) + uj(10))                                   # 中指 / 无名指 分界
    side5 = _smooth(b45 - 0.012, b45 + 0.012, u)
    side4 = np.clip(_smooth(b34 - 0.012, b34 + 0.012, u) - side5, 0.0, 1.0)
    # 手掌那块网格很稀（三角形边长 8-10 mm），过渡带太窄会让相邻两点一个折、一个不折，网格被拉开（实测 ±4 mm 时最大拉长 5.3 倍）。
    # 所以过渡带放宽到 ±12 mm、沿掌骨从 -10% 到 70%，再沿网格做 12 轮邻点平均，保证相邻顶点不突变。
    F = mano.faces
    nb = [set() for _ in range(len(V))]
    for f in F:
        for i in range(3):
            nb[f[i]].update((f[(i + 1) % 3], f[(i + 2) % 3]))
    nb = [np.fromiter(s_, int) for s_ in nb]
    out = {}
    for nm, m, chain, qi in PALM_RAYS:
        c = J[0] + CMC_FRAC * (J[m] - J[0])
        e = J[m] - c
        L = float(np.linalg.norm(e))
        t = ((V - c) @ (e / L)) / L
        s = _smooth(-0.1, 0.7, t) * (side5 if nm == "lit" else side4)
        for _ in range(12):
            s = 0.5 * s + 0.5 * np.array([s[n].mean() for n in nb])
        out[nm] = dict(c=c, axis=np.asarray(ax[nm]["flex"], np.float64), s=s, chain=chain, qi=qi)
    tot = out["lit"]["s"] + out["rng"]["s"]
    over = tot > 1.0
    for nm in ("lit", "rng"):
        out[nm]["s"] = np.where(over, out[nm]["s"] / np.maximum(tot, 1e-9), out[nm]["s"])
    return out


def forward_ext(mano, q, scale=1.0):
    """带"手指绕自身转"和"掌骨弯（掌弓）"的手：返回 (顶点 778×3, 21 点 OpenPose 顺序)，腕原点、乘 scale。
    掌骨弯为 0 时和 Mano.forward(Rs_of(I, theta_ext(q))) 完全一样。"""
    q = np.asarray(q, np.float64)
    Rs = mano.Rs_of(np.eye(3), theta_ext(mano, q))
    ang = {nm: (float(q[qi]) if len(q) > qi else 0.0) for nm, _, _, qi in PALM_RAYS}
    if not any(ang.values()):
        return mano.forward(Rs, scale=scale, verts=True)
    # 下面照抄 hand43_mano.Mano.forward（骨架 → 姿态修正 → 线性蒙皮），只是按组分开累加，好让掌骨那一组整体转
    vs, J = mano.v_template, mano.J_rest
    GR, Gt = [None] * 16, [None] * 16
    GR[0], Gt[0] = Rs[0], J[0].copy()
    for i in range(1, 16):
        pa = HM.PARENTS[i]
        GR[i] = GR[pa] @ Rs[i]
        Gt[i] = GR[pa] @ (J[i] - J[pa]) + Gt[pa]
    GR, Jg = np.stack(GR), np.stack(Gt)
    vp = vs + mano.posedirs @ (Rs[1:] - np.eye(3)).reshape(-1)
    At = Jg - np.einsum("jab,jb->ja", GR, J)
    Pj = np.einsum("jab,vb->jva", GR, vp) + At[:, None, :]          # 每个关节单独带动时顶点的位置
    W = mano.weights
    rays = palm_rays(mano)
    grp = {"root": [0], "lit": list(rays["lit"]["chain"]), "rng": list(rays["rng"]["chain"])}
    rest = [j for j in range(16) if j not in grp["root"] + grp["lit"] + grp["rng"]]
    C = {k: np.einsum("vj,jva->va", W[:, js], Pj[js]) for k, js in dict(grp, rest=rest).items()}
    Wsum = {k: W[:, js].sum(1) for k, js in dict(grp, rest=rest).items()}
    Rm = {nm: HM.exp_so3(rays[nm]["axis"] * np.radians(ang[nm])) for nm in ("lit", "rng")}
    kk = {nm: rays[nm]["c"] - Rm[nm] @ rays[nm]["c"] for nm in ("lit", "rng")}
    T = lambda nm, Cg, w: Cg @ Rm[nm].T + w[:, None] * kk[nm][None, :]  # noqa: E731  刚体变换作用在"带权和"上
    s5, s4 = rays["lit"]["s"], rays["rng"]["s"]
    v = (C["rest"] + (1.0 - s5 - s4)[:, None] * C["root"]
         + s5[:, None] * T("lit", C["root"], Wsum["root"]) + s4[:, None] * T("rng", C["root"], Wsum["root"])
         + T("lit", C["lit"], Wsum["lit"]) + T("rng", C["rng"], Wsum["rng"]))
    Jg2 = Jg.copy()
    for nm in ("lit", "rng"):
        for j in rays[nm]["chain"]:
            Jg2[j] = Rm[nm] @ (Jg[j] - rays[nm]["c"]) + rays[nm]["c"]
    j21 = np.concatenate([Jg2, v[HM.TIP_VERTS]], 0)[HM.OP_FROM_MANO]
    o = Jg[0]
    return (v - o) * scale, (j21 - o) * scale


def load_tuned(kind, mano=None):
    """读用户在调整台存的标准手。返回 (theta45, R, o, 存档 dict) 或 None。R/o：拍子→手（右手约定、腕原点、scale=1，米）。"""
    try:
        with io.open(SAVE, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return None
    g = d.get(kind) if isinstance(d, dict) else None
    if not isinstance(g, dict):
        return None
    if isinstance(g.get("snap"), dict):
        # 11-14：点「确认」时把那一版单独存成 snap；之后用户怎么调（自动保存）都不影响程序，直到再点确认
        s = g["snap"]
        if "q" not in s or "R" not in s or "o" not in s:
            return None
        g = dict(g, q=s["q"], R=s["R"], o=s["o"], confirmed_at=s.get("confirmed_at", g.get("confirmed_at", "")))
    elif "q" not in g or "R" not in g or "o" not in g:
        return None
    if not g.get("confirmed"):
        # 复核代理 11-13 查出：存档分不出"用户真调好了"还是"只是起点 / 手抖点了一下"，没确认的一律不用
        return None
    import racket45_canon as RC                       # 晚导入：canon 也导入了 racket45_grip
    mano = mano or HM.Mano()
    th = theta_ext(mano, g["q"])
    return th, np.asarray(g["R"], np.float64), np.asarray(g["o"], np.float64), g


def ok_start(mano):
    """直板起点（用户 11-13：「你先让手摆成一个 ok 的手势」）：拇指尖碰食指尖围成圈，中/无名/小指伸开微弯；
    拍柄从这个圈里穿过去（直板就是拇指、食指围着拍柄钳住），拍头朝掌心那边，正手面朝拇指食指那边（三指在拍背一侧）。
    返回 (q 21 个解剖参数, R 3×3, o 3)，手系、scale=1、米。"""
    import racket45_canon as RC
    from scipy.optimize import least_squares
    from hand43_mano import unit
    ax = RC._axes(mano)
    q0 = np.array([0, 40, 70, 45] + [-4, 12, 15, 5] + [2, 14, 18, 6] + [8, 18, 22, 8] + [35, 30, 60, 20, 25], float)
    lo, hi = RC.bounds_params()
    free = list(range(0, 4)) + list(range(16, 21))                    # 只动食指、拇指

    def J_of(q):
        return mano.forward(mano.Rs_of(np.eye(3), RC.theta_from_params(mano, q, ax)), verts=False)[1]

    def res(x):
        q = q0.copy()
        q[free] = x
        J = J_of(q)
        return np.r_[60.0 * (np.linalg.norm(J[4] - J[8]) - 0.010), 0.004 * (x - q0[free])]   # 指腹对指腹约 1 cm

    sol = least_squares(res, q0[free], bounds=(lo[free], hi[free]))
    q = q0.copy()
    q[free] = sol.x
    J = J_of(q)
    ring = np.asarray([J[3], J[4], J[6], J[7], J[8], 0.5 * (J[2] + J[5])])
    c = ring.mean(0)
    nr = np.linalg.svd(ring - c)[2][2]                                # 圈所在平面的法向 = 拍柄方向
    if np.dot(nr, mano.n_rest) < 0:
        nr = -nr                                                      # 拍头朝掌心那边
    z = (c - J[10]) - np.dot(c - J[10], nr) * nr                     # 正手面：从中指指向圈（三指在拍背一侧）
    R = RG._frame(nr, z)
    o = c + nr * 0.008                                                # 拍肩刚穿过圈
    return [round(float(v), 2) for v in q], np.round(R, 6).tolist(), [round(float(v), 6) for v in o]


def pen_up50(mano, deg=50.0):
    """攻坚组 11-14：标准直板手里红面和手心几乎平行（夹角 7°），把拍子绕拍柄"立起来"45-60° 后，直板 3 个人红面朝前的帧
    42% → 86-89%，用户批注的 4 帧全对。这里给一个起点：用户已确认的直板手，手指不动，R' = exp(y·50°)·R，y = 拍柄轴（柄→拍头），
    拍肩 o 不变。符号实测：+50° 时红面和掌心夹角 6.6° → 56.2°、红面偏向指尖（红面·手长轴 +0.11 → +0.69）；−50° 是 43.9°、偏向手腕，不对。
    只转拍子时拍面会扫过手指（中、无名指尖跑到红面一侧），三指要用户自己调回拍背——自动微调穿不过拍面，试过不行。"""
    t = load_tuned("pen", mano)
    if t is None:
        return None
    _, Rm, o, g = t
    R2 = HM.exp_so3(Rm[:, 1] * np.radians(deg)) @ Rm
    return dict(q=[round(float(v), 2) for v in g["q"]], R=np.round(R2, 6).tolist(), o=[round(float(v), 6) for v in o],
                base=g.get("confirmed_at", ""))


def build():
    import racket45_canon as RC
    mano = HM.Mano()
    ax = RC._axes(mano)
    init = {}
    for kind in ("pen", "shake"):
        if kind == "pen":
            q, R, o = ok_start(mano)
            init[kind] = dict(q=q, R=R, o=o)
            continue
        p = os.path.join(RG.DATA, "_claude_手部诊断", "racket", "grip_%s.json" % kind)
        with io.open(p, encoding="utf-8") as f:
            g = json.load(f)
        q = g["report"].get("q") or sum((g["report"]["关节角_度"][k] for k in ("食指", "中指", "无名指", "小指", "拇指")), [])
        init[kind] = dict(q=[float(v) for v in q], R=g["R"], o=g["o"])
    data = dict(
        nv=int(mano.v_template.shape[0]), nf=int(len(mano.faces)),
        v_template=_b64(mano.v_template, np.float32), faces=_b64(mano.faces, np.int32),
        weights=_b64(mano.weights, np.float32), posedirs=_b64(mano.posedirs.reshape(-1, 135), np.float32),
        J_rest=np.round(mano.J_rest, 7).tolist(), parents=[int(v) for v in HM.PARENTS],
        tips=[int(v) for v in HM.TIP_VERTS], op=[int(v) for v in HM.OP_FROM_MANO],
        axes={k: dict({kk: [float(x) for x in vv] for kk, vv in d.items()},
                      **({"roll": [float(x) for x in finger_roll_axes(mano)[k]]} if k in FINGER_ORDER else {}))
              for k, d in ax.items()},
        fingers={k: list(v) for k, v in RC.FINGERS.items()}, lim_f=RC.LIM_F, lim_t=RC.LIM_T,
        n=[float(x) for x in mano.n_rest], p=[float(x) for x in mano.p_rest], q=[float(x) for x in mano.q_rest],
        RK={k: float(v) for k, v in RG.RK.items()}, finger_r=RG.FINGER_R, palm_half=RG.PALM_HALF,
        init=init, pen_up50=pen_up50(mano), page=PAGE_ID,
        palm={nm: dict(c=[float(x) for x in r["c"]], axis=[float(x) for x in r["axis"]], s=_b64(r["s"], np.float32), qi=r["qi"],
                       chain=list(r["chain"])) for nm, r in palm_rays(mano).items()})
    os.makedirs(OUT_DIR, exist_ok=True)
    html = TEMPLATE.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False))
    with io.open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    return os.path.join(OUT_DIR, "index.html"), len(html)


def show():
    mano = HM.Mano()
    for kind in ("pen", "shake"):
        t = load_tuned(kind, mano)
        if t is None:
            print(kind, "：还没有用户确认过的标准手（调了没点「确认」也算没有）")
            continue
        th, R, o, g = t
        print("  （用户已确认：%s）" % g.get("confirmed_at", ""))
        V, J = forward_ext(mano, g["q"])
        frac, dep = RG.penetration(V, R, o, kind)
        P = lambda X: (np.atleast_2d(X) - o) @ R  # noqa: E731
        bt = RG.RK["blade_t"] / 2
        print("%s（存于 %s）穿模 %.1f%% / 最深 %.1f mm" % (kind, g.get("updated", "?"), frac * 100, dep * 1000))
        if kind == "pen":
            for nm, j in (("中指尖", 12), ("无名指尖", 16), ("小指尖", 20)):
                print("  %s 离拍背 %.1f mm" % (nm, (-P(J[j])[0, 2] - bt) * 1000))
            print("  拇指尖离正手面 %.1f mm" % ((P(J[4])[0, 2] - bt) * 1000))


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>握拍调整台</title>
<style>
:root{--bg:#f6f5f2;--panel:#fff;--ink:#222;--mute:#666;--line:#ddd;--ok:#1a7f37;--bad:#c2410c;--acc:#2563eb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 "Microsoft YaHei",system-ui,sans-serif}
#wrap{display:flex;height:100vh}#view{flex:1;position:relative;min-width:0}#cv{width:100%;height:100%;display:block}
#side{width:430px;overflow:auto;background:var(--panel);border-left:1px solid var(--line);padding:10px 14px}
h1{font-size:17px;margin:4px 0 6px}.tabs button,.vbtn button,.tool button{border:1px solid var(--line);background:#fafafa;padding:5px 10px;border-radius:6px;cursor:pointer;margin:2px}
.tabs button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
fieldset{border:1px solid var(--line);border-radius:8px;margin:8px 0;padding:6px 8px}legend{color:var(--mute);font-size:13px}
.row{display:grid;grid-template-columns:96px 1fr 52px;align-items:center;gap:6px;margin:2px 0}.row label{font-size:13px}
.row input[type=range]{width:100%}.row output{text-align:right;font-variant-numeric:tabular-nums;font-size:13px}
#chk div{margin:2px 0}.ok{color:var(--ok)}.bad{color:var(--bad)}#status{font-size:12px;color:var(--mute);margin:4px 0}
.note{font-size:12px;color:var(--mute)}#hint{position:absolute;left:10px;top:8px;background:rgba(255,255,255,.85);padding:6px 8px;border-radius:6px;font-size:12px;color:#444;max-width:calc(100% - 430px)}
.vbtn{position:absolute;left:10px;bottom:10px}.drag{position:absolute;right:10px;top:8px;background:rgba(255,255,255,.9);padding:6px 8px;border-radius:6px;font-size:13px}
.drag button{border:1px solid var(--line);background:#fafafa;padding:4px 9px;border-radius:6px;cursor:pointer;margin:1px}.drag button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
details{border:1px solid var(--line);border-radius:8px;margin:6px 0;padding:4px 8px}summary{cursor:pointer;color:#333;font-size:13px}.legend{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 3px 0 8px;vertical-align:middle}
@media (max-width:820px){#wrap{flex-direction:column;height:auto}#view{height:62vh;min-height:300px}#side{width:auto;border-left:0;border-top:1px solid var(--line)}
  #hint{display:none}.drag{top:4px;right:4px;left:4px;font-size:12px;padding:3px 5px}.drag button{padding:2px 6px;font-size:12px}
  .vbtn{left:4px;right:4px;bottom:4px;display:flex;flex-wrap:wrap;gap:2px}.vbtn button{padding:2px 6px;font-size:12px;margin:0}}
</style></head><body>
<div id="wrap"><div id="view"><canvas id="cv"></canvas>
<div id="hint">鼠标左键拖动＝抓住模型转（往哪拖就往哪转），滚轮＝缩放，右键拖动＝平移。<span class="legend" style="background:#e46a6a"></span>正手面
<span class="legend" style="background:#5b8fd6"></span>反手面<span class="legend" style="background:#7a5230"></span>拍柄
<span class="legend" style="background:#d11"></span>穿进拍子的地方。<b>纯 3D 模型，没有任何视频画面。</b></div>
<div class="drag">用鼠标拖拍子：<button data-m="off" class="on">不拖</button><button data-m="translate">移动（拖箭头）</button><button data-m="rotate">转动（拖圆环）</button></div>
<div class="vbtn"><button data-v="palm">从手心看</button><button data-v="back">从手背看</button><button data-v="thumb">从拇指侧看</button><button data-v="tip">从指尖看</button><button data-v="face">正对正手面</button></div></div>
<div id="side"><h1>✋ 握拍调整台</h1>
<div class="tabs"><button data-k="pen" class="on">直板标准手</button><button data-k="shake">横板标准手</button></div>
<div class="note" id="kindnote"></div>
<div id="status">正在加载…</div>
<fieldset><legend>对照标准握法（绿＝做到了）</legend><div id="chk"></div></fieldset>
<details><summary>拍子位置（滑块微调；也可以在左边用鼠标直接拖拍子）</summary><div id="gr"></div></details>
<div id="fing"></div>
<div class="tool"><button id="confirm" style="background:#1a7f37;color:#fff;border-color:#1a7f37">✔ 就用这只（确认这是标准手）</button> <span id="cstate" class="note"></span><br><button id="up50" title="以你确认过的直板手为基础，把拍子绕拍柄立起 50°；手指不动">直板·拍面立起 50° 起点</button> <button id="reset">这一种恢复成起点（直板＝OK 手势）</button></div>
<p class="note">每动一下都会自动保存（存在核对台里，不用导出）。调好了告诉 Claude，就会把这只标准手套到所有这种握法的片段上。</p>
</div></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/TrackballControls.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/TransformControls.js"></script>
<script>
const D = /*__DATA__*/null;
const dec = (s, T) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };
const VT = dec(D.v_template, Float32Array), FA = dec(D.faces, Int32Array), WT = dec(D.weights, Float32Array), PD = dec(D.posedirs, Float32Array);
const NV = D.nv, J0 = D.J_rest, PAR = D.parents, RK = D.RK;
// ---------- 小线代 ----------
const I3 = () => [1,0,0, 0,1,0, 0,0,1];
const mm = (A, B) => { const C = new Array(9); for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) C[r*3+c] = A[r*3]*B[c] + A[r*3+1]*B[3+c] + A[r*3+2]*B[6+c]; return C; };
const mv = (A, v) => [A[0]*v[0]+A[1]*v[1]+A[2]*v[2], A[3]*v[0]+A[4]*v[1]+A[5]*v[2], A[6]*v[0]+A[7]*v[1]+A[8]*v[2]];
const mtv = (A, v) => [A[0]*v[0]+A[3]*v[1]+A[6]*v[2], A[1]*v[0]+A[4]*v[1]+A[7]*v[2], A[2]*v[0]+A[5]*v[1]+A[8]*v[2]];
const add = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]], sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]], sc = (a, s) => [a[0]*s, a[1]*s, a[2]*s];
const nrm = a => Math.hypot(a[0], a[1], a[2]), mid = (a, b) => sc(add(a, b), 0.5);
function exps(w, ang) { // 绕单位轴 w 转 ang 弧度
  const c = Math.cos(ang), s = Math.sin(ang), t = 1 - c, [x, y, z] = w;
  return [t*x*x+c, t*x*y-s*z, t*x*z+s*y,  t*x*y+s*z, t*y*y+c, t*y*z-s*x,  t*x*z-s*y, t*y*z+s*x, t*z*z+c];
}
const fromRows = R => [R[0][0],R[0][1],R[0][2], R[1][0],R[1][1],R[1][2], R[2][0],R[2][1],R[2][2]];
const DEG = Math.PI / 180;
// ---------- 解剖参数 → 16 个局部旋转（同 racket45_canon.theta_from_params） ----------
const FN = ["idx", "mid", "rng", "lit"];
function RsOf(q) {
  const Rs = []; for (let i = 0; i < 16; i++) Rs.push(I3());
  let k = 0;
  for (const nm of FN) {
    const [j1, j2, j3] = D.fingers[nm], fl = D.axes[nm].flex, ab = D.axes[nm].abd;
    const rl = q[21 + FN.indexOf(nm)] || 0;   // 绕自身转（侧过来贴）
    // 先弯、再整体绕指根长轴转：弯的方向跟着转（用户 11-14：掌指关节弯没有随着指头转动方向一起变化）
    Rs[j1] = mm(mm(exps(ab, q[k]*DEG), exps(D.axes[nm].roll, rl*DEG)), exps(fl, q[k+1]*DEG));
    Rs[j2] = exps(fl, q[k+2]*DEG); Rs[j3] = exps(fl, q[k+3]*DEG); k += 4;
  }
  const t = D.axes.thb;
  Rs[13] = mm(mm(exps(t.abd, q[17]*DEG), exps(t.flex, q[16]*DEG)), exps(t.roll, q[18]*DEG));
  Rs[14] = exps(t.flex, q[19]*DEG); Rs[15] = exps(t.flex, q[20]*DEG);
  return Rs;
}
// ---------- 前向（同 hand43_mano.Mano.forward：骨架 → 姿态修正 → 线性蒙皮），腕原点、米 ----------
const VP = new Float32Array(NV*3), VO = new Float32Array(NV*3);
const S5 = dec(D.palm.lit.s, Float32Array), S4 = dec(D.palm.rng.s, Float32Array);
const GRP = new Int8Array(16); GRP[0] = 1; D.palm.lit.chain.forEach(j => GRP[j] = 2); D.palm.rng.chain.forEach(j => GRP[j] = 3);
function forward(Rs, q) {
  const GR = [], Gt = [];
  GR[0] = Rs[0]; Gt[0] = J0[0].slice();
  for (let i = 1; i < 16; i++) { const p = PAR[i]; GR[i] = mm(GR[p], Rs[i]); Gt[i] = add(mv(GR[p], sub(J0[i], J0[p])), Gt[p]); }
  const pf = new Float32Array(135);
  for (let i = 1; i < 16; i++) { const R = Rs[i]; for (let e = 0; e < 9; e++) pf[(i-1)*9+e] = R[e] - ((e % 4 === 0) ? 1 : 0); }
  for (let r = 0; r < NV*3; r++) { let s = VT[r]; const o = r*135; for (let k = 0; k < 135; k++) s += PD[o+k]*pf[k]; VP[r] = s; }
  const At = []; for (let j = 0; j < 16; j++) At.push(sub(Gt[j], mv(GR[j], J0[j])));
  const o0 = Gt[0];
  // 掌弓（11-14 用户）：小指、无名指的掌骨根转轴；掌骨弯为 0 时和原来逐位一样
  const a5 = (q && q[D.palm.lit.qi]) || 0, a4 = (q && q[D.palm.rng.qi]) || 0;
  const R5 = exps(D.palm.lit.axis, a5*DEG), R4 = exps(D.palm.rng.axis, a4*DEG);
  const k5 = sub(D.palm.lit.c, mv(R5, D.palm.lit.c)), k4 = sub(D.palm.rng.c, mv(R4, D.palm.rng.c));
  for (let v = 0; v < NV; v++) {
    const C = [[0,0,0],[0,0,0],[0,0,0],[0,0,0]], Wg = [0,0,0,0];
    const x = [VP[v*3], VP[v*3+1], VP[v*3+2]];
    for (let j = 0; j < 16; j++) { const w = WT[v*16+j]; if (w === 0) continue; const g = GRP[j], P = add(mv(GR[j], x), At[j]);
      C[g][0] += w*P[0]; C[g][1] += w*P[1]; C[g][2] += w*P[2]; Wg[g] += w; }
    const s5 = S5[v], s4 = S4[v];
    const T5 = (Cg, w) => add(mv(R5, Cg), sc(k5, w)), T4 = (Cg, w) => add(mv(R4, Cg), sc(k4, w));
    let out = add(C[0], sc(C[1], 1 - s5 - s4));
    out = add(out, add(sc(T5(C[1], Wg[1]), s5), sc(T4(C[1], Wg[1]), s4)));
    out = add(out, add(T5(C[2], Wg[2]), T4(C[3], Wg[3])));
    VO[v*3] = out[0] - o0[0]; VO[v*3+1] = out[1] - o0[1]; VO[v*3+2] = out[2] - o0[2];
  }
  const Gt2 = Gt.map(g => g.slice());
  D.palm.lit.chain.forEach(j => { Gt2[j] = add(mv(R5, sub(Gt[j], D.palm.lit.c)), D.palm.lit.c); });
  D.palm.rng.chain.forEach(j => { Gt2[j] = add(mv(R4, sub(Gt[j], D.palm.rng.c)), D.palm.rng.c); });
  const all = Gt2.map(g => sub(g, o0)).concat(D.tips.map(t => [VO[t*3], VO[t*3+1], VO[t*3+2]]));
  return D.op.map(i => all[i]);       // 21 点 OpenPose 顺序
}
// ---------- 拍子 ----------
const HN = D.n, HP = D.p, HQ = D.q;   // 掌心向、手长轴、拇指向（手模板系）
function racketPose(g) {
  const R0 = fromRows(g.R0), o0 = g.o0, r = g.rk;
  let R = mm(exps(HN, r.yaw*DEG), mm(exps(HQ, r.pitch*DEG), mm(R0, exps([0,1,0], r.roll*DEG))));
  const o = add(o0, add(sc(HP, r.dp/1000), add(sc(HN, r.dn/1000), sc(HQ, r.dq/1000))));
  return {R, o};
}
const cy = RK.blade_h/2 - RK.shoulder;
function solidDepth(P, kind) {
  const r = Math.hypot(P[0]/(RK.blade_w/2), (P[1]-cy)/(RK.blade_h/2));
  const inPlane = Math.max((1-r)*Math.min(RK.blade_h, RK.blade_w)/2, 0);
  const db = Math.min(Math.max(RK.blade_t/2 - Math.abs(P[2]), 0), inPlane);
  const L = kind === "shake" ? RK.handle_len_shake : RK.handle_len_pen;
  const inLen = Math.min(Math.max(P[1]+L, 0), Math.max(-P[1], 0));
  const dh = Math.min(Math.max(RK.handle_w/2-Math.abs(P[0]), 0), Math.max(RK.handle_t/2-Math.abs(P[2]), 0), inLen);
  return Math.max(db, dh);
}
function distAxis(X, R, o, kind) { const L = kind === "shake" ? RK.handle_len_shake : RK.handle_len_pen; const P = mtv(R, sub(X, o)); const yy = Math.min(Math.max(P[1], -L), 0); return Math.hypot(P[0], P[1]-yy, P[2]); }
const ell = P => Math.hypot(P[0]/(RK.blade_w/2), (P[1]-cy)/(RK.blade_h/2));
// ---------- 状态 ----------
const KN = {pen: "直板", shake: "横板"};
const NOTE = {pen: "直板（用户 11-13 定）：中指、无名指、小指三根并排贴在拍背上，指尖一定压在拍背上；拇指、食指在正手面钳住拍肩；拍柄穿过虎口。起点是 OK 手势、拍柄从圈里穿过——圈比拍柄细，一开始有红色穿模是正常的，要调。",
  shake: "横板：食指压在反手面的拍面上；虎口贴拍肩；中指、无名指、小指握住拍柄，拍柄斜抵手心；拇指搭正手面。（横板目前页面用的是每段按视频手形拟合的，这里调的横板标准手要换上去请告诉 Claude。）"};
const pad25 = q => { const a = q.slice(); while (a.length < 27) a.push(0); return a; };   // 21 原参数 + 4 手指绕自身转 + 2 掌骨弯
function initState(kind) {
  const g = D.init[kind];
  return {q: pad25(g.q), R0: g.R, o0: g.o, rk: {roll: 0, yaw: 0, pitch: 0, dp: 0, dn: 0, dq: 0}};
}
let S = {pen: initState("pen"), shake: initState("shake")}, K = "pen";
// ---------- three.js ----------
let scene, camera, renderer, controls, tcon, handMesh, racket, marks = [], ready = false;
function setupThree() {
  const cv = document.getElementById("cv");
  renderer = new THREE.WebGLRenderer({canvas: cv, antialias: true}); renderer.setPixelRatio(window.devicePixelRatio);
  scene = new THREE.Scene(); scene.background = new THREE.Color(0xf6f5f2);
  camera = new THREE.PerspectiveCamera(35, 1, 0.002, 10);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x666666, 0.75)); const dl = new THREE.DirectionalLight(0xffffff, 0.55); dl.position.set(0.3, 0.5, 0.4); scene.add(dl);
  const dl2 = new THREE.DirectionalLight(0xffffff, 0.3); dl2.position.set(-0.4, -0.3, -0.4); scene.add(dl2);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(NV*3), 3));
  g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(NV*3), 3));
  g.setIndex(Array.from(FA));
  handMesh = new THREE.Mesh(g, new THREE.MeshLambertMaterial({vertexColors: true, side: THREE.DoubleSide}));
  scene.add(handMesh);
  racket = new THREE.Group(); scene.add(racket);
  for (let i = 0; i < 6; i++) { const m = new THREE.Mesh(new THREE.SphereGeometry(0.0035, 12, 8), new THREE.MeshBasicMaterial({color: 0x1a7f37})); marks.push(m); scene.add(m); }
  // 先建拖拍子的控件、后建镜头控件（复核代理 11-13 查出：反过来时"打开页面第一下就拖拍子"，松手后镜头会粘着鼠标一直转）
  tcon = new THREE.TransformControls(camera, cv); tcon.setSpace("local"); tcon.setSize(0.7); scene.add(tcon);
  tcon.addEventListener("dragging-changed", e => { if (controls) controls.enabled = !e.value; });
  controls = new THREE.TrackballControls(camera, cv); controls.rotateSpeed = 3.0; controls.zoomSpeed = 1.2; controls.panSpeed = 0.6;
  controls.staticMoving = true; controls.target.set(0, 0.07, 0.02);
  tcon.addEventListener("objectChange", () => {          // 拖完：把拍子现在的位置朝向当新的起点，滑块归零
    const e = new THREE.Matrix4().makeRotationFromQuaternion(racket.quaternion).elements, p = racket.position;
    const g = S[K]; g.R0 = [[e[0], e[4], e[8]], [e[1], e[5], e[9]], [e[2], e[6], e[10]]]; g.o0 = [p.x, p.y, p.z];
    g.rk = {roll: 0, yaw: 0, pitch: 0, dp: 0, dn: 0, dq: 0}; syncs.forEach(f => f()); update(true, true);
  });
  view("palm"); resize(); window.addEventListener("resize", resize);
  (function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
}
function buildRacket(kind) {
  while (racket.children.length) racket.remove(racket.children[0]);
  const cyl = new THREE.CylinderGeometry(1, 1, RK.blade_t, 64, 1); cyl.rotateX(Math.PI/2); cyl.scale(RK.blade_w/2, RK.blade_h/2, 1); cyl.translate(0, cy, 0);
  const mats = [new THREE.MeshLambertMaterial({color: 0x9a9a9a, transparent: true, opacity: 0.6}),
    new THREE.MeshLambertMaterial({color: 0xe46a6a, transparent: true, opacity: 0.55, side: THREE.DoubleSide}),
    new THREE.MeshLambertMaterial({color: 0x5b8fd6, transparent: true, opacity: 0.55, side: THREE.DoubleSide})];
  racket.add(new THREE.Mesh(cyl, mats));
  const L = kind === "shake" ? RK.handle_len_shake : RK.handle_len_pen;
  const bx = new THREE.BoxGeometry(RK.handle_w, L, RK.handle_t); bx.translate(0, -L/2, 0);
  racket.add(new THREE.Mesh(bx, new THREE.MeshLambertMaterial({color: 0x7a5230, transparent: true, opacity: 0.8})));
}
function resize() { const v = document.getElementById("view"); const w = v.clientWidth, h = v.clientHeight; renderer.setSize(w, h, false); camera.aspect = w/Math.max(h, 1); camera.updateProjectionMatrix(); if (controls && controls.handleResize) controls.handleResize(); }
function sceneCenter() {   // 手的中心和拍面中心的中点（随调整变化）
  let sx = 0, sy = 0, sz = 0; for (let v = 0; v < NV; v++) { sx += VO[v*3]; sy += VO[v*3+1]; sz += VO[v*3+2]; }
  const hc = [sx/NV, sy/NV, sz/NV], {R, o} = racketPose(S[K]), bc = add(mv(R, [0, cy, 0]), o);
  return mid(hc, bc);
}
function view(which) {
  const c = sceneCenter(), d = 0.62; let dir, up = HP;
  if (which === "palm") dir = HN; else if (which === "back") dir = sc(HN, -1); else if (which === "thumb") dir = HQ;
  else if (which === "tip") { dir = HP; up = HN; } else { const {R} = racketPose(S[K]); dir = [R[2], R[5], R[8]]; up = [R[1], R[4], R[7]]; }
  camera.position.set(c[0]+dir[0]*d, c[1]+dir[1]*d, c[2]+dir[2]*d); camera.up.set(up[0], up[1], up[2]); controls.target.set(c[0], c[1], c[2]); camera.lookAt(...c);
}
// ---------- 计算 + 读数 ----------
function check(kind, J, R, o) {
  const P = X => mtv(R, sub(X, o)), bt = RK.blade_t/2, out = [];
  const mmf = v => (v*1000).toFixed(1);
  const item = (ok, txt) => out.push([ok, txt]);
  const pts = [];
  if (kind === "pen") {
    // 11-14：中指可以是侧面贴（用户照片）——指尖、末节、中节里取离拍背最近、又在拍面范围里的那一处
    for (const [nm, a, bb, c] of [["中指", 10, 11, 12], ["无名指", 14, 15, 16], ["小指", 18, 19, 20]]) {
      const cand = [["指尖", J[c], 0.001], ["末节", mid(J[bb], J[c]), D.finger_r], ["第二节", mid(J[a], J[bb]), D.finger_r]];
      let best = null;
      for (const [part, X, r] of cand) {
        const p = P(X), gap = -p[2] - bt - r, inb = ell(p) < 1 && p[1] > 0;
        const score = (inb ? 0 : 1) + Math.abs(gap);
        if (!best || score < best.score) best = {part, X, gap, inb, score};
      }
      const ok = best.gap > -0.002 && best.gap < 0.004 && best.inb;
      const where = best.gap < -0.004 ? "<b>跑到正手面那一侧了</b>（隔着拍子 " + mmf(-best.gap) + " mm）" : "离拍背 " + mmf(best.gap) + " mm";
      item(ok, nm + "贴拍背（最近的是" + best.part + "）：" + where + "，" + (best.inb ? "在拍面范围里" : "<b>不在拍面范围里</b>")); pts.push([best.X, ok]);
    }
    const pt = P(J[4]), gt = pt[2] - bt; item(gt > -0.0008 && gt < 0.005, "拇指尖贴正手面：" + (gt < -0.003 ? "<b>跑到拍背那一侧了</b>（隔着拍子 " + mmf(-gt) + " mm）" : "离正手面 " + mmf(gt) + " mm")); pts.push([J[4], gt > -0.0008 && gt < 0.005]);
    const im = mid(J[6], J[7]), pi = P(im), gi = pi[2] - bt - D.finger_r; item(gi > -0.002 && gi < 0.005, "食指中节贴正手面：" + (gi < -0.004 ? "<b>跑到拍背那一侧了</b>（隔着拍子 " + mmf(-gi) + " mm）" : "离正手面 " + mmf(gi) + " mm")); pts.push([im, gi > -0.002 && gi < 0.005]);
    const side = P(J[4])[0] * pi[0] < 0; item(side, "拇指、食指分在拍柄两边（钳形）" + (side ? "" : "：现在在同一边"));
    const nz = [R[2], R[5], R[8]], ca = Math.max(-1, Math.min(1, (nz[0]*HN[0] + nz[1]*HN[1] + nz[2]*HN[2]) / nrm(nz) / nrm(HN)));
    const fa = Math.acos(ca) * 180 / Math.PI, toTip = nz[0]*HP[0] + nz[1]*HP[1] + nz[2]*HP[2];
    item(fa >= 45 && fa <= 65, "红面和手心的夹角 " + fa.toFixed(0) + "°（目标 50–60°）" + (toTip > 0.05 ? "，红面偏向指尖" : toTip < -0.05 ? "，<b>红面偏向手腕</b>" : ""));
  } else {
    for (const [nm, X] of [["食指中节", mid(J[6], J[7])], ["食指末节", J[7]]]) {
      const p = P(X), gap = -p[2] - bt - D.finger_r, inb = ell(p) < 1 && p[1] > 0.005;
      item(gap > -0.002 && gap < 0.005 && inb, nm + "贴反手面：离反手面 " + mmf(gap) + " mm，" + (inb ? "在拍面上" : "<b>不在拍面上</b>")); pts.push([X, gap > -0.002 && gap < 0.005 && inb]);
    }
    const pt = P(mid(J[3], J[4])), gt = pt[2] - bt - D.finger_r; item(gt > -0.002 && gt < 0.006, "拇指搭正手面：离正手面 " + mmf(gt) + " mm");
    const yw = P(mid(J[2], J[5]))[1]; item(yw > -0.02 && yw < 0.01, "虎口贴拍肩：沿拍柄离拍肩 " + mmf(yw) + " mm");
    const sh = 0.5*(RK.handle_t + RK.handle_w)/2;
    for (const [nm, a, b] of [["中指", 10, 11], ["无名指", 14, 15], ["小指", 18, 19]]) {
      const d = distAxis(mid(J[a], J[b]), R, o, kind) - sh - D.finger_r; item(d < 0.008, nm + "握住拍柄：离柄面 " + mmf(d) + " mm"); pts.push([mid(J[a], J[b]), d < 0.008]);
    }
  }
  const sh = 0.5*(RK.handle_t + RK.handle_w)/2;
  const dw = distAxis(mid(J[2], J[5]), R, o, kind) - sh - 0.5*D.finger_r;
  item(dw < (kind === "pen" ? 0.008 : 0.012), "拍柄" + (kind === "pen" ? "穿过" : "顶住") + "虎口：虎口离柄面 " + mmf(dw) + " mm");
  return {out, pts};
}
let saveTimer = null;
function update(save, fromDrag) {
  const g = S[K], Rs = RsOf(g.q), J = forward(Rs, g.q), {R, o} = racketPose(g);
  const pos = handMesh.geometry.attributes.position, col = handMesh.geometry.attributes.color;
  let nbad = 0, maxd = 0;
  for (let v = 0; v < NV; v++) {
    const X = [VO[v*3], VO[v*3+1], VO[v*3+2]]; pos.setXYZ(v, X[0], X[1], X[2]);
    const d = solidDepth(mtv(R, sub(X, o)), K); if (d > 0.0005) { nbad++; maxd = Math.max(maxd, d); }
    if (d > 0.0005) col.setXYZ(v, 0.85, 0.07, 0.07); else col.setXYZ(v, 0.93, 0.76, 0.64);
  }
  pos.needsUpdate = true; col.needsUpdate = true; handMesh.geometry.computeVertexNormals(); handMesh.geometry.computeBoundingSphere();
  if (!fromDrag) { const m = new THREE.Matrix4(); m.set(R[0], R[1], R[2], 0, R[3], R[4], R[5], 0, R[6], R[7], R[8], 0, 0, 0, 0, 1);
    racket.quaternion.setFromRotationMatrix(m); racket.position.set(o[0], o[1], o[2]); }
  const c = check(K, J, R, o);
  c.out.push([nbad === 0, nbad === 0 ? "不穿模" : "穿模：" + nbad + " 个点，最深 " + (maxd*1000).toFixed(1) + " mm（手上红色处）"]);
  document.getElementById("chk").innerHTML = c.out.map(([ok, t]) => '<div class="' + (ok ? "ok" : "bad") + '">' + (ok ? "✔ " : "✘ ") + t + "</div>").join("");
  marks.forEach((mk, i) => { const p = c.pts[i]; mk.visible = !!p; if (p) { mk.position.set(p[0][0], p[0][1], p[0][2]); mk.material.color.set(p[1] ? 0x1a7f37 : 0xc2410c); } });
  if (save) { clearTimeout(saveTimer); saveTimer = setTimeout(doSave, 700); }
}
// ---------- 滑块 ----------
const FL = {idx: "食指", mid: "中指", rng: "无名指", lit: "小指"};
const FJ = ["左右张开", "掌指关节弯", "第二节弯", "末节弯"];
const TJ = ["根部往掌心弯", "根部张开", "根部转", "中间关节弯", "末节弯"];
function slider(host, label, get, set, lo, hi, step) {
  const d = document.createElement("div"); d.className = "row";
  d.innerHTML = "<label>" + label + "</label><input type=range min=" + lo + " max=" + hi + " step=" + (step || 1) + "><output></output>";
  const inp = d.querySelector("input"), out = d.querySelector("output");
  const sync = () => { inp.value = get(); out.textContent = (+get()).toFixed(0); };
  inp.addEventListener("input", () => { set(+inp.value); out.textContent = (+inp.value).toFixed(0); update(true); });
  inp.addEventListener("dblclick", () => { set(0); sync(); update(true); });
  host.appendChild(d); return sync;
}
let syncs = [];
function buildUI() {
  syncs = [];
  const gr = document.getElementById("gr"); gr.innerHTML = "";
  const rk = () => S[K].rk;
  for (const [k, lab, lo, hi] of [["roll", "绕拍柄转（°）", -180, 180], ["yaw", "在掌面内摆（°）", -180, 180], ["pitch", "往手心/手背倾（°）", -180, 180],
      ["dp", "沿手指方向（mm）", -60, 60], ["dn", "往手心方向（mm）", -60, 60], ["dq", "往拇指一侧（mm）", -60, 60]])
    syncs.push(slider(gr, lab, () => rk()[k], v => { rk()[k] = v; }, lo, hi));
  const fh = document.getElementById("fing"); fh.innerHTML = "";
  const pa = document.createElement("details"); pa.open = true; pa.innerHTML = "<summary>手掌弯（掌弓）：小指、无名指的掌骨根往手心折（建议 0–30°，弯太多指根之间的皮会被拉开）</summary>"; fh.appendChild(pa);
  syncs.push(slider(pa, "小指掌骨弯", () => S[K].q[25] || 0, v => { S[K].q[25] = v; }, -90, 90));
  syncs.push(slider(pa, "无名指掌骨弯", () => S[K].q[26] || 0, v => { S[K].q[26] = v; }, -90, 90));
  const fs = document.createElement("details"); fs.open = true; fs.innerHTML = "<summary>拇指</summary>"; fh.appendChild(fs);
  // 11-14 用户：「把大拇指的所有方向都给到 360 度」——解剖限位内掰不到想要的样子，拇指 5 个滑块都放开成一整圈
  for (let i = 0; i < 5; i++) syncs.push(slider(fs, TJ[i], () => S[K].q[16+i], v => { S[K].q[16+i] = v; }, -180, 180));
  FN.forEach((nm, f) => {
    const s = document.createElement("details"); s.open = (nm === "idx"); s.innerHTML = "<summary>" + FL[nm] + "</summary>"; fh.appendChild(s);
    // 11-14 用户要把食指左右张开调到 -40（原来限 ±20）：四指的"左右张开"都放宽到 ±90
    for (let i = 0; i < 4; i++) syncs.push(slider(s, FJ[i], () => S[K].q[f*4+i], v => { S[K].q[f*4+i] = v; }, i === 0 ? -90 : D.lim_f[i][0], i === 0 ? 90 : D.lim_f[i][1]));
    syncs.push(slider(s, "绕自身转（侧过来贴）", () => S[K].q[21+f] || 0, v => { S[K].q[21+f] = v; }, -90, 90));
  });
  syncs.forEach(f => f());
  document.getElementById("kindnote").textContent = NOTE[K];
  document.getElementById("cstate").textContent = S[K].confirmed
    ? ("程序现在用的是 " + S[K].confirmed_at + " 确认的那一版；你之后的调整要再点一次「确认」才会换上去")
    : "还没确认：程序不会用这只手";
}
// ---------- 存取（核对台 /api） ----------
const st = t => document.getElementById("status").innerHTML = t;
function packOne(g) { const {R, o} = racketPose(g); return {q: g.q.map(v => +(+v).toFixed(2)), rk: g.rk, R0: g.R0, o0: g.o0,
    confirmed: !!g.confirmed, confirmed_at: g.confirmed_at || "", snap: g.snap || null,
    R: [[R[0], R[1], R[2]], [R[3], R[4], R[5]], [R[6], R[7], R[8]]], o: o, updated: new Date().toLocaleString("zh-CN")}; }
async function doSave() {
  const body = {data: {pen: packOne(S.pen), shake: packOne(S.shake)}};
  try {
    const r = await fetch("/api/save?page=" + D.page, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    const j = await r.json();
    if (j.ok) st("✔ 已自动保存 " + new Date().toLocaleTimeString("zh-CN")); else st('<span class="bad">没存上：' + (j.error || r.status) + "</span>");
  } catch (e) { st('<span class="bad">没连上核对台的保存服务（请从核对台打开这一页）。这次的改动先存在浏览器里。</span>'); try { localStorage.setItem("p045g", JSON.stringify(body.data)); } catch (_) {} }
}
async function load() {
  let d = null;
  try { const r = await fetch("/api/load?page=" + D.page); const j = await r.json(); if (j.ok && j.data && Object.keys(j.data).length) d = j.data; } catch (e) {}
  if (!d) { try { d = JSON.parse(localStorage.getItem("p045g") || "null"); } catch (e) {} }
  if (d) for (const k of ["pen", "shake"]) if (d[k] && d[k].q && d[k].rk && d[k].R0) S[k] = {q: pad25(d[k].q), rk: Object.assign({}, d[k].rk), R0: d[k].R0, o0: d[k].o0,
    confirmed: !!d[k].confirmed, confirmed_at: d[k].confirmed_at || "", snap: d[k].snap || null};
  st(d ? "已读入上次保存的调整（" + ((d[K] && d[K].updated) || "") + "）" : "还没调过：显示的是程序算的初始值");
}
// ---------- 启动 ----------
(async function () {
  if (typeof THREE === "undefined") { st('<span class="bad">三维显示库没加载上（要联网）。</span>'); return; }
  await load(); setupThree(); buildRacket(K); buildUI(); update(false); view("palm");
  document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => {
    document.querySelectorAll(".tabs button").forEach(x => x.classList.toggle("on", x === b)); K = b.dataset.k; buildRacket(K); buildUI(); update(false); });
  document.querySelectorAll(".vbtn button").forEach(b => b.onclick = () => view(b.dataset.v));
  document.querySelectorAll(".drag button").forEach(b => b.onclick = () => {
    document.querySelectorAll(".drag button").forEach(x => x.classList.toggle("on", x === b));
    if (b.dataset.m === "off") tcon.detach(); else { tcon.attach(racket); tcon.setMode(b.dataset.m); } });
  document.getElementById("confirm").onclick = () => {
    S[K].confirmed = true; S[K].confirmed_at = new Date().toLocaleString("zh-CN");
    const pz = racketPose(S[K]); S[K].snap = {q: S[K].q.map(v => +(+v).toFixed(2)), R: [[pz.R[0], pz.R[1], pz.R[2]], [pz.R[3], pz.R[4], pz.R[5]], [pz.R[6], pz.R[7], pz.R[8]]],
      o: pz.o.slice(), confirmed_at: S[K].confirmed_at};
    buildUI(); update(true);
    st("✔ 已确认" + KN[K] + "标准手。告诉 Claude 一声，就会套到所有" + KN[K] + "片段上。"); };
  document.getElementById("reset").onclick = () => { if (!confirm("把" + KN[K] + "恢复成起点" + (K === "pen" ? "（OK 手势）" : "") + "？现在调的会被替换（每次保存都留了记录）。")) return; const keep = {confirmed: S[K].confirmed, confirmed_at: S[K].confirmed_at, snap: S[K].snap};
    S[K] = Object.assign(initState(K), keep); buildUI(); update(true); };
  document.getElementById("up50").onclick = () => {
    const u = D.pen_up50;
    if (!u) { alert("还没有确认过的直板手，先在「直板标准手」里调好并点确认。"); return; }
    if (!confirm("以你 " + u.base + " 确认的直板手为基础，把拍子绕拍柄立起 50°（手指不动）。\n拍面会扫过手指，中指、无名指、小指要你自己调回拍背。\n程序在你再点「确认」之前，仍用旧的那只手。")) return;
    const keep = {confirmed: S.pen.confirmed, confirmed_at: S.pen.confirmed_at, snap: S.pen.snap};
    S.pen = Object.assign({q: pad25(u.q), R0: u.R, o0: u.o, rk: {roll: 0, yaw: 0, pitch: 0, dp: 0, dn: 0, dq: 0}}, keep);
    if (K !== "pen") document.querySelector('.tabs button[data-k="pen"]').click(); buildUI(); update(true); };
})();
</script></body></html>
"""

if __name__ == "__main__":
    if "--show" in sys.argv:
        show()
    else:
        p, n = build()
        print(p, "%.1f MB" % (n / 1e6))
