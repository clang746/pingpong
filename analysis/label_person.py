# -*- coding: utf-8 -*-
"""一拍标注记的是画面里哪个人、这一拍该配哪副单人骨架 —— 口径只此一份。

## 为什么单独一个模块(「两个人都能标」第 1 步,2026-10-22)

方案见 `规划-两个人都能标.md`。labels 会多三列(第 2 步加):

    track_id   标的是 *_persons.npz 里的哪条轨迹。**不是界面上的"N号"**:
               N号 = persons 列表下标 + 1,轨迹号本身不连续
    track_npz  记人那一刻那份 persons.npz 的内容指纹(sha1 前 16 位)
    track_box  这个人在 t_sec 附近的位置 "cx,cy,h"(原视频像素,
               关键点包围盒的中心和人高)

服务端存的时候要算、训练配拍时要解析、诊断脚本要统计、重跑任务要写旁证。
四处各写一套,迟早对不上 —— 这个项目反复栽在"改了后面的忘了前面的"。
所以全放这里,**不连库**:要用任务状态的,由调用方查好传进来;
`label_track_sql` / `latest_me_jobs` 只用调用方给的连接做 SELECT。

## NULL 的含义写死

三列都是 NULL(以前的标注、没有多人骨架的视频、旧页面发来的、直接
INSERT 的迁移脚本)= **原来那份单人骨架**,也就是 pick_person 自动挑的那个人。
训练对它的处理和改之前一行不差。

## 绝不退回自动骨架

记了 K 号、K 又不是系统原来跟的人:K 的骨架没好就**跳过并写明原因**,
不拿自动挑的那个人的骨架顶上 —— 那等于把 B 的技术配到 A 的动作上。
跳过不是判废:标注原样留着,骨架算好了,下次训练自动回来。
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "backend"))
# self_pick 顶上 import db 只是加载模块、拿到常量和函数,**不连库**
# (第 1 步的自测把 db.connect 换成直接抛错来证明这一点)
import self_pick as SP  # noqa: E402

SAME_FRAC = SP.SAME_FRAC          # 重合到这个比例就算系统原来跟的那个人
NEAR_FRAMES = SP.MAX_GUIDE_GAP    # t 前后这么多帧内没有采样,就算"此刻不在画面"
BOX_MATCH_H = 0.5                 # 按位置认人:中心距 < 这么多个人高算同一个人
KP_CONF = 0.3                     # 关键点置信度门槛(和 guide_for、auto_overlap 一致)
MIN_KP = 6                        # 一帧至少这么多个可信关键点才算"认出了这个人"

# me/<轨迹>/ 里的旁证:第 3 步 run_job 写,这里读。键名两边共用这两个常量
SOURCE_FILE = "_来源.json"
SOURCE_FP_KEY = "persons指纹"

# 跳过的三类(训练对账、诊断脚本按这几个字归类,别各写一套说法)
SKIP_PENDING = "所选的人骨架还没算完"
SKIP_FAILED = "所选的人重算失败"
SKIP_STALE = "轨迹号失效(按位置也认不回)"

TRACK_COLS = ("track_id", "track_npz", "track_box")


# ------------------------------------------------------------ 文件与缓存 --
def _stat_key(path):
    st = os.stat(path)
    return (os.path.abspath(path), st.st_mtime_ns, st.st_size)


def persons_npz(wd):
    """分析目录里的多人骨架文件。→ 路径 或 None"""
    if not wd or not os.path.isdir(wd):
        return None
    hit = sorted(glob.glob(os.path.join(glob.escape(wd), "*_persons.npz")))
    return hit[0] if hit else None


_FP_CACHE = {}


def persons_fp(wd):
    """persons.npz 的内容指纹(sha1 前 16 位)。→ str 或 None(没有多人骨架)

    多人骨架一旦重跑,轨迹号会重新编,指纹就对不上 —— 训练靠它判断
    "这条标注记的轨迹号已经失效"。按 (路径, 修改时间, 大小) 缓存。
    """
    p = persons_npz(wd)
    if not p:
        return None
    key = _stat_key(p)
    if key not in _FP_CACHE:
        h = hashlib.sha1()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _FP_CACHE[key] = h.hexdigest()[:16]
    return _FP_CACHE[key]


_TRACK_CACHE = {}


def _tracks(wd):
    """→ ({track_id: 轨迹}, fps) 或 (None, None)。按文件修改时间缓存。"""
    p = persons_npz(wd)
    if not p:
        return None, None
    key = _stat_key(p)
    if key not in _TRACK_CACHE:
        import multi_person as MP
        tr, fps = MP.load(p)
        _TRACK_CACHE[key] = ({t["tid"]: t for t in tr}, fps)
    return _TRACK_CACHE[key]


def track_ids(wd):
    tr, _ = _tracks(wd)
    return sorted(tr) if tr else []


_SINGLE_CACHE = {}


def _single(wd):
    """原来那份单人骨架的逐帧关键点。→ (kp, sc, frames, fps) 或 None"""
    hit = sorted(glob.glob(os.path.join(glob.escape(wd or ""), "*_keypoints.npz")))
    if not hit:
        return None
    key = _stat_key(hit[0])
    if key not in _SINGLE_CACHE:
        from skeleton_sequence import load_keypoints
        _SINGLE_CACHE[key] = load_keypoints(wd)
    return _SINGLE_CACHE[key]


_OV_CACHE = {}


def auto_overlap(wd):
    """self_pick.auto_overlap 的缓存版(零点几秒一次,训练每段视频都要问)。
    按单人骨架和多人骨架两个文件的修改时间缓存,骨架重跑过就自动失效。"""
    fs = sorted(glob.glob(os.path.join(glob.escape(wd), "*_keypoints.npz"))
                + glob.glob(os.path.join(glob.escape(wd), "*_persons.npz")))
    key = tuple(_stat_key(f) for f in fs)
    if key not in _OV_CACHE:
        _OV_CACHE[key] = SP.auto_overlap(wd) if fs else {}
    return _OV_CACHE[key]


# ------------------------------------------------------------ 位置 --------
def _box(kp, sc):
    """一帧关键点 → (cx, cy, h):包围盒的中心和高度。可信点不够返回 None。"""
    v = np.asarray(kp)[np.asarray(sc) >= KP_CONF]
    if len(v) < MIN_KP:
        return None
    x0, y0 = v.min(axis=0)
    x1, y1 = v.max(axis=0)
    if y1 - y0 <= 0:
        return None
    return (float(x0 + x1) / 2, float(y0 + y1) / 2, float(y1 - y0))


def _nearest_box(frames, kp, sc, target):
    """在 target 前后 NEAR_FRAMES 帧内,离 target 最近的、认得出人的那一帧。
    → ((cx, cy, h), 帧号) 或 (None, None)"""
    frames = np.asarray(frames).astype(int)
    d = np.abs(frames - int(target))
    for i in np.argsort(d, kind="stable"):
        if d[i] > NEAR_FRAMES:
            break
        b = _box(kp[i], sc[i])
        if b is not None:
            return b, int(frames[i])
    return None, None


def box_at(wd, track_id, t_sec):
    """K 号轨迹在 t_sec 最近一个采样帧上的位置。→ "cx,cy,h" 或 None

    None = 这段视频没有多人骨架、没有这条轨迹,或者这个人在 t 前后
    ±NEAR_FRAMES 帧内没有认得出的采样(人不在画面里,存了也没有骨架可配)。
    """
    tr, fps = _tracks(wd)
    if not tr or int(track_id) not in tr:
        return None
    t = tr[int(track_id)]
    b, _f = _nearest_box(t["frames"], t["kp"], t["sc"], round(float(t_sec) * fps))
    return None if b is None else "%.1f,%.1f,%.1f" % b


def parse_box(s):
    """"cx,cy,h" → (cx, cy, h) 或 None(空的、坏的都是 None,不猜)"""
    try:
        cx, cy, h = (float(x) for x in str(s).split(","))
    except (TypeError, ValueError):
        return None
    return (cx, cy, h) if h > 0 else None


def recovers_auto(wd, track_box, t_sec):
    """轨迹号失效时,按位置把"系统自动挑的那个人"认回来。→ (认回来了?, 说明)

    拿 track_box 和原来那份单人骨架在 t 时刻的位置比:中心距 < BOX_MATCH_H
    个人高就算是他。t 那一帧单人骨架没检出,就在 ±NEAR_FRAMES 帧内找。
    只认得回自动挑的那个人 —— 别人的骨架本来就要按新轨迹号重算。
    """
    b = parse_box(track_box)
    if b is None:
        return False, "没记位置"
    got = _single(wd)
    if got is None:
        return False, "原来那份单人骨架没有逐帧关键点,没法按位置比"
    kp, sc, fr, fps = got
    a, f = _nearest_box(fr, kp, sc, round(float(t_sec) * fps))
    if a is None:
        return False, "%.2fs 前后原来那份单人骨架没认出人" % float(t_sec)
    dist = float(np.hypot(a[0] - b[0], a[1] - b[1])) / b[2]
    if dist < BOX_MATCH_H:
        return True, "按位置认回自动挑的人(第 %d 帧,中心距 %.2f 个人高)" % (f, dist)
    return False, "和自动挑的人位置对不上(第 %d 帧,中心距 %.2f 个人高)" % (f, dist)


# ------------------------------------------------------------ 重算结果 ----
def me_result_ok(wd, track_id):
    """me/<K>/ 的重算结果能不能用:角度表在,**而且**旁证里记的 persons 指纹
    等于现在这份 persons.npz 的指纹(多人骨架重跑过,轨迹号就指到别人身上了)。"""
    d = SP.me_dir(wd, track_id)
    if not glob.glob(os.path.join(glob.escape(d), "*_angles.csv")):
        return False
    try:
        with open(os.path.join(d, SOURCE_FILE), encoding="utf-8") as f:
            src = json.load(f)
    except (OSError, ValueError):
        return False
    fp = persons_fp(wd)
    return bool(fp) and src.get(SOURCE_FP_KEY) == fp


def _field(job, k):
    try:
        return job[k]
    except (KeyError, IndexError, TypeError):
        return None


def resolve_skeleton(wd, track_id, track_npz=None, track_box=None, t_sec=None,
                     job=None):
    """这一拍该配哪副单人骨架。→ dict:

        skel      "main"(原来那份,wd)/ "me/K" / None(跳过)
        dir       骨架目录 或 None
        explicit  是不是记了人的新标注(配拍容差按它分档)
        skip      None 或 SKIP_PENDING / SKIP_FAILED / SKIP_STALE
        how       一句人话:为什么是这副骨架、或者为什么跳过

    job:me_jobs 里 (这段视频, K) **最近一个**任务(有 status、note),没有就 None。
    规则(规划 §4 那张表):
      NULL                                   → main,原样走老路径
      K,指纹对得上,auto_overlap[K] ≥ 0.9   → main(K 就是系统原来跟的人)
      K,指纹对得上,任务 failed              → 跳过(重算失败;不算判废)
      K,指纹对得上,任务 done 且 me_result_ok → me/K
      K,指纹对得上,其他(排队/在算/没任务/结果作废)→ 跳过(还没算完)
      K,指纹对不上,按位置认得回自动挑的人   → main
      K,指纹对不上,认不回                   → 跳过(轨迹号失效)
    """
    if track_id is None:
        return {"skel": "main", "dir": wd, "explicit": False, "skip": None,
                "how": "没记人,算系统原来跟的人"}
    k = int(track_id)
    fp = persons_fp(wd)
    if track_npz and fp and track_npz == fp:
        ov = float(auto_overlap(wd).get(k, 0.0))
        if ov >= SAME_FRAC:
            return {"skel": "main", "dir": wd, "explicit": True, "skip": None,
                    "how": "%s就是系统原来跟的人(重合 %.3f)" % (who(k), ov)}
        st = _field(job, "status")
        if st == "failed":
            return {"skel": None, "dir": None, "explicit": True, "skip": SKIP_FAILED,
                    "how": "%s(%s):%s" % (SKIP_FAILED, who(k),
                                          _field(job, "note") or "没写原因")}
        if st == "done" and me_result_ok(wd, k):
            return {"skel": "me/%d" % k, "dir": SP.me_dir(wd, k), "explicit": True,
                    "skip": None, "how": "%s的重算骨架" % who(k)}
        why = {"queued": "排队中", "running": "正在算",
               "done": "上次算的结果作废了(文件不见了或多人骨架重跑过),等重算",
               None: "还没排重算"}.get(st, "任务状态 %s" % st)
        return {"skel": None, "dir": None, "explicit": True, "skip": SKIP_PENDING,
                "how": "%s(%s,%s)" % (SKIP_PENDING, who(k), why)}
    # 指纹对不上(多人骨架重跑过,或者文件没了):轨迹号不可信,只按位置认
    ok, how = recovers_auto(wd, track_box, t_sec)
    if ok:
        return {"skel": "main", "dir": wd, "explicit": True, "skip": None, "how": how}
    return {"skel": None, "dir": None, "explicit": True, "skip": SKIP_STALE,
            "how": "%s:记的是%s,%s" % (SKIP_STALE, who(k), how)}


# ------------------------------------------------------------ 读库的帮手 --
def label_track_sql(con, alias="l"):
    """SELECT 里取这三列的写法。库还没加列(老库、老备份)就当 NULL。
    只用调用方给的连接查 PRAGMA,不改库。"""
    have = {r[1] for r in con.execute("PRAGMA table_info(labels)")}
    return ", ".join(("%s.%s" % (alias, c)) if c in have else ("NULL AS %s" % c)
                     for c in TRACK_COLS)


def latest_me_jobs(con):
    """{(video_id, track_id): 最近一个任务 {status, note}}。表不在就当没任务。
    只读:只用调用方给的连接做 SELECT。"""
    try:
        rows = con.execute("SELECT id, video_id, track_id, status, note FROM me_jobs"
                           " ORDER BY id").fetchall()
    except Exception:          # 老库没有 me_jobs 表
        return {}
    out = {}
    for r in rows:
        if r[1] is None or r[2] is None:
            continue
        out[(int(r[1]), int(r[2]))] = {"id": r[0], "status": r[3], "note": r[4]}
    return out


def who(track_id):
    """给人看的"标的是谁"(诊断脚本打印用)。"""
    return "没记人" if track_id is None else "轨迹%d" % int(track_id)
