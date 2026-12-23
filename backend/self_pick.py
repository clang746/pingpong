#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""上传者在自己的视频里标"这是我",并且**真的生效**(任务 6,2026-09-19)。

## 为什么不能直接用多人骨架算

画面里每个人的多人轨迹(`*_persons.npz`)是**每 4 帧采一次**的,
成长指标用的单人骨架是**逐帧**的。拿同一个人只换采样率实测(5 个视频):
腕速中位 -27%~-67%、p90 -45%~-74%、每分钟拍数最多 -43%,而且每段偏得
不一样,没法校正。用它算"我",上传者一点"这是我"曲线就凭空掉一截,
以为自己退步了 —— 比不生效还糟。

所以做法是:**按"我"那条轨迹引导,逐帧重跑一遍单人骨架**(GPU,worker 里跑)。

## 几条规矩

- 重跑结果放 `work_dir/me/<轨迹号>/`,**不覆盖原来的单人骨架** ——
  标注、时间轴灰柱、n_strokes 都锚在原骨架上,覆盖了已有标注就错位。
  放子目录还因为各处都用 `glob("*_angles.csv")[0]` 找角度表,
  和原文件放同一层会被错拿
- 选的轨迹和系统自动挑的单人骨架重合 >= SAME_FRAC,就是同一个人,不重跑
- 同一 (视频, 轨迹) 只重跑一次,来回切换直接用缓存
- 成长数据:当前的"我"重跑完了就用 me 目录算,否则用原目录。
  算成长只有 growth_store 一份,它问这里的 growth_source
- **和工作人员冲突时以工作人员为准**(用户 2026-09-19 定;任务 6 原来是以本人为准,
  已推翻):工作人员把这个人标成不分析,"我"就不生效
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import db as D

SAME_FRAC = 0.9          # 重合到这个比例就算同一个人,不重跑
MATCH_TORSO = 0.3        # 两副骨架关键点中位距离 < 这么多个躯干长,算"是同一个人"
MAX_GUIDE_GAP = 12       # 轨迹两次采样相隔超过这么多帧就不插值(那段人丢了)
LSH, RSH, LHIP, RHIP = 5, 6, 11, 12


def work_dir(v):
    try:
        if v["work_dir"]:
            return v["work_dir"]
    except (KeyError, IndexError):
        pass
    return os.path.join(D.UPLOAD_DIR, "..", "processed", str(v["id"]))


def me_dir(wd, track_id):
    # 子目录名从 paths 取:递归扫描的脚本靠 paths.is_derived 跳过同一个名字,
    # 两边必须是同一个常量,不然改了这边那边就把衍生骨架当成新视频
    import paths as P
    return os.path.join(wd, P.ME_SUBDIR, str(int(track_id)))


def has_me_result(wd, track_id):
    return bool(glob.glob(os.path.join(me_dir(wd, track_id), "*_angles.csv")))


def _tracks(wd):
    import multi_person as MP
    hit = glob.glob(os.path.join(wd, "*_persons.npz"))
    if not hit:
        return None, None
    return MP.load(hit[0])


def track_ids(wd):
    tr, _ = _tracks(wd)
    return [t["tid"] for t in tr] if tr else []


def _torso(kp, sc):
    ok = (sc[:, LSH] > .3) & (sc[:, RSH] > .3) & (sc[:, LHIP] > .3) & (sc[:, RHIP] > .3)
    if ok.sum() < 5:
        return None
    sh = (kp[ok, LSH] + kp[ok, RSH]) / 2
    hp = (kp[ok, LHIP] + kp[ok, RHIP]) / 2
    return float(np.median(np.linalg.norm(sh - hp, axis=1)))


def auto_overlap(wd):
    """系统自动挑的单人骨架,落在各条多人轨迹上的比例。→ {track_id: 比例}

    逐个多人采样帧,看单人骨架离哪条轨迹最近(关键点中位距离 < MATCH_TORSO
    个躯干长才算对上)。任务 6 调查时用的同一套比法。
    """
    from skeleton_sequence import load_keypoints
    tr, _ = _tracks(wd)
    got = load_keypoints(wd)
    if not tr or got is None:
        return {}
    kp, sc, fr, _fps = got
    tl = _torso(kp, sc) or 100.0
    idx = {int(f): i for i, f in enumerate(fr)}
    votes, n = {}, 0
    for f in sorted({int(x) for t in tr for x in t["frames"]}):
        if f not in idx:
            continue
        a, asc = kp[idx[f]], sc[idx[f]]
        best = None
        for t in tr:
            w = np.where(t["frames"] == f)[0]
            if not len(w):
                continue
            ok = (asc > .3) & (t["sc"][w[0]] > .3)
            if ok.sum() < 5:
                continue
            d = float(np.median(np.linalg.norm(a[ok] - t["kp"][w[0]][ok], axis=1))) / tl
            if best is None or d < best[1]:
                best = (t["tid"], d)
        n += 1
        if best and best[1] < MATCH_TORSO:
            votes[best[0]] = votes.get(best[0], 0) + 1
    return {k: v / n for k, v in votes.items()} if n else {}


def auto_track(wd):
    """系统自动挑的是哪条轨迹。→ (track_id, 比例) 或 (None, 0)"""
    ov = auto_overlap(wd)
    if not ov:
        return None, 0.0
    k = max(ov, key=ov.get)
    return k, ov[k]


def follow_frac(wd, track_id):
    """me/<K>/ 重跑出来的单人骨架,落在 K 号多人轨迹采样帧上的比例。
    比法和 auto_overlap 一样:关键点中位距离 < MATCH_TORSO 个躯干长才算对上。
    → 比例 或 None(没跑、没骨架、认不出躯干)。这是"重跑有没有跟住 K"的旁证。"""
    from skeleton_sequence import load_keypoints
    tr, _ = _tracks(wd)
    me = me_dir(wd, track_id)
    got = load_keypoints(me)
    if not tr or got is None:
        return None
    t = next((x for x in tr if x["tid"] == int(track_id)), None)
    if t is None:
        return None
    kp, sc, fr, _fps = got
    tl = _torso(kp, sc)
    if tl is None:
        return None
    idx = {int(f): i for i, f in enumerate(fr)}
    hit = n = 0
    for f, tk, tsc in zip(t["frames"], t["kp"], t["sc"]):
        if int(f) not in idx:
            continue
        i = idx[int(f)]
        ok = (sc[i] > .3) & (tsc > .3)
        if ok.sum() < 5:
            continue
        d = float(np.median(np.linalg.norm(kp[i][ok] - tk[ok], axis=1))) / tl
        n += 1
        if d < MATCH_TORSO:
            hit += 1
    return round(hit / n, 3) if n else None


def ensure_track_skeleton(con, v, track_id):
    """某人第一次被标(逐拍或批量存成功之后),如果要用 me/<K>/ 而它又不能用,
    就排一个重跑任务。→ 任务行 或 None(不需要排)

    规则(规划 §3.2):
      - K 就是系统原来跟的人(auto_overlap >= SAME_FRAC)→ 不排,用原来那份
      - me/K 结果可用 → 不排
      - 最近一个任务 queued/running → 不排(已经在排)
      - 最近一个 done 但结果不能用 → 标 failed + 排新的
      - 最近一个 failed → 不自动重排(要人点重试),免得注定失败的任务反复占 GPU
      - 一个都没有 → 排队 why='label'
    不走 choose():不写 self_pick_log、不改 subjects、不重算成长。
    """
    from label_person import me_result_ok
    wd = work_dir(v)
    k = int(track_id)
    if float(auto_overlap(wd).get(k, 0.0)) >= SAME_FRAC:
        return None                      # K 就是系统原来跟的人,不用重算
    if me_result_ok(wd, k):
        return None                      # 结果能用
    j = D.me_job(con, v["id"], k)
    if j and j["status"] in ("queued", "running"):
        return j
    if j and j["status"] == "done":
        # 记着跑完了,结果却不能用(文件没了 / 指纹对不上):标 failed + 重排
        with con:
            con.execute("UPDATE me_jobs SET status='failed',"
                        " note='结果作废:多人骨架重跑过 / 文件不见了'"
                        " WHERE id=?", (j["id"],))
    elif j and j["status"] == "failed":
        return None                      # 失败不自动重排,要人点重试
    # 排队。me_jobs 没有唯一约束,两个组员同时存可能排出两份 —— BEGIN IMMEDIATE 挡一下。
    with con:
        con.execute("BEGIN IMMEDIATE")
        try:
            j2 = D.me_job(con, v["id"], k)
            if not (j2 and j2["status"] in ("queued", "running")):
                con.execute("INSERT INTO me_jobs(video_id, track_id, status,"
                            " created_at, why) VALUES(?,?,'queued',?,'label')",
                            (v["id"], k, D.now()))
        finally:
            con.execute("COMMIT")
    return D.me_job(con, v["id"], k)


def guide_for(wd, track_id):
    """→ frame_idx -> 中心点 或 None。多人轨迹每 4 帧一个点,中间线性插值;
    两点相隔太远(人丢了)或在轨迹覆盖范围外,返回 None —— 那几帧宁可空着。
    中心点的算法和多人轨迹、pick_person 一致:置信够的关键点取平均。"""
    tr, _ = _tracks(wd)
    t = next((x for x in (tr or []) if x["tid"] == int(track_id)), None)
    if t is None:
        raise ValueError("这段视频里没有 %s 号轨迹" % track_id)
    fs, cs = [], []
    for f, k, s in zip(t["frames"], t["kp"], t["sc"]):
        v = k[s >= 0.3]
        if len(v) >= 6:
            fs.append(int(f))
            cs.append(v.mean(axis=0))
    fs = np.asarray(fs)
    cs = np.asarray(cs, dtype=float)

    def g(fi):
        if not len(fs) or fi < fs[0] or fi > fs[-1]:
            return None
        j = int(np.searchsorted(fs, fi))
        if fs[j] == fi:
            return cs[j]
        a, b = j - 1, j
        if fs[b] - fs[a] > MAX_GUIDE_GAP:
            return None
        w = (fi - fs[a]) / (fs[b] - fs[a])
        return cs[a] + (cs[b] - cs[a]) * w
    return g


# ------------------------------------------------------------ 状态与生效 ----
def state(con, v):
    """这段视频"我"的现状,给 /myvideo、成长页、标注台用。

    → {track, status, overlap, note}。status:
        None        没选过"我"
        same        选的就是系统原来分析的人,数据不变
        queued/running  正在按你选的人重新分析
        done        已按你选的人重新分析,数据有变化
        failed      重新分析失败(数据还是原来的)
        blocked     工作人员把这个人标成了不分析,以工作人员为准,不生效
    """
    tid = D.current_self_pick(con, v["id"])
    # 系统自动挑的那个人被工作人员排除了:退回自动骨架也不行(以工作人员为准)
    ax = auto_excluded(con, v)
    if tid is None:
        if ax:
            return {"track": None, "status": "uncounted", "note":
                    "工作人员核对后,系统分析的那个人不是要分析的人,这段暂不计入成长记录。"
                    "如果画面里有你,在下面点你那一行的「这是我」"}
        return {"track": None, "status": None, "note": ""}
    r = con.execute("SELECT overlap FROM self_pick_log WHERE video_id=?"
                    " ORDER BY id DESC LIMIT 1", (v["id"],)).fetchone()
    ov = r["overlap"] if r else None
    # **冲突以工作人员为准**(用户 2026-09-19 定,推翻任务 6 原来的"以本人为准"):
    # 工作人员核对过、把这个人标成不分析,上传者再说"这是我"也不生效 ——
    # 不重跑、成长数据不按他算。记录照留(可能是工作人员看错了,标注台上看得见)。
    if staff_excluded(con, v["id"], tid):
        return {"track": tid, "status": "blocked", "overlap": ov,
                "note": "工作人员核对过这段视频,把你选的这个人标成了不分析,所以没按他重新分析,"
                        + ("系统原来分析的那个人也被排除了,这段暂不计入成长记录。" if ax
                           else "数据还是原来的。")
                        + "如果这确实是你,请联系工作人员"}
    if ov is not None and ov >= SAME_FRAC:
        return {"track": tid, "status": "same", "overlap": ov,
                "note": "你选的就是系统原来分析的那个人,数据不变"}
    wd = work_dir(v)
    j = D.me_job(con, v["id"], tid)
    st = j["status"] if j else "queued"
    if st == "done" and has_me_result(wd, tid):
        if not con.execute("SELECT 1 FROM growth_metrics WHERE video_id=?",
                           (v["id"],)).fetchone():
            return {"track": tid, "status": "done", "overlap": ov,
                    "note": "已按你选的人重新分析,但这段里你的挥拍太少或太短,"
                            "算不出指标,这段暂不计入成长记录"}
        return {"track": tid, "status": "done", "overlap": ov,
                "note": "这段视频已按你选的人重新分析,数据有变化"}
    if st == "failed":
        return {"track": tid, "status": "failed", "overlap": ov,
                "note": "按你选的人重新分析没成功," + ("这段暂不计入成长记录" if ax
                                                      else "现在显示的还是原来那个人的数据")}
    return {"track": tid, "status": st, "overlap": ov,
            "note": "正在按你选的人重新分析," + ("完成前这段暂不计入成长记录" if ax
                                               else "完成前显示的还是原来那个人的数据")}


def staff_excluded(con, video_id, track_id):
    """工作人员有没有把这条轨迹明确标成不分析(chosen=0)。没选过人不算排除。"""
    r = con.execute("SELECT chosen FROM subjects WHERE video_id=? AND track_id=?",
                    (video_id, int(track_id))).fetchone()
    return bool(r) and not r["chosen"]


_AUTO_CACHE = {}


def _auto_track_cached(wd):
    """auto_track 要读两个 npz、逐帧比对,零点几秒;成长页每段视频都要问一次。
    按两个文件的修改时间缓存 —— 骨架重跑过就自动失效。"""
    fs = glob.glob(os.path.join(wd, "*_keypoints.npz")) + glob.glob(os.path.join(wd, "*_persons.npz"))
    key = (os.path.abspath(wd), tuple(sorted((f, os.path.getmtime(f)) for f in fs)))
    if key not in _AUTO_CACHE:
        _AUTO_CACHE[key] = auto_track(wd)
    return _AUTO_CACHE[key]


def auto_excluded(con, v, auto_dir=None):
    """系统自动挑的那个人,是不是工作人员标成了不分析的。

    **以工作人员为准**:是的话,这段视频不能用自动骨架算成长 —— 那是工作人员
    明确排除的人(#1 就是这样:自动骨架 100% 落在 1 号,工作人员排除的正是 1 号)。
    工作人员没排除过任何人时直接返回 False,不去读骨架文件。
    """
    ex = {r["track_id"] for r in con.execute(
        "SELECT track_id FROM subjects WHERE video_id=? AND chosen=0", (v["id"],))}
    if not ex:
        return False
    tid, _frac = _auto_track_cached(auto_dir or work_dir(v))
    return tid in ex


def growth_source(con, v, auto_dir=None):
    """成长数据该用哪副单人骨架算。→ (目录 或 None, 是不是"我"的骨架)

    **"我"生效没生效只在这里判断**(state 的 done)。成长计算的唯一一份
    (growth_store)、worker 重新处理、backfill 都经过这里,不另写一套。
    auto_dir:系统自动挑的那副在哪,不给就按 v 的 work_dir。

    目录为 None = 这段不该计入:"我"没生效,而自动挑的那个人又是工作人员
    排除的 —— 以工作人员为准,不拿一个被排除的人的数据冒充上传者的。
    """
    s = state(con, v)
    if s["status"] == "done":
        return me_dir(work_dir(v), s["track"]), True
    if auto_excluded(con, v, auto_dir):
        return None, False
    return auto_dir or work_dir(v), False


def save_growth(con, v):
    """按当前该用的骨架重算这段视频的成长记录。→ True 算出来了 / False 算不出
    (实现在 growth_store.save —— 全平台只有那一份)"""
    import growth_store as GS
    return GS.save(con, v)[0] is not None


def refresh(con, v):
    """工作人员改了选人之后调:"我"可能因此失效(被排除)或恢复(又勾回来),
    自动挑的那个人也可能刚被排除或勾回 —— 成长记录要跟上。"""
    if not v["uploader_id"]:
        return
    s = state(con, v)
    if s["status"] == "queued" and not D.me_job(con, v["id"], s["track"]):
        D.queue_me_job(con, v["id"], s["track"])
    save_growth(con, v)       # 生效的骨架可能变了(或变成不计入),照当前状态重算


def choose(con, v, track_id, user_id):
    """记下"我是哪一个"并让它生效。→ {state, queued}

    同一个人(重合 >= SAME_FRAC)不重跑;这条轨迹重跑过就直接用缓存;
    都不是才排 GPU 任务,由 worker 去跑。能立刻生效的,成长记录当场重算。
    工作人员已经把这个人标成不分析的:只记录,不生效、不重跑(以工作人员为准)。
    """
    wd = work_dir(v)
    ov = None
    if track_id is not None:
        if int(track_id) not in track_ids(wd):
            raise ValueError("这段视频里没有 %s 号" % track_id)
        ov = round(float(auto_overlap(wd).get(int(track_id), 0.0)), 3)
    D.add_self_pick(con, v["id"], track_id, user_id, overlap=ov)
    queued = False
    if (track_id is not None and (ov or 0) < SAME_FRAC
            and not staff_excluded(con, v["id"], track_id)):
        j = D.me_job(con, v["id"], track_id)
        if not (j and j["status"] == "done" and has_me_result(wd, track_id)):
            if j and j["status"] == "done":          # 记着跑完了,文件却没了:重排
                with con:
                    con.execute("UPDATE me_jobs SET status='failed', note='结果文件不见了'"
                                " WHERE id=?", (j["id"],))
            D.queue_me_job(con, v["id"], track_id)
            queued = D.me_job(con, v["id"], track_id)["status"] in ("queued", "running")
    s = state(con, v)
    # 按当前状态重算(只读角度表,便宜):改回原来的人、用缓存的重跑结果、
    # 或者自动挑的人被工作人员排除而"我"还在排队 —— 这时要立刻变成不计入
    save_growth(con, v)
    return {"state": s, "queued": queued}


def run_job(con, job, model):
    """worker 调:按引导轨迹逐帧重跑单人骨架,存进 me 目录;跑完若它仍是当前的"我",
    重算成长记录。→ (ok, 说明)。调用方负责持 gpu_lock。"""
    import json
    import types
    import batch_reference as br
    import label_person as LP
    v = con.execute("SELECT * FROM videos WHERE id=?", (job["video_id"],)).fetchone()
    if not v:
        return False, "视频不存在"
    wd = work_dir(v)
    k = int(job["track_id"])
    out = me_dir(wd, k)
    os.makedirs(out, exist_ok=True)
    name = os.path.basename(glob.glob(os.path.join(wd, "*_angles.csv"))[0])[:-len("_angles.csv")]
    args = types.SimpleNamespace(hand="right", stride=1, top_peaks=3)
    br.analyze_one(model, v["stored_path"], out, name, args,
                   guide=guide_for(wd, k))
    # 旁证:重跑用的引导是谁、这份 persons 的指纹、跟没跟住 K。训练和诊断按它核对。
    tr, _ = _tracks(wd)
    t = next((x for x in (tr or []) if x["tid"] == k), None)
    inferred_hand = (t or {}).get("info", {}).get("持拍手")
    try:
        src = {
            LP.SOURCE_FP_KEY: LP.persons_fp(wd),
            "track_id": k,
            "why": job["why"] if "why" in job.keys() else None,
            "hand": "right",                 # 现在所有骨架都按右手算(自动骨架也一样)
            "inferred_hand": inferred_hand,  # 多人轨迹摘要里推的持拍手,只作旁证
            "follow_frac": follow_frac(wd, k),
            "finished_at": D.now(),
        }
        with open(os.path.join(out, LP.SOURCE_FILE), "w", encoding="utf-8") as f:
            json.dump(src, f, ensure_ascii=False, indent=2)
    except Exception as e:
        # 旁证写失败不该把整个重跑判成失败:骨架已经算好了
        print("    写 _来源.json 失败(不影响结果):", e)
    # 先标 done 再算成长:growth_source 看的是任务状态
    D.finish_me_job(con, job["id"], True, "重跑完成")
    why = job["why"] if "why" in job.keys() else None
    if D.current_self_pick(con, v["id"]) == k:
        ok = save_growth(con, v)
        return True, "重跑完成" + ("" if ok else ",但成长记录算不出(数据不全/太短)")
    # 标注触发的任务,上传者根本没点"这是我",不该说"上传者已改选别人"
    if why == "label":
        return True, "重跑完成(标注用骨架)"
    return True, "重跑完成(上传者已改选别人,结果先存着,改回来直接用)"
