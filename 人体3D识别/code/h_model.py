#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H 模型 · 顶层入口（用户 2026-12-21 定：去掉中间模型名，整条流水线就叫「H 模型」）。

一条命令按顺序把一整段做成 H 模型并挂上服务器核对台 p032：

    python analysis/h_model.py --video 16 --start 1096 --end 1320 --track 0
    python analysis/h_model.py --video 16 --select          # 自动选段选人（不给 start/end/track）
    python analysis/h_model.py --batch list.txt             # 批量：每行 video[,track,start,end]，缺的自动选
    python analysis/h_model.py --all-missing               # 批量：_H补齐清单_163.csv 里还没做 H 的段
    （批量是"阶段优先"：标定→一次 ks2 跑全部动作轨迹→F 合集→H 逐段→手部批量→下游逐段→上页；
      台账写 `_wb_040/_h_model/_ledger.json`；失败段落 reason 不阻塞其它段。）

阶段（按顺序；已完成的阶段自动跳过，--force 才重做；--stages 可只跑其中几步）：
    calib   标定     四角（session_pnp_ext → table_calib → /edge 拖线）→ 焦距/位姿
    select  选段     自动选人（h_model_select：人高/腕动/肩宽/采样密度/覆盖率 + 严格/放宽两档）
    motion  动作轨迹  ks2 GPU 上跑（hum32_batch），拉回 v1_hum32_<段>.npz
    ground  落地修正  hum40_batch_f（F_hum40）
    body    人体 3D   hum40_batch_h（H_hum40）
    hand    手部      hum40_hamer prepare/upload/run/pull/attach（HaMeR → hands/hand_H_*）
    hand3d  手部跟踪  hand43_track --one（_claude_手部诊断/out/hand43_*）
    racket  球拍      racket45_grip --only + hum40_racket45_prep --only（rack/）
    mesh    网格       hum40_hand43_prep --only + hum40_mesh_export pick/server/align --only
    wrist   腕角      hum40_wrist_metrics --only（写 settings["W"]）
    clip    片段视频   ffmpeg 620 宽 H.264 → _wb_032/clips/web/v<vid>_<s0>_<s1>.mp4
    page    上核对台   hum40_view.load_item + 守规自检 → ks2_page_add_items.py 并入 p032

规则见 AGENTS.md 6.13：新 H 上页面必须带 MANO 手 + 左栏视频/2D 骨架；只追加不整页重建。

每段状态记在 <数据>/_wb_040/_h_model/<段>/state.json；所有临时指标表写进该目录，不覆盖全量
F指标.csv / H指标.csv / 腕角指标.csv。
"""
import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from paths import DATA_ROOT

DATA = DATA_ROOT
DATA_F = DATA.replace("\\", "/")
ROOT = os.path.dirname(HERE)
def _py_env(name, env_name):
    """解释器路径：优先环境变量；否则用当前解释器同级的兄弟环境（如 Pose2SimGPU）。"""
    v = os.environ.get(env_name)
    if v:
        return v
    cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable))),
                        name, "python.exe" if os.name == "nt" else "python")
    return cand if os.path.exists(cand) else sys.executable


PY_CPU = os.environ.get("H_MODEL_PY_CPU") or sys.executable
PY_GPU = _py_env("Pose2SimGPU", "H_MODEL_PY_GPU")
REMOTE = "ks2"
R_HUM32 = "/gemini/code/zoo/hum32/code"
R_HAMER = "/gemini/code/zoo/hamer"
R_HUB = "/gemini/code/zoo/hub41"
R_PAGE = "/gemini/data-1/hub41/_wb_040/对比页/compare.html"

STAGES = ["calib", "select", "motion", "ground", "body", "hand", "hand3d", "racket", "mesh", "wrist", "clip", "page"]
STAGE_CN = {"calib": "标定", "select": "选段", "motion": "动作轨迹", "ground": "落地修正", "body": "人体3D",
            "hand": "手部", "hand3d": "手部跟踪", "racket": "球拍", "mesh": "网格",
            "wrist": "腕角", "clip": "片段视频", "page": "上核对台"}


# ---------------------------------------------------------------- 小工具
def run(cmd, timeout=None, cwd=None, retries=1, retry_on=()):
    """跑子进程。retries>1 时对 rc!=0 或输出含 retry_on 关键词的情况重跑（mesh server 偶发失败用）。"""
    rc, txt = 1, ""
    for k in range(max(1, retries)):
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout, cwd=cwd)
        rc, txt = r.returncode, r.stdout.decode("utf-8", "replace")
        hit = rc != 0 or any(w in txt for w in retry_on)
        if not hit:
            return rc, txt
        if k + 1 < max(1, retries):
            print("  [重试 %d/%d] rc=%d %s" % (k + 1, retries, rc, txt.strip().splitlines()[-1][:100] if txt.strip() else ""))
            time.sleep(3)
    return rc, txt


def ssh(cmd, timeout=None, stdin_path=None, retries=3):
    """ssh 包一层重试：ks2 偶发 connect timeout（v96/v257 的 page 失败就是这个），最多试 retries 次。"""
    last = (255, "")
    for k in range(retries):
        kw = {}
        f = None
        if stdin_path:
            f = open(stdin_path, "rb")
            kw["stdin"] = f
        try:
            r = subprocess.run(["ssh", "-o", "ConnectTimeout=20", REMOTE, cmd],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, **kw)
            rc, txt = r.returncode, r.stdout.decode("utf-8", "replace")
        except subprocess.TimeoutExpired:
            rc, txt = 124, "ssh timeout %ss" % timeout
        finally:
            if f:
                f.close()
        clean = "\n".join(l for l in txt.splitlines()
                          if not l.startswith("**") and "post-quantum" not in l
                          and "vulnerable to" not in l and "store now" not in l)
        if rc != 255 and "Connection timed out" not in clean and "connect to host" not in clean:
            return rc, clean
        last = (rc, clean)
        if k + 1 < retries:
            print("  [ssh 重试 %d/%d] %s" % (k + 1, retries, (clean.strip().splitlines()[-1] if clean.strip() else cmd[:60])))
            time.sleep(2)
    return last


def scp_to(local, remote, timeout=600):
    # 本机 scp 返回码不可信，改成 ssh + stdin
    rc, out = ssh("cat > %s" % remote, timeout=timeout, stdin_path=local)
    return rc, out


def scp_from(remote, local, timeout=300):
    subprocess.run(["scp", "-o", "ConnectTimeout=20", REMOTE + ":" + remote, local],
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    return os.path.exists(local)


def db_row(video_id):
    db = os.path.join(DATA, "platform", "pingpong.db")
    con = sqlite3.connect("file:%s?mode=ro" % db.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row
    r = con.execute("select id,orig_name,session_key,width,height,fps,duration,stored_path"
                    " from videos where id=?", (int(video_id),)).fetchone()
    con.close()
    return dict(r) if r else None


def video_size(video_id, row):
    w, h = row.get("width"), row.get("height")
    if w and h:
        return int(w), int(h)
    import cv2
    cap = cv2.VideoCapture(row["stored_path"])
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


# ---------------------------------------------------------------- 选段选人 + 批量工具
def build_pnp_master():
    """把 session_pnp_ext + table_calib 四角 + /edge 解（table_pnp_solve.solve_video）合成一张标定表。
    批量 M2 用一张表（hum32_batch 按 session_key 查焦距）；单段 stage_calib 仍写自己的 pnp/pnp_full。"""
    import numpy as np
    import table_pnp_solve as T
    base = os.path.join(DATA, "_wb_011")
    master = {}
    for p in (os.path.join(base, "session_pnp_ext.json"), os.path.join(base, "session_pnp.json")):
        if os.path.exists(p):
            master.update(json.load(open(p, encoding="utf-8")))
    try:
        con = sqlite3.connect("file:%s?mode=ro" % os.path.join(DATA, "platform", "pingpong.db").replace("\\", "/"),
                              uri=True)
        cal = {r[0]: r[1] for r in con.execute("select session_key, corners from table_calib")}
        vids = {r[0]: (r[1], r[2], r[3]) for r in con.execute("select id, session_key, width, height from videos")}
        con.close()
    except Exception:
        cal, vids = {}, {}
    hm_root = os.path.join(DATA, "_wb_040", "_h_model")
    if os.path.isdir(hm_root):
        for nm in sorted(os.listdir(hm_root)):
            q = os.path.join(hm_root, nm, "pnp.json")
            if not os.path.exists(q):
                continue
            try:
                d1 = json.load(open(q, encoding="utf-8"))
            except Exception:
                continue
            for k2, v2 in d1.items():
                if k2 not in master:
                    master[k2] = v2
    for sk, c in cal.items():
        if sk in master:
            continue
        try:
            cc = json.loads(c) if isinstance(c, str) else c
        except Exception:
            continue
        # 尺寸：找该 session 的第一条视频画幅
        w, h = 1280, 720
        for vid, (vsk, vw, vh) in vids.items():
            if vsk == sk and vw and vh:
                w, h = int(vw), int(vh)
                break
        sol = T.solve(cc, (w, h))
        if sol is not None:
            e = dict(sol); e["video"] = None; e["focal_source"] = "pnp"; e["corners_source"] = "table_calib 四角"
            master[sk] = e
    db48 = os.path.join(DATA, "_wb_048", "edge_labels.db")
    if os.path.exists(db48):
        dims = {}
        mp = os.path.join(DATA, "_wb_048", "frames_manifest.json")
        if os.path.exists(mp):
            for f in json.load(open(mp, encoding="utf-8")).get("frames", []):
                dims[f.get("frame_id")] = (f.get("W") or 960, f.get("H") or 540)
        for vid, (vsk, vw, vh) in vids.items():
            if not vsk or vsk in master:
                continue
            rv = T.solve_video(db48, vid, None, dim_by_frame=dims)
            b = rv.get("best")
            if b is None:
                continue
            sol = dict(b["sol"])
            fw, fh = dims.get(b["frame"], (960, 540))
            k = (vw or fw) / float(fw)
            sol["focal"] = round(sol["focal"] * k, 3)
            sol["size"] = [int(vw or fw), int(vh or fh)]
            sol["video"] = vid
            sol["focal_source"] = "pnp"
            sol["corners_source"] = "/edge 拖线四角(%s, %s)" % (b["frame"], sol.get("method", "quad4"))
            master[vsk] = sol
    return master


SEL_REMOTE = "/tmp/h_model_select.py"


def sel_ensure_remote():
    """把 analysis/h_model_select.py 传到 ks2（有变化才传）。"""
    local = os.path.join(HERE, "h_model_select.py")
    rc, out = ssh("md5sum %s 2>/dev/null | cut -d' ' -f1" % SEL_REMOTE)
    import hashlib
    md5 = hashlib.md5(open(local, "rb").read()).hexdigest()
    if md5 in out:
        return
    scp_to(local, SEL_REMOTE)
    print("  [选段] h_model_select.py 已传到 ks2")


def select_videos(items, tag="sel"):
    """items: [{"video":int, "session_key":str, "h":int}, ...] → {video: clip dict or None}, failed。
    在 ks2 上跑 h_model_select.py（pose 数据在 ks2），返回 clips/failed。"""
    sel_ensure_remote()
    vids = " ".join(str(int(x["video"])) for x in items)
    hs = " ".join(str(int(x.get("h") or 1080)) for x in items)
    sks = " ".join((x.get("session_key") or "v%d" % int(x["video"])).replace(" ", "_") for x in items)
    out = "/tmp/%s.json" % tag
    cmd = ("/root/miniconda3/bin/python %s --videos %s --h %s --session %s --out %s > /tmp/%s.log 2>&1; "
           "tail -2 /tmp/%s.log; ls -la %s 2>/dev/null | wc -l"
           % (SEL_REMOTE, vids, hs, sks, out, tag, tag, out))
    rc, txt = ssh(cmd, timeout=600)
    if rc != 0:
        raise SystemExit("选段失败：%s" % txt[-400:])
    tmp = os.path.join(DATA, "_wb_048", "_sel_%s.json" % tag)
    if not scp_from(out, tmp):
        raise SystemExit("选段：拉不回结果 %s" % out)
    d = json.load(open(tmp, encoding="utf-8"))
    clips = {str(c["video_id"]): c for c in d.get("clips", [])}
    failed = d.get("failed", {})
    return clips, failed


def stage_select(ctx):
    """选段选人：按平台口径（人高/腕动/肩宽/密度/覆盖）自动定 track 和窗口。"""
    if ctx.get("track") is not None and ctx.get("start") is not None and ctx.get("end") is not None:
        print("  选段：已给 --track/--start/--end，不用选")
        return True
    item = dict(video=ctx["video"], session_key=ctx["session_key"],
                h=ctx.get("h") or int((ctx.get("row") or {}).get("height") or 1080))
    clips, failed = select_videos([item], tag="sel_v%d" % item["video"])
    c = clips.get(str(ctx["video"]))
    if c is None:
        raise SystemExit("选段失败：%s" % failed.get(str(ctx["video"]), "无结果"))
    ctx["track"] = int(c["target_track"])
    ctx["start"] = int(c["start_frame"])
    ctx["end"] = int(c["end_frame"])
    ctx["seg"] = "v%d_%d_%d" % (ctx["video"], ctx["start"], ctx["end"])
    # 选段后窗口变了：run_dir/state 跟着换到新段目录（单段模式下 main 已提前选好，这里只是兜底）
    rd = os.path.join(DATA, "_wb_040", "_h_model", ctx["seg"])
    os.makedirs(rd, exist_ok=True)
    ctx["run_dir"] = rd
    print("  选段：track %d，%d-%d（%s）" % (ctx["track"], ctx["start"], ctx["end"], c.get("note", "")))
    return True


# ---------------------------------------------------------------- 各阶段
def stage_calib(ctx):
    """四角 → 位姿。用户 2026-12-21：越靠下的线越近（从上往下拍）+ 已知台面 2.74×1.525，
    四角就能解出焦距和位姿（table_pnp_solve.solve），对边平行不再是退化。

    来源优先级：已有 session_pnp_ext.json → table_calib 四角 → /edge 拖线四角。
    结果写 <run>/pnp.json（多一个场次）并上传到 ks2 供 motion 用。
    """
    import numpy as np
    import table_pnp_solve as T
    seg = ctx["seg"]
    row = ctx["row"]
    sk = ctx["session_key"]
    pnp_path = os.path.join(ctx["run_dir"], "pnp.json")
    pnp = {}
    for p in (os.path.join(DATA, "_wb_011", "session_pnp_ext.json"),
              os.path.join(DATA, "_wb_011", "session_pnp.json")):
        if os.path.exists(p):
            pnp.update(json.load(open(p, encoding="utf-8")))
    # 2026-12-22 批量跑新场次时发现：F 的 build_session_frames 会把 _wb_032/npz/ 里**所有** M2 轨迹的场次
    # 一起归组，表里没有的场次走 plane_fit → 踝点不够就 ValueError「点太少」（v86 的场次曾因此报错，
    # 因为当时表里只有旧 18 场次 + 本场次）。把先前 h_model 已解出的场次（各 <run>/pnp.json）并进来，
    # 全量表就覆盖所有已知场次。
    hm_root = os.path.join(DATA, "_wb_040", "_h_model")
    if os.path.isdir(hm_root):
        for nm in sorted(os.listdir(hm_root)):
            q = os.path.join(hm_root, nm, "pnp.json")
            if not os.path.exists(q):
                continue
            try:
                d1 = json.load(open(q, encoding="utf-8"))
            except Exception:
                continue
            for k2, v2 in d1.items():
                if k2 not in pnp:
                    pnp[k2] = v2
    if sk in pnp:
        ctx["pnp"] = pnp[sk]
        ctx["calib_source"] = "session_pnp_ext(已有)"
        # 写整张表（全部场次）+ 本场次覆盖：F/H 的 build_session_frames 会对表里没有的场次做 plane_fit，
        # 只给一场会让他场次退化（v86 实测 ValueError 点太少）
        full = dict(pnp)
        full_path = os.path.join(ctx["run_dir"], "pnp_full.json")
        json.dump(full, open(full_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        json.dump({sk: pnp[sk]}, open(pnp_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        ctx["pnp_file"] = full_path
        print("  标定：%s 已在标定表，focal=%.1f source=%s" % (sk, pnp[sk]["focal"],
                                                          pnp[sk].get("focal_source", "pnp")))
        return True
    W, H = video_size(ctx["video"], row)
    corners, src = None, None
    # 1) table_calib 人工四角
    try:
        con = sqlite3.connect("file:%s?mode=ro" % os.path.join(DATA, "platform", "pingpong.db").replace("\\", "/"),
                              uri=True)
        con.row_factory = sqlite3.Row
        r = con.execute("select corners from table_calib where session_key=?", (sk,)).fetchone()
        con.close()
        if r:
            c = json.loads(r["corners"]) if isinstance(r["corners"], str) else r["corners"]
            corners, src = np.asarray(c, float), "table_calib 四角"
    except Exception:
        pass
    # 2) /edge 拖的四条边（逐帧扫描所有有拖线的帧，按 score 取最好的一帧；
    #    只取首帧会把 v199/v49/v36 这种"首帧太扁解不出、后面帧能解"的段判死）
    if corners is None:
        db48 = os.path.join(DATA, "_wb_048", "edge_labels.db")
        if os.path.exists(db48):
            mpath = os.path.join(DATA, "_wb_048", "frames_manifest.json")
            dims = {}
            if os.path.exists(mpath):
                mm = json.load(open(mpath, encoding="utf-8"))
                for f in mm.get("frames", []):
                    dims[f.get("frame_id")] = (f.get("W") or 960, f.get("H") or 540)
            rv = T.solve_video(db48, ctx["video"], None, dim_by_frame=dims)
            b = rv.get("best")
            if b is not None:
                # 拖线坐标是抽帧图（960 宽）的像素，换算到视频原始尺寸
                fw, fh = dims.get(b["frame"], (960, 540))
                sol = b["sol"]
                corners = np.asarray(sol["corners"], float) * np.array([W / float(fw), H / float(fh)])
                # 把解里的 R/t/焦距/候选按 原视频画幅 重新缩放（solve 用 960 画幅出的值）
                k = W / float(fw)
                sol = dict(sol)
                sol["focal"] = round(sol["focal"] * k, 3)
                sol["size"] = [int(W), int(H)]
                sol["corners"] = corners.tolist()
                if sol.get("candidates"):
                    sol["candidates"] = [dict(c2, focal=round(c2["focal"] * k, 3)) for c2 in sol["candidates"]]
                src = "/edge 拖线四角(%s, 逐帧扫描 %d/%d 帧可解)" % (b["frame"], rv["n_quads"], rv["n_frames"])
    if corners is None:
        raise SystemExit("标定失败：场次 %s 既不在标定表，也没有 table_calib 四角或 /edge 拖线" % sk)
    if src.startswith("/edge"):
        pass  # sol 已在上面拿到
    else:
        sol = T.solve(corners, (W, H))
    if sol is None:
        raise SystemExit("标定失败：四角解不出（%s）" % src)
    entry = dict(sol)
    entry["video"] = ctx["video"]
    entry["focal_source"] = "pnp"
    entry["corners_source"] = src
    entry["candidates"] = sol.get("candidates")
    full = dict(pnp)
    full[sk] = entry
    full_path = os.path.join(ctx["run_dir"], "pnp_full.json")
    json.dump(full, open(full_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({sk: entry}, open(pnp_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ctx["pnp"] = entry
    ctx["calib_source"] = src
    ctx["pnp_file"] = full_path
    print("  标定：%s 由%s 解出 focal=%.1f err=%.2fpx 相机高 %.2f m（候选 %s）"
          % (sk, src, entry["focal"], entry["err_px"], entry["cam_z"],
             [(c["name"], round(c["focal"]), c["err_px"]) for c in (entry.get("candidates") or [])]))
    return True


def stage_motion(ctx):
    """动作轨迹：ks2 GPU 跑 hum32_batch（M2 那段代码），拉回 v1_hum32_<段>.npz。"""
    seg, vid = ctx["seg"], ctx["video"]
    dst = os.path.join(DATA, "_wb_032", "npz", "v1_hum32_%s.npz" % seg)
    if os.path.exists(dst) and not ctx["force"]:
        print("  动作轨迹：已有 %s，跳过" % os.path.basename(dst))
        return True
    pm = {"clips": [{
        "video_id": str(vid), "session_key": ctx["session_key"],
        "start_frame": ctx["start"], "end_frame": ctx["end"], "n_anchor": 0,
        "votes": {str(ctx["track"]): 1}, "weighted": {str(ctx["track"]): 1.0},
        "target_track": ctx["track"], "confidence": "ok",
        "note": "h_model 顶层入口：track=%s 由参数给定" % ctx["track"]}]}
    tag = "hm_v%d_%d_%d" % (vid, ctx["start"], ctx["end"])
    rdir = "/tmp/%s" % tag
    rc, out = ssh("mkdir -p %s && cat > %s/pm.json && echo ok" % (rdir, rdir), stdin_path=ctx["_write"](json.dumps(pm)))
    if rc != 0 or "ok" not in out:
        raise SystemExit("动作轨迹：上传 person_map 失败 %s" % out[-300:])
    # pnp：标定阶段的 pnp.json（只含本场次）传上去；没有就传默认标定表
    pnp_local = ctx.get("pnp_file")
    pnp_remote = "%s/session_pnp.json" % R_HUM32
    if pnp_local and os.path.exists(pnp_local):
        pnp_remote = "%s/session_pnp_hmodel.json" % R_HUM32
        scp_to(pnp_local, pnp_remote)
    log = "/gemini/code/zoo/hum32/out/%s.log" % tag
    cmd = ("cd %s && setsid nohup /gemini/code/envs/hum32_gvhmr/bin/python -u hum32_batch.py "
           "--person-map %s/pm.json --pnp %s --tag %s > %s 2>&1 < /dev/null & echo started"
           % (R_HUM32, rdir, pnp_remote, tag, log))
    rc, out = ssh(cmd)
    if "started" not in out:
        raise SystemExit("动作轨迹：启动失败 %s" % out[-300:])
    print("  动作轨迹：ks2 已启动（tag=%s），等完成…" % tag)
    t0 = time.time()
    while True:
        time.sleep(20)
        rc, tail = ssh("tail -c 600 %s | tr '\\r' '\\n' | tail -3" % log)
        if "完成" in tail and "摘要" in tail:
            print("  " + tail.strip().splitlines()[-1])
            break
        if "Traceback" in tail or "失败" in tail and "完成 0" in tail:
            raise SystemExit("动作轨迹：失败\n%s" % tail[-600:])
        if time.time() - t0 > 3600:
            raise SystemExit("动作轨迹：等超时（1 小时），看 ks2 %s" % log)
    # 拉回：tar out/batch/<tag>/*/hum32_*.npz
    tgz = "/tmp/%s.tgz" % tag
    ssh("cd /gemini/code/zoo/hum32/out/batch/%s && tar czf %s */hum32_*.npz" % (tag, tgz))
    local_tgz = os.path.join(ctx["run_dir"], "motion_%s.tgz" % tag)
    scp_from(tgz, local_tgz)
    import tarfile
    with tarfile.open(local_tgz) as tf:
        tf.extractall(os.path.join(ctx["run_dir"], "motion"))
    got = None
    for root, _, fs in os.walk(os.path.join(ctx["run_dir"], "motion")):
        for f in fs:
            if f.startswith("hum32_") and f.endswith(".npz"):
                got = os.path.join(root, f)
    if not got:
        raise SystemExit("动作轨迹：拉回里没有 hum32 npz")
    import shutil
    shutil.copy2(got, dst)
    print("  动作轨迹：→ %s" % dst)
    return True


def _npz_frames(path):
    import numpy as np
    d = np.load(path, allow_pickle=True)
    return d


def stage_ground(ctx):
    """落地修正（F）。只处理这一段；F 的 --only 是 video_id 过滤，CSV 写进 run 目录防覆盖全量表。"""
    vid = ctx["video"]
    out = os.path.join(DATA, "_wb_040", "npz", "F_hum40_%s.npz" % ctx["seg"])
    if os.path.exists(out) and not ctx["force"]:
        print("  落地修正：已有 %s，跳过" % os.path.basename(out))
        return True
    csv = os.path.join(ctx["run_dir"], "F指标_%s.csv" % ctx["seg"])
    cmd = [PY_CPU, os.path.join(HERE, "hum40_batch_f.py"), "--only", str(vid),
           "--csv", csv, "--pnp", ctx["pnp_file"]]
    rc, txt = run(cmd, timeout=1800, cwd=ROOT)
    tail = "\n".join(txt.strip().splitlines()[-4:])
    print("  落地修正：rc=%d %s" % (rc, tail))
    return rc == 0 and os.path.exists(out)


def stage_body(ctx):
    """人体 3D（H）。--one 是子串匹配 F_hum40_*.npz；CSV 写进 run 目录。"""
    out = os.path.join(DATA, "_wb_040", "npz", "H_hum40_%s.npz" % ctx["seg"])
    if os.path.exists(out) and not ctx["force"]:
        print("  人体3D：已有 %s，跳过" % os.path.basename(out))
        return True
    csv = os.path.join(ctx["run_dir"], "H指标_%s.csv" % ctx["seg"])
    cmd = [PY_CPU, os.path.join(HERE, "hum40_batch_h.py"), "--one", ctx["seg"],
           "--csv", csv, "--pnp", ctx["pnp_file"]]
    rc, txt = run(cmd, timeout=3600, cwd=ROOT)
    lines = [l for l in txt.strip().splitlines() if l.strip()]
    print("  人体3D：rc=%d %s" % (rc, " | ".join(lines[-3:])[:500]))
    if not os.path.exists(out):
        raise SystemExit("人体3D：没产出 %s\n%s" % (out, txt[-800:]))
    return True


def stage_hand(ctx):
    """手部：hum40_hamer prepare/upload/run/pull/attach，只对这一段（--only）。"""
    seg = ctx["seg"]
    script = os.path.join(HERE, "hum40_hamer.py")
    key = "H_hum40_" + seg
    hand_out = os.path.join(DATA, "_wb_040", "hands", "hand_%s.npz" % key)
    if os.path.exists(hand_out) and not ctx["force"]:
        print("  手部：已有 %s，跳过" % os.path.basename(hand_out))
        return True
    rc, txt = run([PY_GPU, script, "--prepare", "--only", key], timeout=1800, cwd=ROOT)
    print("  手部 prepare：rc=%d %s" % (rc, "\n".join(txt.strip().splitlines()[-2:])[:400]))
    rc, txt = run([PY_GPU, script, "--upload", "--only", key], timeout=900, cwd=ROOT, retries=2)
    if rc != 0:
        raise SystemExit("手部 upload 失败：%s" % txt[-400:])
    # 先（重）起 ks2 tmux：先删掉该段的旧结果，否则 runner 会当"已有结果，跳过"
    # 且日志最后一行只有 ALL_DONE（不打段名）。所以直接判「ks2 上该段结果文件在不在」更稳。
    rres = "%s/hamer_out/hamer_%s.npz" % (R_HAMER, key)
    ssh("rm -f %s" % rres)
    rc, txt = run([PY_GPU, script, "--run", "--only", key], cwd=ROOT)
    print("  手部 run：ks2 tmux 已启动，等结果…")
    t0 = time.time()
    while True:
        time.sleep(15)
        rc, out = ssh("ls -la %s 2>/dev/null | wc -l; tail -c 400 %s/hamer_run.log | tr '\\r' '\\n' | tail -2"
                      % (rres, R_HAMER))
        if out.strip().splitlines()[:1] and out.strip().splitlines()[0].strip() == "1":
            break
        if "CRASH" in out or "Traceback" in out:
            raise SystemExit("手部：ks2 推理失败\n%s" % out[-500:])
        if time.time() - t0 > 3600:
            raise SystemExit("手部：等 ks2 推理超时（看 %s/hamer_run.log）" % R_HAMER)
    rc, txt = run([PY_GPU, script, "--pull", "--only", key], timeout=600, cwd=ROOT)
    print("  手部 pull：rc=%d %s" % (rc, txt.strip().splitlines()[-1:]))
    rc, txt = run([PY_GPU, script, "--attach", "--only", key], timeout=900, cwd=ROOT)
    lines = txt.strip().splitlines()
    print("  手部 attach：rc=%d %s" % (rc, " | ".join(lines[-2:])[:400]))
    if not os.path.exists(hand_out):
        raise SystemExit("手部：没产出 %s\n%s" % (hand_out, txt[-600:]))
    return True


def _py_for_stage(group):
    """hand43 / racket / prep / mesh 用 GPU 环境（numpy 2.2.6）；其余 CPU。"""
    return PY_GPU if group == "gpu" else PY_CPU


def stage_hand3d(ctx):
    key = "H_hum40_" + ctx["seg"]
    out = os.path.join(DATA, "_claude_手部诊断", "out", "hand43_%s.npz" % key)
    if os.path.exists(out) and not ctx["force"]:
        print("  手部跟踪：已有 %s，跳过" % os.path.basename(out))
        return True
    rc, txt = run([PY_GPU, os.path.join(HERE, "hand43_track.py"), "--one", key], timeout=3600, cwd=ROOT)
    print("  手部跟踪：rc=%d %s" % (rc, " | ".join(txt.strip().splitlines()[-2:])[:400]))
    if not os.path.exists(out):
        raise SystemExit("手部跟踪：没产出 %s\n%s" % (out, txt[-600:]))
    return True


def stage_racket(ctx):
    key = "H_hum40_" + ctx["seg"]
    out = os.path.join(DATA, "_wb_040", "rack", "%s.npz" % key)
    if os.path.exists(out) and not ctx["force"]:
        print("  球拍：已有 %s，跳过" % os.path.basename(out))
        return True
    rc, txt = run([PY_GPU, os.path.join(HERE, "racket45_grip.py"), "--only", key], timeout=3600, cwd=ROOT)
    lines = txt.strip().splitlines()
    print("  球拍（锁拍）：rc=%d %s" % (rc, " | ".join(lines[-2:])[:400]))
    rc2, txt2 = run([PY_GPU, os.path.join(HERE, "hum40_racket45_prep.py"), "--only", key],
                    timeout=600, cwd=ROOT)
    print("  球拍（模板）：rc=%d %s" % (rc2, " | ".join(txt2.strip().splitlines()[-2:])[:300]))
    if not os.path.exists(out):
        raise SystemExit("球拍：没产出 %s\n%s" % (out, txt[-400:] + txt2[-400:]))
    return True


def stage_mesh(ctx):
    key = "H_hum40_" + ctx["seg"]
    out_h43 = os.path.join(DATA, "_wb_040", "h43", "%s.npz" % key)
    out_mesh = os.path.join(DATA, "_wb_040", "hands", "mesh_%s.npz" % key)
    if os.path.exists(out_mesh) and os.path.exists(out_h43) and not ctx["force"]:
        print("  网格：已有 %s，跳过" % os.path.basename(out_mesh))
        return True
    rc, txt = run([PY_GPU, os.path.join(HERE, "hum40_hand43_prep.py"), "--only", key],
                  timeout=900, cwd=ROOT)
    print("  网格（紧凑包 h43）：rc=%d %s" % (rc, " | ".join(txt.strip().splitlines()[-2:])[:300]))
    mx = os.path.join(HERE, "hum40_mesh_export.py")
    rc, txt = run([PY_GPU, mx, "--pick", "--only", key], timeout=300, cwd=ROOT)
    print("  网格 pick：rc=%d %s" % (rc, " | ".join(txt.strip().splitlines()[-2:])[:300]))
    rc, txt = run([PY_GPU, mx, "--server", "--only", key], timeout=1200, cwd=ROOT,
                  retries=3, retry_on=("服务器导出失败", "Connection timed out"))
    print("  网格 server：rc=%d %s" % (rc, " | ".join(txt.strip().splitlines()[-2:])[:300]))
    if rc != 0:
        raise SystemExit("网格：ks2 导出失败\n%s" % txt[-600:])
    for k in range(2):
        rc, txt = run([PY_GPU, mx, "--align", "--only", key], timeout=600, cwd=ROOT)
        print("  网格 align：rc=%d %s" % (rc, " | ".join(txt.strip().splitlines()[-2:])[:300]))
        if os.path.exists(out_mesh):
            break
        meshraw = os.path.join(DATA, "_wb_040", "hands", "meshraw_%s.npz" % key)
        if not os.path.exists(meshraw):
            print("  网格 align：没产出且拉回来的 meshraw 不在，重跑 server")
            rc, txt = run([PY_GPU, mx, "--server", "--only", key], timeout=1200, cwd=ROOT)
    if not os.path.exists(out_mesh):
        raise SystemExit("网格：没产出 %s" % out_mesh)
    return True


def stage_wrist(ctx):
    key = "H_hum40_" + ctx["seg"]
    import numpy as np
    hp = os.path.join(DATA, "_wb_040", "npz", "%s.npz" % key)
    if not ctx["force"] and os.path.exists(hp):
        st = json.loads(str(np.load(hp, allow_pickle=True)["settings"]))
        if "W" in st:
            print("  腕角：已有 settings['W']，跳过")
            return True
    rc, txt = run([PY_CPU, os.path.join(HERE, "hum40_wrist_metrics.py"), "--only", key],
                  timeout=600, cwd=ROOT)
    print("  腕角：rc=%d %s" % (rc, " | ".join(txt.strip().splitlines()[-2:])[:400]))
    st = json.loads(str(np.load(hp, allow_pickle=True)["settings"]))
    return "W" in st


CLIP_FPS = 30.0   # 页面/骨架统一时间轴：片段第 k 帧 = 骨架第 k 帧（item.fps=30）


def _clip_meta(path):
    """ffprobe 片段：返回 (fps, nb_frames, duration) 或 None。"""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=r_frame_rate,nb_frames,duration", "-of", "default=nw=1", path],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    except Exception:
        return None
    d = {}
    for line in r.stdout.decode("utf-8", "replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip()
    try:
        num, den = (d.get("r_frame_rate", "0/1").split("/") + ["1"])[:2]
        fps = float(num) / float(den or 1)
    except Exception:
        fps = 0.0
    try:
        nb = int(d.get("nb_frames", "-1"))
    except Exception:
        nb = -1
    try:
        dur = float(d.get("duration", "0"))
    except Exception:
        dur = 0.0
    return dict(fps=fps, nb=nb, dur=dur)


def _clip_expect(seg, start, end):
    """该段实际有骨架的帧区间 (first_frame, n_frames)：以 npz 的 frames 为准（截断段只切前 n 帧）。"""
    import numpy as np
    for p in (os.path.join(DATA, "_wb_040", "npz", "H_hum40_%s.npz" % seg),
              os.path.join(DATA, "_wb_032", "npz", "v1_hum32_%s.npz" % seg)):
        if os.path.exists(p):
            try:
                d = np.load(p, allow_pickle=True)
                if "frames" in d.files:
                    fr = np.asarray(d["frames"])
                    if len(fr):
                        return int(fr[0]), int(len(fr))
            except Exception:
                pass
    return int(start), int(end) - int(start) + 1


def _cut_clip_frames(src, f0, n, out, width=620):
    """按源帧号逐帧切 f0 .. f0+n-1，固定按 30fps 编码（cv2 顺序 grab + rawvideo 管道喂 ffmpeg）。

    不能用 ffmpeg -ss/-t 按时间切：输出会沿用源视频帧率（60/50/25/24…），
    页面按 item.fps=30 找视频 → 60fps 源骨架只走一半视频就完了（像慢动作）、25fps 源骨架先跑完。
    2026-12-23 用户报「v179 等 3D/2D 骨架像慢动作、不同步」就是这个问题。
    """
    import cv2
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError("打不开源视频 %s" % src)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    h = int(round(H * width / float(W) / 2.0)) * 2
    for _ in range(f0):
        if not cap.grab():
            break
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", "%dx%d" % (width, h), "-r", str(int(CLIP_FPS)), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    got = 0
    for _ in range(n):
        ok, im = cap.read()
        if not ok:
            break
        if im.shape[1] != width or im.shape[0] != h:
            im = cv2.resize(im, (width, h), interpolation=cv2.INTER_AREA)
        p.stdin.write(im.tobytes())
        got += 1
    cap.release()
    p.stdin.close()
    err = p.stderr.read().decode("utf-8", "replace")
    rc = p.wait()
    return got, rc, err


def stage_clip(ctx):
    vid, seg = ctx["video"], ctx["seg"]
    out = os.path.join(DATA, "_wb_032", "clips", "web", "%s.mp4" % seg)
    f0, n_exp = _clip_expect(seg, ctx["start"], ctx["end"])
    if os.path.exists(out) and not ctx["force"]:
        m = _clip_meta(out)
        if m and abs(m["fps"] - CLIP_FPS) < 0.05 and m["nb"] == n_exp:
            print("  片段视频：已有 %s（30fps，%d 帧，与骨架一致），跳过" % (os.path.basename(out), m["nb"]))
            return True
        print("  片段视频：已有 %s 与骨架不同步（%s），重切" % (
            os.path.basename(out), "无 ffprobe" if not m else "fps=%.2f 帧=%d，应为 30fps/%d 帧" % (m["fps"], m["nb"], n_exp)))
    row = ctx["row"]
    src = row["stored_path"]
    if os.path.exists(src):
        tmp_out = out + ".tmp.mp4"
        try:
            got, rc, err = _cut_clip_frames(src, f0, n_exp, tmp_out)
        except Exception as e:
            got, rc, err = 0, 1, str(e)
        m = _clip_meta(tmp_out) if rc == 0 else None
        ok = rc == 0 and m and m["nb"] == n_exp and abs(m["fps"] - CLIP_FPS) < 0.05
        print("  片段视频：逐帧切 %d 帧 @30fps rc=%d got=%d %s" % (
            n_exp, rc, got, "" if ok else (err or "")[-200:]))
        if ok:
            os.replace(tmp_out, out)
            return True
        try:
            os.remove(tmp_out)
        except OSError:
            pass
    else:
        print("  片段视频：源视频不在本机（%s），做不了逐帧切" % src)
    # 本机没有源视频（数据在 ks2）→ 用 /edge 抽帧图里属于该段的帧做 1 秒静帧片段
    note = _still_clip(ctx, out)
    print("  片段视频：逐帧切失败，%s" % note)
    return os.path.exists(out)


def _still_clip(ctx, out):
    """源视频不在本机时的兜底：/edge 抽帧图（960 宽）做 620 宽 1 秒 mp4。"""
    import cv2
    man = os.path.join(DATA, "_wb_048", "frames_manifest.json")
    if not os.path.exists(man):
        return "没有 frames_manifest，做不了静帧"
    mm = json.load(open(man, encoding="utf-8"))
    cands = [f for f in mm.get("frames", []) if int(f.get("video_id", -1)) == ctx["video"]
             and ctx["start"] <= int(f.get("frame_no", -1)) <= ctx["end"]]
    if not cands:
        return "段内没有抽帧图"
    cands.sort(key=lambda f: abs(int(f["frame_no"]) - ctx["start"]))
    fp = os.path.join(DATA, "_wb_048", cands[0].get("img", ""))
    if not os.path.exists(fp):
        return "抽帧图 %s 不存在" % fp
    im = cv2.imread(fp)
    if im is None:
        return "抽帧图读不了"
    h, w = im.shape[:2]
    if w > 620:
        im = cv2.resize(im, (620, int(round(h * 620.0 / w))), interpolation=cv2.INTER_AREA)
    tmp = out + ".jpg"
    cv2.imwrite(tmp, im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    rc, txt = run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-t", "1", "-i", tmp,
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", "-vf", "scale=620:-2", out], timeout=120, cwd=ROOT)
    try:
        os.remove(tmp)
    except OSError:
        pass
    return "用静帧 %s 做了 1 秒片段（rc=%d）" % (cands[0]["frame_id"], rc)


def stage_page(ctx):
    """并入服务器核对台 p032：load_item + metrics + 视频 base64 → patch json → ks2_page_add_items.py。"""
    import base64
    import numpy as np
    from hum40_view import load_item
    import hum32_metrics as M
    key = "H_hum40_" + ctx["seg"]
    npz = os.path.join(DATA, "_wb_040", "npz", "%s.npz" % key)
    hands = os.path.join(DATA, "_wb_040", "hands")
    vid_path = os.path.join(DATA, "_wb_032", "clips", "web", "%s.mp4" % ctx["seg"])
    it = load_item(npz, hands)
    try:
        it["metrics"] = M.compute(npz)
    except Exception:
        it["metrics"] = {}
    # 守规自检（AGENTS 6.13）
    miss = []
    if not (it.get("hand") and (it.get("hand") or {}).get("mesh")):
        miss.append("hand/mesh")
    if not it.get("h43"):
        miss.append("h43")
    if not it.get("rack"):
        miss.append("rack")
    if not it.get("wrist"):
        miss.append("wrist")
    if not it.get("kp"):
        miss.append("kp2d")
    if not os.path.exists(vid_path):
        miss.append("视频")
    if miss:
        raise SystemExit("上核对台：守规自检不过，缺 %s（先补跑对应阶段）" % miss)
    vkey = "%s_%s_%s" % (it["video_id"], it["start"], it["end"])
    # --force 时先用 replace 原位替换；但条目还没在页上时 replace 贴不到也不新增（2026-12-22 踩过：
    # 17 段新条目 --force 全部「原位替换 0 条」且没加进去）→ 先查在不在页上，不在就按追加提交。
    replace = bool(ctx["force"])
    if replace:
        rc0, out0 = ssh("grep -c 'H_hum40_%s' '%s' 2>/dev/null || true" % (ctx["seg"], R_PAGE))
        if "0" == (out0.strip().splitlines()[-1].strip() if out0.strip() else ""):
            replace = False
    patch = {"items": [it], "videos": {vkey: base64.b64encode(open(vid_path, "rb").read()).decode("ascii")},
             "replace": replace}
    pj = os.path.join(ctx["run_dir"], "page_%s.json" % ctx["seg"])
    s = json.dumps(patch, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    open(pj, "w", encoding="utf-8").write(s)
    remote = "/tmp/%s_%s.json" % (ctx["tag"], ctx["seg"])
    rc, out = scp_to(pj, remote)
    if rc != 0:
        print("  上核对台：传 patch 失败 rc=%d（重试一次）" % rc)
        rc, out = scp_to(pj, remote)
        if rc != 0:
            return False
    rc, out = ssh("cd %s && /root/miniconda3/bin/python ks2_page_add_items.py --patch %s 2>&1 | tail -8"
                  % (R_HUB, remote), timeout=300)
    print("  上核对台：rc=%d\n%s" % (rc, out.strip()))
    if rc != 0:
        return False
    # 追加模式下同名已存在会跳过；把实际结果落到 state
    ctx["page_key"] = vkey
    # 成功判定：守规自检通过 + 没有「异常」；不再依赖具体措辞（原位替换 0 条时 rc 也是 0）
    return ("守规自检：全部通过" in out) and ("异常" not in out or "异常 0" in out) and ("跳过已存在 0" in out or "新增条目 1" in out or "原位替换 1" in out or "全部已存在" in out)


# ---------------------------------------------------------------- 批量模式
def _video_row(video_id):
    row = db_row(video_id)
    if row is None:
        raise SystemExit("平台库里没有 video_id=%d" % video_id)
    sk = row.get("session_key") or ("v%d" % video_id)
    return row, sk


def _state_for(seg):
    run_dir = os.path.join(DATA, "_wb_040", "_h_model", seg)
    os.makedirs(run_dir, exist_ok=True)
    sp = os.path.join(run_dir, "state.json")
    st = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else {"steps": {}}
    return run_dir, sp, st


def _mk_ctx(video, start, end, track, sess_key, force, row):
    seg = "v%d_%d_%d" % (video, start, end)
    run_dir, state_path, state = _state_for(seg)
    def _write(text):
        p = os.path.join(run_dir, "_tmp_%d.txt" % int(time.time() * 1000))
        open(p, "w", encoding="utf-8").write(text)
        return p
    ctx = dict(video=video, start=start, end=end, track=track, seg=seg,
               session_key=sess_key, row=row, run_dir=run_dir, force=force,
               tag="hm_%s" % seg, pnp=None, pnp_file=None, _write=_write)
    return ctx, state_path, state


_MASTER_CACHE = {}


def _get_master():
    if "m" not in _MASTER_CACHE:
        print("  [pnp] 构建 master 标定表（全量 /edge + table_calib，约 2 分钟，只做一次）…")
        _MASTER_CACHE["m"] = build_pnp_master()
    return _MASTER_CACHE["m"]


def _load_pnp_if_needed(ctx):
    """批量下 ground/body 需要 pnp_full：没有就现生成一份（合并各 run + master）。
    master 只建一次（build_pnp_master 会把 ~140 段 /edge 拖线全解一遍，很贵）。"""
    if ctx.get("pnp_file") and os.path.exists(ctx["pnp_file"]):
        return
    seg = ctx["seg"]
    full_path = os.path.join(ctx["run_dir"], "pnp_full.json")
    if os.path.exists(full_path):
        ctx["pnp_file"] = full_path
        return
    master = _get_master()
    json.dump(master, open(full_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ctx["pnp_file"] = full_path


def _ledger_path():
    return os.path.join(DATA, "_wb_040", "_h_model", "_ledger.json")


def ledger_load():
    p = _ledger_path()
    if os.path.exists(p):
        try:
            return json.load(open(p, encoding="utf-8"))
        except Exception:
            pass
    return {"segments": {}}


def ledger_update(seg, **kw):
    d = ledger_load()
    e = d["segments"].setdefault(seg, {})
    e.update(kw)
    e["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(_ledger_path()), exist_ok=True)
    json.dump(d, open(_ledger_path(), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def _batch_list(args, stage_hint):
    """--batch 清单 → [dict(video, session_key, h, track, start, end, seg)]。
    支持三种来源：
      --batch file.json   {"items":{"151":{"track":0,"start":512,"end":704}, ...}} 或
                          {"clips":[{"video_id":"151","target_track":0,...}]} 或 [{"video":151,...}]
      --batch file.txt    每行 "video" 或 "video,track,start,end"（缺的自动选）
      --all-missing       从 _H补齐清单_163.csv 里未做 H 的段（无 H npz）自动选
    """
    items = []
    if args.batch:
        if args.batch.lower().endswith(".json"):
            d = json.load(open(args.batch, encoding="utf-8"))
            if isinstance(d, dict) and "clips" in d:
                for c in d["clips"]:
                    items.append(dict(video=int(c["video_id"]), session_key=c.get("session_key", ""),
                                      track=c.get("target_track"), start=c.get("start_frame"),
                                      end=c.get("end_frame")))
            elif isinstance(d, list):
                items = [dict(video=int(x["video"]), session_key=x.get("session_key", ""),
                              track=x.get("track"), start=x.get("start"), end=x.get("end"),
                              h=x.get("h")) for x in d]
            else:
                for k2, v2 in (d.get("items") or {}).items():
                    items.append(dict(video=int(k2), session_key=v2.get("session_key", ""),
                                      track=v2.get("track"), start=v2.get("start"),
                                      end=v2.get("end"), h=v2.get("h")))
        else:
            for line in open(args.batch, encoding="utf-8"):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [x.strip() for x in line.replace("\t", ",").split(",")]
                it = dict(video=int(parts[0]), session_key="", track=None, start=None, end=None)
                if len(parts) >= 4 and parts[1] != "":
                    it.update(track=int(parts[1]), start=int(parts[2]), end=int(parts[3]))
                items.append(it)
    elif args.all_missing:
        csvp = os.path.join(DATA, "_H补齐清单_163.csv")
        rows = list(__import__("csv").DictReader(open(csvp, encoding="utf-8-sig")))
        import glob as _g
        for r in rows:
            v = int(r["video_id"])
            if _g.glob(os.path.join(DATA, "_wb_040", "npz", "H_hum40_v%d_*.npz" % v)):
                continue
            items.append(dict(video=v, session_key=r.get("session_key", ""), track=None,
                              start=None, end=None))
    for it in items:
        row, sk = _video_row(it["video"])
        it["session_key"] = it.get("session_key") or sk
        if not it.get("h"):
            it["h"] = int(row.get("height") or 540)
        if it.get("track") is not None and it.get("start") is not None and it.get("end") is not None:
            it["seg"] = "v%d_%d_%d" % (it["video"], it["start"], it["end"])
        if it.get("seg") and it.get("track") is None:
            m2 = os.path.join(DATA, "_wb_032", "npz", "v1_hum32_%s.npz" % it["seg"])
            if os.path.exists(m2):
                try:
                    import numpy as np
                    it["track"] = int(np.load(m2, allow_pickle=True)["track_id"])
                except Exception:
                    pass
    return items


def run_batch(items, stages, force=False, dry=False, jobs=1):
    """批量：一条命令跑完多段。顺序是阶段优先而非段优先，让一次性开销摊开：
    1) 先给所有缺 track/窗口的段选段（一次 ks2 调用）；
    2) 标定：逐段 stage_calib（写各自 pnp.json）→ 合成 master 表上传 ks2 一次；
    3) 动作轨迹：一批 person_map 一次 ks2 启动（一次载模型，省 90s/段）；
    4) F：合集一次 `--only`；H：逐段 `--one`（每段独立进程省内存）；
    5) 手部：全部 prepare --only 打一个 tar → 一次 upload（不解包旧的）→ 一次 tmux run → 一次 pull → attach --only；
    6) hand3d/racket/mesh/wrist/clip/page：逐段（阶段函数已有跳过/重试）；
    7) 全程写 _ledger.json 台账；失败的段落 reason，不阻塞其它段。
    """
    todo = list(items)
    # 1) 选段
    need_sel = [it for it in todo if not it.get("seg")]
    if need_sel:
        print("== 选段（%d 段）==" % len(need_sel))
        for it in need_sel:
            row, sk = _video_row(it["video"])
            it["session_key"] = sk
            it["h"] = int(row.get("height") or it.get("h") or 540)
        clips, failed = select_videos(need_sel, tag="batch%d" % int(time.time()))
        for it in need_sel:
            c = clips.get(str(it["video"]))
            if c is None:
                it["fail"] = "选段失败: " + failed.get(str(it["video"]), "无结果")
                print("  v%d 选段失败：%s" % (it["video"], it["fail"]))
                continue
            it.update(track=int(c["target_track"]), start=int(c["start_frame"]),
                      end=int(c["end_frame"]), seg="v%d_%d_%d" % (it["video"], c["start_frame"], c["end_frame"]),
                      sel_note=c.get("note", ""), tier=c.get("tier"))
            print("  v%d → track %d %d-%d（%s）" % (it["video"], it["track"], it["start"], it["end"], c.get("note", "")))
    ok_items = [it for it in todo if it.get("seg") and not it.get("fail")]
    for it in todo:
        if it.get("fail"):
            ledger_update("v%d" % it["video"], ok=False, fail=it["fail"])

    def _ctx_for(it):
        row, sk = _video_row(it["video"])
        ctx, sp, st = _mk_ctx(it["video"], it["start"], it["end"], it["track"], sk, force, row)
        return ctx, sp, st

    # 2) 标定
    if "calib" in stages:
        print("== 标定 ==")
        for it in ok_items:
            ctx, sp, st = _ctx_for(it)
            try:
                if not dry:
                    stage_calib(ctx)
                    st["steps"]["calib"] = {"ok": True, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
                    json.dump(st, open(sp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                it["calib_ok"] = True
            except SystemExit as e:
                it["calib_ok"] = False; it["calib_err"] = str(e)[:200]
                print("  ✗ v%d 标定：%s" % (it["video"], str(e)[:160]))
                ledger_update(it["seg"], ok=False, fail="calib: " + str(e)[:200])

    # 3) 动作轨迹（一次 ks2 启动；已有 M2 npz 的段跳过）
    if "motion" in stages:
        need_m = []
        for it in ok_items:
            m2p = os.path.join(DATA, "_wb_032", "npz", "v1_hum32_%s.npz" % it["seg"])
            if os.path.exists(m2p) and not force:
                print("  v%d 动作轨迹已有，跳过" % it["video"]); it["m2_ok"] = True
            else:
                need_m.append(it)
        print("== 动作轨迹（一次启动 %d 段）==" % len(need_m))
        # 标定 master 表（calib 刚写的 pnp.json 已并入）
        master = _get_master() if not dry else {}
        # 让每段 pnp_full 就绪（ground 需要）
        for it in ok_items:
            ctx, sp, st = _ctx_for(it)
            if not dry:
                try:
                    _load_pnp_if_needed(ctx)
                except Exception:
                    pass
        pm = {"clips": [{
            "video_id": str(it["video"]), "session_key": it["session_key"],
            "start_frame": it["start"], "end_frame": it["end"], "n_anchor": 0,
            "votes": {str(it["track"]): 1}, "weighted": {str(it["track"]): 1.0},
            "target_track": it["track"], "confidence": "ok",
            "note": "h_model --batch：自动选段" if it.get("sel_note") else "h_model --batch：指定"}
            for it in need_m]}
        if not need_m:
            print("  动作轨迹：全部已有，跳过")
        elif dry:
            print("  [dry] 将由 ks2 hum32_batch 一次跑 %d 段" % len(need_m))
        else:
            tag = "hm_batch%d" % int(time.time())
            rdir = "/tmp/%s" % tag
            tmp = os.path.join(DATA, "_wb_048", "_batch_pm_%s.json" % tag)
            os.makedirs(os.path.dirname(tmp), exist_ok=True)
            open(tmp, "w", encoding="utf-8").write(json.dumps(pm, ensure_ascii=False))
            rc, out = ssh("mkdir -p %s && cat > %s/pm.json && echo ok" % (rdir, rdir), stdin_path=tmp)
            if rc != 0 or "ok" not in out:
                raise SystemExit("批量动作轨迹：上传 person_map 失败 %s" % out[-300:])
            pnp_remote = "%s/session_pnp_hmodel_batch.json" % R_HUM32
            tmp_master = os.path.join(DATA, "_wb_048", "_batch_master_%s.json" % tag)
            json.dump(master, open(tmp_master, "w", encoding="utf-8"), ensure_ascii=False)
            scp_to(tmp_master, pnp_remote)
            # 把这些段的场次都补进 master 后上传（上面 build_pnp_master 只含已有 pnp 的段）
            log = "/gemini/code/zoo/hum32/out/%s.log" % tag
            cmd = ("cd %s && setsid nohup /gemini/code/envs/hum32_gvhmr/bin/python -u hum32_batch.py "
                   "--person-map %s/pm.json --pnp %s --tag %s > %s 2>&1 < /dev/null & echo started"
                   % (R_HUM32, rdir, pnp_remote, tag, log))
            rc, out = ssh(cmd)
            if "started" not in out:
                raise SystemExit("批量动作轨迹：启动失败 %s" % out[-300:])
            print("  已启动 ks2 tag=%s，等完成（%d 段，约 %.0f 分钟）…" % (
                tag, len(need_m), len(need_m) * 1.5))
            t0 = time.time()
            while True:
                time.sleep(30)
                rc, tail = ssh("tail -c 800 %s | tr '\r' '\n' | tail -3" % log)
                if "完成" in tail and "摘要" in tail:
                    print("  " + tail.strip().splitlines()[-1]); break
                if "Traceback" in tail or ("失败" in tail and "完成 0" in tail):
                    raise SystemExit("批量动作轨迹失败\n%s" % tail[-600:])
                if time.time() - t0 > 7200:
                    raise SystemExit("批量动作轨迹：等超时（2 小时），看 ks2 %s" % log)
            tgz = "/tmp/%s.tgz" % tag
            ssh("cd /gemini/code/zoo/hum32/out/batch/%s && tar czf %s */hum32_*.npz" % (tag, tgz))
            local_tgz = os.path.join(DATA, "_wb_048", "_batch_m2_%s.tgz" % tag)
            scp_from(tgz, local_tgz)
            import tarfile, shutil
            xd = os.path.join(DATA, "_wb_048", "_batch_m2_%s" % tag)
            os.makedirs(xd, exist_ok=True)
            with tarfile.open(local_tgz) as tf:
                tf.extractall(xd)
            got = 0
            for root, _, fs in os.walk(xd):
                for f in fs:
                    if f.startswith("hum32_") and f.endswith(".npz"):
                        segn = f[len("hum32_"):-4]
                        shutil.copy2(os.path.join(root, f),
                                     os.path.join(DATA, "_wb_032", "npz", "v1_hum32_%s.npz" % segn))
                        got += 1
            print("  动作轨迹：拉回 %d/%d 段 → _wb_032/npz/v1_hum32_*.npz" % (got, len(need_m)))

    # 4) F 合集一次 + H 逐段
    if "ground" in stages:
        print("== 落地修正 F（合集一次）==")
        for it in ok_items:
            if (not force) and os.path.exists(os.path.join(DATA, "_wb_040", "npz", "F_hum40_%s.npz" % it["seg"])):
                print("  v%d 已有 F，跳过" % it["video"]); it["f_ok"] = True; continue
            if dry:
                continue
            ctx, sp, st = _ctx_for(it)
            try:
                _load_pnp_if_needed(ctx)
            except Exception as e:
                it["f_ok"] = False; it["fail"] = "pnp: %s" % str(e)[:120]; print("  ✗ v%d %s" % (it["video"], it["fail"])); continue
        need_f = [it for it in ok_items if not dry and not it.get("f_ok") and not it.get("fail")]
        if need_f:
            # 一次 --only 全合集（hum40_batch_f 的 --only 是 video_id 逗号集合）
            ids = ",".join(str(it["video"]) for it in need_f)
            pnp_tmp = os.path.join(DATA, "_wb_048", "_batch_pnp_f.json")
            master = _get_master()
            json.dump(master, open(pnp_tmp, "w", encoding="utf-8"), ensure_ascii=False)
            csv = os.path.join(DATA, "_wb_048", "_batch_F指标.csv")
            rc, txt = run([PY_CPU, os.path.join(HERE, "hum40_batch_f.py"), "--only", ids,
                           "--csv", csv, "--pnp", pnp_tmp], timeout=3600, cwd=ROOT, retries=2)
            print("  落地修正：rc=%d %s" % (rc, " | ".join(txt.strip().splitlines()[-3:])[:300]))
            for it in need_f:
                it["f_ok"] = os.path.exists(os.path.join(DATA, "_wb_040", "npz", "F_hum40_%s.npz" % it["seg"]))
                if not it["f_ok"]:
                    it["fail"] = "F 没产出"; ledger_update(it["seg"], ok=False, fail="F 没产出")
    if "body" in stages:
        print("== 人体3D H（逐段）==")
        for it in ok_items:
            if it.get("fail"):
                continue
            out = os.path.join(DATA, "_wb_040", "npz", "H_hum40_%s.npz" % it["seg"])
            if os.path.exists(out) and not force:
                print("  v%d 已有 H，跳过" % it["video"]); it["h_ok"] = True; continue
            if dry:
                continue
            ctx, sp, st = _ctx_for(it)
            try:
                _load_pnp_if_needed(ctx)
                ok = stage_body(ctx)
                it["h_ok"] = bool(ok)
                st["steps"]["body"] = {"ok": bool(ok), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
                json.dump(st, open(sp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            except SystemExit as e:
                it["h_ok"] = False; it["fail"] = "H: " + str(e)[:160]
                print("  ✗ v%d 人体3D：%s" % (it["video"], str(e)[:160]))
                ledger_update(it["seg"], ok=False, fail=str(e)[:200])

    # 5) 手部批量（prepare → 一个 tar → 一次 upload/run/pull → attach）
    if "hand" in stages:
        print("== 手部（批量）==")
        need_h = [it for it in ok_items if not it.get("fail") and
                  (force or not os.path.exists(os.path.join(DATA, "_wb_040", "hands", "hand_H_hum40_%s.npz" % it["seg"])))]
        for it in ok_items:
            if not it.get("fail") and it not in need_h:
                it["hand_ok"] = True
        if need_h and not dry:
            keys = ",".join("H_hum40_" + it["seg"] for it in need_h)
            rc, txt = run([PY_GPU, os.path.join(HERE, "hum40_hamer.py"), "--prepare", "--only", keys],
                          timeout=3600, cwd=ROOT, retries=1)
            print("  手部 prepare：rc=%d %s" % (rc, "\n".join(txt.strip().splitlines()[-2:])[:300]))
            # 删掉 ks2 上这些段的旧结果（force 时）
            rs = " ".join("%s/hamer_out/hamer_H_hum40_%s.npz" % (R_HAMER, it["seg"]) for it in need_h)
            ssh("rm -f %s" % rs)
            rc, txt = run([PY_GPU, os.path.join(HERE, "hum40_hamer.py"), "--upload", "--only", keys],
                          timeout=900, cwd=ROOT, retries=2)
            print("  手部 upload：rc=%d %s" % (rc, txt.strip().splitlines()[-1:]))
            rc, txt = run([PY_GPU, os.path.join(HERE, "hum40_hamer.py"), "--run"], cwd=ROOT)
            print("  手部 run：ks2 tmux 已启动，等结果（%d 段）…" % len(need_h))
            t0 = time.time()
            while True:
                time.sleep(20)
                rc, out = ssh("ls %s/hamer_out/hamer_H_hum40_*.npz 2>/dev/null | wc -l; "
                              "tail -c 400 %s/hamer_run.log | tr '\r' '\n' | tail -2" % (R_HAMER, R_HAMER))
                lines = out.strip().splitlines()
                if lines and ("ALL_DONE" in out or "CRASH" in out or "Traceback" in out):
                    break
                if time.time() - t0 > 7200:
                    raise SystemExit("手部：等 ks2 推理超时（看 %s/hamer_run.log）" % R_HAMER)
            print("  手部 run 结束：%s" % (lines[-1] if lines else ""))
            miss = []
            # pull（--only 用空格分隔的段名）→ 分几次 scp 也行；直接用 tar 拉更快
            tgz = "/tmp/ham_batch.tgz"
            lst = " ".join("hamer_H_hum40_%s.npz" % it["seg"] for it in need_h)
            rc, out = ssh("cd %s/hamer_out && tar czf %s %s 2>/dev/null; ls -la %s" % (R_HAMER, tgz, lst, tgz))
            local_tgz = os.path.join(DATA, "_wb_040", "_hamer_result", "_ham_batch.tgz")
            if scp_from(tgz, local_tgz):
                import tarfile
                with tarfile.open(local_tgz) as tf:
                    tf.extractall(os.path.join(DATA, "_wb_040", "_hamer_result"))
                os.remove(local_tgz)
            rc, txt = run([PY_GPU, os.path.join(HERE, "hum40_hamer.py"), "--attach", "--only", keys],
                          timeout=1800, cwd=ROOT, retries=1)
            print("  手部 attach：rc=%d %s" % (rc, " | ".join(txt.strip().splitlines()[-2:])[:300]))
            for it in need_h:
                it["hand_ok"] = os.path.exists(os.path.join(DATA, "_wb_040", "hands", "hand_H_hum40_%s.npz" % it["seg"]))
                if not it["hand_ok"]:
                    it["fail"] = "手部没产出"; ledger_update(it["seg"], ok=False, fail="手部没产出")

    # 6) 下游逐段
    downs = [s for s in ("hand3d", "racket", "mesh", "wrist", "clip", "page") if s in stages]
    if downs:
        print("== 下游 %s（逐段）==" % ",".join(downs))
        for it in ok_items:
            if it.get("fail"):
                continue
            ctx, sp, st = _ctx_for(it)
            ok_all = True
            for s in downs:
                if dry:
                    print("  [dry] v%d %s" % (it["video"], s)); continue
                print("→ v%d %s" % (it["video"], s))
                t0 = time.time()
                try:
                    ok = bool(FN[s](ctx))
                except SystemExit as e:
                    print("  ✗ v%d %s：%s" % (it["video"], s, str(e)[:200]))
                    st["steps"][s] = {"ok": False, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                      "sec": round(time.time() - t0, 1), "err": str(e)[:300]}
                    ok_all = False
                    it["fail"] = "%s: %s" % (s, str(e)[:160])
                    break
                st["steps"][s] = {"ok": ok, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "sec": round(time.time() - t0, 1)}
                json.dump(st, open(sp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                if not ok:
                    ok_all = False
                    it["fail"] = "%s 未通过" % s
                    break
            it["downstream_ok"] = ok_all
            ledger_update(it["seg"], ok=ok_all, fail=it.get("fail"), video=it["video"],
                          track=it.get("track"), tier=it.get("tier"),
                          steps={k: v.get("ok") for k, v in st["steps"].items()})

    # 7) 汇总
    good = [it for it in ok_items if not it.get("fail")]
    bad = [it for it in ok_items if it.get("fail")]
    print("\n批量完成：成功 %d / %d，失败 %d" % (len(good), len(ok_items), len(bad)))
    for it in bad:
        print("  ✗ v%d：%s" % (it["video"], it["fail"]))
    for it in ok_items:
        ledger_update(it["seg"], ok=not it.get("fail"), fail=it.get("fail"), video=it["video"],
                      track=it.get("track"), tier=it.get("tier"))
    return 0 if not bad else 1


FN = {"calib": stage_calib, "select": stage_select, "motion": stage_motion, "ground": stage_ground,
      "body": stage_body, "hand": stage_hand, "hand3d": stage_hand3d,
      "racket": stage_racket, "mesh": stage_mesh, "wrist": stage_wrist,
      "clip": stage_clip, "page": stage_page}


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="H 模型顶层入口：一段视频（或一批）→ H 模型（带手）+ 上服务器核对台")
    ap.add_argument("--video", type=int, default=None)
    ap.add_argument("--start", type=int, default=None, help="起始帧（源视频帧号）")
    ap.add_argument("--end", type=int, default=None, help="结束帧（含）")
    ap.add_argument("--track", type=int, default=None, help="选哪条人轨迹（已跑过动作轨迹的段自动读）")
    ap.add_argument("--session-key", default="", help="默认取平台库 videos.session_key")
    ap.add_argument("--stages", default="", help="逗号分隔，只跑这些阶段（默认全部；batch 模式默认含 select）")
    ap.add_argument("--force", action="store_true", help="重做已完成的阶段；页面上原位替换")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划")
    ap.add_argument("--batch", default="", help="批量清单：json（clips/items）或文本（每行 video[,track,start,end]）")
    ap.add_argument("--all-missing", action="store_true", help="批量：对 _H补齐清单_163.csv 里还没做 H 的段")
    ap.add_argument("--select", action="store_true", help="单段模式：不给 --start/--end/--track 时自动选段选人")
    a = ap.parse_args()

    if a.batch or a.all_missing:
        items = _batch_list(a, "batch")
        if not items:
            raise SystemExit("批量清单为空")
        stages = [x.strip() for x in a.stages.split(",") if x.strip()] or list(STAGES)
        unknown = [x for x in stages if x not in STAGES]
        if unknown:
            raise SystemExit("未知阶段：%s（可选：%s）" % (unknown, STAGES))
        print("H 模型批量：%d 段；阶段 %s%s" % (len(items), ",".join(stages), "（dry-run）" if a.dry_run else ""))
        return run_batch(items, stages, force=a.force, dry=a.dry_run)

    if a.video is None:
        raise SystemExit("要么给 --video（单段），要么给 --batch/--all-missing（批量）")
    if a.start is None or a.end is None:
        if not a.select:
            raise SystemExit("单段模式需要 --start/--end（或加 --select 自动选段）")
        row0 = db_row(a.video)
        if row0 is None:
            raise SystemExit("平台库里没有 video_id=%d" % a.video)
        hh = int(row0.get("height") or 540)
        clips, failed = select_videos([dict(video=a.video, session_key=a.session_key or row0.get("session_key") or "",
                                            h=hh)], tag="sel_v%d" % a.video)
        c = clips.get(str(a.video))
        if c is None:
            raise SystemExit("选段失败：%s" % failed.get(str(a.video), "无结果"))
        a.track = int(c["target_track"]); a.start = int(c["start_frame"]); a.end = int(c["end_frame"])
        if not a.session_key:
            a.session_key = row0.get("session_key") or ""
        print("选段：track %d，%d-%d（%s）" % (a.track, a.start, a.end, c.get("note", "")))

    row = db_row(a.video)
    if row is None:
        raise SystemExit("平台库里没有 video_id=%d" % a.video)
    seg = "v%d_%d_%d" % (a.video, a.start, a.end)
    run_dir = os.path.join(DATA, "_wb_040", "_h_model", seg)
    os.makedirs(run_dir, exist_ok=True)
    state_path = os.path.join(run_dir, "state.json")
    state = json.load(open(state_path, encoding="utf-8")) if os.path.exists(state_path) else {"steps": {}}
    sk = a.session_key or row.get("session_key") or ("v%d" % a.video)
    if a.track is None:
        m2 = os.path.join(DATA, "_wb_032", "npz", "v1_hum32_%s.npz" % seg)
        if os.path.exists(m2):
            try:
                import numpy as np
                a.track = int(np.load(m2, allow_pickle=True)["track_id"])
            except Exception:
                a.track = None
    stages = [s.strip() for s in a.stages.split(",") if s.strip()] or list(STAGES)
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit("未知阶段：%s（可选：%s）" % (unknown, STAGES))

    # 写临时文件的小助手
    def _write(text):
        p = os.path.join(run_dir, "_tmp_%d.txt" % int(time.time() * 1000))
        open(p, "w", encoding="utf-8").write(text)
        return p

    ctx = dict(video=a.video, start=a.start, end=a.end, track=a.track, seg=seg,
               session_key=sk, row=row, run_dir=run_dir, force=a.force, tag="hm_%s" % seg,
               pnp=None, pnp_file=None, _write=_write)

    print("H 模型：v%d %d-%d（%s）轨迹 %s；阶段 %s%s" % (
        a.video, a.start, a.end, sk, a.track, ",".join(stages), "（dry-run）" if a.dry_run else ""))
    fn = {"calib": stage_calib, "select": stage_select, "motion": stage_motion, "ground": stage_ground,
          "body": stage_body, "hand": stage_hand, "hand3d": stage_hand3d,
          "racket": stage_racket, "mesh": stage_mesh, "wrist": stage_wrist,
          "clip": stage_clip, "page": stage_page}
    ok_all = True
    for s in stages:
        # 前序阶段没跑的话，从 PnP/已有产物里补上下文
        if s in ("motion", "ground", "body") and not ctx.get("pnp_file"):
            try:
                stage_calib(ctx)
            except SystemExit as e:
                print("  [标定] %s" % e)
                ok_all = False
                break
        if s != "calib" and s in ("ground", "body", "motion") and a.track is None:
            raise SystemExit("需要 --track（还没有动作轨迹文件可读轨迹号）")
        if a.dry_run:
            done = state["steps"].get(s, {}).get("ok")
            print("  [计划] %-7s %s%s" % (s, STAGE_CN[s], "（上次已完成）" if done and not a.force else ""))
            continue
        print("→ %s（%s）" % (STAGE_CN[s], s))
        t0 = time.time()
        try:
            ok = bool(fn[s](ctx))
        except SystemExit as e:
            print("  ✗ %s" % e)
            state["steps"][s] = {"ok": False, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "sec": round(time.time() - t0, 1), "err": str(e)[:500]}
            ok_all = False
            break
        state["steps"][s] = {"ok": ok, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                             "sec": round(time.time() - t0, 1)}
        json.dump(state, open(state_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if not ok:
            ok_all = False
            print("  ✗ %s 未通过" % STAGE_CN[s])
            break
    if not a.dry_run:
        json.dump(state, open(state_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("完成%s：%s；状态 %s" % ("" if ok_all else "（有失败）", seg, state_path))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())