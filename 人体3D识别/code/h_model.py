#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H 模型 · 顶层入口（用户 2026-12-21 定：去掉中间模型名，整条流水线就叫「H 模型」）。

一条命令按顺序把一整段做成 H 模型并挂上服务器核对台 p032：

    python analysis/h_model.py --video 16 --start 1096 --end 1320 --track 0

阶段（按顺序；已完成的阶段自动跳过，--force 才重做；--stages 可只跑其中几步）：
    calib   标定     四角（session_pnp_ext → table_calib → /edge 拖线）→ 焦距/位姿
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

STAGES = ["calib", "motion", "ground", "body", "hand", "hand3d", "racket", "mesh", "wrist", "clip", "page"]
STAGE_CN = {"calib": "标定", "motion": "动作轨迹", "ground": "落地修正", "body": "人体3D",
            "hand": "手部", "hand3d": "手部跟踪", "racket": "球拍", "mesh": "网格",
            "wrist": "腕角", "clip": "片段视频", "page": "上核对台"}


# ---------------------------------------------------------------- 小工具
def run(cmd, timeout=None, cwd=None):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       timeout=timeout, cwd=cwd)
    return r.returncode, r.stdout.decode("utf-8", "replace")


def ssh(cmd, timeout=None, stdin_path=None):
    kw = {}
    f = None
    if stdin_path:
        f = open(stdin_path, "rb")
        kw["stdin"] = f
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=20", REMOTE, cmd],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, **kw)
    if f:
        f.close()
    txt = r.stdout.decode("utf-8", "replace")
    clean = "\n".join(l for l in txt.splitlines()
                      if not l.startswith("**") and "post-quantum" not in l
                      and "vulnerable to" not in l and "store now" not in l)
    return r.returncode, clean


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
    rc, txt = run([PY_GPU, script, "--upload", "--only", key], timeout=900, cwd=ROOT)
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
    rc, txt = run([PY_GPU, mx, "--server", "--only", key], timeout=1200, cwd=ROOT)
    print("  网格 server：rc=%d %s" % (rc, " | ".join(txt.strip().splitlines()[-2:])[:300]))
    if rc != 0:
        raise SystemExit("网格：ks2 导出失败\n%s" % txt[-600:])
    rc, txt = run([PY_GPU, mx, "--align", "--only", key], timeout=600, cwd=ROOT)
    print("  网格 align：rc=%d %s" % (rc, " | ".join(txt.strip().splitlines()[-2:])[:300]))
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


def stage_clip(ctx):
    vid, seg = ctx["video"], ctx["seg"]
    out = os.path.join(DATA, "_wb_032", "clips", "web", "%s.mp4" % seg)
    if os.path.exists(out) and not ctx["force"]:
        print("  片段视频：已有 %s，跳过" % os.path.basename(out))
        return True
    row = ctx["row"]
    dur = (ctx["end"] - ctx["start"] + 1) / float(row.get("fps") or 30.0)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(ctx["start"] / float(row.get("fps") or 30.0)),
           "-t", str(dur), "-i", row["stored_path"], "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "20", "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
           "-vf", "scale=620:-2", out]
    rc, txt = run(cmd, timeout=600, cwd=ROOT)
    print("  片段视频：rc=%d %s" % (rc, "" if rc == 0 else txt[-300:]))
    if rc == 0 and os.path.exists(out):
        return True
    # 本机没有源视频（数据在 ks2）→ 用 /edge 抽帧图里属于该段的帧做 1 秒静帧片段
    note = _still_clip(ctx, out)
    print("  片段视频：ffmpeg 失败（rc=%d），%s" % (rc, note))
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
    patch = {"items": [it], "videos": {vkey: base64.b64encode(open(vid_path, "rb").read()).decode("ascii")},
             "replace": bool(ctx["force"])}
    pj = os.path.join(ctx["run_dir"], "page_%s.json" % ctx["seg"])
    s = json.dumps(patch, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    open(pj, "w", encoding="utf-8").write(s)
    remote = "/tmp/%s_%s.json" % (ctx["tag"], ctx["seg"])
    scp_to(pj, remote)
    rc, out = ssh("cd %s && /root/miniconda3/bin/python ks2_page_add_items.py --patch %s 2>&1 | tail -8"
                  % (R_HUB, remote), timeout=300)
    print("  上核对台：rc=%d\n%s" % (rc, out.strip()))
    if rc != 0:
        return False
    # 追加模式下同名已存在会跳过；把实际结果落到 state
    ctx["page_key"] = vkey
    return "异常 0" in out or "全部已存在" in out or "新增条目 1" in out or "原位替换 1" in out


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="H 模型顶层入口：一段视频 → H 模型（带手）+ 上服务器核对台")
    ap.add_argument("--video", type=int, required=True)
    ap.add_argument("--start", type=int, required=True, help="起始帧（源视频帧号）")
    ap.add_argument("--end", type=int, required=True, help="结束帧（含）")
    ap.add_argument("--track", type=int, default=None, help="选哪条人轨迹（已跑过动作轨迹的段自动读）")
    ap.add_argument("--session-key", default="", help="默认取平台库 videos.session_key")
    ap.add_argument("--stages", default="", help="逗号分隔，只跑这些阶段（默认全部）")
    ap.add_argument("--force", action="store_true", help="重做已完成的阶段；页面上原位替换")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划")
    a = ap.parse_args()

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
    fn = {"calib": stage_calib, "motion": stage_motion, "ground": stage_ground,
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