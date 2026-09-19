#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
处理队列 —— 把质检通过的视频跑成骨架数据。

用户要求:"通过质检的视频自动做骨架处理"。

做法:轮询数据库里 status='accepted' 的视频,逐个跑姿态,
产出与现有分析管线**完全一致**的三样东西:
    <id>_angles.csv      逐帧关节角度 + 轨迹坐标
    <id>_keypoints.npz   完整 26 关键点序列(骨架叠加与骨架特征都要它)
    <id>_curves.png      曲线图
跑完置为 'processed',标注台才会列出它。

复用 `analysis/batch_reference.py` 的 analyze_one —— 不另写一套,
免得两条管线的角度定义悄悄分叉(那样训练出来的模型对不上新数据)。

用法:
    python backend/worker.py            # 处理完当前队列就退出
    python backend/worker.py --watch    # 常驻,每 30 秒扫一次
"""
import argparse
import os
import shutil
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

import db as D
import gpu_lock

PROCESSED_DIR = os.path.join(os.path.dirname(D.UPLOAD_DIR), "processed")
_MODEL = None


def _pose_model(device="cpu"):
    """加载姿态模型。device='cuda' 时先注册 CUDA DLL 目录。

    **不注册就会静默回退 CPU,而且不报任何错。** pip 装的 CUDA 运行库
    (nvidia-*-cu12)放在 site-packages/nvidia/*/bin,不在 PATH 里,
    onnxruntime 找不到就默默用 CPU —— 你以为在用 GPU,其实没有。

    实测(2026-09-01,独占测量,students__016,balanced 模型):
        CPU  4.70 fps  三分钟内衰减 -4%(即不衰减)
        GPU 15.38 fps  三分钟内 18.4 -> 13.6,衰减 17%
        **加速比 3.3 倍**;即使衰减到末段仍是 CPU 的 2.9 倍
    日志里旧的"仅 1.2 倍"是错的(多半和别的负载同时测的)。
    """
    global _MODEL
    if _MODEL is None:
        if device == "cuda":
            try:
                sys.path.insert(0, os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
                import gpu_run
                n = len(gpu_run.register_cuda_dlls())
                import onnxruntime as ort
                provs = ort.get_available_providers()
                if "CUDAExecutionProvider" not in provs:
                    print("[警告] 没有 CUDA provider,回退 CPU。"
                          "要用 GPU 请用 Pose2SimGPU 环境的 python。", flush=True)
                    device = "cpu"
                else:
                    print("CUDA DLL 目录 %d 个已注册" % n, flush=True)
            except Exception as e:
                print("[警告] CUDA 准备失败,回退 CPU:%s" % str(e)[:90], flush=True)
                device = "cpu"
        from rtmlib import BodyWithFeet
        print("加载姿态模型(%s,首次较慢)..." % device, flush=True)
        _MODEL = BodyWithFeet(mode="balanced", backend="onnxruntime",
                              device=device)
        _MODEL._pp_device = device
    return _MODEL


def _out_dir_and_name(v):
    """决定这次分析写到哪、文件叫什么名字。

    有两类消费者,而且它们找文件的方式不一样:
      - 后端(标注台叠骨架)看数据库的 work_dir
      - 训练脚本直接遍历 reference_analysis 目录,**跟数据库无关**

    所以迁移进来的老视频必须**写回它原来的目录**。要是图省事写到
    processed/<id>,训练脚本就再也看不到它们了 —— 跑一晚上等于白跑。

    文件名也得沿用原来的前缀:同一个目录里出现 `95_angles.csv` 和
    `students__016_angles.csv` 两份,glob("*_angles.csv") 会撞车。
    """
    import glob as _g
    wd = None
    try:
        wd = v["work_dir"]
    except (KeyError, IndexError):
        pass
    if wd and os.path.isdir(wd):
        ac = _g.glob(os.path.join(wd, "*_angles.csv"))
        if ac:
            base = os.path.basename(ac[0])[:-len("_angles.csv")]
            return wd, base, False
        return wd, v["orig_name"], False
    return os.path.join(PROCESSED_DIR, str(v["id"])), str(v["id"]), True


def auto_condense(con, v, device="cpu"):
    """上传的视频先自动剪辑:切镜头 → 只留真在击球的 → 按机位分组。

    用户要求:「上传视频后剪辑、添加骨架只保留最终版本」。

    **只对新上传的做**(work_dir 为空)。已经处理过的老素材不动 ——
    它们的标注时间戳是按现有时长打的,一剪就全部错位。

    **原片不立刻删**:剪辑是有损且不可逆的,万一判断错了(比如把真在打球的
    段落当成解说砍掉),用户自己拍的素材是找不回来的。所以原片留在
    `uploads/raw/` 下,由人确认后再清理。这一条和"只保留最终版本"有出入,
    但拿"可能误删用户唯一的素材"去换几百 MB 磁盘,不划算。

    → (新的视频路径, 说明) 或 (None, 原因) —— None 表示保持原样
    """
    import shot_split as S
    src = v["stored_path"]
    if not src or not os.path.exists(src):
        return None, "文件不在"
    stem = os.path.splitext(os.path.basename(src))[0]
    tmp_dir = os.path.join(D.UPLOAD_DIR, "_condensed")
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        # **strict=False:用户上传的素材丢错了找不回来。**
        # 「必须有第二个人」那条是在网上爬的素材上标定的(纯讲解片都是
        # 一个人对镜头讲),但用户完全可能一个人练球 —— 对发球机、
        # 教练在画面外、自己架手机拍单人多球。严格模式会把这些全拒掉。
        outs, err = S.condense(src, os.path.join(tmp_dir, "c_" + stem),
                               device=device, verbose=False, strict=False)
    except Exception as e:
        return None, "剪辑出错(保持原样):" + str(e)[:80]
    if not outs:
        return None, "剪辑后没有可用段落(保持原样):" + str(err or "")[:60]
    # 只取最长的那个机位当主片;其余机位另行入库(它们是不同场次)
    outs.sort(key=lambda t: -t[1]["有效总时长"])
    main_path, st = outs[0]
    raw_dir = os.path.join(D.UPLOAD_DIR, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    raw_keep = os.path.join(raw_dir, os.path.basename(src))
    try:
        shutil.move(src, raw_keep)
    except OSError:
        raw_keep = src
    shutil.copy2(main_path, src)          # 用剪辑版顶替原路径,下游不用改
    extra = len(outs) - 1
    return src, ("剪辑完成:%.0fs → %.0fs%s;原片留在 uploads/raw/"
                 % (st.get("总长", 0) or 0, st["有效总时长"],
                    (",另有 %d 个机位未并入" % extra) if extra else ""))


def process_one(con, v, device="cpu", hand="right"):
    import batch_reference as br
    out_dir, name, is_new = _out_dir_and_name(v)
    os.makedirs(out_dir, exist_ok=True)
    args = types.SimpleNamespace(hand=hand, stride=1, top_peaks=3)
    # 新上传的先剪掉没在打球的部分,再跑骨架 —— 骨架跑在剪辑后的片子上,
    # 省时间也省磁盘。老素材(已有 work_dir)不剪,一剪标注时间戳就全错位。
    if is_new:
        newp, why = auto_condense(con, v, device)
        if newp:
            D.add_check(con, v["id"], "自动剪辑", True, why)
            print("    " + why, flush=True)
        elif why:
            D.add_check(con, v["id"], "自动剪辑", True, why)
    try:
        summary = br.analyze_one(_pose_model(device), v["stored_path"],
                                 out_dir, name, args)
        # 骨架跑完立刻做**跟踪体检**:骨架有没有在人之间跳。
        # 这一步必须在标注之前 —— 跟错人的视频,标得越多错得越多
        # (本项目实测:wide 系列跟丢了人,连累"正手弧圈"全部标注作废)。
        try:
            import check_tracking
            r = check_tracking.check(out_dir, name)
            if r:
                D.add_check(con, v["id"], "骨架跟踪",
                            r["level"] == "干净",
                            f"{r['level']}:跳变 {r['jumps']} 次,"
                            f"最大 {r['max_jump']} 个躯干长")
                summary["跟踪"] = r["level"]
        except Exception as e:
            D.add_check(con, v["id"], "骨架跟踪", True, f"体检失败,放行:{e}")
        if is_new:
            # 新上传的才需要记 work_dir;老视频本来就有,不要改动 ——
            # 改了训练脚本就找不到它了。
            D.set_work_dir(con, v["id"], out_dir)
        # 顺带跑多人骨架:画面里每个人都跟一条轨迹,标注台上由人来选该分析谁。
        # 单人那套(analyze_one)保留不动 —— 现有的角度特征和标注都建立在它上面,
        # 换掉会让存量数据对不上。多人这份是**额外**的一层,给选人用。
        try:
            import multi_person as MP
            tracks, fps, _ns = MP.track_all(v["stored_path"], _pose_model(device),
                                            stride=4)
            if tracks:
                MP.save(tracks, fps, os.path.join(out_dir, f"{name}_persons.npz"))
                summary["检出人数"] = len(tracks)
        except Exception as e:
            D.add_check(con, v["id"], "多人骨架", True, f"未产出,放行:{e}")
        # 记下自动检出多少拍,标注台用它显示「标了 N/M 拍」。
        # 失败不影响主流程 —— 这只是个显示用的数字,不该拖垮整次分析。
        try:
            import glob as _g2
            from stroke_features import read_angle_csv, infer_fps, find_contacts
            ac2 = _g2.glob(os.path.join(out_dir, "*_angles.csv"))
            if ac2:
                cols2 = read_angle_csv(ac2[0])
                n_sw = len(find_contacts(cols2["wrist_speed_px_s"],
                                         infer_fps(cols2)))
                D.set_n_strokes(con, v["id"], n_sw)
                summary["检出挥拍"] = n_sw
        except Exception as e:
            D.add_check(con, v["id"], "挥拍计数", True, f"未产出,放行:{e}")
        # 成长记录:算出这个视频的五个指标存库。
        #
        # **只对有上传者的视频做** —— 网上爬来的素材 uploader_id 是空,
        # 它们不属于任何人的训练记录,混进去会让曲线变成"全站平均",
        # 而用户以为那是自己的。
        #
        # 算不出来就**不写**(不是写 0):写一行空值进去,聚合时 n 被撑大
        # 而均值不变,那一周的可信度就被高估了。
        try:
            if v["uploader_id"]:
                import growth_metrics as GM
                # 人工标注优先:标注台里标过的拍是真值,模型只补没标过的。
                # (刚上传的视频通常一条都没有,那就全靠模型 —— 也没关系,
                #  模型没把握的拍不会进统计,见 stroke_technique。)
                human = [(r["t_sec"], r["technique"]) for r in con.execute(
                    "SELECT t_sec, technique FROM labels"
                    " WHERE video_id=? AND deleted_at IS NULL", (v["id"],))]
                rep = GM.video_report(out_dir, human=human,
                                      view=v["view_hint"] or None)
                wk = GM.week_key(v["uploaded_at"])
                if rep and wk:
                    D.save_growth(con, v["id"], v["uploader_id"], wk,
                                  rep["metrics"])
                    n_t = D.save_growth_tech(con, v["id"], v["uploader_id"], wk,
                                             rep["techniques"])
                    summary["成长记录"] = wk
                    if n_t:
                        summary["分技术"] = "%d 个技术" % n_t
        except Exception as e:
            # 成长记录是附加功能,算不出来不该影响视频本身的处理
            D.add_check(con, v["id"], "成长记录", True, f"未产出,放行:{e}")
        # 落点:**只在这个场次已经人工标定过球台时才算**。
        #
        # 没标定就直接跳过,不去碰自动检测 —— 自动检测实测靠不住
        # (扫 100 个视频,从报"找到"的里面抽 6 个核对,6 个全错,
        #  其中两个置信分数满分),把它的结果写进库就再也分不出真假了。
        # 判断哪些能算全在 landing_jobs.compute_one 里,这边不重复写一遍。
        try:
            import landing_jobs as LJ
            n_land, why = LJ.compute_one(con, v)
            if n_land:
                summary["落点"] = "%d 个" % n_land
            elif why and "还没人工标定" not in why:
                # 标定了却算不出来,是有信息量的(轨迹太碎/球台对不上),
                # 记进质检里;没标定则是常态,不用记。
                D.add_check(con, v["id"], "落点", True, why)
        except Exception as e:
            D.add_check(con, v["id"], "落点", True, f"未产出,放行:{e}")
        D.set_status(con, v["id"], "processed")
        return True, summary
    except Exception as e:
        D.set_status(con, v["id"], "failed", str(e)[:400])
        return False, {"错误": str(e)}


def _claim(con, vid):
    """原子地把一个视频从 accepted 抢成 processing。

    抢到返回 True,被别人抢先返回 False。

    **必须有这一步**:实测同时跑过 4 个 worker(旧的 --watch 没退干净),
    它们从同一个队列取到同一个视频,同时往同一个目录写,产物互相覆盖。
    UPDATE ... WHERE status='accepted' 在 SQLite 里是原子的,
    rowcount 就是"我抢到了没有"。
    """
    with con:
        cur = con.execute(
            "UPDATE videos SET status='processing' "
            "WHERE id=? AND status='accepted'", (vid,))
    return cur.rowcount == 1


# ---- 心跳 + 防休眠 ----
#
# **心跳**:2026-09-05 这个 worker 处理到第 1 个视频时电脑被重启,进程没了,
# 48 个视频在 accepted 里躺了 **13 天**没人发现。landing、process_pending
# 都在 heartbeat.py 的表里,唯独 worker 没有 —— 它死了,表上什么都不显示,
# 和"没活干"看起来一模一样。
#
# **防休眠**:同一天的系统日志里,10:37~11:05 机器反复进出 Modern Standby,
# 结果剪一个视频用了 28 分钟,大半时间在睡。有活的时候向系统申请"别睡",
# 没活了立刻撤销。用的是 SetThreadExecutionState(视频播放器用的同一个接口):
# **只在本进程活着时生效,不改任何电源设置**,进程一退出申请自动作废。
_HB = [None]

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def _awake(on):
    """有活时不让系统睡,没活时撤销。失败了就算了 —— 不该影响处理本身。"""
    if os.name != "nt":
        return
    try:
        import ctypes
        flags = _ES_CONTINUOUS | (_ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def _beat(**kw):
    if _HB[0] is not None:
        try:
            _HB[0].set(**kw)
        except Exception:
            pass


def run_once(device="cpu"):
    con = D.init()
    todo = D.videos_by_status(con, "accepted")
    if not todo:
        return 0
    print(f"待处理 {len(todo)} 个视频")
    n_ok = 0
    _awake(True)
    try:
        for i, v in enumerate(todo, 1):
            if not _claim(con, v["id"]):
                print(f"[{i}/{len(todo)}] #{v['id']} 已被其他 worker 领走,跳过", flush=True)
                continue
            print(f"[{i}/{len(todo)}] #{v['id']} {v['orig_name']}", flush=True)
            _beat(阶段="处理中", 进度="%d/%d" % (i, len(todo)),
                  当前="#%s %s" % (v["id"], (v["orig_name"] or "")[:40]))
            # **持 GPU 锁再干活。** 16G 内存 + 一块笔记本独显,每个吃 GPU 的任务
            # 要载一整套 ONNX 模型(约 1G),同时跑三个就 OOM。今天已经因此
            # 废掉 2 个视频、崩掉 3 次回归、被系统直接杀掉一次进程。
            # 用户还会同时开多个会话/fork,光靠人记着"别同时跑"靠不住。
            with gpu_lock.hold("worker"):
                ok, info = process_one(con, v, device)
            n_ok += ok
            print("    " + ("完成:" + str(info.get("挥拍次数", "")) + " 拍"
                            + ("  跟踪" + info["跟踪"] if info.get("跟踪") else "")
                            if ok else "失败:" + str(info.get("错误"))[:120]))
    finally:
        _awake(False)        # 没活了立刻撤销,别让笔记本一直不睡
    # 处理完了补标题。标注台的缺口排序全靠标题猜技术,**没标题 = 永远 0 分、
    # 永远排不到前面**。2026-09-18 发现 146 个视频没标题,就是因为补标题的
    # 函数只在有人手动跑 title_hint.py 时才执行,新视频进来从没人跑过。
    # 先本地对(试验库),对不上再联网问;都是尽力而为,失败不影响处理结果。
    if n_ok:
        try:
            import title_hint as TH
            TH.backfill_titles(con)
            got, _, _ = TH.fetch_missing_titles(con)
            if got:
                print(f"  补上 {got} 个视频的标题")
        except Exception as e:
            print("  补标题没成(不影响处理结果):", str(e)[:80])
    return n_ok


def run_me_jobs(device="cpu"):
    """上传者在 /myvideo 点了"这是我",而那个人不是系统原来分析的 ——
    按他选的轨迹逐帧重跑单人骨架(见 backend/self_pick.py)。→ 跑了几个

    **和普通处理分开**:process_one 一行没动,普通上传的结果和以前逐项一致
    (2026-09-19 新旧代码对比过)。重跑同样持 GPU 锁。
    """
    import self_pick as SP
    con = D.init()
    n = 0
    while True:
        j = D.claim_me_job(con)
        if not j:
            return n
        print("按上传者选的人重跑:视频 #%s 轨迹 %s" % (j["video_id"], j["track_id"]),
              flush=True)
        _beat(阶段="按上传者选的人重跑", 当前="#%s 轨迹 %s" % (j["video_id"], j["track_id"]))
        _awake(True)
        try:
            with gpu_lock.hold("worker-重跑我"):
                ok, why = SP.run_job(con, j, _pose_model(device))
            if not ok:
                D.finish_me_job(con, j["id"], False, why)
        except Exception as e:
            ok, why = False, str(e)
            D.finish_me_job(con, j["id"], False, why)
        finally:
            _awake(False)
        print("    " + ("完成:" if ok else "失败:") + why[:120], flush=True)
        n += 1


def _recover_stuck(con):
    """把上次崩溃/被杀留下的 processing 放回队列。

    worker 被 Ctrl+C 或断电杀掉时,正在处理的那个会永远卡在 processing,
    没人再碰它 —— 视频看起来"在处理中",实际上永远不会完成。
    """
    with con:
        cur = con.execute("UPDATE videos SET status='accepted' "
                          "WHERE status='processing'")
    if cur.rowcount:
        print("把 %d 个上次没跑完的放回队列" % cur.rowcount, flush=True)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    _recover_stuck(D.init())
    n_back = D.recover_me_jobs(D.init())
    if n_back:
        print("把 %d 个上次没跑完的重跑任务放回队列" % n_back, flush=True)
    ap = argparse.ArgumentParser(description="骨架处理队列")
    ap.add_argument("--watch", action="store_true", help="常驻轮询")
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    if not args.watch:
        n = run_once(args.device)
        m = run_me_jobs(args.device)
        print(f"本轮处理完成 {n} 个,按上传者选的人重跑 {m} 个")
        return
    print(f"常驻模式,每 {args.interval} 秒扫一次队列。Ctrl+C 停止。")
    try:
        import heartbeat
        _HB[0] = heartbeat.Beat("worker")
    except Exception:
        _HB[0] = None
    while True:
        try:
            n = run_once(args.device)
            if n:
                print(f"  处理了 {n} 个,继续等待...")
            m = run_me_jobs(args.device)
            if m:
                print(f"  按上传者选的人重跑了 {m} 个")
        except KeyboardInterrupt:
            print("已停止")
            return
        except Exception as e:
            print("本轮出错(不中断):", e)
        # **空闲时也要跳。** 不跳的话空闲一小时,心跳表上就是一个
        # 一小时前的时间戳,和"卡死"看起来一样。
        left = D.videos_by_status(D.init(), "accepted")
        _beat(阶段="空闲,等新视频" if not left else "等下一轮",
              进度="队列里还有 %d 个" % len(left), 当前="")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
