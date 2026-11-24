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
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

import db as D
import gpu_lock

PROCESSED_DIR = os.path.join(os.path.dirname(D.UPLOAD_DIR), "processed")
_MODEL = None

# ---- 单个视频的处理上限（任务-005）----------------------------------------
#
# 以前没有上限:`process_one` 卡在 onnxruntime / ffmpeg 里面时,整个 --watch
# 就跟着停在那儿,队列一天不动,而**没有任何地方会说话** —— 心跳停在
# "处理中",看上去和"正在忙"一模一样(任务-001 的 4-2)。
#
# 光加个计时器没用:卡住的时候 python 层的计时代码根本轮不到执行。
# 所以每个视频**另起一个子进程**跑,父进程只负责等;超时就 kill 掉、
# 记一条失败、接着下一个。
#
# 30 分钟是照现状定的:目前最长的视频(#136,212 拍)在 CPU 上跑完约 18 分钟。
# 上限太小会把"慢但正常"的视频判死,太大又等于没设。
# 改法:`--task-timeout 分钟数`,或环境变量 PINGPONG_TASK_TIMEOUT_MIN。
TASK_TIMEOUT_MIN = 30
BEAT_WHILE_S = 20          # 处理过程中每隔这么久跳一次心跳
_RESULT_MARK = "__RESULT__"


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
        #
        # **算成长只调 growth_store.save —— 全平台只有那一份**(任务 7)。
        # 以前这里自己写了一遍 video_report + save_growth,而且只认自动骨架:
        # 上传者选过"这是我"的视频被重新处理时,成长记录会被自动骨架悄悄覆盖回去。
        # 现在用哪副骨架由 self_pick.growth_source 定("我"生效就用"我"的)。
        # out_dir 传进去当"自动骨架在哪":刚上传的视频,v 这一行还没有 work_dir。
        try:
            import growth_store as GS
            rep, wk, n_t = GS.save(con, v, auto_dir=out_dir)
            if rep:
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


def _kill_tree(pid):
    """连同它拉起来的东西一起杀掉。

    Windows 上 `Popen.kill()` 只杀直接子进程;ffmpeg / onnxruntime 起的
    孙进程会留下来继续占 CPU 和显存,杀了等于没杀。
    """
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                           capture_output=True, timeout=20)
        else:
            os.kill(int(pid), 9)
    except Exception:
        pass


# ---- 子进程收尾:Job Object + 父进程看门 + 清孤儿（任务-009）------------------
#
# 任务-005 用子进程做超时隔离以后留下一个洞:**worker 被 taskkill /F(不带 /T)、
# Ctrl+C、断电杀掉时,子进程没人收。** 它有四个后果,都是实打实的:
#   ① GPU 被占两次 —— gpu_lock 记的是 worker 的 pid,pid 一死锁就放行下一个
#      任务,而子进程还在吃显存(CLAUDE.md 里的 OOM 场景);
#   ② 同一段视频处理两遍 —— 重启时 `_recover_stuck` 把 processing 放回 accepted,
#      新的子进程和孤儿往同一个输出目录写;
#   ③ 自启补不起来 —— `running_pids("worker.py")` 把子进程也算成 worker,
#      `worker_alive()` 一直 True,自启以为不用管;
#   ④ 正常处理时误报"worker 跑了 2 份",还劝人 taskkill 掉一个 —— 照做就制造孤儿。
#
# 三道锁,从强到弱:
#   ① Job Object(KILL_ON_JOB_CLOSE):worker 一死,Windows 把整棵进程树
#      (含 ffmpeg / onnxruntime 起的孙进程)一起收掉。这是主修。
#   ② `--parent-pid`:子进程拿 OpenProcess(SYNCHRONIZE) 等父进程,父进程一没
#      就自己退出、**不改视频状态**(留在 processing,重启时放回队列 = 自动重试)。
#      这是 job 建不起来时的兜底。
#   ③ 启动时清孤儿:上两项都没兜住时(断电、被挪出 job),main() 在
#      `_recover_stuck` 之前把残留的 `worker.py --one` 杀掉。
_JOB = [None]
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


def _bind_job():
    """把本进程放进一个"句柄一关就杀光"的 Job Object。→ True/False

    **必须在起任何子进程之前调**(main() 里 `--one` 分支之后、`_recover_stuck`
    之前):之后起的子进程自动继承这个 job。句柄存进 `_JOB`,活多久存多久 ——
    句柄一关就等于"worker 没了",Windows 会把整棵树收掉,这正是要的效果。

    失败只打一行警告、照常跑(和 `_awake` 一样):绑不进 job 不该让 worker
    起不来,那种情况下还有 `--parent-pid` 和启动时清孤儿兜着。
    """
    if os.name != "nt":
        return False
    if _JOB[0]:
        return True
    try:
        import ctypes
        from ctypes import wintypes

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [("ReadOperationCount", ctypes.c_ulonglong),
                        ("WriteOperationCount", ctypes.c_ulonglong),
                        ("OtherOperationCount", ctypes.c_ulonglong),
                        ("ReadTransferCount", ctypes.c_ulonglong),
                        ("WriteTransferCount", ctypes.c_ulonglong),
                        ("OtherTransferCount", ctypes.c_ulonglong)]

        class _BASIC_LIMIT(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class _EXTENDED_LIMIT(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", _BASIC_LIMIT),
                        ("IoInfo", _IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            raise OSError("CreateJobObjectW 失败(错误码 %s)" % ctypes.get_last_error())
        info = _EXTENDED_LIMIT()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(
                job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError("SetInformationJobObject 失败(错误码 %s)"
                          % ctypes.get_last_error())
        if not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
            raise OSError("AssignProcessToJobObject 失败(错误码 %s)"
                          % ctypes.get_last_error())
        _JOB[0] = job            # **故意不关**:句柄一关就等于"worker 死了"
        return True
    except Exception as e:
        print("[警告] 没法把子进程绑到 Job Object(%s)—— 靠 --parent-pid 兜底"
              % e, flush=True)
        return False


def _die_with_parent():
    """父进程没了:连自己的孙进程一起收掉,然后直接退出。

    **不改任何视频状态**:留在 processing,worker 重启时 `_recover_stuck`
    把它放回队列 —— 那才是"自动重试"的正路(CLAUDE.md:崩溃 ≠ 判定结果)。
    """
    print("[child] 父进程已经不在了,自己退出;这段视频留在 processing,"
          "重启时会放回队列", flush=True)
    try:
        _kill_tree(os.getpid())      # /T:ffmpeg 这些孙进程一起
    except Exception:
        pass
    os._exit(3)


def _watch_parent(parent_pid):
    """父进程没了就自己退出(后台线程)。→ 线程 / None

    兜底用:Job Object 建不起来、或者这个进程被挪出了 job 时,子进程也不能
    变成没人管的孤儿 —— 它还在吃显存、还在往那个输出目录写。
    """
    if not parent_pid:
        return None

    def loop():
        try:
            if os.name == "nt":
                import ctypes
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.OpenProcess.restype = ctypes.c_void_p
                k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int,
                                            ctypes.c_uint32]
                k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                h = k32.OpenProcess(0x00100000, False, int(parent_pid))  # SYNCHRONIZE
                if not h:
                    _die_with_parent()      # 起的时候父进程就已经没了
                    return
                k32.WaitForSingleObject(h, 0xFFFFFFFF)   # INFINITE
                _die_with_parent()
            else:
                while True:
                    time.sleep(2)
                    try:
                        os.kill(int(parent_pid), 0)
                    except OSError:
                        _die_with_parent()
                        return
        except Exception as e:
            print("[警告] 看门线程出错(不影响处理):%s" % e, flush=True)

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    return th


def _kill_orphans():
    """清掉上次留下的 `worker.py --one` 子进程。→ 杀了几个

    **必须在 `_recover_stuck` 之前调。** 先放回队列、再杀孤儿的话,新的子进程
    可能已经开始处理,孤儿还在往同一个目录写。反过来才对:先确认没人在写,
    再把那个视频放回队列。

    **只清"爸爸已经不在了"的**:爸还活着的子进程是另一个 worker 正在用的,
    杀了就是白毁一段素材(还要重启才回得来)。所以拿 CIM 的 ParentProcessId
    和还活着的正主对一遍。
    """
    try:
        import autostart as AS
        kids = AS.running_pids("worker.py", role="child", with_parent=True)
        live = set(AS.running_pids("worker.py"))
    except Exception as e:
        print("[警告] 查残留子进程失败(%s),跳过清孤儿" % e, flush=True)
        return 0
    n = 0
    for pid, ppid in kids:
        if pid == os.getpid():
            continue
        if ppid in live:
            print("子进程 pid %s 的父进程(pid %s)还活着,不动它" % (pid, ppid),
                  flush=True)
            continue
        _kill_tree(pid)
        print("清掉上次留下的子进程 pid %s(它还在占 GPU/写目录)" % pid, flush=True)
        n += 1
    return n


def _parse_result(out):
    """从子进程输出里找最后一行 `__RESULT__{...}`。→ dict / None"""
    for ln in reversed((out or "").splitlines()):
        if ln.startswith(_RESULT_MARK):
            try:
                return json.loads(ln[len(_RESULT_MARK):])
            except ValueError:
                return None
    return None


def _min_txt(m):
    """分钟数怎么写给人看:30 → "30",0.5 → "0.5"。"""
    return "%g" % float(m)


def _beat_tick(v, prog="", seconds=0, limit_s=0):
    _beat(阶段="处理中", 进度=prog,
          当前="#%s %s" % (v["id"], (v["orig_name"] or "")[:40]),
          当前视频秒=int(seconds), 当前视频上限秒=int(limit_s))



# ---- 超时/崩溃:先重试,别把素材一棍子打死（2026-10-30 第 2 次退回）----------
#
# **崩溃 ≠ 判定结果**(CLAUDE.md)。这台机器 16G,处理视频时内存不足是常事:
# 加子进程隔离之前,worker 硬崩 → 整个进程没了 → 重启时 `_recover_stuck`
# 把 processing 放回 accepted,等于自动重试。加了隔离以后,超时/崩溃反而
# 被直接记成 failed,而平台上**没有任何入口能把 failed 放回队列** ——
# 一次内存不足就永久毁掉一段素材。
#
# 所以:同一个视频前两次超时/崩溃都放回队列(排到队尾),第 3 次才判失败。
# "第几次"就拿质检里 `处理中断` 这一项的条数,不另加表字段。
INTERRUPT_CHECK = "处理中断"
MAX_INTERRUPTS = 3


def _interrupt_times(con, vid):
    """这个视频因为超时/崩溃被打断过几次。"""
    try:
        r = con.execute("SELECT COUNT(*) c FROM intake_checks"
                        " WHERE video_id=? AND name=?",
                        (vid, INTERRUPT_CHECK)).fetchone()
        return int(r["c"]) if r is not None else 0
    except Exception:
        return 0


def _interrupted(con, v, why, detail="", extra=None):
    """记一笔「处理中断」,按次数决定放回队列还是判失败。→ (False, 摘要)"""
    n = _interrupt_times(con, v["id"]) + 1
    try:
        D.add_check(con, v["id"], INTERRUPT_CHECK, False,
                    "第 %d 次:%s%s" % (n, why, (";" + detail) if detail else ""))
    except Exception:
        pass
    info = {"第几次": n}
    info.update(extra or {})
    if n >= MAX_INTERRUPTS:
        msg = ("已经连续 %d 次超时/崩溃,先不重试了(再试大概还是同样结果)。"
               "最后一次:%s" % (n, why))
        D.set_status(con, v["id"], "failed", msg)
        info["错误"] = msg
        return False, info
    # 放回队列排到队尾。**只动还写着 processing 的那一行** —— 别把别人
    # (或另一次运行)已经改成 processed/void 的视频拽回队列。
    with con:
        cur = con.execute("UPDATE videos SET status='accepted'"
                          " WHERE id=? AND status='processing'", (v["id"],))
    back = cur.rowcount == 1
    print("    %s —— 第 %d 次,%s" % (
        why, n, "已放回队列重试" if back else "但它已经不是 processing,不动"),
        flush=True)
    info["错误"] = "%s(第 %d 次,%s)" % (why, n, "已放回队列" if back else "未回队列")
    info["放回队列"] = back
    return False, info


def _process_with_timeout(con, v, device="cpu", limit_min=TASK_TIMEOUT_MIN, prog=""):
    """处理一个视频,超过 limit_min 分钟就收场。→ (成功?, 摘要)

    limit_min <= 0 退回老做法(同进程、不设上限),留着排查用。
    """
    if limit_min <= 0:
        _beat_tick(v, prog)
        with gpu_lock.hold("worker"):
            return process_one(con, v, device)

    limit_s = max(1, int(limit_min * 60))
    t0 = time.time()
    _beat_tick(v, prog, 0, limit_s)
    cmd = [sys.executable, os.path.abspath(__file__),
           "--one", str(v["id"]), "--device", device,
           # 兜底(任务-009):Job Object 没建起来时,子进程靠这个知道父进程还在不在
           "--parent-pid", str(os.getpid())]
    timed_out, out = False, ""
    with gpu_lock.hold("worker"):
        p = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
            errors="replace", cwd=os.path.dirname(os.path.abspath(__file__)))
        stop = threading.Event()

        def tick():
            # **处理过程中也要跳。** 以前只在两轮之间跳,一段视频跑 40 分钟,
            # 心跳就 40 分钟不动,"在跑"和"卡住"分不出来。
            while not stop.wait(BEAT_WHILE_S):
                _beat_tick(v, prog, time.time() - t0, limit_s)

        th = threading.Thread(target=tick, daemon=True)
        th.start()
        try:
            out = p.communicate(timeout=limit_s)[0] or ""
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(p.pid)
            try:
                out = p.communicate(timeout=20)[0] or ""
            except Exception:
                out = ""
        finally:
            stop.set()
            th.join(timeout=2)
    spent = time.time() - t0
    if timed_out:
        return _interrupted(
            con, v, "超过 %s 分钟没结束,被强制停掉" % _min_txt(limit_min),
            "输出尾巴 " + ((out or "").strip()[-120:] or "空"),
            {"处理秒": int(spent)})
    res = _parse_result(out)
    if res is None:
        return _interrupted(
            con, v, "处理程序异常退出,没给出结果",
            "退出码 %s,输出尾巴 %s" % (p.returncode,
                                       (out or "").strip()[-120:] or "空"),
            {"处理秒": int(spent)})
    info = res.get("info") or {}
    info.setdefault("处理秒", int(spent))
    return bool(res.get("ok")), info


def _child_main(vid, device="cpu", parent_pid=None):
    """子进程入口:只处理这一个视频,最后打一行 `__RESULT__{...}` 给父进程。

    `parent_pid` 给了就先挂一个看门线程:父进程一没,自己退出、不改视频状态。
    """
    _watch_parent(parent_pid)
    con = D.init()
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    if not v:
        print(_RESULT_MARK + json.dumps(
            {"ok": False, "info": {"错误": "找不到视频 #%s" % vid}},
            ensure_ascii=False), flush=True)
        return 2
    ok, info = process_one(con, v, device)
    print(_RESULT_MARK + json.dumps(
        {"ok": bool(ok), "info": info or {}}, ensure_ascii=False, default=str),
        flush=True)
    return 0 if ok else 1


def run_once(device="cpu", task_timeout=TASK_TIMEOUT_MIN):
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
            # 超时隔离 + 处理中持续心跳都在 _process_with_timeout 里(任务-005)。
            # **持 GPU 锁再干活**那条规矩没变,只是挪进函数里了 —— 子进程自己
            # 不再拿锁(同一把锁不能跨进程重入),由父进程这一个入口统一拿。
            ok, info = _process_with_timeout(
                con, v, device, limit_min=task_timeout,
                prog="%d/%d" % (i, len(todo)))
            n_ok += ok
            print("    " + ("完成:" + str(info.get("挥拍次数", "")) + " 拍"
                            + ("  跟踪" + info["跟踪"] if info.get("跟踪") else "")
                            + ("  用时 %.0f 分" % (info["处理秒"] / 60.0)
                               if info.get("处理秒") else "")
                            if ok else "失败:" + str(info.get("错误"))[:160]))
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
        _beat(阶段="按上传者选的人重跑", 当前="#%s 轨迹 %s" % (j["video_id"], j["track_id"]),
              当前视频秒=0, 当前视频上限秒=0)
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
    ap = argparse.ArgumentParser(description="骨架处理队列")
    ap.add_argument("--watch", action="store_true", help="常驻轮询")
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--me-only", action="store_true",
                    help="只跑重跑任务,不处理新视频(库副本上测重跑链用,别碰真处理目录)")
    ap.add_argument("--task-timeout", type=float, default=None, metavar="分钟",
                    help="单个视频处理上限,超时记失败、接着下一个。"
                         "默认 %d;0 = 不设上限(老行为)" % TASK_TIMEOUT_MIN)
    ap.add_argument("--one", type=int, default=None, metavar="视频ID",
                    help="只处理这一个视频就退出(父进程做超时隔离时用的子进程入口)")
    ap.add_argument("--parent-pid", type=int, default=None, metavar="PID",
                    help="父进程的 pid;父进程没了就自己退出(--one 子进程用)")
    args = ap.parse_args()
    limit = args.task_timeout
    if limit is None:
        try:
            limit = float(os.environ.get("PINGPONG_TASK_TIMEOUT_MIN") or TASK_TIMEOUT_MIN)
        except ValueError:
            limit = TASK_TIMEOUT_MIN
    # **子进程分支必须排在 _recover_stuck 前面。** 那个函数把所有
    # status='processing' 的放回 accepted —— 子进程要是在父进程处理别的视频时
    # 跑一遍,就把父进程手上那个视频抢回队列了。
    if args.one is not None:
        return _child_main(args.one, args.device, args.parent_pid)
    # **先给自己套上 Job Object,再清孤儿,最后才动队列**(任务-009):
    #   ① 之后起的子进程都进这个 job,worker 一死 Windows 全收;
    #   ③ 上次没兜住的孤儿必须先杀掉 —— 否则它会跟新进程抢同一个输出目录。
    _bind_job()
    _kill_orphans()
    _recover_stuck(D.init())
    n_back = D.recover_me_jobs(D.init())
    if n_back:
        print("把 %d 个上次没跑完的重跑任务放回队列" % n_back, flush=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    if not args.watch:
        n = 0 if args.me_only else run_once(args.device, task_timeout=limit)
        m = run_me_jobs(args.device)
        print(f"本轮处理完成 {n} 个,按上传者选的人重跑 {m} 个")
        return
    print(f"常驻模式,每 {args.interval} 秒扫一次队列;单个视频上限 {limit} 分钟。Ctrl+C 停止。")
    try:
        import heartbeat
        _HB[0] = heartbeat.Beat("worker")
    except Exception:
        _HB[0] = None
    while True:
        try:
            n = 0 if args.me_only else run_once(args.device, task_timeout=limit)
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
              进度="队列里还有 %d 个" % len(left), 当前="",
              当前视频秒=0, 当前视频上限秒=0)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
