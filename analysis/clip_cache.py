# -*- coding: utf-8 -*-
"""把 condense 里**只和视频本身有关**的中间结果缓存起来。

## 为什么

判据是一轮一轮调出来的,每轮都要在回归集上重跑验证。但实测一轮要
**4 小时以上**(17 个样本,每个 10~25 分钟),一天只能跑两轮 —— 迭代被卡死。

而每轮变的其实只是**阈值**,源视频从来没变。真正贵的是姿态估计
(占 condense 的 73%),它的输出(腕速序列、胯速序列、帧号)和阈值无关。

所以缓存这些"和阈值无关"的量:

    looks_rendered   零梯度像素占比
    ball_ever_seen   整片球飞上限
    detect_shots     镜头切分
    score_shots      每段的人物统计
    swing_stats      每段的腕速/胯速序列(最贵的一项)
    ball_flight_rate 每个窗口的球飞率

改阈值后重跑,这些直接读缓存,只重算判定 —— 秒级。

## 失效

缓存键含**文件大小 + 修改时间 + 代码版本号**。改了检测算法(不是阈值)
要手动把 `ALGO_VERSION` 加一,否则会拿旧结果骗自己。
**这一点最容易出错**:改了 detect_candidates 的参数却忘了升版本号,
就会用旧缓存验证新算法,得出完全错误的结论。

## 用法

    import clip_cache
    clip_cache.enable()      # 打补丁,之后 shot_split 的调用自动走缓存
    clip_cache.clear()       # 清空
"""

import hashlib
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "_clip_cache")

# **改了检测算法就把这个数加一**(改阈值不用)。
# 忘了加会用旧缓存验证新算法 —— 结论完全错误且很难发现。
ALGO_VERSION = 1

_patched = False
_orig = {}


def _key(path, tag, extra=""):
    try:
        st = os.stat(path)
        sig = "%d_%d" % (st.st_size, int(st.st_mtime))
    except OSError:
        sig = "nofile"
    h = hashlib.md5(
        ("%s|%s|%s|%s|v%d" % (path, sig, tag, extra, ALGO_VERSION)).encode("utf-8")
    ).hexdigest()
    return os.path.join(CACHE_DIR, h + ".pkl")


def _load(fp):
    try:
        with open(fp, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _save(fp, val):
    os.makedirs(CACHE_DIR, exist_ok=True)
    try:
        with open(fp, "wb") as f:
            pickle.dump(val, f, protocol=4)
    except Exception:
        pass        # 缓存写不进去不该影响主流程


def _wrap(mod, name, tag_fn):
    """把 mod.name 换成带缓存的版本。tag_fn(args, kwargs) -> 缓存标签。"""
    fn = getattr(mod, name)
    _orig[name] = fn

    def cached(*args, **kwargs):
        try:
            path = args[0]
            tag = tag_fn(args, kwargs)
        except Exception:
            return fn(*args, **kwargs)
        fp = _key(path, name, tag)
        hit = _load(fp)
        if hit is not None:
            return hit["v"]
        val = fn(*args, **kwargs)
        _save(fp, {"v": val})
        return val

    setattr(mod, name, cached)


def enable():
    """给 shot_split 里"只和视频有关"的几个函数打上缓存补丁。"""
    global _patched
    if _patched:
        return
    import shot_split as S

    _wrap(S, "looks_rendered", lambda a, k: "")
    _wrap(S, "ball_ever_seen", lambda a, k: "")
    _wrap(S, "detect_shots", lambda a, k: "")
    # score_shots 的 strict 只影响"要不要丢",不影响统计量;
    # 但它返回的 keep/why 是带判定的,所以把 strict 放进键里,安全第一。
    _wrap(S, "score_shots", lambda a, k: "shots%d_strict%s"
          % (len(a[1]) if len(a) > 1 else -1, k.get("strict", True)))
    _wrap(S, "ball_flight_rate",
          lambda a, k: "%.3f_%.3f" % (a[1], a[2]))
    # swing_stats 的 model 参数不能进键(对象),用 a/b/stride 标识
    _wrap(S, "swing_stats",
          lambda a, k: "%d_%d_%s_%s" % (a[1], a[2], k.get("stride"),
                                        k.get("want_series", False)))
    _patched = True


def disable():
    import shot_split as S
    for name, fn in _orig.items():
        setattr(S, name, fn)
    _orig.clear()
    globals()["_patched"] = False


def clear():
    import shutil
    if os.path.isdir(CACHE_DIR):
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
        return True
    return False


def stats():
    if not os.path.isdir(CACHE_DIR):
        return 0, 0.0
    n = sz = 0
    for f in os.listdir(CACHE_DIR):
        p = os.path.join(CACHE_DIR, f)
        try:
            sz += os.path.getsize(p)
            n += 1
        except OSError:
            pass
    return n, sz / (1024.0 ** 2)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--clear" in sys.argv:
        print("已清空" if clear() else "本来就是空的")
    n, mb = stats()
    print("缓存 %d 项,%.1f MB,算法版本 v%d" % (n, mb, ALGO_VERSION))
