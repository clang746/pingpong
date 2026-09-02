# -*- coding: utf-8 -*-
"""多人骨架:把画面里每个人都跟出来,由人来选该分析谁。

## 为什么要改

原来 `analyze_reference_video.pick_person()` 只保留一个人(首帧取包围盒最大的,
之后跟最近的)。这有两个问题:

  1. **可能跟错人。** 本项目实测吃过亏:wide 系列骨架跟到了旁观者身上,
     连累"正手弧圈"整批标注作废。机器选错了,人还看不出来。
  2. **两个对打的人可能都要分析。** 用户指出这是"多选题",不是二选一。

改成:把每个人都跟成一条轨迹存下来,标注台上把所有骨架都画出来,
**由工作人员勾选该关注谁**。选择结果入库,以后可以拿它学"该分析谁"。

## 朝向这个雷点(用户提出,值得单独说)

两个人对打时朝向相反,同一个技术在画面上是镜像的。

**不能按朝向镜像来统一。** 代码里有过这个开关(`skeleton_sequence.normalize`
的 `canonical_side`),按肩膀左右顺序统一朝向,实测准确率 88.6% → 80.7%。
原因:正手与反手的本质区别就是**手臂从身体哪一侧过来**,按朝向镜像等于
把这两类对调。

正确做法是按**持拍手**归一化 —— 让持拍手永远在同一侧。这样朝向相反的
两个人变得可比,而正手仍是正手。持拍手可以从数据推:挥拍时位移大的
那只手腕就是。左利手镜像后看起来像右利手,这对动作分类是好事,
但利手要单独存成元数据,别丢。

## 场次怎么算(重要)

同一个视频里的两个人 = **同一机位、不同人**。所以是同一个 `session_key`
下的两个 `subject`,不是两个场次。这反而有用:它给了"同机位内的人物变化",
能帮模型区分"认动作"和"认这个人"。
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_io import open_video

MIN_SCORE = 0.3
MIN_VALID_JOINTS = 6
# 中心点位移超过画面高度的这个比例 = 不可能是同一个人,另起一条轨迹
MAX_STEP_H = 0.25
# 轨迹存活所需的最少帧数比例(相对视频总采样帧)。太短的多半是误检
MIN_TRACK_FRAC = 0.10

# Halpe26 关节下标
LSH, RSH, LHIP, RHIP, LWR, RWR, NOSE = 5, 6, 11, 12, 9, 10, 0


class Track:
    """一个人的轨迹。"""

    def __init__(self, tid, frame_i, kp, sc, center):
        self.tid = tid
        self.frames = [frame_i]
        self.kp = [kp]
        self.sc = [sc]
        self.center = center
        self.last_frame = frame_i

    def add(self, frame_i, kp, sc, center):
        self.frames.append(frame_i)
        self.kp.append(kp)
        self.sc.append(sc)
        self.center = center
        self.last_frame = frame_i

    def __len__(self):
        return len(self.frames)


def _center(kp, sc):
    v = kp[sc >= MIN_SCORE]
    return v.mean(axis=0) if len(v) >= MIN_VALID_JOINTS else None


def track_all(path, model, stride=2, max_gap_frames=45):
    """跟出画面里所有人。→ (轨迹列表, fps, 采样帧数)

    贪心最近邻匹配。乒乓球场景里同时出现的人不多(两个球员 + 偶尔的教练/
    旁观者),不需要上真正的多目标跟踪器 —— 那会引入一堆调不动的超参。
    """
    cap = open_video(path)
    if not cap.isOpened():
        return [], 0.0, 0
    import cv2
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tracks, next_id, n_sampled = [], 0, 0
    i = 0
    H = None
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % stride == 0:
            ok, fr = cap.retrieve()
            if ok:
                if H is None:
                    H = fr.shape[0]
                n_sampled += 1
                kps, scs = model(fr)
                dets = []
                if kps is not None:
                    for k, s in zip(kps, scs):
                        c = _center(k, s)
                        if c is not None:
                            dets.append((k, s, c))
                alive = [t for t in tracks if i - t.last_frame <= max_gap_frames]
                used = set()
                # 先让已有轨迹认领最近的检测
                for t in sorted(alive, key=lambda t: -len(t)):
                    best, bd = None, 1e18
                    for j, (k, s, c) in enumerate(dets):
                        if j in used:
                            continue
                        d = float(np.linalg.norm(c - t.center))
                        if d < bd:
                            best, bd = j, d
                    if best is not None and bd <= H * MAX_STEP_H:
                        k, s, c = dets[best]
                        t.add(i, k, s, c)
                        used.add(best)
                # 没被认领的检测各自开新轨迹
                for j, (k, s, c) in enumerate(dets):
                    if j not in used:
                        tracks.append(Track(next_id, i, k, s, c))
                        next_id += 1
        i += 1
    cap.release()
    keep = [t for t in tracks if len(t) >= max(3, n_sampled * MIN_TRACK_FRAC)]
    keep.sort(key=lambda t: -len(t))
    return keep, fps, n_sampled


def racket_hand(kp, sc):
    """哪只手持拍。→ 'right' / 'left' / None

    挥拍时位移大的那只手腕就是持拍手。比"哪只手置信度高"可靠得多 ——
    置信度反映的是检测质量,不是谁在挥拍。

    参数是数组而不是 Track 对象:接口那边从 npz 读出来的就是数组,
    让它去造一个假的 Track 壳来糊弄函数,只会埋 bug(实测就炸了一次:
    壳对象没有 __len__)。
    """
    kp = np.asarray(kp); sc = np.asarray(sc)
    out = {}
    for name, idx in (("left", LWR), ("right", RWR)):
        p = kp[:, idx].astype(float).copy()
        p[sc[:, idx] < MIN_SCORE] = np.nan
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        d = d[np.isfinite(d)]
        out[name] = float(np.nanpercentile(d, 90)) if len(d) > 5 else 0.0
    if max(out.values()) <= 0:
        return None
    return "right" if out["right"] >= out["left"] else "left"


def facing(kp, sc):
    """身体朝向画面哪一边。→ 'left' / 'right' / None

    用肩膀在画面上的左右顺序判断。**这个值只作元数据记录,
    绝不能拿它去镜像统一朝向** —— 那会把正手和反手对调(见模块开头)。
    """
    kp = np.asarray(kp); sc = np.asarray(sc)
    ok = (sc[:, LSH] >= MIN_SCORE) & (sc[:, RSH] >= MIN_SCORE)
    if ok.sum() < 5:
        return None
    d = float(np.nanmedian(kp[ok, RSH, 0] - kp[ok, LSH, 0]))
    return "right" if d > 0 else "left"


def summarize(tid, kp, sc, frames, fps, W, H):
    """给标注台看的一条摘要。参数全是数组,不依赖 Track 对象。"""
    kp = np.asarray(kp); sc = np.asarray(sc); frames = np.asarray(frames)
    v = kp[sc >= MIN_SCORE]
    hs = []
    for k, s in zip(kp, sc):
        g = k[s >= MIN_SCORE]
        if len(g) >= MIN_VALID_JOINTS:
            hs.append((g[:, 1].max() - g[:, 1].min()) / H)
    # 手腕活动量:用来提示"这个人像是在打球"还是"站着不动"
    hand = racket_hand(kp, sc)
    wi = RWR if hand == "right" else LWR
    p = kp[:, wi].astype(float).copy()
    p[sc[:, wi] < MIN_SCORE] = np.nan
    dd = np.linalg.norm(np.diff(p, axis=0), axis=1)
    dd = dd[np.isfinite(dd)]
    torso = np.nanmedian(np.linalg.norm(
        (kp[:, LSH] + kp[:, RSH]) / 2 - (kp[:, LHIP] + kp[:, RHIP]) / 2, axis=1))
    return {
        "track_id": int(tid),
        "帧数": int(len(frames)),
        "起止秒": [round(float(frames[0]) / fps, 1), round(float(frames[-1]) / fps, 1)],
        "人高占画面": round(float(np.median(hs)), 3) if hs else 0.0,
        "画面位置": [round(float(np.median(v[:, 0])) / W, 3),
                     round(float(np.median(v[:, 1])) / H, 3)] if len(v) else None,
        "持拍手": hand,
        "朝向": facing(kp, sc),
        "手腕活动量": round(float(np.nanpercentile(dd, 90) / torso), 2)
        if len(dd) > 5 and torso and np.isfinite(torso) and torso > 1 else 0.0,
    }


def save(tracks, fps, out_path):
    """存成一个 npz。轨迹长度不一,用对象数组。"""
    np.savez_compressed(
        out_path,
        n_tracks=np.int32(len(tracks)),
        fps=np.float32(fps),
        ids=np.asarray([t.tid for t in tracks], dtype=np.int32),
        **{("kp_%d" % t.tid): np.asarray(t.kp, dtype=np.float32) for t in tracks},
        **{("sc_%d" % t.tid): np.asarray(t.sc, dtype=np.float32) for t in tracks},
        **{("fr_%d" % t.tid): np.asarray(t.frames, dtype=np.int32) for t in tracks},
    )
    return out_path


def load(path):
    """→ [{tid, kp(T,26,2), sc(T,26), frames(T,)}], fps"""
    z = np.load(path)
    out = []
    for tid in z["ids"]:
        out.append({"tid": int(tid), "kp": z["kp_%d" % tid],
                    "sc": z["sc_%d" % tid], "frames": z["fr_%d" % tid]})
    return out, float(z["fps"])
