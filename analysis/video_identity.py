# -*- coding: utf-8 -*-
"""分析目录的身份旁证 —— 这个目录里的骨架,到底是哪一段视频跑出来的。

## 为什么要有这个文件

分析目录的名字(`batch_reference.ascii_safe`)只哈希**文件名**,不看内容:

    md5("ball_trajectory__back__001.mp4")[:6]  ->  ae077c

于是 `dataset/backhand_push_block/` 和 `dataset/forehand_drive/` 下两段
**同名但完全不同**的片子,拿到同一个目录名 `ball_trajectory__back__001_ae077c`
(一段 2.0MB/37.7s,一段 7.7MB/38.5s)。2026-09-20 盘上有 16 组这样的真撞车。

后果不是报错,是**静默配错**:`retrain_with_labels` 当时按字母序猜子集,
把 11 条 forehand_drive 的标注配到了 backhand_push_block 那段的骨架上,
错样本进了正式模型,谁也没发现。

改目录名的代价太大(145 个分析目录、关键帧目录、4 张 CSV 的视频名列、
`_取样台账.csv`、`excluded_videos`、`video_dedup` 的规范 id、库里 45 行的
work_dir 全挂在旧 id 上),所以:

  1. **老目录保持原名、id 不改**,但每个目录里放一份身份旁证(这个文件);
  2. **新产出的目录名带内容指纹**(`_c<6位>`),同名不同片不会再撞;
  3. 取标注一律按 (子集, 视频) 或库里的 video_id,绝不只按文件名。

## 指纹取什么

大小 + **前 8MB 的 md5**,跟平台库 `videos.content_hash` 用的是同一套
(backend/db.py),这样盘上和库里说的是同一种身份。整片哈希对 GB 级素材太慢,
前 8MB 已经覆盖容器头 + 首个 GOP,不同的片子几乎不可能一样;再加上大小、
时长、分辨率、fps 一起比,撞上的概率可以不考虑。

## 怎么用

    python analysis/video_identity.py                 # 体检:逐目录比对,只报不改
    python analysis/video_identity.py --write         # 补写旁证 + 扩 _index.csv 的列
    python analysis/video_identity.py --subset matches
"""

import argparse
import csv
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SIDECAR = "_源文件身份.json"       # 放在分析目录里,跟骨架一起走
HEAD_BYTES = 8 * 1024 * 1024       # 与 backend/db.py 的 content_hash 一致
# _index.csv 新增的列(旧列一个不动,老文件读进来缺这几列就是空)
ID_COLS = ["源文件大小", "前8MB哈希", "时长秒", "指纹"]


def head_md5(path, n=HEAD_BYTES):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read(n))
    return h.hexdigest()


def probe(path):
    """读视频元信息 -> (时长秒, 分辨率, fps)。读不出来就给 None,不抛。"""
    try:
        from video_io import open_video
        import cv2
    except Exception:
        return None, None, None
    cap = open_video(path)
    if not cap.isOpened():
        return None, None, None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    dur = round(n / fps, 2) if fps else None
    return dur, (f"{w}x{h}" if w and h else None), (round(fps, 3) if fps else None)


def fingerprint(path):
    """一段源视频的身份。文件不在就抛 FileNotFoundError,调用方接住报出来。"""
    st = os.stat(path)
    hm = head_md5(path)
    dur, res, fps = probe(path)
    return {"原文件名": os.path.basename(path),
            "源文件大小": st.st_size,
            "前8MB哈希": hm,
            "时长秒": dur,
            "分辨率": res,
            "fps": fps,
            "指纹": tag_of(st.st_size, hm)}


def tag_of(size, head_hash):
    """内容指纹:大小 + 前8MB哈希 再压成 6 位,够短能进目录名。"""
    return hashlib.md5(f"{size}:{head_hash}".encode()).hexdigest()[:6]


def tag(path):
    st = os.stat(path)
    return tag_of(st.st_size, head_md5(path))


def tagged_name(safe, path):
    """新分析目录的名字:老的安全名后面缀上内容指纹。

    **只给新目录用。**老目录改名会牵动 145 个目录和 5 张表里的 id,
    改不得 —— 老目录靠旁证文件认身份。
    """
    return f"{safe}_c{tag(path)}"


# 源文件怎么找到的。**只有 strict 这一条能用来判"两段是不是同一片子"** ——
# 另外两条都是按名字找的,而同名不同片正是这个文件要防的那个坑
# (任务 12 就栽在"源文件找不到就按文件名全局搜",两边搜到同一个文件,
#  真撞车被判成了"同一段跑两遍")。
BY_PATH = "strict"            # dataset/<子集>/<相对路径>,当初记在 _index.csv 里
BY_ID = "ascii_cache按id"     # dataset/_ascii_cache/<安全名>.<ext>
BY_NAME = "unlabeled按文件名"  # dataset/unlabeled/<原文件名>,素材归位后的去处
NAME_BASED = (BY_ID, BY_NAME)  # 按名字找到的,内容存疑


def resolve_source(ds, sub, rel, safe):
    """找这个分析目录的源文件 -> (路径, 怎么找到的)。找不到给 (None, None)。

    三条都是查记录,不做全局搜索:
      ① `dataset/<子集>/<相对路径>` —— _index.csv 当初记的原路径,唯一可靠的一条;
      ② `dataset/_ascii_cache/<安全名>.*` —— 王老师那批按安全名缓存的副本;
      ③ `dataset/unlabeled/<原文件名>` —— 素材归位后统一挪到的那个平目录。
    ②③ 都是按名字对上的,同名不同片时会指向同一个文件,所以标成存疑。
    """
    if rel:
        cand = os.path.join(ds, sub, rel)
        if os.path.exists(cand):
            return cand, BY_PATH
    cache = os.path.join(ds, "_ascii_cache")
    if os.path.isdir(cache):
        for f in os.listdir(cache):
            if os.path.splitext(f)[0] == safe:
                return os.path.join(cache, f), BY_ID
    if rel:
        cand = os.path.join(ds, "unlabeled", os.path.basename(rel))
        if os.path.exists(cand):
            return cand, BY_NAME
    return None, None


def sidecar_path(analysis_dir):
    return os.path.join(analysis_dir, SIDECAR)


def read_sidecar(analysis_dir):
    p = sidecar_path(analysis_dir)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def write_sidecar(analysis_dir, src_path, extra=None, how=BY_PATH):
    """给分析目录写身份旁证,返回写进去的内容。"""
    fp = fingerprint(src_path)
    fp["相对路径"] = extra.get("相对路径") if extra else None
    fp["来源解析"] = how
    fp["内容存疑"] = (how in NAME_BASED)   # 按名字找到的源文件,不能当身份证据
    fp["记录时间"] = __import__("time").strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(analysis_dir, exist_ok=True)
    with open(sidecar_path(analysis_dir), "w", encoding="utf-8") as f:
        json.dump(fp, f, ensure_ascii=False, indent=1)
    return fp


def diff(old, new):
    """两份身份有哪些对不上 -> [人话说明]。只比两边都有值的字段。"""
    out = []
    for k, label in (("源文件大小", "大小"), ("前8MB哈希", "前8MB哈希"),
                     ("时长秒", "时长"), ("分辨率", "分辨率"), ("fps", "fps")):
        a, b = old.get(k), new.get(k)
        if a in (None, "") or b in (None, ""):
            continue
        if k == "时长秒":
            try:
                if abs(float(a) - float(b)) <= 0.05:
                    continue
            except (TypeError, ValueError):
                pass
        if str(a) != str(b):
            out.append(f"{label}: 旁证 {a} ≠ 现在 {b}")
    return out


def check_dir(analysis_dir, src_path):
    """分析目录的旁证跟源文件对不对得上 -> (结论, 说明列表)。

    结论: ok / 无旁证 / 源文件不在 / 对不上
    """
    old = read_sidecar(analysis_dir)
    if old is None:
        return "无旁证", []
    if not os.path.exists(src_path):
        return "源文件不在", [src_path]
    d = diff(old, fingerprint(src_path))
    return ("对不上" if d else "ok"), d


# ---------------- 体检 / 补写 ----------------

def _index_rows(sub_dir):
    p = os.path.join(sub_dir, "_index.csv")
    if not os.path.exists(p):
        return p, [], []
    for enc in ("utf-8-sig", "gbk", "gb18030"):
        try:
            with open(p, encoding=enc) as f:
                r = csv.DictReader(f)
                return p, list(r), list(r.fieldnames or [])
        except UnicodeDecodeError:
            continue
    return p, [], []


def _save_index(path, rows, cols):
    keys = list(cols)
    for c in ID_COLS:
        if c not in keys:
            keys.append(c)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def audit(subsets=None, write=False):
    ra = P.REFERENCE_ANALYSIS
    ds = P.DATASET
    stat = {"ok": 0, "无旁证": 0, "源文件不在": 0, "对不上": 0, "新写": 0,
            "索引里没有": 0}
    bad = []
    by_tag = {}      # 内容指纹 -> [(子集, 安全名)],**只收 strict 解析的**
    shared = {}      # 按名字兜底找到的源文件 -> 谁在用它
    for sub in sorted(os.listdir(ra)):
        sub_dir = os.path.join(ra, sub)
        if not os.path.isdir(sub_dir):
            continue
        if subsets and sub not in subsets:
            continue
        idx_path, rows, cols = _index_rows(sub_dir)
        by_safe = {r.get("安全名"): r for r in rows if r.get("安全名")}
        changed = False
        for name in sorted(os.listdir(sub_dir)):
            d = os.path.join(sub_dir, name)
            if not os.path.isdir(d) or name.startswith("_"):
                continue
            r = by_safe.get(name)
            if not r:
                stat["索引里没有"] += 1
                bad.append((sub, name, "索引里没有", ["_index.csv 里查不到这个安全名"]))
                continue
            rel = (r.get("相对路径") or r.get("原文件名") or "").strip()
            src, how = resolve_source(ds, sub, rel, name)
            if src is None:
                stat["源文件不在"] += 1
                bad.append((sub, name, "源文件不在",
                            [f"{sub}/{rel} 不在,_ascii_cache 和 unlabeled 里也没有"]))
                continue
            if how in NAME_BASED:
                shared.setdefault(src, []).append((sub, name, how))
            verdict, notes = check_dir(d, src)
            if verdict in ("无旁证", "源文件不在") and write:
                fp = write_sidecar(d, src, r, how)
                r.update({k: fp.get(k) for k in ID_COLS})
                changed = True
                stat["新写"] += 1
                if how == BY_PATH:
                    by_tag.setdefault(fp["指纹"], []).append((sub, name))
                continue
            if verdict == "ok":
                sc = read_sidecar(d) or {}
                if sc.get("指纹") and sc.get("来源解析", BY_PATH) == BY_PATH:
                    by_tag.setdefault(sc["指纹"], []).append((sub, name))
                if write and not all(r.get(c) for c in ID_COLS):
                    r.update({k: sc.get(k) for k in ID_COLS})
                    changed = True
            stat[verdict] = stat.get(verdict, 0) + 1
            if verdict != "ok":
                bad.append((sub, name, verdict, notes))
        if write and changed:
            _save_index(idx_path, rows, cols)
            print(f"  [写] {idx_path}")

    print("\n=== 分析目录身份体检 ===")
    for k, v in stat.items():
        if v:
            print(f"   {k}: {v}")
    if bad:
        print(f"\n有问题的 {len(bad)} 个目录:")
        for sub, name, verdict, notes in bad:
            print(f"   [{verdict}] {sub}/{name}" + (f"  {'; '.join(map(str, notes))}" if notes else ""))
    multi = {k: v for k, v in shared.items() if len(v) > 1}
    if shared:
        print(f"\n按名字兜底找到源文件的目录: {sum(len(v) for v in shared.values())} 个"
              "(原路径已不在盘上,旁证里标了'内容存疑')")
        if multi:
            print(f"   其中 {len(multi)} 个源文件被多个分析目录共用 —— "
                  "**不能据此判定它们是同一段视频**,只能说按名字对上了:")
            for src, lst in sorted(multi.items()):
                who = ", ".join(f"{s2}/{n2}" for s2, n2, _ in lst)
                print(f"      {os.path.basename(src)} <- {who}")
    dup_name = {}
    for tg, lst in by_tag.items():
        for sub, name in lst:
            dup_name.setdefault(name, set()).add(tg)
    collide = {n: t for n, t in dup_name.items() if len(t) > 1}
    if collide:
        print(f"\n**同名不同片(真撞车,按原路径指纹判的)** {len(collide)} 组 "
              "—— 取标注必须带子集:")
        for n, t in sorted(collide.items()):
            where = [f"{s}" for tg in t for s, nm in by_tag[tg] if nm == n]
            print(f"   {n}: {len(t)} 段不同内容,在 {'/'.join(sorted(where))}")
    return stat, bad


def main():
    ap = argparse.ArgumentParser(description="分析目录身份旁证:体检与补写")
    ap.add_argument("--write", action="store_true",
                    help="给没有旁证的目录补写,并把指纹列写进 _index.csv")
    ap.add_argument("--subset", nargs="*", help="只看这几个子集")
    a = ap.parse_args()
    audit(set(a.subset) if a.subset else None, a.write)


if __name__ == "__main__":
    main()
