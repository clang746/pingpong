# -*- coding: utf-8 -*-
"""任务-031 第 0 步：列出可用场次（只读，不写库、不改平台）。

做什么
  从真库（file:...?mode=ro）读 table_calib(src='human') 的 20 个场次，
  剔除 table_unusable 里的；每个场次查 videos 表拿视频 id/stored_path/宽高/fps。
  镜头判定用两份 json（任务单指的「011 不动区间 + 012 漂移结论」）：
    - E:/pingpong_data/_wb_011/camera_segments.json：longest_still_range_frame（最长不动区间，帧）
    - E:/pingpong_data/_wb_012/camera_segments.json：ORB 重做版，calib_frame、
      usable_5px/usable_20px/usable_40px（相对标定帧向前/向后各可用多少秒）、
      off_median_px/off_p90_px、drift_slope_px_per_sec、drift_linear_r2
  可用窗口 = 011 不动区间 ∩ (calib_frame ± usable_20px×fps)；窗口 ≥5 s 才可用。
  001 那种「斜率大 + R² 高」的单向摇（012 结论：28 px/s、R²=0.78）直接弃。
  坐标对得上检查：四角标在 E:/pingpong_data/platform/table_bg/<ref_video_id>.jpg；
  只对「参考视频本身」硬卡 bg 图宽高 vs open_video 宽高；同场次其他视频分辨率不同
  是正常的（切片），记角点缩放比 = 宽_视频 / 宽_bg。

命令
  python analysis/spin31_sessions.py            # 生成 _wb_031/sessions.csv
  python analysis/spin31_sessions.py --verbose  # 额外打印每行判断

输出  E:/pingpong_data/_wb_031/sessions.csv
  列：场次, 视频, stored_path, fps, 宽_库, 高_库, 宽_bg, 高_bg, 宽_视频, 高_视频,
      角点缩放比, 四角像素, 背景参考视频, 标定帧_012, 镜头不动区间_帧, 漂移窗口_帧,
      可用窗口_帧, 窗口长_s, 中位漂移px1920, P90漂移px1920, 漂移斜率px每秒,
      能不能用, 原因
单位  像素均为「转正后画面」像素；漂移已归一到 1920 宽（px@1920）。
"""
import argparse
import csv
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 路径一律从环境变量读，默认值是负责人本机的布局（组员按自己的目录改这两个变量即可）
PINGPONG_DATA = os.environ.get("PINGPONG_DATA", r"E:/pingpong_data")
SPIN31_ROOT = os.environ.get("SPIN31_ROOT", os.path.join(PINGPONG_DATA, "_wb_031"))
DB = "file:" + os.path.join(PINGPONG_DATA, "platform", "pingpong.db").replace("\\", "/") + "?mode=ro"
BG_DIR = os.path.join(PINGPONG_DATA, "platform", "table_bg")
SEG011 = os.environ.get("SPIN31_SEG011", os.path.join(PINGPONG_DATA, "_wb_011", "camera_segments.json"))
SEG012 = os.environ.get("SPIN31_SEG012", os.path.join(PINGPONG_DATA, "_wb_012", "camera_segments.json"))
OUT = os.path.join(SPIN31_ROOT, "sessions.csv")

MIN_WINDOW_SEC = 5.0       # 可用窗口至少 5 秒
DRIFT_KEY = "usable_20px"  # 主口径：相对标定帧漂移 ≤20 px 的秒数


def bg_size(vid):
    """背景图尺寸（只读文件头，程序不看图内容）。"""
    import cv2
    p = os.path.join(BG_DIR, "%s.jpg" % vid)
    if not os.path.exists(p):
        return None
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    return img.shape[1], img.shape[0]  # (w, h)


def video_size(path):
    """open_video 转正后的画面尺寸（只读元数据）。"""
    import cv2
    from analysis.video_io import open_video
    cap = open_video(path)
    if not cap.isOpened():
        return None
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    return int(w), int(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    con = sqlite3.connect(DB, uri=True)
    con.row_factory = sqlite3.Row
    unusable = {r["session_key"]: r["reason"]
                for r in con.execute("select session_key,reason from table_unusable")}
    calibs = con.execute(
        "select session_key,corners,ref_video_id,center_score from table_calib "
        "where src='human'").fetchall()
    s011 = json.load(open(SEG011, encoding="utf-8")) if os.path.exists(SEG011) else {}
    s012 = json.load(open(SEG012, encoding="utf-8")) if os.path.exists(SEG012) else {}

    rows = []
    for c in calibs:
        sk = c["session_key"]
        if sk in unusable:
            rows.append(dict(场次=sk, 视频="", stored_path="", fps="", 宽_库="", 高_库="",
                             宽_bg="", 高_bg="", 宽_视频="", 高_视频="", 角点缩放比="",
                             四角像素="", 背景参考视频="", 标定帧_012="", 镜头不动区间_帧="",
                             漂移窗口_帧="", 可用窗口_帧="", 窗口长_s="", 中位漂移px1920="",
                             P90漂移px1920="", 漂移斜率px每秒="",
                             能不能用="否", 原因="在 table_unusable：%s" % unusable[sk]))
            continue
        corners = json.loads(c["corners"])
        vids = con.execute(
            "select id,orig_name,stored_path,width,height,fps,status from videos "
            "where session_key=? order by id", (sk,)).fetchall()
        g11 = s011.get(sk)
        g12 = s012.get(sk)

        for v in vids:
            vid, sp, w_db, h_db, fps, status = (v["id"], v["stored_path"],
                v["width"], v["height"], v["fps"], v["status"])
            row = dict(场次=sk, 视频=vid, stored_path=sp or "", fps=fps if fps else "",
                       宽_库=w_db if w_db is not None else "",
                       高_库=h_db if h_db is not None else "",
                       宽_bg="", 高_bg="", 宽_视频="", 高_视频="", 角点缩放比="",
                       四角像素=";".join("%.0f,%.0f" % (p[0], p[1]) for p in corners),
                       背景参考视频=c["ref_video_id"],
                       标定帧_012=g12.get("calib_frame") if g12 else "",
                       镜头不动区间_帧="", 漂移窗口_帧="", 可用窗口_帧="", 窗口长_s="",
                       中位漂移px1920=g12.get("off_median_px") if g12 else "",
                       P90漂移px1920=g12.get("off_p90_px") if g12 else "",
                       漂移斜率px每秒=(round(g12["drift_slope_px_per_sec"], 2)
                                       if g12 and g12.get("drift_slope_px_per_sec") is not None else ""),
                       能不能用="", 原因="")

            reasons = []
            ok = True
            if status != "processed":
                ok = False
                reasons.append("status=%s" % status)
            if not fps:
                ok = False
                reasons.append("fps 缺失")

            # ---- 镜头窗口：011 不动区间 ∩ 012 标定帧±usable_20px
            win = None
            if g11 and g11.get("longest_still_range_frame"):
                lo1, hi1 = g11["longest_still_range_frame"]
                row["镜头不动区间_帧"] = "%d-%d" % (lo1, hi1)
            if g12 and g12.get(DRIFT_KEY) and g12.get("calib_frame") is not None:
                f0 = g12["calib_frame"]
                before, after = g12[DRIFT_KEY]           # 秒
                lo2 = f0 - before * (fps or 30)
                hi2 = f0 + after * (fps or 30)
                row["漂移窗口_帧"] = "%d-%d" % (round(lo2), round(hi2))
                if g11 and g11.get("longest_still_range_frame"):
                    lo1, hi1 = g11["longest_still_range_frame"]
                    lo, hi = max(lo1, lo2), min(hi1, hi2)
                else:
                    lo, hi = lo2, hi2
                if hi > lo:
                    win = (int(round(lo)), int(round(hi)))
                    row["可用窗口_帧"] = "%d-%d" % win
                    row["窗口长_s"] = round((hi - lo) / (fps or 30), 1)
            if win is None or (win[1] - win[0]) / (fps or 30) < MIN_WINDOW_SEC:
                ok = False
                reasons.append("可用窗口不足 %.0f s（011 不动区间/012 漂移窗口取交集）" % MIN_WINDOW_SEC)
            if g12 and (g12.get("drift_slope_px_per_sec") or 0) > 20 \
                    and (g12.get("drift_linear_r2") or 0) > 0.6:
                ok = False
                reasons.append("单向摇（斜率 %.0f px/s、R²=%.2f，任务-012 结论）"
                               % (g12["drift_slope_px_per_sec"], g12["drift_linear_r2"]))

            # ---- 宽高：bg 图 vs open_video；只有参考视频硬卡
            wv = hv = None
            if sp and os.path.exists(sp):
                s = video_size(sp)
                if s:
                    wv, hv = s
            if wv:
                row["宽_视频"], row["高_视频"] = wv, hv
            is_ref = str(vid) == str(c["ref_video_id"])
            wbg = hbg = None
            s = bg_size(c["ref_video_id"])
            if s:
                wbg, hbg = s
                if is_ref:
                    row["宽_bg"], row["高_bg"] = wbg, hbg
            if is_ref and wv and wbg and (wv, hv) != (wbg, hbg):
                ok = False
                reasons.append("参考视频宽高和 bg 图不一致 bg=%dx%d video=%dx%d"
                               % (wbg, hbg, wv, hv))
            if is_ref and not wbg:
                ok = False
                reasons.append("bg 标定图不存在 table_bg/%s.jpg" % c["ref_video_id"])
            if wv and wbg:
                row["角点缩放比"] = round(wv / wbg, 4)
            if not wv:
                ok = False
                reasons.append("视频打不开或文件不在")
            # 库宽高可能未转正，不做硬判，只在和视频方向不同时备注
            if w_db and h_db and wv and ((w_db > h_db) != (wv > hv)):
                reasons.append("备注:库宽高疑似未转正(库%dx%d 视频%dx%d)" % (w_db, h_db, wv, hv))

            row["能不能用"] = "是" if ok else "否"
            row["原因"] = "; ".join(reasons)
            rows.append(row)
            if a.verbose:
                print(sk, vid, row["能不能用"], row["原因"])

    con.close()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cols = ["场次", "视频", "stored_path", "fps", "宽_库", "高_库", "宽_bg", "高_bg",
            "宽_视频", "高_视频", "角点缩放比", "四角像素", "背景参考视频", "标定帧_012",
            "镜头不动区间_帧", "漂移窗口_帧", "可用窗口_帧", "窗口长_s", "中位漂移px1920",
            "P90漂移px1920", "漂移斜率px每秒", "能不能用", "原因"]
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    usable = [r for r in rows if r["能不能用"] == "是"]
    print("→ %s  共 %d 行，能用 %d 行" % (OUT, len(rows), len(usable)))
    for r in usable:
        print("  可用: %-30s vid=%-4s %sx%s fps=%-5s 窗口%s(%ss) 漂移%s px@1920" % (
            r["场次"], r["视频"], r["宽_视频"], r["高_视频"], r["fps"],
            r["可用窗口_帧"], r["窗口长_s"], r["中位漂移px1920"]))


if __name__ == "__main__":
    main()
