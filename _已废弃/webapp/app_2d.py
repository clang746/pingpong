# -*- coding: utf-8 -*-
"""
单机位 2D 动作诊断界面(Streamlit)。

与 app.py(3D管线,吃 .mot)不同:这个页面面向**单机位真实素材**,
读 batch_reference 已产出的分析结果(角度CSV/曲线图/关键帧),
选一个"选手"视频 + 一个技术基准 → 出教练级诊断。

不跑姿态推理(纯读缓存),因此秒开、不占算力。

启动:
    streamlit run app_2d.py --server.port 8502
数据来源:
    E:\\pingpong_data\\reference_analysis\\<技术>\\<视频>\\*_angles.csv
    E:\\pingpong_data\\reference_analysis\\<技术>\\_technique_stats.csv (聚合基准)
"""

import glob
import os
import re
import subprocess
import sys

import streamlit as st

sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
from compare_to_reference import (read_angle_csv, diagnose, load_ball_hits,
                                  apply_ball_filter, export_keyframes)  # noqa: E402
from player_radar import (compute_metrics, cohort_metrics, to_scores,
                          render_radar, DIMS)  # noqa: E402

ROOT = r"E:\pingpong_data\reference_analysis"
DATASET = r"E:\pingpong_data\dataset"
PYEXE = r"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe"
BALL_TRACKER = r"E:\乒乓球动作识别\analysis\ball_tracker.py"


def resolve_source_video(tech, folder_name):
    """从分析目录名反推 dataset 源视频路径(英文数据集命名可逆)。"""
    stem = re.sub(r"_[0-9a-f]{6}$", "", folder_name)
    for ext in (".mp4", ".mov", ".avi", ".MP4"):
        p = os.path.join(DATASET, tech, stem + ext)
        if os.path.exists(p):
            return p
    return None
VIEW_CN = {"side": "侧面", "back": "后方", "front_side": "正侧面",
           "front": "正面", "closeup": "特写", "wide": "全景"}

st.set_page_config(page_title="单机位动作诊断", page_icon="🏓", layout="wide")


def list_analyzed():
    """返回 {技术: [(视频名, 角度CSV路径, 目录)]}。"""
    out = {}
    for tech_dir in sorted(glob.glob(os.path.join(ROOT, "*"))):
        if not os.path.isdir(tech_dir):
            continue
        tech = os.path.basename(tech_dir)
        vids = []
        for csvp in sorted(glob.glob(os.path.join(tech_dir, "*", "*_angles.csv"))):
            vids.append((os.path.basename(os.path.dirname(csvp)), csvp,
                         os.path.dirname(csvp)))
        if vids:
            out[tech] = vids
    return out


def load_baseline(tech_dir):
    """读 _technique_stats.csv,返回 {视角: (mean,std,n)}。"""
    import csv as _csv
    p = os.path.join(tech_dir, "_technique_stats.csv")
    if not os.path.exists(p):
        return {}
    out = {}
    with open(p, encoding="utf-8-sig") as f:
        for r in _csv.DictReader(f):
            out[r["视角"]] = (float(r["触球肘角均值"]), float(r["标准差"] or 8),
                             int(r["样本数"]))
    return out


st.sidebar.title("🏓 单机位 2D 动作诊断")
data = list_analyzed()
if not data:
    st.sidebar.error(f"{ROOT} 下没有已分析结果。先跑 batch_reference.py。")
    st.stop()

tech = st.sidebar.selectbox("技术动作", list(data.keys()))
vids = data[tech]
vid_name = st.sidebar.selectbox("选手视频", [v[0] for v in vids])
sel = next(v for v in vids if v[0] == vid_name)

tech_dir = os.path.join(ROOT, tech)
baselines = load_baseline(tech_dir)
# 猜该视频视角
guessed_view = next((v for v in VIEW_CN.values() if v in vid_name), None) or \
    next((VIEW_CN[k] for k in VIEW_CN if f"__{k}__" in vid_name), None)

st.sidebar.markdown("**参考基准**")
has_baseline = bool(baselines)
if not has_baseline:
    st.sidebar.warning(f"该技术({tech})还没有聚合基准。\n"
                       "先对它跑 reference_stats.py 生成 _technique_stats.csv,"
                       "或在下方手动输入**本技术**的正确基准(切勿沿用别的技术)。")
options = (["聚合基准(推荐)", "手动输入"] if has_baseline else ["手动输入"])
mode = st.sidebar.radio("基准来源", options, label_visibility="collapsed")
if mode == "聚合基准(推荐)":
    view_opts = list(baselines.keys())
    default_i = view_opts.index(guessed_view) if guessed_view in view_opts else 0
    view = st.sidebar.selectbox("参考视角(须与选手同视角!)", view_opts, index=default_i)
    ref_mean, ref_std, ref_n = baselines[view]
    st.sidebar.caption(f"{view}: {ref_mean:.0f}°±{ref_std:.0f}° (N={ref_n})")
else:
    st.sidebar.caption("⚠️ 手动值必须是**当前技术**的参考肘角,别套用其他技术。")
    ref_mean = st.sidebar.number_input("参考触球肘角均值(°)", value=110.0)
    ref_std = st.sidebar.number_input("标准差(°)", value=8.0)
    ref_n = "手动"
tol = st.sidebar.slider("容差(°)", 5, 25, 12)

st.title(f"动作诊断 — {tech}")
st.caption(f"选手视频: {vid_name}")

if guessed_view and mode == "聚合基准(推荐)":
    st.info(f"提示:该视频疑似「{guessed_view}」视角。**务必**确保参考基准也是同视角"
            "——实测同一动作不同视角肘角可差一倍。")

src_video = resolve_source_video(tech, vid_name)
ball_csv = os.path.join(sel[2], f"{vid_name}_ball.csv")

res = diagnose(read_angle_csv(sel[1]), ref_mean, ref_std, tol)
if "error" in res:
    st.error(res["error"])
    st.stop()

# —— 球事件过滤(有球轨迹缓存则自动应用)——
if os.path.exists(ball_csv):
    use_ball = st.sidebar.checkbox("球事件过滤真挥拍(推荐)", value=True)
    if use_ball:
        hits = load_ball_hits(ball_csv)
        res, n_junk = apply_ball_filter(res, hits, tol)
        if n_junk:
            st.success(f"球过滤: 剔除 {n_junk} 个无球印证的假挥拍"
                       f"(捡球/走动),保留 {res['n']} 个真击球")
elif src_video:
    if st.sidebar.button("🎾 生成球轨迹(约1-3分钟)"):
        with st.spinner("追踪球轨迹中…"):
            r = subprocess.run([PYEXE, BALL_TRACKER, src_video,
                                "--csv", ball_csv],
                               capture_output=True, timeout=900)
        if os.path.exists(ball_csv):
            st.rerun()
        else:
            st.error("球追踪失败: " + r.stderr.decode("utf-8", "ignore")[-300:])
    st.sidebar.caption("生成后可自动剔除捡球/走动的假挥拍")

c1, c2, c3, c4 = st.columns(4)
c1.metric("检出挥拍", f"{res['n']} 拍")
c2.metric("合格率", f"{res['ok_rate']}%")
c3.metric("偏伸直", f"{res['n_high']} 拍")
c4.metric("偏屈", f"{res['n_low']} 拍")

st.subheader("总体诊断")
for tag, msg in res["findings"]:
    (st.success if tag == "好" else st.warning)(msg)
if not res["findings"]:
    st.write("无突出问题。")

col_l, col_r = st.columns(2)
with col_l:
    st.subheader(f"最需关注的挥拍")
    rows = [{"时间(s)": s["t"], "触球肘角(°)": s["elbow"],
             "偏差(°)": f"{'+' if s['dev']>0 else ''}{s['dev']:.0f}",
             "方向": "偏伸直" if s["dev"] > 0 else "偏屈"}
            for s in res["worst"][:8]]
    st.dataframe(rows, use_container_width=True, hide_index=True)
with col_r:
    st.subheader("角度曲线与挥拍时刻")
    curves = glob.glob(os.path.join(sel[2], "*_curves.png"))
    if curves:
        st.image(curves[0], use_container_width=True)

st.subheader("选手水平雷达(同技术组内百分位)")
radar_png = os.path.join(sel[2], "radar.png")
ball_for_radar = ball_csv if os.path.exists(ball_csv) else None
rcol1, rcol2 = st.columns([3, 2])
with rcol1:
    if not os.path.exists(radar_png):
        if st.button("📊 生成水平雷达(约几秒)"):
            with st.spinner(f"以 {tech} 全组为对照计算中…"):
                cohort = cohort_metrics(tech)
                raw = compute_metrics(sel[1], ball_for_radar)
                scores = to_scores(raw, cohort)
                render_radar(scores, f"选手水平雷达 — {vid_name}", radar_png)
            st.rerun()
        else:
            st.caption("点按钮生成。带球轨迹的视频维度更全(速度/弧线/落点)。")
    else:
        st.image(radar_png, use_container_width=True)
        if st.button("重新生成雷达"):
            os.remove(radar_png)
            st.rerun()
with rcol2:
    st.caption("**维度说明**")
    st.markdown(
        "- 速度/力量/动作规范/稳定性:可靠\n"
        "- 弧线*/落点*:可测但含义需教练解读\n"
        "- **旋转:单机位无法测量,故不含**(非遗漏)\n"
        "- 分数=同组百分位,非绝对定级\n"
        "- 无球轨迹时速度/弧线/落点会缺(留空)")

st.subheader("问题拍关键帧(带骨架,取帧已按 -0.12s 触球标定修正)")
flag_dir = os.path.join(sel[2], "flagged_keyframes")
flagged = sorted(glob.glob(os.path.join(flag_dir, "*.jpg")))
if flagged:
    st.image(flagged[:6], width=300)
elif src_video:
    if st.button("📸 导出最严重挥拍的关键帧(约20秒)"):
        with st.spinner("加载姿态模型并截取关键帧…"):
            export_keyframes(src_video, res["worst"][:5], flag_dir)
        st.rerun()
else:
    st.caption("找不到源视频,无法导出问题拍关键帧。")

st.subheader("挥拍瞬间样例(批处理自动截取)")
kfs = sorted(glob.glob(os.path.join(sel[2], "*_kf*.jpg")))
if kfs:
    st.image(kfs[:4], width=260)
else:
    st.caption("该视频无关键帧截图。")

st.caption("⚠️ 单机位2D画面内角度诊断,视角须与参考一致;具体数字需真参考校准+教练确认。")
