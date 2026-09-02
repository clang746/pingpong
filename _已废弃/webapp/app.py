# -*- coding: utf-8 -*-
"""
乒乓球动作分析系统 — 网页界面(Streamlit)。

启动:
    C:\\Users\\23108\\Miniconda3\\envs\\Pose2Sim\\python.exe -m streamlit run app.py

设计原则(方案第 3 节"输出原则"):
    面向教练/选手,只展示 具体缺陷 + 图 + 白话,统计机器全部留在后台。
"""

import glob
import os
import sys

import streamlit as st

sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
from analyze_session import analyze, DEFAULT_XLSX  # noqa: E402

DATA_ROOT = r"E:\pingpong_data"

st.set_page_config(page_title="乒乓球动作分析系统", page_icon="🏓", layout="wide")


def find_sessions():
    """扫描含 Pose2Sim 输出(kinematics/*.mot)的会话目录。"""
    out = []
    for d in sorted(glob.glob(os.path.join(DATA_ROOT, "*"))) + \
            sorted(glob.glob(os.path.join(DATA_ROOT, "sessions", "*"))):
        if os.path.isdir(d) and glob.glob(os.path.join(d, "kinematics", "*.mot")):
            out.append(d)
    return out


# ---------------- 侧栏 ----------------
st.sidebar.title("🏓 乒乓球动作分析")
sessions = find_sessions()
if not sessions:
    st.sidebar.error(f"在 {DATA_ROOT} 下没有找到已完成 Pose2Sim 管线的会话目录")
    st.stop()
session = st.sidebar.selectbox(
    "选择拍摄会话", sessions, format_func=os.path.basename)
hand = st.sidebar.radio("持拍手", ["right", "left"],
                        format_func=lambda x: "右手" if x == "right" else "左手",
                        horizontal=True)
xlsx = st.sidebar.text_input("阈值登记表路径", DEFAULT_XLSX)
run = st.sidebar.button("▶ 运行分析", type="primary", use_container_width=True)
st.sidebar.caption("分析结果同时保存到该会话目录的 report/ 下,可离线查看。")

# ---------------- 主区 ----------------
st.title(f"动作分析 — {os.path.basename(session)}")

if run:
    with st.spinner("分段 → 规则检查 → 一致性对比 → 生成图表 …"):
        try:
            res = analyze(session, xlsx, hand)
        except SystemExit as e:
            st.error(str(e))
            st.stop()
    st.session_state["res"] = res

res = st.session_state.get("res")
if res is None:
    st.info("← 在左侧选择会话,点击「运行分析」")
    st.stop()

results = res["results"]
n_bad = sum(1 for r in results if r["状态"] == "超标")
n_core_bad = sum(1 for r in results if r["状态"] == "超标" and r.get("重要") == "核心")

c1, c2, c3, c4 = st.columns(4)
c1.metric("检出挥拍", f"{len(res['strokes'])} 次")
c2.metric("规则检查", f"{len(results)} 项")
c3.metric("超标项", f"{n_bad}", delta=None)
c4.metric("核心超标", f"{n_core_bad}",
          delta="需要关注" if n_core_bad else "全部达标",
          delta_color="inverse" if n_core_bad else "normal")

tab1, tab2, tab3 = st.tabs(["📈 角度与阶段", "📋 规则检查", "🔁 拍间一致性"])

with tab1:
    st.image(res["png_angles"], use_container_width=True)
    if res["strokes"]:
        st.markdown("**分段明细**")
        rows = [{"拍次": i,
                 "引拍开始": f"f{s['start']} ({s['start']/res['fps']:.2f}s)",
                 "触球": f"f{s['contact']} ({s['contact']/res['fps']:.2f}s)",
                 "随挥结束": f"f{s['follow_end']}",
                 "峰值腕速(m/s)": round(s["peak_speed"], 2)}
                for i, s in enumerate(res["strokes"], 1)]
        st.dataframe(rows, use_container_width=True, hide_index=True)

with tab2:
    icon = {"超标": "❌", "合格": "✅", "跳过": "⏭️"}
    order = {"超标": 0, "合格": 1, "跳过": 2}
    rows = [{"状态": f"{icon.get(r['状态'], '')} {r['状态']}",
             "动作/阶段": f"{r.get('动作', '')}/{r.get('阶段', '')}",
             "测量项": r.get("测量项", ""),
             "重要程度": r.get("重要", ""),
             "详情": r.get("详情", "")}
            for r in sorted(results, key=lambda r: order.get(r["状态"], 9))]
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.caption("阈值来源与可信级别见阈值登记表;未经教练确认/文献支持的阈值仅供参考。")

with tab3:
    if res["png_consistency"]:
        st.image(res["png_consistency"], use_container_width=True)
        st.caption("以第 1 拍为临时基准,只反映稳定性;正式参考模板等参考库/教练示范就位后替换。")
    else:
        st.info("检出挥拍不足 2 次,无法做拍间对比。")

with open(res["report_path"], "r", encoding="utf-8") as f:
    st.download_button("⬇ 下载完整报告 (Markdown)", f.read(),
                       file_name=f"{res['session_name']}_report.md")
