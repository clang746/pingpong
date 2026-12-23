#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任务-032 · 第 4 步：把各方案的 3D 结果做成一个能逐帧看的对比网页。

为什么是网页而不是一堆图
------------------------
任务单第 5 步要「等用户看图」。静态图只能看几个瞬间，而「人做得准不准」
恰恰要看连续帧里的手脚有没有跳、有没有反关节、深度有没有突然翻面。
所以做成一个能拖时间轴、能切方案、能三视图同看的小页面，用户自己翻。

页面内容
--------
- 左：2D 面板，画平台骨架 kp2d（Halpe26 前 17 点）与人框，和模型看到的输入一致
- 右上：三视图（正视 X-Y / 侧视 Z-Y / 俯视 X-Z），同一帧同时看
- 右下：指标卡（重投影、IoU、身高、骨长CV、着地离散、焦距来源）
- 顶部：片段选择 + 方案切换 + 播放

所有数据内嵌成一个 JSON，不依赖网络，直接双击能开。

用法
----
  python hum32_view.py --npz-dir E:/pingpong_data/_wb_032/npz --out 任务032-对比.html
  python hum32_view.py --self-test
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

COCO17 = ["nose", "l_eye", "r_eye", "l_ear", "r_ear",
          "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip",
          "l_knee", "r_knee", "l_ankle", "r_ankle"]

BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def load_item(path):
    """读一个 npz，压成前端够用的最小结构（3 位小数，够看不够撑）。"""
    d = np.load(path, allow_pickle=True)
    st = {}
    if "settings" in d:
        try:
            st = json.loads(str(d["settings"]))
        except Exception:
            st = {}
    j = np.asarray(d["joints_cam"], dtype=np.float64)
    # 统一到「z 向上」的右手系，和 _wb_011/对照/3D查看.html 完全一致：
    #   (X, Y, Z) = (x_cam, z_cam, -y_cam)
    # 相机系是 x 右 / y 下 / z 前；Z=-y 让头在上，X×Y=-y=Z 仍是右手系。
    # 早先我改成 y 向上却没同步改 makeBasis 里的退化判断（原版判 f[2]），
    # 结果俯仰接近竖直时基向量会算歪——这就是「拖动时感觉怪」的原因。
    jz = np.stack([j[..., 0], j[..., 2], -j[..., 1]], axis=-1)
    flat = jz.reshape(-1, 3)
    okp = np.isfinite(flat).all(1)
    if okp.any():
        p_ok = flat[okp]
        lo, hi = p_ok.min(0), p_ok.max(0)
        center = (lo + hi) / 2.0
        radius = float(np.linalg.norm(p_ok - center, axis=1).max())
    else:
        center, radius = np.zeros(3), 1.0

    item = {
        "name": os.path.basename(path).replace(".npz", ""),
        "method": str(d["method"]) if "method" in d else "",
        "video_id": st.get("video_id"), "start": st.get("start"), "end": st.get("end"),
        "track_id": int(d["track_id"]) if "track_id" in d else None,
        "focal": st.get("focal"), "focal_source": st.get("focal_source"),
        "focal_note": st.get("focal_note", ""),
        "session_key": st.get("session_key", ""),
        "width": st.get("width"), "height": st.get("height"),
        "person_confidence": st.get("person_confidence"),
        "votes": st.get("votes"),
        "frames": int(j.shape[0]),
        "fps": float(d["fps"]) if "fps" in d.files else 30.0,
        "first_frame": int(d["frames"][0]) if "frames" in d else 0,
        "j": np.round(jz, 3).tolist(),
        # 包围球：前端按它自动取景，保证人正好填满画面
        "center": [round(float(v), 3) for v in center],
        "radius": round(float(radius), 3),
        # 地板网格的高度：用这段里最低的关节点，网格就画在脚下
        "ground_z": round(float(np.nanmin(flat[okp][:, 2])) if okp.any() else 0.0, 3),
    }
    if "kp2d" in d:
        kp = np.asarray(d["kp2d"], dtype=np.float64)
        item["kp"] = np.round(kp, 1).tolist()
    if "bbx_xyxy" in d:
        item["bbx"] = np.round(np.asarray(d["bbx_xyxy"], dtype=np.float64), 1).tolist()
    return item


def build_html(items, videos=None, title="任务-032 · 3D 人对比"):
    """把数据塞进 HTML 模板。模板与数据分离，调样式不用动这个脚本。"""
    data = json.dumps({"items": items, "bones": BONES, "joints": COCO17,
                       "videos": videos or {}},
                      ensure_ascii=False, separators=(",", ":"))
    tpl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "hum32_view_template.html")
    with open(tpl_path, encoding="utf-8") as fh:
        tpl = fh.read()
    return tpl.replace("__TITLE__", title).replace("__DATA__", data)


def self_test():
    ok = True
    # 1) 骨架边数应与 COCO17 的 16 根骨一致
    print("  1) 骨数 = %d（应为 16）" % len(BONES))
    ok &= len(BONES) == 16
    # 2) 所有端点都在 0..16 内
    flat = [i for b in BONES for i in b]
    print("  2) 端点范围 = %d..%d" % (min(flat), max(flat)))
    ok &= min(flat) >= 0 and max(flat) <= 16
    # 3) 造一个最小 item，生成的 HTML 必须自包含（无外链）且能塞进 JSON
    n = 3
    item = {"name": "t", "video_id": 1, "start": 0, "end": 2, "track_id": 0,
            "focal": 1000.0, "focal_source": "pnp", "width": 1280, "height": 720,
            "frames": n, "first_frame": 0,
            "j": np.zeros((n, 17, 3)).tolist(),
            "kp": np.zeros((n, 17, 3)).tolist(),
            "bbx": np.zeros((n, 4)).tolist(),
            "metrics": {"height_m": 1.7}}
    html = build_html([item])
    # 「无外链」= 不引用任何外部资源。批注接口 http://127.0.0.1:8620 是本机平台，
    # 不算外链（页面在 file:// 下要跨源写库，必须写全地址），单独放行。
    import re as _re
    exts = _re.findall(r'(?:src|href)\s*=\s*["\']https?://', html)
    hosts = [u for u in _re.findall(r'https?://[^\s"\'<>)]+', html)
             if "127.0.0.1:8620" not in u]
    print("  3) HTML 长度 %d 字节，外部资源 %d 处、非本机地址 %d 个（都应为 0）"
          % (len(html), len(exts), len(hosts)))
    ok &= (len(html) > 4000 and not exts and not hosts)
    # 4) 内嵌 JSON 必须能被解析回来
    i0 = html.index('type="application/json">') + len('type="application/json">')
    i1 = html.index('</script>', i0)
    parsed = json.loads(html[i0:i1])
    print("  4) 内嵌数据可解析，items = %d" % len(parsed["items"]))
    ok &= len(parsed["items"]) == 1
    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", default=r"E:\pingpong_data\_wb_032\npz")
    ap.add_argument("--npz", nargs="*", default=[])
    ap.add_argument("--out", default=r"E:\pingpong_data\_wb_032\任务032-对比.html")
    ap.add_argument("--frames-dir", default=r"E:\pingpong_data\_wb_032\frames",
                    help="每片段一张代表帧 jpg，文件名与 npz 同名（不含 .npz）")
    ap.add_argument("--videos", default=r"E:\pingpong_data\_wb_032\clips\web",
                    help="压缩后的片段视频目录，文件名 <video_id>_<start>_<end>.mp4")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    # 显式给了 --npz 就只跑那些，不再叠加目录里的（否则 try/探针稿会混进来）
    files = list(args.npz)
    if not files and args.npz_dir and os.path.isdir(args.npz_dir):
        files = sorted(glob.glob(os.path.join(args.npz_dir, "*.npz")))
    # 腕部接口文件（*_wrist.npz）没有 joints_cam，不能当结果读
    files = [f for f in files if os.path.exists(f) and "_wrist" not in os.path.basename(f)]
    if not files:
        print("没找到 npz")
        return 1

    items = [load_item(f) for f in files]
    # 指标直接复用 hum32_metrics.compute，保证网页上的数和命令行报表是同一份算法
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import hum32_metrics as M
        for it, f in zip(items, files):
            try:
                it["metrics"] = M.compute(f)
            except Exception as e:
                it["metrics"] = {}
                print("  指标失败 %s：%s" % (os.path.basename(f), e))
    except Exception as e:
        print("  没加载到 hum32_metrics（%s），网页将不显示指标" % e)
    # 片段视频内嵌成 base64：2D 面板要跟骨架逐帧同步，只靠一张静态帧看不出动作。
    # 同一个片段跑了多个方案（M2/M3/M0），视频只存一份，按 video_id_start_end 索引。
    import base64
    videos, nvid = {}, 0
    for it in items:
        key = "%s_%s_%s" % (it["video_id"], it["start"], it["end"])
        if key in videos:
            continue
        # 文件名带 v 前缀（v21_115_205.mp4），key 里没有
        vp = os.path.join(args.videos, "v" + key + ".mp4")
        if os.path.exists(vp):
            with open(vp, "rb") as fh:
                videos[key] = base64.b64encode(fh.read()).decode("ascii")
            nvid += 1
    print("  内嵌片段视频 %d 个（%.2f MB）" % (nvid, sum(len(v) for v in videos.values()) / 1048576))

    # 只有拿不到视频的片段才退回静态帧当封面
    nimg = 0
    for it in items:
        key = "%s_%s_%s" % (it["video_id"], it["start"], it["end"])
        if key in videos:
            continue
        cand = [os.path.join(args.frames_dir, it["name"] + ".jpg"),
                os.path.join(args.frames_dir,
                             it["name"].replace("M3_", "").replace("M0_", "") + ".jpg")]
        jp = next((c for c in cand if os.path.exists(c)), "")
        if jp:
            with open(jp, "rb") as fh:
                it["img"] = base64.b64encode(fh.read()).decode("ascii")
            nimg += 1
    if nimg:
        print("  内嵌代表帧 %d / %d 张（没有视频的片段）" % (nimg, len(items)))

    items.sort(key=lambda x: (str(x.get("video_id")), x.get("start") or 0))
    html = build_html(items, videos)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(html)
    print("写出 %s（%d 个片段，%.2f MB）" % (args.out, len(items),
                                          os.path.getsize(args.out) / 1048576))
    return 0


if __name__ == "__main__":
    sys.exit(main())
