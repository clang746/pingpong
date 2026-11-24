"""第 1 步：把 PnP 当时用的那套四角 3D 坐标投回**标定用的背景帧**，和人点的像素角画在一起。

- 绿圈 = `table_calib` 里人点的 4 个像素角
- 红叉 = 用 PnP 的 R、t、focal 投回来的 4 个点
- 黄线 = 每个角「人点 → 投影」的偏差（长度就是误差）

**必须用背景帧**（`platform/table_bg/<vid>.jpg`），不能用视频里随便一帧：
本任务要核对的正是"标定那一刻的几何"，而有的场次镜头会动。

中文路径下 `cv2.imwrite` 会静默失败，这里一律用 `cv2.imencode(...)[1].tofile(...)`。

用法：python analysis/check_corners.py
产物：`<DATA_ROOT>/_wb_012\\四角核对\\<场次>.jpg` + `corners_check.json`
"""
import json
import os

import cv2
import numpy as np
from paths import DATA_ROOT

D = DATA_ROOT + "/_wb_011"          # 上一轮的输入（只读）
OUT = DATA_ROOT + "/_wb_012\四角核对"
BG = DATA_ROOT + "/platform\table_bg"
L, W = 2.74, 1.525


def save_jpg(path, img, q=90):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("编码失败 %s" % path)
    buf.tofile(path)


def main():
    os.makedirs(OUT, exist_ok=True)
    pnp = json.load(open(os.path.join(D, "session_pnp.json"), encoding="utf-8"))
    rows = []
    print("%-28s %-6s %9s %9s   %s" % ("场次", "视频", "均值px", "最大px", "结论"))
    for sk, p in pnp.items():
        vid = p["video"]
        bgp = os.path.join(BG, "%d.jpg" % vid)
        if not os.path.exists(bgp):
            print("%-28s %-6d 没有背景帧缓存" % (sk, vid))
            continue
        img = cv2.imdecode(np.fromfile(bgp, np.uint8), cv2.IMREAD_COLOR)
        H, Wp = img.shape[:2]

        # PnP 当时用的那套（没归一化、带 handed）
        e1, e2 = (L, W) if p["long01"] else (W, L)
        sg = p["handed"]
        obj = np.array([[0, 0, 0], [e1, 0, 0], [e1, sg * e2, 0], [0, sg * e2, 0]], np.float64)
        R, t, f = np.array(p["R"]), np.array(p["t"]), p["focal"]
        K = np.array([[f, 0, Wp / 2.0], [0, f, H / 2.0], [0, 0, 1]], float)
        uv, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K, None)
        uv = uv.reshape(-1, 2)

        q = np.array(p["corners"], float)
        d = np.linalg.norm(uv - q, axis=1)

        for i in range(4):
            cv2.circle(img, (int(q[i][0]), int(q[i][1])), 13, (0, 220, 0), 3)      # 人点：绿圈
            cv2.drawMarker(img, (int(uv[i][0]), int(uv[i][1])), (0, 0, 255),
                           cv2.MARKER_TILTED_CROSS, 26, 3)                          # 投影：红叉
            cv2.line(img, tuple(q[i].astype(int)), tuple(uv[i].astype(int)), (0, 220, 255), 1)

        ok = "重合（≤5px）" if d.max() <= 5 else "偏差 >5px"
        cv2.putText(img, "%s  mean %.2f  max %.2f px  -> %s" % (sk, d.mean(), d.max(), ok),
                    (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 255, 255), 3)
        name = sk.replace("__", "_") + ".jpg"
        save_jpg(os.path.join(OUT, name), img)

        rows.append(dict(session=sk, video=vid, size=[Wp, H],
                         mean_px=round(float(d.mean()), 2), max_px=round(float(d.max()), 2),
                         per_corner_px=[round(float(x), 2) for x in d],
                         within_5px=bool(d.max() <= 5), image=name))
        print("%-28s %-6d %9.2f %9.2f   %s" % (sk, vid, d.mean(), d.max(), ok))

    json.dump(rows, open(DATA_ROOT + "/_wb_012\corners_check.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    n_ok = sum(1 for r in rows if r["within_5px"])
    print("\n%d/%d 个场次四角投回都在 5 px 以内" % (n_ok, len(rows)))
    print("图在", OUT)


if __name__ == "__main__":
    main()
