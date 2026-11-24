# -*- coding: utf-8 -*-
"""任务-050 第十七轮：**可辨识度**——看得见的部分能不能唯一确定整张台子（用户 11-18 补定第 3 条）。

数学
----
球台在球台系里是已知刚体：台面 z=0 上 2.74 m × 1.525 m 的外沿矩形，网在长边中线上。
未知量是相机位姿 (R,t) 和焦距 f（同一段视频共用）。画面里每条看得见的边是一条直线，
给 2 个约束（线段两端点到投影边所在直线的距离）。

  · 4 条线 = 8 个约束 → (R,t,f) 7 个未知量，可解（单应闭式解出初值 + 高斯牛顿抛光）；
  · 3 条线 = 6 个约束 → f 先用同视频 4 线帧的中位固定，剩 6 个未知量恰好定死；
  · 只露两条平行边 → J 接近奇异，定不住——这正是「贴得好但定不住」的情况。

可信度 = 角点不确定度：把线的测量噪声 σ 经 J = ∂残差/∂(R,t,f) 传到四个角（含出画面、被挡的角），
Σ = σ²(JᵀJ)⁻¹，角点 std / 台面长边(px) = 不确定度（% 台长）。小 = 高可信度，不管露没露角。

为什么做这个
------------
`tbl50_lines2quad.py` 要求恰好 4 条线；11-19 导出 214 帧里 **45 帧只有 3 条线**（被挡、出画面），
全被扔了。改成按已知矩形拟合位姿：能定死的收进真值；自动链路的锚点以后也按它选。

用法（CPU）：
  /gemini/code/envs/zs10/bin/python tbl50_ident.py \
      --human /gemini/data-1/tbl50_human_all/labels.json \
      --quad  /gemini/data-1/tbl50_human_all/gt_quad_all.json \
      --out   /gemini/data-1/tbl50_human_all/ident.json
"""
import argparse
import itertools
import json

import cv2
import numpy as np

A, B = 1.37, 0.7625            # 外沿半长/半宽（米）
CORNERS = np.array([[A, B, 0.0], [A, -B, 0.0], [-A, -B, 0.0], [-A, B, 0.0]])   # 逆时针
WORLD_LINES = {
    "long_neg":  np.array([[-A, -B, 0.0], [A, -B, 0.0]]),
    "long_pos":  np.array([[-A, B, 0.0], [A, B, 0.0]]),
    "short_neg": np.array([[-A, -B, 0.0], [-A, B, 0.0]]),
    "short_pos": np.array([[A, -B, 0.0], [A, B, 0.0]]),
    "net":       np.array([[-A, 0.0, 0.0], [A, 0.0, 0.0]]),
}
LINE_KEYS = list(WORLD_LINES)


def rodrigues(w):
    R, _ = cv2.Rodrigues(np.asarray(w, float).reshape(3))
    return R


def project(X, rot, t, f, cx, cy):
    Xc = X @ rot.T + t
    z = np.clip(Xc[:, 2], 1e-6, None)
    return np.stack([f * Xc[:, 0] / z + cx, f * Xc[:, 1] / z + cy], axis=1)


def pt_line_dist(pts, a, b):
    d = b - a
    n = np.array([-d[1], d[0]])
    n = n / (np.linalg.norm(n) + 1e-9)
    return np.abs((np.asarray(pts, float) - a) @ n)


def gauss_newton(res_fn, theta0, iters=50):
    """数值雅可比的 LM。res_fn(th)->残差向量。"""
    th = np.asarray(theta0, float).copy()
    r = res_fn(th)
    cost = float(r @ r)
    lam = 1e-3
    for _ in range(iters):
        n = len(th)
        J = np.empty((len(r), n))
        for j in range(n):
            h = 1e-5 * max(1.0, abs(th[j]))
            tp, tm = th.copy(), th.copy()
            tp[j] += h; tm[j] -= h
            J[:, j] = (res_fn(tp) - res_fn(tm)) / (2 * h)
        JtJ = J.T @ J
        dg = np.diag(JtJ).copy()
        dg[dg <= 0] = 1e-9
        try:
            step = np.linalg.solve(JtJ + lam * np.diag(dg), -J.T @ r)
        except np.linalg.LinAlgError:
            break
        cand = th + step
        rc = res_fn(cand)
        if float(rc @ rc) < cost:
            th, r, cost = cand, rc, float(rc @ rc)
            lam = max(lam * 0.4, 1e-9)
        else:
            lam *= 4.0
            if lam > 1e8:
                break
    return th, r, cost


def lookat(C):
    """相机在 C 看台心，up=世界 z。返回 (R,t)。"""
    z = C / (np.linalg.norm(C) + 1e-9)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    return R, -R @ C


def f_from_H(H, cx, cy):
    """已知主点，从单应里解 f：Zhang 两约束 |m1|²=|m2|²、m1·m2=0，一维网格搜 f。"""
    best, bf = None, None
    for f in np.geomspace(0.2 * (2 * cx), 5.0 * (2 * cx), 300):
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], float)
        M = np.linalg.inv(K) @ H
        a, b = M[:, 0], M[:, 1]
        c = float(a @ a - b @ b) ** 2 + float(a @ b) ** 2
        if best is None or c < best:
            best, bf = c, f
    return bf


def fit_4line(quad, W, Himg):
    """4 线帧：8 种角点对应（4 旋转 × 2 方向）→ 单应 → f 初值 → GN(7 参数 w,t,f)。

    物理守卫（负责人 11-19 指示，v2）：
      · det R = +1（旋转不是反射——旧版在 r3[2]<0 时三列全取负，det 变 −1）；
      · 相机在台面上方：C = −Rᵀt 的 C[2] > 0（世界 z 向上）；
      · 台面在相机前方：四个台角在相机系里 z > 0；
      · f 在物理范围 (10, 5·W)。
    D2 对称的等价解投影相同，取满足守卫中代价最低者即可（不影响可辨识度）。
    """
    cx, cy = W / 2.0, Himg / 2.0
    q = np.asarray(quad, float).reshape(4, 2)
    best = None
    for s in range(4):
        for rev in (False, True):
            # CORNERS 固定原序，q 按 idx 排列 —— 这才真正枚举了 4 旋转 × 2 方向的角对应
            idx = [(s + i) % 4 for i in range(4)] if not rev else [(s - i) % 4 for i in range(4)]
            Hm, _ = cv2.findHomography(CORNERS[:, :2].astype(np.float64), q[idx])
            if Hm is None:
                continue
            f0 = f_from_H(Hm, cx, cy)
            if f0 is None or f0 <= 10:
                continue
            K = np.array([[f0, 0, cx], [0, f0, cy], [0, 0, 1]], float)
            M = np.linalg.inv(K) @ Hm
            lam = np.linalg.norm(M[:, 0])
            if lam < 1e-9:
                continue
            r1, r2 = M[:, 0] / lam, M[:, 1] / lam
            r3 = np.cross(r1, r2)                       # 右手系，det=+1 由叉积保证
            R0 = np.stack([r1, r2, r3], axis=1)
            U, S, Vt = np.linalg.svd(R0)                # f 稍偏时 ‖r2‖≠1，正交化到最近旋转
            R0 = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
            t0 = M[:, 2] / lam
            if float(np.linalg.det(R0)) <= 0:
                continue
            if float((-R0.T @ t0)[2]) <= 0:             # 相机不在台面上方：镜像孪生，弃
                continue

            def res(th, qi=q[idx]):
                p = project(CORNERS, rodrigues(th[:3]), th[3:6], th[6], cx, cy)
                return (p - qi).reshape(-1)
            th0 = np.concatenate([cv2.Rodrigues(R0)[0].reshape(3), t0, [f0]])
            th, r, cost = gauss_newton(res, th0)
            R = rodrigues(th[:3])
            C = -R.T @ th[3:6]
            Xc = (R @ CORNERS.T).T + th[3:6]
            if (float(np.linalg.det(R)) <= 0 or C[2] <= 0 or np.any(Xc[:, 2] <= 0)
                    or not (10.0 < th[6] < 5.0 * (2 * cx))):
                continue                                # GN 后仍不满足守卫：弃
            proj = project(CORNERS, rodrigues(th[:3]), th[3:6], th[6], cx, cy)
            L = max(float(np.linalg.norm(proj[(i + 1) % 4] - proj[i])) for i in range(4))
            if best is None or cost < best["cost"]:
                best = dict(cost=cost, theta=th.tolist(), f=float(th[6]), proj=proj.tolist(),
                            side_px=L, med=float(np.median(np.abs(r))),
                            cam_z=float(C[2]))
    return best


def line_res_factory(segs, keys, f, cx, cy):
    def res(th):
        rot = rodrigues(th[:3])
        out = []
        for seg, key in zip(segs, keys):
            p = project(WORLD_LINES[key], rot, th[3:], f, cx, cy)
            out.append(pt_line_dist(seg, p[0], p[1]))
        return np.concatenate(out)
    return res


def corner_fn_factory(f, cx, cy, use_f):
    """返回 corner_fn(th, world_corner) -> 图像点（use_f 时 th[6] 是 f）。"""
    if use_f:
        def cf(th, c):
            return project(c[None], rodrigues(th[:3]), th[3:6], th[6], cx, cy)[0]
    else:
        def cf(th, c):
            return project(c[None], rodrigues(th[:3]), th[3:], f, cx, cy)[0]
    return cf


def identifiability(res_fn, corner_fn, theta, side_px, sigma=2.0):
    """J=∂残差/∂θ（数值）；Σ=σ²(JᵀJ)⁻¹；worst 角点 std / 长边 → % 台长。"""
    th = np.asarray(theta, float)
    r = res_fn(th)
    n = len(th)
    J = np.empty((len(r), n))
    for j in range(n):
        h = 1e-5 * max(1.0, abs(th[j]))
        tp, tm = th.copy(), th.copy()
        tp[j] += h; tm[j] -= h
        J[:, j] = (res_fn(tp) - res_fn(tm)) / (2 * h)
    JtJ = J.T @ J
    try:
        Sigma = (sigma ** 2) * np.linalg.inv(JtJ)
    except np.linalg.LinAlgError:
        return None
    worst = 0.0
    for c in CORNERS:
        dc = np.empty((2, n))
        for j in range(n):
            h = 1e-5 * max(1.0, abs(th[j]))
            tp, tm = th.copy(), th.copy()
            tp[j] += h; tm[j] -= h
            pp, pm = corner_fn(tp, c), corner_fn(tm, c)
            dc[:, j] = (pp - pm) / (2 * h)
        worst = max(worst, float(np.sqrt(max(np.trace(dc @ Sigma @ dc.T), 0.0))))
    return 100.0 * worst / max(side_px, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default="/gemini/data-1/tbl50_human_all/labels.json")
    ap.add_argument("--quad", default="/gemini/data-1/tbl50_human_all/gt_quad_all.json")
    ap.add_argument("--out", default="/gemini/data-1/tbl50_human_all/ident.json")
    ap.add_argument("--ident-thr", type=float, default=2.0, help="3 线帧收进真值的不确定度上限（%%台长）")
    ap.add_argument("--med-thr", type=float, default=6.0, help="3 线帧线距中位上限（px）")
    a = ap.parse_args()
    rows = json.load(open(a.human, encoding="utf-8"))
    quads = json.load(open(a.quad, encoding="utf-8"))
    out = {}

    # ---------- 第一遍：4 线帧 ----------
    for r in rows:
        fid = r["frame_id"]
        if fid not in quads:
            continue
        W, Himg = r["W"], r["H"]
        sol = fit_4line(quads[fid], W, Himg)
        if sol is None:
            out[fid] = dict(tier="4线", ok=False, why="位姿解失败",
                            video_id=str(r["video_id"]))
            continue
        th = np.array(sol["theta"])
        _cf = corner_fn_factory(0.0, W / 2.0, Himg / 2.0, use_f=True)

        def res4(t, q=np.array(sol["proj"]).reshape(4, 2), cx=W / 2.0, cy=Himg / 2.0):
            p = project(CORNERS, rodrigues(t[:3]), t[3:6], t[6], cx, cy)
            return (p - q).reshape(-1)
        ident = identifiability(res4, _cf, th, sol["side_px"])
        out[fid] = dict(tier="4线", ok=True, f=sol["f"], theta=th.tolist(),
                        quad=sol["proj"], med=sol["med"], ident_pct=ident,
                        video_id=str(r["video_id"]), session_key=r["session_key"],
                        W=W, H=Himg)

    fvid = {}
    for v in out.values():
        if v.get("ok"):
            fvid.setdefault(v["video_id"], []).append(v["f"])
    fvid = {k: float(np.median(x)) for k, x in fvid.items()}
    fglob = float(np.median(list(fvid.values()))) if fvid else 1500.0
    n4 = sum(1 for v in out.values() if v.get("ok"))
    print("4 线帧位姿解出 %d/%d；有 f 的视频 %d 个，全局 f=%.0fpx" %
          (n4, len(quads), len(fvid), fglob))

    # ---------- 第二遍：3 线帧 ----------
    for r in rows:
        fid = r["frame_id"]
        if len(r["lines"]) >= 4 or fid in out:
            continue
        W, Himg = r["W"], r["H"]
        f = fvid.get(str(r["video_id"]), fglob)
        segs = [np.asarray(s, float) for s in r["lines"]]
        inits = [v["theta"][:6] for v in out.values()
                 if v.get("ok") and v["video_id"] == str(r["video_id"])]
        if len(inits) > 8:                      # 同视频 4 线帧太多时均匀抽样，别让 GN 爆炸
            step = len(inits) / 8.0
            inits = [inits[int(i * step)] for i in range(8)]
        if not inits:
            inits = [np.concatenate([np.zeros(3), np.array([0, 0, d])]) for d in (2.5, 4.0, 6.5, 10.0)]
            for phi in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                for rad, h in ((2.5, 1.5), (4.0, 2.5), (6.5, 4.0)):
                    C = np.array([rad * np.cos(phi), rad * np.sin(phi), h])
                    R, t = lookat(C)
                    w, _ = cv2.Rodrigues(R)
                    inits.append(np.concatenate([w.reshape(3), t]))
        best = None
        for keys in itertools.permutations(LINE_KEYS, len(segs)):
            rf = line_res_factory(segs, keys, f, W / 2.0, Himg / 2.0)
            for th0 in inits:
                r0 = rf(np.asarray(th0, float))         # 初值就差得离谱的（指派错/位姿错）不浪费 GN
                if float(np.median(np.abs(r0))) > 400:
                    continue
                th, rr, cost = gauss_newton(rf, th0)
                med = float(np.median(np.abs(rr)))
                if best is None or med < best["med"]:
                    best = dict(theta=th.tolist(), med=med, keys=list(keys))
        if best is None or best["med"] > a.med_thr:
            out[fid] = dict(tier="%d线" % len(segs), ok=False,
                            why="残差过大" if best else "无解",
                            med=None if best is None else best["med"],
                            video_id=str(r["video_id"]), session_key=r["session_key"])
            continue
        th = np.array(best["theta"])
        proj = project(CORNERS, rodrigues(th[:3]), th[3:], f, W / 2.0, Himg / 2.0)
        L = max(float(np.linalg.norm(proj[(i + 1) % 4] - proj[i])) for i in range(4))
        _cf = corner_fn_factory(f, W / 2.0, Himg / 2.0, use_f=False)
        ident = identifiability(line_res_factory(segs, best["keys"], f, W / 2.0, Himg / 2.0),
                                _cf, th, L)
        out[fid] = dict(tier="%d线" % len(segs), ok=True, f=f, theta=th.tolist(),
                        quad=proj.tolist(), med=best["med"], ident_pct=ident,
                        keys=best["keys"], video_id=str(r["video_id"]),
                        session_key=r["session_key"], W=W, H=Himg)

    # ---------- 汇总 ----------
    stat = {}
    for v in out.values():
        t = v["tier"]
        s = stat.setdefault(t, [0, 0, []])
        s[0] += 1
        if v.get("ok") and (t == "4线" or (v.get("ident_pct") is not None
                                          and v["ident_pct"] <= a.ident_thr
                                          and v["med"] <= a.med_thr)):
            s[1] += 1
    for t, (n, ok, _r) in sorted(stat.items()):
        print("%s：可定死 %d/%d" % (t, ok, n))
    rescued = sorted((fid, round(out[fid]["ident_pct"], 2), round(out[fid]["med"], 1))
                     for fid, v in out.items()
                     if v["tier"] != "4线" and v.get("ok")
                     and v.get("ident_pct") is not None
                     and v["ident_pct"] <= a.ident_thr)
    print("3 线救回样例（前 10）：%s" % rescued[:10])
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("IDENT_OK → %s" % a.out)


if __name__ == "__main__":
    main()
