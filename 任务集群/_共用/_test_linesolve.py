# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, r'E:/乒乓球动作识别/analysis')
import numpy as np
import tbl44_infer as TI

H_true = np.array([[900, -180, 180], [60, 620, 90], [0.03, 0.12, 1.0]])
rng = np.random.default_rng(7)
lines = {}
for k, (p1, p2) in TI.LINES_PLANE.items():
    t = np.linspace(0.1, 0.9, 2)[:, None]
    seg = p1 + (np.asarray(p2) - np.asarray(p1)) * t
    ph = np.c_[seg, np.ones(2)] @ H_true.T
    xy = ph[:, :2] / ph[:, 2:3]
    xy = xy + rng.normal(0, 3.0, xy.shape)
    lines[k] = xy.tolist()

from scipy.optimize import least_squares
corrs = []
for k, seg in lines.items():
    p1, p2 = TI.LINES_PLANE[k]
    img = np.asarray(seg, float)
    d = img[1] - img[0]
    l = np.array([d[1], -d[0], -(d[1] * img[0][0] - d[0] * img[0][1])])
    l = l / np.hypot(l[0], l[1])
    corrs.append((k, np.asarray(p1), np.asarray(p2), l, img))

def residuals(H):
    res = []
    for k, p1, p2, l_img, _img in corrs:
        t = np.linspace(0, 1, 20)[:, None]
        seg = p1 + (p2 - p1) * t
        ph = np.c_[seg, np.ones(len(seg))] @ H.T
        w = ph[:, 2]
        xy = ph[:, :2] / np.where(np.abs(w) < 1e-9, 1e-9, w)[:, None]
        res.extend(xy @ l_img[:2] + l_img[2])
    return np.array(res)

r_true = residuals(H_true)
print('真值H残差 中位 %.2f 最大 %.2f' % (np.median(np.abs(r_true)), np.abs(r_true).max()))
p0 = np.array([900, -180, 180, 60, 620, 90, 0.03, 0.12])
print('p0 残差 中位 %.2f' % np.median(np.abs(residuals(np.append(p0, 1.0).reshape(3, 3)))))
print('p0+0.5 残差 中位 %.2f' % np.median(np.abs(residuals(np.append(p0 + 0.5, 1.0).reshape(3, 3)))))

# 直接最小二乘
r = least_squares(lambda p: residuals(np.append(p, 1.0).reshape(3, 3)), p0)
print('独立优化后 残差 中位 %.2f' % np.median(np.abs(r.fun)))
H = np.append(r.x, 1.0).reshape(3, 3)
import cv2
q_true = cv2.perspectiveTransform(TI.CORNERS_PLANE.reshape(-1, 1, 2), H_true).reshape(-1, 2)
q_rec = cv2.perspectiveTransform(TI.CORNERS_PLANE.reshape(-1, 1, 2), H).reshape(-1, 2)
print('四角误差 px:', np.round(np.linalg.norm(q_true - q_rec, axis=1), 2).tolist())
