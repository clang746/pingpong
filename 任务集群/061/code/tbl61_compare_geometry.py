"""061 的数值求解器。输入均为同一去畸变像素系，无人工参考角输入。"""
import cv2
import numpy as np


def _quad(points):
    p = np.asarray(points, dtype=np.float64).reshape(4, 2)
    return np.all(np.isfinite(p)) and cv2.isContourConvex(p.astype(np.float32))


def _fitted_line(points):
    points = np.asarray(points, np.float32).reshape(-1, 2)
    if len(points) < 3 or np.ptp(points, axis=0).max() < 4:
        return None
    vx, vy, x, y = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([-vy, vx, vy*x - vx*y], dtype=float)


def three_edge_candidates(training_edges, K):
    """四种被遮挡边，各试长短边指派。返回的四角保持原始环序。"""
    inv = np.linalg.inv(np.asarray(K, dtype=float))
    lines = [_fitted_line(p) for p in training_edges]
    solutions = []
    for missing in range(4):
        near = (missing + 2) % 4
        e0, e1 = (near - 1) % 4, (near + 1) % 4
        if any(lines[i] is None for i in (e0, near, e1)):
            continue
        vanish = inv @ np.cross(lines[e0], lines[e1])
        va = inv @ np.cross(lines[e0], lines[near])
        vb = inv @ np.cross(lines[e1], lines[near])
        if np.linalg.norm(vanish) < 1e-8 or min(abs(va[2]), abs(vb[2])) < 1e-8:
            continue
        direction = vanish / np.linalg.norm(vanish)
        va, vb = va / va[2], vb / vb[2]
        da, db = direction @ va, direction @ vb
        if abs(db) < 1e-5 or da / db <= 0:
            continue
        ratio = da / db
        separation = np.linalg.norm(vb * ratio - va)
        if separation < 1e-5:
            continue
        for width, length in ((1.525, 2.74), (2.74, 1.525)):
            a = va * (width / separation)
            b = vb * (ratio * width / separation)
            for sign in (-1, 1):
                shift = sign * length * direction
                world = np.empty((4, 3))
                world[near], world[(near + 1) % 4] = a, b
                world[e0], world[(near + 2) % 4] = a + shift, b + shift
                if world[:, 2].min() <= 1e-5:
                    continue
                pix = world @ K.T
                q = pix[:, :2] / pix[:, 2:3]
                if _quad(q):
                    solutions.append((missing, width, q))
    return solutions


def _segment_error(xy, a, b):
    d = b - a
    length = max(d @ d, 1e-8)
    t = np.clip((xy - a) @ d / length, 0, 1)
    return np.linalg.norm(xy - a - t[:, None] * d, axis=1)


def centerline_residual(quad, short_edge, observed):
    """在标准台面取两个端线的中点，再投到像素；observed 独立于边拟合。"""
    unit = np.float32([[0,0], [1,0], [1,1], [0,1]])
    H = cv2.getPerspectiveTransform(unit, np.asarray(quad, np.float32))
    mids = [(unit[i] + unit[(i+1)%4]) / 2 for i in (short_edge, (short_edge+2)%4)]
    a, b = cv2.perspectiveTransform(np.float32(mids).reshape(-1,1,2), H)[:,0,:]
    return float(np.median(_segment_error(np.asarray(observed).reshape(-1,2), a, b)))


def select_rectangle(initial, train, check, K, pixel_noise=2.0, middle=None):
    """用未参加拟合的可见边段选解。输出四角、选择原因及预测角分歧像素数。"""
    initial = np.asarray(initial, float)
    if not _quad(initial):
        return None, "invalid_initial", None
    evidence = [(i, np.asarray(p, float).reshape(-1, 2)) for i,p in enumerate(check) if len(p) >= 2]
    if len(evidence) < 3:
        return None, "insufficient_edges", None
    candidates = [(-1, 0, initial)] + three_edge_candidates(train, np.asarray(K, float))
    scored = []
    for i, width, q in candidates:
        residuals = [np.median(_segment_error(pts, q[j], q[(j+1)%4])) for j,pts in evidence]
        if middle is not None and len(middle) >= 3:
            choices = (0, 1) if i == -1 else ((i if width == 1.525 else (i+1)%4),)
            residuals.append(min(centerline_residual(q, s, middle) for s in choices))
        scored.append((float(np.mean(residuals)), i, q))
    scored.sort(key=lambda c:c[0])
    score, chosen, best = scored[0]
    plausible = [q for e, _, q in scored if e <= score + pixel_noise*.5]
    spread = max(np.linalg.norm(q-best, axis=1).max() for q in plausible)
    scale = max(np.linalg.norm(best-np.roll(best, 1, axis=0), axis=1))
    if score > 2*pixel_noise or spread > max(2*pixel_noise, .035*scale):
        return None, "ambiguous", float(spread)
    return best, ("observed" if chosen == -1 else f"restored_edge_{chosen}"), float(spread)


def table_motion(previous_gray, current_gray, reference_quad, ignored_corner=None):
    """以台面分块为单位验证 LK 平面运动。可留出可疑角所在象限。"""
    q = np.asarray(reference_quad, np.float32).reshape(4, 2)
    if not _quad(q):
        return None
    unit = np.float32([[0,0], [1,0], [1,1], [0,1]])
    model = cv2.getPerspectiveTransform(q, unit)
    mask = np.zeros(previous_gray.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.round(q)), 255)
    points = cv2.goodFeaturesToTrack(previous_gray, 260, .01, 4, mask=mask)
    if points is None or len(points) < 15:
        return None
    uv = cv2.perspectiveTransform(points, model).reshape(-1,2)
    if ignored_corner is not None:
        corner = unit[ignored_corner]
        keep = np.max(np.abs(uv-corner), axis=1) > .45
        points, uv = points[keep], uv[keep]
    if len(points) < 15:
        return None
    forward, okf, _ = cv2.calcOpticalFlowPyrLK(previous_gray, current_gray, points, None)
    if forward is None:
        return None
    reverse, okr, _ = cv2.calcOpticalFlowPyrLK(current_gray, previous_gray, forward, None)
    if reverse is None:
        return None
    good = (okf.ravel() != 0) & (okr.ravel() != 0) & (np.linalg.norm(reverse-points, axis=2).ravel() < 1.25)
    p = points[good].reshape(-1,2)
    f = forward[good].reshape(-1,2)
    uv = uv[good]
    if len(p) < 15:
        return None
    # 在每个空间格内留一部分点作独立检查，避免只跟住一处局部运动。
    cells = np.clip((uv * 4).astype(int), 0, 3)
    check = np.zeros(len(p), dtype=bool)
    for cell in np.unique(cells, axis=0):
        indices = np.flatnonzero((cells == cell).all(axis=1))
        if len(indices) >= 2:
            check[indices[::3]] = True
    if check.sum() < 4 or (~check).sum() < 8:
        return None
    H, inliers = cv2.findHomography(p[~check], f[~check], cv2.RANSAC, 2.0)
    if H is None or inliers is None or inliers.sum() < 7:
        return None
    xy = uv[~check][inliers.ravel().astype(bool)]
    if cv2.contourArea(cv2.convexHull(xy.astype(np.float32))) < .16:
        return None
    check_p = cv2.perspectiveTransform(p[check,None,:], H)[:,0,:]
    residuals = np.linalg.norm(check_p - f[check], axis=1)
    if np.quantile(residuals,.75) > 2.5:
        return None
    updated = cv2.perspectiveTransform(q[:,None,:], H)[:,0,:]
    return updated if _quad(updated) else None


def track_between_anchors(grays, left=None, right=None, suspect=None, tolerance=.035):
    """同一连续镜头的小窗口，从独立锚点双向追。返回逐帧四角或 None。"""
    n = len(grays)
    if not n:
        return []

    def walk(order, anchor):
        out = [None] * n
        if anchor is None:
            return out
        q = np.asarray(anchor, dtype=np.float32)
        start = order[0]
        if not _quad(q):
            return out
        out[start] = q
        for old, idx in zip(order, order[1:]):
            corner = suspect[old] if suspect is not None else None
            q = table_motion(grays[old], grays[idx], q, corner)
            if q is None:
                break
            out[idx] = q
        return out

    forward = walk(range(n), left)
    backward = walk(range(n-1,-1,-1), right)
    out = []
    for i, (a, b) in enumerate(zip(forward, backward)):
        if i == 0 and left is not None:
            out.append(forward[0])
        elif i == n-1 and right is not None:
            out.append(backward[-1])
        elif a is None or b is None:
            out.append(b if a is None else a)
        else:
            alternatives = [np.roll(q,j,axis=0) for q in (b,b[::-1]) for j in range(4)]
            b = min(alternatives, key=lambda q: np.linalg.norm(q-a,axis=1).sum())
            scale = np.linalg.norm(a-np.roll(a,1,axis=0),axis=1).max()
            if np.linalg.norm(a-b,axis=1).max() > tolerance*scale:
                out.append(None)
            else:
                out.append(a if i < n/2 else b)
    return out
