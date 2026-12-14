"""Bake a retargeted v73-refined scene using the v73_seam and slim15 profiles."""

import bpy, bmesh
import numpy as np
from collections import defaultdict


def bake(frames):
    """Build and return the visible continuous athlete. Call once on a fresh scene."""
    frames = list(frames)
    if not frames or any(f >= g for f, g in zip(frames, frames[1:])):
        raise ValueError("Expected increasing source frames")
    s = bpy.context.scene
    b = s.objects["Player | skinned surface"]
    r = b.modifiers[0].object

    def coords(mesh):
        v = np.empty((len(mesh.vertices), 3), dtype="f")
        mesh.vertices.foreach_get("co", v.ravel())
        return v.astype(float)

    def loops(faces):
        e = defaultdict(int)
        for f in faces:
            for a, c in zip(f, f[1:] + f[:1]):
                e[tuple(sorted((a, c)))] += 1
        adj = defaultdict(list)
        for (a, c), cnt in e.items():
            if cnt == 1:
                adj[a].append(c)
                adj[c].append(a)
        assert all(len(v) == 2 for v in adj.values()), [
            (k, len(v)) for k, v in adj.items() if len(v) != 2
        ][:10]
        result = []
        while adj:
            first = min(adj)
            ring = [first]
            while True:
                nxt = adj.pop(ring[-1])
                j = next((a for a in nxt if a in adj), None)
                if j is None:
                    break
                ring.append(j)
            result.append(ring)
        return result

    p = coords(b.data)
    x, y, z = p.T

    def g(t, m, w):
        return np.exp(-(((t - m) / w) ** 2))

    def step(v):
        v = np.clip(v, 0, 1)
        return v * v * (3 - 2 * v)

    # Distinct vasti, teardrop above the medial knee, patella and tibial ridge.
    a = np.abs(x)
    u = a - np.interp(z, [0.055, 0.43, 0.79], [0.17, 0.13, 0.09])
    v = y - np.interp(z, [0.055, 0.43, 0.79], [0.058, 0.019, 0])
    ang = np.arctan2(v, u)
    side = np.cos(ang)
    fr = -np.sin(ang)
    F = np.maximum(fr, 0)
    B = np.maximum(-fr, 0)

    def bulge(c, h, w, t):
        return g(side, c, w) * g(z, h, t)

    d = F * (
        0.010 * bulge(-0.51, 0.503, 0.36, 0.048)
        + 0.010 * bulge(0.62, 0.578, 0.34, 0.097)
        + 0.009 * bulge(0.08, 0.629, 0.37, 0.109)
        - 0.005 * bulge(-0.22, 0.549, 0.15, 0.067)
        - 0.004 * bulge(0.39, 0.578, 0.13, 0.079)
    )
    d += F * (
        0.007 * bulge(0, 0.433, 0.49, 0.023)
        - 0.004 * bulge(0, 0.401, 0.55, 0.009)
        - 0.003 * bulge(0, 0.464, 0.54, 0.012)
        + 0.004 * bulge(0.14, 0.339, 0.23, 0.060)
    )
    d += B * (
        0.009 * bulge(-0.43, 0.297, 0.34, 0.060)
        + 0.007 * bulge(0.42, 0.311, 0.32, 0.059)
        - 0.004 * bulge(0.03, 0.294, 0.15, 0.054)
        - 0.006 * g(z, 0.428, 0.022)
        + 0.007 * bulge(0.43, 0.601, 0.44, 0.11)
    )
    d += side**4 * (
        0.004 * g(z, 0.429, 0.025)
        - 0.003 * g(z, 0.385, 0.021)
        - 0.004 * g(z, 0.34, 0.042)
    )
    d *= step((z - 0.115) / 0.1) * step((0.764 - z) / 0.08)
    k = b.shape_key_add(
        name="Quadriceps | patellar tendon | calf bellies", from_mix=False
    )
    k.data.foreach_set(
        "co",
        (p + np.stack([np.sign(x) * side * d, -fr * d, np.zeros_like(d)], 1))
        .astype("f")
        .ravel(),
    )
    k.value = 1
    remove = np.zeros(len(p), bool)
    for suffix in ["L", "R"]:
        bone = r.data.bones["Forearm." + suffix]
        origin = np.array(bone.tail_local)
        axis = np.array(bone.vector.normalized())
        t = (p - origin) @ axis
        rad = np.linalg.norm(p - origin - t[:, None] * axis, axis=1)
        remove |= (t > -0.087) & (rad < 0.104) & (t < 0.120)
    faces = [
        list(f.vertices)
        for f in b.data.polygons
        if not any(remove[i] for i in f.vertices)
    ]
    arms = sorted(loops(faces), key=lambda ids: -p[ids, 0].mean())

    if len(arms) != 2:
        raise ValueError("Expected two wrist boundaries")
    sizes = [54] * 4 + [32] * 3 + [16] * 2
    starts = []

    def norm(q):
        return q / max(np.linalg.norm(q), 1e-10)

    def smooth(q, n):
        for _ in range(n):
            q = 0.5 * q + 0.25 * (np.roll(q, 1, 0) + np.roll(q, -1, 0))
        return q

    def normal(q):
        q = q - q.mean(0)
        return norm(np.cross(q, np.roll(q, -1, 0)).sum(0))

    def link(loop1, loop2):
        a, c = len(loop1), len(loop2)
        i = j = 0
        while i < a or j < c:
            f = [loop1[i % a], loop2[j % c]]
            next_a = (i + 1) / a
            next_c = (j + 1) / c
            if next_c <= next_a:
                j += 1
                f.append(loop2[j % c])
            if next_a <= next_c:
                i += 1
                f.append(loop1[i % a])
            faces.append(f)

    def angle(a, b, axis):
        return np.arctan2(np.dot(np.cross(a, b), axis), np.dot(a, b))

    keep = np.unique(np.concatenate([np.asarray(f, dtype=int) for f in faces]))
    remap = np.full(len(p), -1, int)
    remap[keep] = np.arange(len(keep))
    faces = [[int(remap[i]) for i in f] for f in faces]
    offset = len(keep)
    pairs = []
    s.frame_set(frames[0])
    for arm, name in zip(arms, ["Left", "Right"]):
        hand = s.objects[name + " hand | MANO"]
        hf = [list(f.vertices) for f in hand.data.polygons]
        ring = loops(hf)[0]
        hp = coords(hand.data)
        mat = np.asarray(hand.matrix_world)
        q = hp @ mat[:3, :3].T + mat[:3, 3]
        source = coords(b.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)[
            arm
        ]
        if normal(source) @ normal(q[ring]) < 0:
            ring.reverse()
        ring = list(
            np.roll(ring, -int(np.argmin(np.linalg.norm(q[ring] - source[0], axis=1))))
        )
        faces.extend([[i + offset for i in f] for f in hf])
        last = list(remap[arm])
        dest = [i + offset for i in ring]
        offset += len(hp)
        starts.append(offset)
        for size in sizes:
            row = list(range(offset, offset + size))
            offset += size
            link(last, row)
            last = row
        link(last, dest)
        pairs.append((arm, hand, hp, ring))

    def ring_interp(points, t):
        a = t * len(points)
        i = np.floor(a).astype(int)
        w = (a - i)[:, None]
        return points[i % len(points)] * (1 - w) + points[(i + 1) % len(points)] * w

    def section(a, h, t, N):
        axis = norm(h.mean(0) - a.mean(0))
        A = a - a.mean(0)
        H = h - h.mean(0)
        param = np.arange(N) / N
        aa = ring_interp(A, param)
        hh = ring_interp(H, param)
        # Spiral each successive cross-section around the forearm, preserving its radius.
        shift = angle(
            norm(A[0] - axis * (A[0] @ axis)), norm(H[0] - axis * (H[0] @ axis)), axis
        )

        def rotate(q, theta):
            return (
                q * np.cos(theta)
                + np.cross(axis, q) * np.sin(theta)
                + (q @ axis)[:, None] * axis * (1 - np.cos(theta))
            )

        a1 = rotate(aa, shift * t)
        h1 = rotate(hh, -shift * (1 - t))
        return (1 - t) * (a.mean(0) + a1) + t * (h.mean(0) + h1)

    def frame_data(f):
        s.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        co = coords(b.evaluated_get(dg).data)
        parts = [co[keep]]
        for arm, hand, hp, ring in pairs:
            mat = np.asarray(hand.matrix_world)
            q = hp @ mat[:3, :3].T + mat[:3, 3]
            a = smooth(co[arm], 5)
            h = q[ring]
            parts[0][remap[arm]] = a
            parts.append(q)
            for j in range(1, 10):
                parts.append(section(a, h, j / 10, sizes[j - 1]))
        return np.vstack(parts)

    first = frame_data(frames[0])
    mesh = bpy.data.meshes.new("PolyOne + MANO • joined wrists")
    mesh.from_pydata(first.tolist(), [], faces)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    print(
        "Topology", len(bm.verts), sum(not e.is_manifold for e in bm.edges), flush=True
    )
    assert all(e.is_manifold for e in bm.edges)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("V73 | continuous athlete", mesh)
    s.collection.objects.link(obj)
    mesh.materials.append(b.data.materials[0])
    for face in mesh.polygons:
        face.use_smooth = True
    obj.shape_key_add(name="Basis")
    keys = mesh.shape_keys
    keys.use_relative = False
    steps = []
    previous = first
    for f in frames:
        point = frame_data(f)
        assert np.isfinite(point).all()
        steps.append((np.linalg.norm(point - previous, axis=1).max(), f))
        previous = point
        key = obj.shape_key_add(name=str(f), from_mix=False)
        key.interpolation = "KEY_LINEAR"
        key.data.foreach_set("co", point.astype("f").ravel())
        keys.eval_time = key.frame
        keys.keyframe_insert("eval_time", frame=f)
    print("maxstep", max(steps), flush=True)
    for o in list(s.objects):
        if o.name.startswith(("Wristband", "Wrist transition")):
            bpy.data.objects.remove(o, do_unlink=True)
    for o in (b, pairs[0][1], pairs[1][1]):
        o.hide_render = True
        o.hide_set(True)
    for c in list(bpy.data.collections):
        if c.name.startswith("Optional | wrist supports"):
            bpy.data.collections.remove(c)
    m = obj.modifiers.new("Surface polish", "SUBSURF")
    m.levels = 0
    m.render_levels = 1

    # Match the original absolute key timing, including the duplicate first pose in Basis.
    o = obj
    keys = mesh.shape_keys.key_blocks

    def read(k):
        v = np.empty(len(k.data) * 3, "f")
        k.data.foreach_get("co", v)
        return v.reshape(-1, 3)

    for j, side in enumerate("LR"):
        bone = r.data.bones["Forearm." + side]
        ax = np.array(bone.vector.normalized())
        origin = np.array(bone.head_local)
        v = p[keep] - origin
        t = v @ ax / bone.length
        rad = np.linalg.norm(v - np.outer(v @ ax, ax), axis=1)
        ix = np.where((t > -0.03) & (t < 0.83) & (rad < 0.075))[0]

        n = ["left", "right"][j]
        ix = np.r_[ix, np.arange(starts[j], starts[j] + sum(sizes))]
        tt = np.r_[t[ix[: -sum(sizes)]], np.repeat(np.linspace(0.63, 0.96, 9), sizes)]
        cut = np.searchsorted(keep, arms[j])
        station = np.arange(0, 0.601, 0.05)
        weights = np.exp(
            -(((tt[: -sum(sizes)][None, :] - station[:, None]) / 0.062) ** 2)
        )
        weights /= weights.sum(1)[:, None]

        def ease(x):
            x = np.clip(x, 0, 1)
            return x * x * (3 - 2 * x)

        # Continuous shaft correction. Maintain ovality and leave the MANO perimeter fixed.
        def adjust(k, e):
            P = k[ix]
            axis = k[cut].mean(0) - e
            axis /= np.linalg.norm(axis)

            def perp(x):
                return x - np.outer(x @ axis, axis)

            q = perp(P - e)
            q0 = q[: -sum(sizes)]
            M = np.column_stack([q0 * 2, np.ones(len(q0))])
            C = np.linalg.solve(
                (M.T * weights[:, None, :]) @ M + np.diag([0.000001] * 4),
                ((M.T * weights[:, None, :]) @ (q0**2).sum(1))[:, :, None],
            )[:, :3, 0]
            ring = np.split(q[-sum(sizes) :], np.cumsum(sizes[:-1]))
            c = np.vstack([C, [a.mean(0) for a in ring]])
            center = np.column_stack(
                [
                    np.interp(tt, np.r_[station, np.linspace(0.63, 0.96, 9)], v)
                    for v in c.T
                ]
            )
            vec = q - center
            rad = np.linalg.norm(vec, axis=1)
            target = (
                np.interp(
                    tt,
                    [0, 0.09, 0.18, 0.26, 0.36, 0.5, 0.6, 0.72, 0.84, 0.92, 1],
                    [36, 40, 43, 41.5, 39, 35, 31.7, 28, 25.8, 25, 24],
                )
                * 0.001
            )
            strength = (
                ease((tt - 0.005) / 0.16)
                * (0.74 + 0.16 * ease((tt - 0.24) / 0.32))
                * (1 - ease((tt - 0.79) / 0.21))
            )
            dr = 0.014 * np.tanh((target - rad) / 0.014) * strength
            dr -= 0.115 * (rad + dr) * ease(tt / 0.19) * (1 - ease((tt - 0.36) / 0.42))
            k[ix] += vec * (dr / np.maximum(rad, 0.005))[:, None]

        mapping = np.full(len(o.data.vertices), -1)
        mapping[ix] = np.arange(len(ix))
        edges = mapping[np.array([ed.vertices[:] for ed in o.data.edges])]
        edges = np.vstack([edges, edges[:, ::-1]])
        a1, a2 = edges[edges[:, 0] >= 0].T
        count = np.bincount(a1)
        ds = []
        bases = []
        for i, key in enumerate(keys):
            s.frame_set(frames[max(i - 1, 0)])
            e = np.array(
                s.objects["H joint | " + n + "_elbow"].matrix_world.translation
            )
            k = read(key)
            adjust(k, e)
            assert np.isfinite(k).all()
            delta = k[ix] - read(key)[ix]
            for it in range(5):
                arr = np.vstack([delta, np.zeros(3)])
                delta = 0.35 * delta + 0.65 * np.column_stack(
                    [np.bincount(a1, arr[a2, c]) / count for c in range(3)]
                )
            delta *= ease((tt + 0.005) / 0.095)[:, None]
            axis = k[cut].mean(0) - e
            axis /= np.linalg.norm(axis)
            up = k[cut[0]] - k[cut].mean(0)
            normal = np.cross(axis, up)
            normal /= np.linalg.norm(normal)
            frame = np.stack([axis, normal, np.cross(axis, normal)], 1)
            ds.append(delta @ frame)
            bases.append(frame)
        for i, key in enumerate(keys):
            k = read(key)
            delta = (
                sum(
                    w * ds[np.clip(i + h, 1, len(frames))]
                    for w, h in zip([1, 4, 6, 4, 1], range(-2, 3))
                )
                / 16
            )
            k[ix] += delta @ bases[i].T
            key.data.foreach_set("co", k.ravel())

    o.data.update()
    s.frame_set(frames[0])
    return obj
