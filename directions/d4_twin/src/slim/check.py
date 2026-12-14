"""blender -b player.blend --python-exit-code 1 -P check.py -- [reference.blend]"""
from pathlib import Path
import sys
import bpy
import bmesh
import numpy as np


def inspect():
    scene = bpy.context.scene
    obj = next(o for o in scene.objects if o.name.endswith("| continuous athlete"))
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    assert not any(not e.is_manifold for e in bm.edges)
    bm.free()
    verts, poses = [], []
    joints = sorted([o for o in scene.objects if o.name.startswith("H joint | ")], key=lambda o:o.name)
    assert len(joints) == 17
    bat = scene.objects.get("Racket | right hand")
    if scene.get("attachment_mode") == "fixed_hands":
        assert bat is None or (bat.hide_render and (bat.hide_get() or bat.hide_viewport))
    elif bat:
        joints.append(bat)
    for f in range(scene.frame_start, scene.frame_end+1):
        scene.frame_set(f)
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        v = np.empty(3*len(mesh.vertices), dtype='f')
        mesh.vertices.foreach_get("co", v)
        assert np.isfinite(v).all()
        verts.append(v.reshape(-1,3))
        poses.append([np.asarray(o.matrix_world).copy() for o in joints])
    v = np.array(verts)
    d = np.diff(v, axis=0)
    print("QA", scene.frame_start, scene.frame_end, v.shape, "nonrigid steps",
          int((d.std(axis=1).max(axis=1)>1e-6).sum()), "mode", scene.get("attachment_mode"))
    return v, np.array(poses)


v, p = inspect()
if "--" in sys.argv and sys.argv.index("--")+1 < len(sys.argv):
    bpy.ops.wm.open_mainfile(filepath=str(Path(sys.argv[sys.argv.index("--")+1]).resolve()))
    ref, transforms = inspect()
    err = np.linalg.norm(v-ref, axis=2)
    print("max vertex mm", err.max()*1000, "max transform delta", abs(p-transforms).max())
    assert err.max() < 1e-5 and abs(p-transforms).max() < 1e-5
