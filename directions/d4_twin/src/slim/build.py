"""Blender worker, invoked by batch.py on a trusted local template."""
from pathlib import Path
import hashlib
import json
import sys
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import motion
import surface


def vertices(obj, dg):
    ob = obj.evaluated_get(dg)
    p = np.empty(len(ob.data.vertices)*3, dtype='f')
    ob.data.vertices.foreach_get("co", p)
    m = np.asarray(ob.matrix_world)
    return p.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def stage(scene, body, frames, full):
    cams = [scene.objects[n] for n in ("Main", "Front", "Side", "Back", "Wrist")]
    for cam in cams:
        cam.animation_data_clear()
    limits = {c: [] for c in cams}
    floor = np.inf
    for f in frames:
        scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        p = vertices(body, dg)
        floor = min(floor, p[:, 2].min())
        hand = vertices(scene.objects["Right hand | MANO"], dg)
        if full:
            bat = vertices(scene.objects["Racket | right hand"], dg)
            p = np.vstack((p, bat))
            hand = np.vstack((hand, bat))
        if not np.isfinite(p).all():
            raise ValueError(f"invalid mesh at {f}")
        for c in cams:
            q = (hand if c == cams[-1] else p) @ np.array(c.matrix_world.to_quaternion().to_matrix())
            limits[c].append([q.min(0), q.max(0)])
    ground = scene.objects["Neutral studio   /   visual floor"]
    ground.location.z = float(floor) - .002 - min(v.co.z for v in ground.data.vertices)
    for c in cams:
        bounds = np.array(limits[c])
        lo, hi = bounds[:, 0].min(0), bounds[:, 1].max(0)
        centers = np.tile((lo+hi)/2, (len(frames), 1))
        if c == cams[-1]:
            centers = bounds.mean(1)
        size = np.abs(bounds[:, :, :2] - centers[:, None, :2]).max()*2.2
        c.data.ortho_scale = max(size, np.median(bounds[:, 1, 1]-bounds[:, 0, 1])/.8)
        for f, center in zip(frames, centers):
            c.location = c.matrix_world.to_quaternion() @ Vector(center+[0, 0, 6])
            if c != cams[-1]:
                break
            c.keyframe_insert("location", frame=f)
    scene.camera = cams[0]
    scene.frame_set(frames[0])
    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            region = area.spaces.active.region_3d
            region.view_location = cams[0].location - cams[0].matrix_world.to_quaternion() @ Vector((0,0,6))
            region.view_distance = cams[0].data.ortho_scale*1.2


def main():
    path, dst = map(Path, sys.argv[sys.argv.index("--")+1:])
    data = json.loads(path.read_bytes())
    scene = bpy.context.scene
    state = motion.apply(data)
    frames = state["frames"]
    body = surface.bake(frames)
    body.name = "Slim | continuous athlete"
    stage(scene, body, frames, bool(data.get("attachments_zup_m")))
    scene.render.filepath = "//render/"
    scene.render.resolution_x = scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    for key in ("stage_report", "deformation_selected"):
        if key in scene:
            del scene[key]
    scene["attachment_mode"] = state["mode"]
    for action in list(bpy.data.actions):
        if not action.users:
            bpy.data.actions.remove(action)
    temp = dst / "building.blend"
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(temp), compress=True):
        raise RuntimeError("save failed")
    final = dst / "player.blend"
    temp.rename(final)
    receipt = dict(mode=state["mode"], first=frames[0], last=frames[-1],
                   count=len(frames), fps=data["fps"], vertices=len(body.data.vertices),
                   sha256=hashlib.sha256(final.read_bytes()).hexdigest())
    (dst/"qa.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
