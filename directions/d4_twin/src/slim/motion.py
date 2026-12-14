"""Offline motion for a freshly opened v73-refined template, Blender 5."""
import hashlib
import json
import math
import statistics

import bpy
import numpy as np
from mathutils import Matrix, Vector

# Source: local project build_player_blender.py (COCO17 axes, anchors, rest shape, bake).
COCO = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
        "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
        "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
UP = Vector((0, 0, 1))
FRONT = Vector((0, -1, 0))


def axis(vector, fallback=UP):
    return vector.normalized() if vector.length > 1e-7 else fallback.copy()


def median(items):
    return Vector(tuple(statistics.median(v[i] for v in items) for i in range(3)))


def basis(direction, reference, last=None):
    along = axis(direction)
    projected = reference - along * along.dot(reference)
    if last is None:
        fallback = FRONT if abs(along.dot(FRONT)) < .9 else Vector((1, 0, 0))
        normal = axis(projected, axis(fallback - along * along.dot(fallback)))
    else:
        old_along, old_normal = last
        normal = old_along.rotation_difference(along) @ old_normal
        confidence = projected.length / max(reference.length, 1e-8)
        if confidence > .12:
            guide = projected.normalized()
            if guide.dot(normal) < 0:
                guide.negate()
            normal = axis(normal.lerp(guide, min(1.0, (confidence - .12) * 1.8)))
    across = axis(along.cross(normal))
    normal = axis(across.cross(along))
    return Matrix((across, along, normal)).transposed(), (along, normal)


def canonical_names(data):
    names = [str(name).lower().replace(" ", "_").replace("-", "_") for name in data["joint_names"]]
    for side, letter in (("left_", "l_"), ("right_", "r_")):
        names = [side + name[2:] if name.startswith(letter) else name for name in names]
    return names


def anchors(joints, height, facing=None):
    nose, eye_l, eye_r, ear_l, ear_r = joints[:5]
    shoulder_l, shoulder_r = joints[5:7]
    hip_l, hip_r = joints[11:13]
    hips = (hip_l + hip_r) / 2
    shoulders = (shoulder_l + shoulder_r) / 2
    spine = axis(shoulders - hips)
    side = axis(.45 * (hip_r - hip_l) + .55 * (shoulder_r - shoulder_l), Vector((1, 0, 0)))
    # COCO label right is anatomical; use the face when reliable to orient the silhouette.
    face_center = (ear_l + ear_r) / 2
    ear_line = axis(ear_r - ear_l, side)
    face_forward = nose - face_center
    face_forward -= ear_line * face_forward.dot(ear_line)
    face_forward -= spine * face_forward.dot(spine)
    body_forward = axis(side.cross(spine), FRONT)
    agreement = body_forward.dot(face_forward)
    if facing is None:
        facing = -1 if agreement < 0 else 1
    body_forward *= facing
    face_forward = axis(face_forward, body_forward)
    head = face_center + .04 * height * face_forward + .006 * height * spine
    neck = shoulders + .025 * height * spine
    result = {"Torso": (hips, shoulders, body_forward), "Head": (neck, head, face_forward)}
    for suffix, sh, el, wr, hp, kn, an in (
        ("L", 5, 7, 9, 11, 13, 15), ("R", 6, 8, 10, 12, 14, 16)
    ):
        shoulder, elbow, wrist, hip, knee, ankle = (joints[i] for i in (sh, el, wr, hp, kn, an))
        upper = axis(elbow - shoulder)
        lower = axis(wrist - elbow)
        palm = axis(.92 * lower + .08 * upper)
        bend = lower.cross(upper)
        hand_normal = .18 * body_forward + bend.cross(palm)
        horizontal = Vector((body_forward.x, body_forward.y, 0))
        thigh, shank = knee - hip, ankle - knee
        feet_forward = axis(horizontal, FRONT)
        feet_forward = axis(feet_forward + .17 * axis(Vector((-shank.x, -shank.y, 0)), feet_forward))
        toe = ankle + height * (.123 * feet_forward - .047 * UP)
        result.update({
            f"Upper Arm.{suffix}": (shoulder, elbow, body_forward),
            f"Forearm.{suffix}": (elbow, wrist, hand_normal),
            f"Hand.{suffix}": (wrist, wrist + .10 * height * palm, hand_normal),
            f"Thigh.{suffix}": (hip, knee, body_forward),
            f"Shin.{suffix}": (knee, ankle, body_forward),
            f"Foot.{suffix}": (ankle, toe, UP),
        })
    return result, agreement


def rest_shape(samples):
    def distance(i, j):
        return statistics.median((pose[i] - pose[j]).length for pose in samples)

    shoulder = distance(5, 6) / 2
    hip = distance(11, 12) / 2
    upper = (distance(5, 7) + distance(6, 8)) / 2
    fore = (distance(7, 9) + distance(8, 10)) / 2
    thigh = (distance(11, 13) + distance(12, 14)) / 2
    shin = (distance(13, 15) + distance(14, 16)) / 2
    trunk = statistics.median((((p[5] + p[6]) - (p[11] + p[12])) / 2).length for p in samples)
    height = (shin + thigh + trunk) / .77
    rest = [(0, 0, 0)] * 17
    pelvis = .055 * height + shin + thigh * .992
    chest = pelvis + trunk
    rest[:5] = [(0, -.094 * height, chest + .126 * height),
                (-.020 * height, -.080 * height, chest + .144 * height),
                (.020 * height, -.080 * height, chest + .144 * height),
                (-.044 * height, -.025 * height, chest + .127 * height),
                (.044 * height, -.025 * height, chest + .127 * height)]
    for sign, indices in ((-1, (5, 7, 9, 11, 13, 15)), (1, (6, 8, 10, 12, 14, 16))):
        sh = Vector((sign * shoulder, 0, chest))
        el = sh + Vector((sign * .87, 0, -.493)).normalized() * upper
        wr = el + Vector((sign * .91, 0, -.416)).normalized() * fore
        hp = Vector((sign * hip, 0, pelvis))
        kn = hp + Vector((sign * .18, -.04, -.983)).normalized() * thigh
        an = kn + Vector((sign * .115, .035, -.993)).normalized() * shin
        for i, p in zip(indices, (sh, el, wr, hp, kn, an)):
            rest[i] = p
    return tuple(Vector(v) for v in rest), height


def bake(rig, frames, samples, rest, h):
    states = {}
    previous_quaternions = {}
    facing = -1 if statistics.median(anchors(points, h)[1] for points in samples) < 0 else 1
    for frame, points in zip(frames, samples):
        for name, (a, b, reference) in anchors(points, h, facing)[0].items():
            bone = rig.pose.bones[name]
            vector = b - a
            orient, states[name] = basis(vector, reference, states.get(name))
            matrix = orient.to_4x4()
            matrix.translation = a
            rest_inverse = bone.bone.matrix_local.inverted()
            position, rotation, _ = (rest_inverse @ matrix).decompose()
            if name in previous_quaternions and previous_quaternions[name].dot(rotation) < 0:
                rotation.negate()
            previous_quaternions[name] = rotation.copy()
            bone.location = position
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = rotation
            bone.scale = (1, vector.length / (rest[name][1] - rest[name][0]).length, 1)
            for prop in ("location", "rotation_quaternion", "scale"):
                bone.keyframe_insert(prop, frame=frame, group=name)
    action = rig.animation_data.action
    action.name = "Source frames"
    channels = action.layers[0].strips[0].channelbag(rig.animation_data.action_slot)
    for curve in channels.fcurves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"



PARTS = {"left_hand":"Left hand | MANO", "right_hand":"Right hand | MANO",
         "racket":"Racket | right hand"}


def parse(data):
    # Same camera transform and fixed clip origin as build_player_blender.load.
    frames = data["frames"]
    if (len(frames)<2 or any(type(f)!=int for f in frames)
            or frames[0]<0 or frames[-1]>1048574
            or any(b!=a+1 for a,b in zip(frames,frames[1:]))):
        raise ValueError("Expected consecutive nonnegative source frames")
    names = canonical_names(data)
    if any(names.count(k)!=1 for k in COCO):
        raise ValueError("Expected unique COCO17 names")
    coords = np.asarray(data["joints_cam"],dtype=float)
    if coords.shape!=(len(frames),len(names),3) or not np.isfinite(coords).all():
        raise ValueError("Expected finite frame x joint x 3 camera coordinates")
    ids = [names.index(k) for k in COCO]
    samples = [[Vector((x,z,-y)) for x,y,z in row] for row in coords[:,ids]]
    center = median([(j[11]+j[12])/2 for j in samples])
    center.z = statistics.median(min(j[15].z,j[16].z) for j in samples)-.08
    return [[v-center for v in j] for j in samples],center


def key(obj,f,previous,*props):
    if "rotation_quaternion" in props:
        q = obj.rotation_quaternion
        if obj.name in previous and previous[obj.name].dot(q)<0:
            q.negate()
        previous[obj.name] = q.copy()
    for prop in props:
        obj.keyframe_insert(data_path=prop,frame=f)


def skin_legs(rig,j,f,prev):
    # Extra deformation bones from leg_anatomy.py, with a straight-knee fallback.
    for i,side in enumerate("LR"):
        hip,knee,ankle = j[11+i],j[13+i],j[15+i]
        bend = (knee-hip).normalized()-(ankle-knee).normalized()
        for part,a,b in (("Femur",hip,knee),("Tibia",knee,ankle)):
            bone = rig.pose.bones["Skin "+part+"."+side]
            y = (b-a).normalized()
            x = y.cross(bend)
            if x.length<1e-6:
                x = y.cross(prev.get("normal"+bone.name,FRONT))
                if x.length<1e-6:
                    x = y.orthogonal()
            x.normalize()
            z = x.cross(y).normalized()
            prev["normal"+bone.name] = z
            mat = Matrix((x,y,z)).transposed().to_4x4()
            mat.translation = a
            bone.rotation_mode = "QUATERNION"
            bone.location,bone.rotation_quaternion,_ = (bone.bone.matrix_local.inverted()@mat).decompose()
            bone.scale = (1,(b-a).length/bone.bone.length,1)
            key(bone,f,prev,"location","rotation_quaternion","scale")


def attachments(scene,parts,n):
    poses = {}
    for k,name in PARTS.items():
        obj = scene.objects[name]
        item = parts[k]
        v = np.asarray(item["vertices"],float)
        t = np.asarray(item["translations"],float)
        r = np.asarray(item["rotation_matrices"],float).reshape(n,3,3)
        faces = np.asarray(item["triangles"])
        if (v.shape!=(len(obj.data.vertices),3) or t.shape!=(n,3)
                or not all(np.isfinite(a).all() for a in (v,t,r))
                or np.max(abs(r@r.transpose(0,2,1)-np.eye(3)))>1e-4
                or np.min(np.linalg.det(r))<.9999
                or not np.array_equal(faces,[list(p.vertices) for p in obj.data.polygons])):
            raise ValueError("Expected template topology and rigid poses for "+k)
        obj.data.vertices.foreach_set("co",v.astype("f").ravel())
        obj.data.update()
        obj["source"] = "attachments_zup_m"
        if k=="racket":
            obj["hand_side"] = item["hand_side"]
            obj["grip"] = json.dumps(item.get("grip",""),ensure_ascii=False)
        poses[obj] = t,r
    return poses


def apply(data):
    s = bpy.context.scene
    rig = s.objects["Pose driver | source-aligned"]
    frames = data["frames"]
    samples,center = parse(data)
    fps = float(data["fps"])
    if not math.isfinite(fps) or not 1<=fps<=32767:
        raise ValueError("Invalid fps")
    parts = data.get("attachments_zup_m")
    mode = "attachments" if parts else "fixed_hands"
    embedded = bpy.data.texts["Embedded COCO17 input.json"]
    result = dict(rig=rig,frames=frames,samples=samples,center=center,mode=mode)
    rig.data.pose_position = "POSE"
    s.frame_set(s.frame_start)
    s.frame_start,s.frame_end = frames[0],frames[-1]
    s.use_preview_range = False
    s.render.fps,s.render.fps_base = round(fps),round(fps)/fps
    poses = attachments(s,parts,len(frames)) if parts else {}
    fixed = []
    if not parts:
        bpy.data.objects.remove(s.objects[PARTS["racket"]],do_unlink=True)
        for side,k in zip("LR",("left_hand","right_hand")):
            bone = rig.pose.bones["Forearm."+side]
            obj = s.objects[PARTS[k]]
            obj["source"] = "Fixed template hand following forearm"
            inv = bone.matrix.to_quaternion().inverted()
            fixed.append((obj,bone,inv@(obj.location-bone.tail),inv@obj.rotation_quaternion))
    # surface.bake joins hands directly. These per-frame template caches are obsolete.
    for obj in list(s.objects):
        if obj.name.startswith(("Wristband","Wrist transition")):
            bpy.data.objects.remove(obj,do_unlink=True)
    nodes = {s.objects["H joint | "+name]:i for i,name in enumerate(COCO)}
    edges = {o:tuple(COCO.index(k) for k in o.name.split(" | ")[1].split(" - "))
             for o in s.objects if o.name.startswith("H bone | ")}
    animated = [rig,*nodes,*edges,*poses,*[x[0] for x in fixed]]
    for obj in animated:
        obj.animation_data_clear()
        obj.rotation_mode = "QUATERNION"
    rest = {b.name:(b.head_local,b.tail_local) for b in rig.data.bones}
    _,height = rest_shape(samples)
    bake(rig,frames,samples,rest,height)
    prev = {}
    for idx,(f,j) in enumerate(zip(frames,samples)):
        skin_legs(rig,j,f,prev)
        if fixed:
            s.frame_set(f)
            for obj,bone,offset,q in fixed:
                rotation = bone.matrix.to_quaternion()
                obj.location = bone.tail+rotation@offset
                obj.rotation_quaternion = rotation@q
                key(obj,f,prev,"location","rotation_quaternion")
        for obj,(t,r) in poses.items():
            obj.location = Vector(t[idx])-center
            obj.rotation_quaternion = Matrix(r[idx].tolist()).to_quaternion()
            key(obj,f,prev,"location","rotation_quaternion")
        for obj,i in nodes.items():
            obj.location = j[i]
            key(obj,f,prev,"location")
        for obj,(a,b) in edges.items():
            v = j[b]-j[a]
            obj.location = (j[a]+j[b])/2
            obj.scale = (1,1,v.length)
            obj.rotation_quaternion = v.to_track_quat("Z","Y")
            key(obj,f,prev,"location","rotation_quaternion","scale")
    for obj in animated:
        ad = obj.animation_data
        for curve in ad.action.layers[0].strips[0].channelbag(ad.action_slot).fcurves:
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"
    raw = json.dumps(data,ensure_ascii=False)
    embedded.clear()
    embedded.write(raw)
    s["source_json_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    s["source"] = json.dumps(data.get("source",data.get("video_id","COCO17")),ensure_ascii=False)
    s["track_id"] = int(data["track_id"])
    s["display_origin_in_remapped_camera_axes"] = center
    for k in ("stage_report","deformation_selected","overlay"):
        if k in s:
            del s[k]
    about = bpy.data.texts.get("ABOUT | Player preview")
    if about:
        about.clear()
        about.write("COCO17 motion / "+mode)
    s.frame_set(frames[0])
    return result
