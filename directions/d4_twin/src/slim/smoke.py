"""Offline, synthetic COCO17 input. No project assets or Blender required."""
import argparse
import json
from pathlib import Path
from batch import validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", type=Path, help="create a new synthetic JSON")
    args = parser.parse_args()
    names = ["nose"] + [side + "_" + part for part in
            ("eye", "ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle")
            for side in ("left", "right")]
    poses = []
    for i in range(12):
        row = [[0, -1.61, 2.88]]
        for x, h, z in [(0.035,1.64,2.92),(.08,1.61,3),(.19,1.42,3),
                        (.32,1.16,2.96),(.37,.95,2.78),(.1,.93,3),
                        (.15,.5,2.92),(.17,.085,3)]:
            row.extend([[x,-h,z],[-x,-h,z]])
        row[10][1] -= i*.016
        row[10][2] -= i*.008
        poses.append(row)
    data = dict(video_id="synthetic", track_id=1, fps=30,
                coordinate_system="Camera X right Y down Z forward, metres",
                frames=list(range(100,112)), joint_names=names, joints_cam=poses)
    validate(data, True)
    for sample, allow in [(data, False), (dict(data, frames=[100]*12), True)]:
        try:
            validate(sample, allow)
        except ValueError:
            continue
        raise AssertionError("invalid job accepted")
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        with args.write.open("x", encoding="utf8") as stream:
            json.dump(data, stream)
    print("PASS: synthetic input, missing attachment guard, duplicate frame guard")


if __name__ == "__main__":
    main()
