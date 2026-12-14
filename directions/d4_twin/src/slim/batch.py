"""Run one isolated Blender process per local input. Python 3.10+."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


def validate(data, allow_body):
    frames = data["frames"]
    if len(frames)<2 or not all(type(i) is int and i >= 0 for i in frames):
        raise ValueError("expected nonnegative integer source frames")
    if any(b != a+1 for a, b in zip(frames, frames[1:])):
        raise ValueError("split gaps, duplicate or reversed frames before processing")
    if not 1 <= data["fps"] <= 240:
        raise ValueError("invalid fps")
    if len(data["joints_cam"]) != len(frames) or len(set(data["joint_names"])) != 17:
        raise ValueError("expected COCO17 for each frame")
    for row in data["joints_cam"]:
        if len(row) != 17 or any(len(v) != 3 or not all(map(math.isfinite, v)) for v in row):
            raise ValueError("bad joint coordinates")
    coord = data.get("coordinate_system", "").lower()
    if not all(d in coord for d in ("x right", "y down", "z forward")):
        raise ValueError("expected camera XYZ: right/down/forward in metres")
    att = data.get("attachments_zup_m")
    if not att and not allow_body:
        raise ValueError("missing hands and bat; --allow-body explicitly enables fallback")
    if att:
        for name in ("left_hand", "right_hand", "racket"):
            for key in ("translations", "rotation_matrices", "source_states"):
                if len(att[name][key]) != len(frames):
                    raise ValueError(f"{name}.{key} not aligned with frames")
    return frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--template", required=True, type=Path)
    p.add_argument("--blender", default="blender")
    p.add_argument("--out", type=Path, required=True)
    for flag in ("allow-body", "dry-run", "resume"):
        p.add_argument("--"+flag, action="store_true")
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    signature = hashlib.sha256(args.template.read_bytes())
    for script in sorted(here.glob("*.py")):
        signature.update(script.read_bytes())
    failed = 0
    for path in args.inputs:
        try:
            content = path.read_bytes()
            frames = validate(json.loads(content), args.allow_body)
            h = signature.copy()
            h.update(content)
            dst = args.out.resolve() / (path.stem+"-"+h.hexdigest()[:12])
            print(path.name, len(frames), dst.name, flush=True)
            if args.dry_run:
                continue
            receipt = dst / "qa.json"
            final = dst / "player.blend"
            if receipt.exists() and final.exists() and args.resume:
                if json.loads(receipt.read_bytes())["sha256"] == hashlib.sha256(final.read_bytes()).hexdigest():
                    print("verified cache hit")
                    continue
            if receipt.exists() or final.exists():
                raise FileExistsError("preserving existing files; use a fresh output path or --resume")
            dst.mkdir(parents=True, exist_ok=True)
            with (dst/"build.log").open("w", encoding="utf8") as log:
                subprocess.run([args.blender, "-b", "--disable-autoexec", str(args.template.resolve()),
                                "--python-exit-code", "1", "-P", str(here/"build.py"), "--",
                                str(path.resolve()), str(dst)], stdout=log, stderr=subprocess.STDOUT, check=True)
            if not receipt.exists():
                raise RuntimeError("missing QA receipt")
        except Exception as exc:
            print(path.name, exc, file=sys.stderr)
            failed += 1
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
