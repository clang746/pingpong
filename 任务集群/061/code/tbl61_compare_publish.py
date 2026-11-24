"""把一组同源 10 fps 视频作为新版本并列加入 p044fin。"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import uuid

import cv2
from paths import DATA_ROOT


DATA = Path("D:/pingpong_data")
PAGE = DATA / "_wb_044/最终标注/050视频/050终版视频.html"
BASE = "060_20261122"
VERSIONS = PAGE.parent / "模型版本"
SNAPSHOTS = DATA / "_wb_061/留档"
JS = Path(__file__).resolve().parents[1] / "webapp/tbl61_compare.js"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def lock():
    import msvcrt
    with (VERSIONS / ".publish.lock").open("a+b") as f:
        for attempt in range(240):
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if attempt == 239:
                    raise
                time.sleep(.5)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def timing(path):
    cap = cv2.VideoCapture(str(path))
    try:
        n = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or n < 1 or abs(cap.get(cv2.CAP_PROP_FPS) - 10) > .001:
            raise ValueError(f"无法匹配 10 fps 核对时间轴：{path}")
        return n
    finally:
        cap.release()


def publish(model_id, label, source, recipe, partial=False):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,64}", model_id):
        raise ValueError("版本 ID 应使用字母、数字、下划线或连字符")
    original = SNAPSHOTS / BASE / "videos"
    full_set = {p.name for p in original.glob("v*.mp4")}
    names = {p.name for p in source.glob("v*.mp4")}
    if len(full_set) != 57 or not names or not names <= full_set or (not partial and names != full_set):
        raise ValueError("视频清单与已发布的 57 段基准不一致")
    if not recipe.is_file():
        raise FileNotFoundError(recipe)
    recipe_hash = digest(recipe)
    private = SNAPSHOTS / model_id
    target = VERSIONS / model_id
    VERSIONS.mkdir(parents=True, exist_ok=True)
    with lock():
        private.mkdir(parents=True, exist_ok=True)
        pinned = private / ("recipe_" + recipe_hash + recipe.suffix)
        if not pinned.exists():
            with recipe.open("rb") as src, pinned.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        if digest(pinned) != recipe_hash:
            raise ValueError("运行依据校验失败")
        rows = {}
        for name in sorted(names):
            n = timing(source / name)
            if n != timing(original / name):
                raise ValueError(f"输出帧数不匹配：{name}")
            rows[name] = {"sha256": digest(source / name), "frames": n}
        identity = {"id": model_id, "label": label, "base": model_id == BASE,
                    "dir": "模型版本/" + model_id, "recipe_sha256": recipe_hash}
        if target.exists():
            manifest = target / "release.json"
            old = json.loads(manifest.read_text("utf-8"))
            if any(old.get(k) != v for k, v in identity.items()):
                raise ValueError("版本 ID 已被使用，请使用新的 ID")
            prior = old["videos"]
            if any(digest(target / n) != row["sha256"] for n, row in prior.items()):
                raise ValueError("已发布版本校验不符，请保留现场")
            if any(prior[n] != rows[n] for n in prior.keys() & rows.keys()):
                raise ValueError("同一版本、同一视频已有不同结果，请登记新版本")
            for n in rows.keys() - prior.keys():
                if not (target / n).exists():
                    with tempfile.NamedTemporaryFile(dir=target, delete=False) as temp:
                        path = Path(temp.name)
                    try:
                        shutil.copyfile(source / n, path)
                        if digest(path) != rows[n]["sha256"]:
                            raise IOError(n)
                        path.rename(target / n)
                    finally:
                        path.unlink(missing_ok=True)
                if digest(target / n) != rows[n]["sha256"]:
                    raise ValueError(f"上次中断后的视频内容不匹配：{n}")
            atomic(manifest, json.dumps(dict(identity, videos={**prior, **rows}), ensure_ascii=False).encode())
        else:
            meta = dict(identity, videos=rows)
            stage = VERSIONS / (".incoming-" + uuid.uuid4().hex)
            stage.mkdir()
            try:
                for name, row in rows.items():
                    shutil.copyfile(source / name, stage / name)
                    if digest(stage / name) != row["sha256"]:
                        raise IOError(name)
                (stage / "release.json").write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
                stage.rename(target)
            finally:
                if stage.exists():
                    for child in stage.iterdir():
                        child.unlink()
                    stage.rmdir()
        releases = []
        for p in sorted(VERSIONS.glob("*/release.json")):
            if p.parent.name.startswith("."):
                continue
            it = json.loads(p.read_text("utf-8"))
            entry = {k: it[k] for k in ("id", "label", "base", "dir")}
            entry["available"] = sorted(int(n[1:-4]) for n in it["videos"])
            releases.append(entry)
        releases.sort(key=lambda it: (not it["base"], it["id"]))
        if not releases[0]["base"]:
            raise ValueError("请先登记原版")
        catalog_file = VERSIONS / "catalog.js"
        if catalog_file.exists():
            prefix = "window.tableReviewModels = "
            previous = json.loads(catalog_file.read_text("utf-8").removeprefix(prefix).rstrip().removesuffix(";"))
            by_id = {m["id"]: m for m in releases}
            full_ids = {int(n[1:-4]) for n in full_set}
            for old in previous:
                new = by_id.get(old["id"])
                if not new or any(new[k] != v for k, v in old.items() if k != "available") or not set(old.get("available", full_ids)) <= set(new["available"]):
                    raise ValueError("发现已登记版本或视频缺失，取消发布")
        atomic(VERSIONS / "compare.js", JS.read_bytes())
        atomic(catalog_file, ("window.tableReviewModels = " +
               json.dumps(releases, ensure_ascii=False) + ";\n").encode())
        before = PAGE.read_bytes()
        html = before.decode("utf-8")
        if 'src="模型版本/compare.js"' not in html:
            anchor = "v.src = 'videos/v' + d.vid + '.mp4';"
            if html.count(anchor) != 1 or html.count("</body>") != 1:
                raise ValueError("页面已变更，请核对原播放器")
            html = html.replace(anchor, f"v.src = '模型版本/{BASE}/v' + d.vid + '.mp4';")
            html = html.replace("</body>", '<script src="模型版本/catalog.js"></script>\n'
                                '<script src="模型版本/compare.js"></script>\n</body>')
            if PAGE.read_bytes() != before:
                raise RuntimeError("核对页正在更新，请重试")
            atomic(PAGE, html.encode())
    print(model_id, len(names), "段已登记")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="只追加本批已经核对过时间轴的视频")
    parser.add_argument("--recipe", type=Path, required=True,
                        help="包含该版本算法、参数及权重引用的可复跑归档")
    args = parser.parse_args()
    publish(args.id, args.label, args.videos, args.recipe, args.partial)
