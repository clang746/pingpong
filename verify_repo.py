# -*- coding: utf-8 -*-
"""仓库自检 / 冒烟测试。

不改任何文件、不需要 GPU，也不需要模型权重。四级检查：

  1. 路径配置   —— 所有 py 语法可编译、没有写死的开发机路径、DATA_ROOT 有定义
  2. 模块结构   —— 两条流水线的入口脚本、README、模型声明齐全
  3. 数据配置   —— PINGPONG_DATA 能改变 paths.DATA_ROOT（说明换机器可用）
  4. 可选实测   —— --deep 时尝试 import torch 并打印设备；无权重的环境自动跳过

用法：
    python verify_repo.py            # 静态自检，秒级
    python verify_repo.py --deep     # 再查一次 torch/CUDA 是否可用

退出码 0 = 全过，1 = 有问题。CI 或组员换机器后先跑这个。
"""
import os, sys, io, ast, argparse

ROOT = os.path.dirname(os.path.abspath(__file__))


def scan_py():
    """语法 + 硬编码 + DATA_ROOT 绑定。"""
    total = bad_hard = bad_syntax = bad_undef = 0
    hard, syntax, undef = [], [], []
    for root, dirs, files in os.walk(ROOT):
        if ".git" in root or os.path.basename(root) == "__pycache__":
            continue
        for f in files:
            if not f.endswith(".py"):
                continue
            p = os.path.join(root, f)
            rel = os.path.relpath(p, ROOT)
            try:
                text = io.open(p, encoding="utf-8", errors="surrogateescape").read()
            except OSError:
                continue
            total += 1
            # paths.py 的兜底值是刻意保留的默认值
            if f not in ("paths.py", "verify_repo.py", "test_repo.py") and ("E:/pingpong_data" in text or "E:\\pingpong_data" in text):
                bad_hard += 1
                hard.append(rel)
            try:
                tree = ast.parse(text)
            except SyntaxError as e:
                bad_syntax += 1
                syntax.append(f"{rel}: {e}")
                continue
            bound = used = False
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom):
                    bound |= any(a.name == "DATA_ROOT" or a.asname == "DATA_ROOT"
                                 for a in n.names)
                elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                    ts = n.targets if isinstance(n, ast.Assign) else [n.target]
                    bound |= any(isinstance(t, ast.Name) and t.id == "DATA_ROOT" for t in ts)
                elif isinstance(n, ast.Name) and n.id == "DATA_ROOT" and isinstance(n.ctx, ast.Load):
                    used = True
            if used and not bound and f != "paths.py":
                bad_undef += 1
                undef.append(rel)
    return total, (hard, syntax, undef), (bad_hard, bad_syntax, bad_undef)


def check_files():
    """两条流水线入口、README、模型/权重声明。"""
    want = {
        "球台识别/code/tbl50_run.py": "球台粗定位入口",
        "球台识别/code/tbl44_pipeline.py": "球台精配准",
        "球台识别/models/tbl50a_self3_best.pt": "当前球台模型",
        "人体3D识别/code/hum32_batch.py": "服务器 GVHMR",
        "人体3D识别/code/hum40_hamer_runner.py": "服务器 HaMeR",
        "人体3D识别/code/hum40_batch.py": "本机 IK/接触约束",
        "人体3D识别/code/hum40_hand_apply.py": "本机手部挂腕",
        "人体3D识别/code/hum40_mesh_export.py": "本机网格导出",
        "人体3D识别/code/hum40_rebuild_page.py": "本机出页",
        "人体3D识别/README.md": "权重下载说明",
        "标注平台/backend/server.py": "标注平台入口",
        "模型管理规范.md": "模型版本规矩",
        "任务集群/README.md": "任务索引",
    }
    missing = [f"{v} ({p})" for p, v in want.items()
               if not os.path.exists(os.path.join(ROOT, p.replace("/", os.sep)))]
    return missing


def check_env():
    """PINGPONG_DATA 必须真的能改 DATA_ROOT。"""
    p = os.path.join(ROOT, "球台识别", "code")
    sys.path.insert(0, p)
    try:
        import paths
        probe = "Z:\\probe_pingpong_data" if os.name == "nt" else "/tmp/probe_pingpong_data"
        os.environ["PINGPONG_DATA"] = probe
        import importlib
        importlib.reload(paths)
        ok = os.path.normpath(paths.DATA_ROOT) == os.path.normpath(probe)
        os.environ.pop("PINGPONG_DATA", None)
        return ok
    except Exception as e:
        print("  环境变量检查失败:", e)
        return False


def deep():
    try:
        import torch
        print("  torch", torch.__version__, "CUDA:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("  设备:", torch.cuda.get_device_name(0))
        else:
            print("  无 GPU：流水线仍可在 CPU 上跑，只是慢")
    except ImportError:
        print("  未装 torch：跳过（静态检查不受影响）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", action="store_true", help="额外检查 torch/CUDA")
    args = ap.parse_args()

    total, details, counts = scan_py()
    hard, syntax, undef = details
    print(f"[1/4] 路径配置：扫描 {total} 个 py；硬编码 {counts[0]}、语法错 {counts[1]}、DATA_ROOT 未定义 {counts[2]}")
    for label, xs in (("硬编码", hard), ("语法", syntax), ("未定义", undef)):
        for x in xs[:5]:
            print(f"    {label}: {x}")

    missing = check_files()
    print(f"[2/4] 模块结构：缺 {len(missing)} 项")
    for x in missing:
        print("    ", x)

    env_ok = check_env()
    print(f"[3/4] 数据配置：PINGPONG_DATA {'生效' if env_ok else '未生效'}")

    if args.deep:
        print("[4/4] 运行环境（可选）：")
        deep()

    ok = not any(counts) and not missing and env_ok
    print("结论:", "PASS" if ok else "FAIL —— 按上面列表修完再交付")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
