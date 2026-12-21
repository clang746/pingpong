# -*- coding: utf-8 -*-
"""仓库完整性的单元测试：结构、路径配置、入口脚本。零第三方依赖。"""
import os, sys, ast, io, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tree_files():
    out = []
    for root, dirs, files in os.walk(ROOT):
        if ".git" in root or "__pycache__" in root:
            continue
        for f in files:
            p = os.path.join(root, f)
            out.append((os.path.relpath(p, ROOT), f, p))
    return out


class RepoTest(unittest.TestCase):

    def test_no_hardcoded_data_path(self):
        bad = []
        for rel, f, p in tree_files():
            if not f.endswith(".py") or f in ("paths.py", "verify_repo.py", "test_repo.py"):
                continue
            try:
                s = io.open(p, encoding="utf-8", errors="surrogateescape").read()
            except OSError:
                continue
            if "E:/pingpong_data" in s or "E:\\pingpong_data" in s:
                bad.append(rel)
        self.assertEqual(bad, [], f"写死数据路径: {bad[:8]}")

    def test_all_py_parse(self):
        bad = []
        for rel, f, p in tree_files():
            if not f.endswith(".py"):
                continue
            try:
                s = io.open(p, encoding="utf-8", errors="surrogateescape").read()
                ast.parse(s)
            except (OSError, SyntaxError) as e:
                bad.append(f"{rel}: {e}")
        self.assertEqual(bad, [], f"语法错误: {bad[:5]}")

    def test_modules_and_docs_present(self):
        want = ["README.md", "LICENSE", "CHANGELOG.md", "NOTICE.md",
                "模型管理规范.md", "verify_repo.py",
                "任务集群/README.md", "球台识别/README.md",
                "人体3D识别/README.md", "标注平台/README.md",
                "标注平台/backend/server.py", "球台识别/code/tbl44_geom.py"]
        for rel in want:
            self.assertTrue(os.path.isfile(os.path.join(ROOT, rel.replace("/", os.sep))),
                            f"缺文件 {rel}")

    def test_task_cluster_is_complete(self):
        import re
        d = os.path.join(ROOT, "任务集群")
        ids = sorted(x for x in os.listdir(d) if len(x) == 3 and x.isdigit())
        self.assertEqual(len(ids), 58, f"任务数应为 58，实际 {len(ids)}")
        for tid in ids:
            self.assertTrue(os.path.isfile(os.path.join(d, tid, "README.md")),
                            f"任务 {tid} 缺 README")

    def test_single_latest_model(self):
        d = os.path.join(ROOT, "球台识别", "models")
        if not os.path.isdir(d):
            # 权重 2026-12-16 起外置到 ks2（见 CHANGELOG），仓库里不带 models/，条目不适用
            self.skipTest("球台权重已外置到 ks2，仓库不含 球台识别/models/")
        pts = [f for f in os.listdir(d) if f.endswith(".pt")]
        self.assertEqual(len(pts), 1, f"球台模型应只留最新一个，实际 {pts}")


if __name__ == "__main__":
    unittest.main()
