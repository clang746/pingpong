# -*- coding: utf-8 -*-
"""数据根配置的单元测试：不需要任何第三方依赖。"""
import os, sys, unittest, tempfile, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "球台识别", "code"))

import paths


class PathsTest(unittest.TestCase):

    def test_under_joins_parts(self):
        self.assertEqual(paths.under("a", "b", "c"),
                         os.path.join(paths.DATA_ROOT, "a", "b", "c"))

    def test_env_overrides_root(self):
        import importlib
        probe = os.path.join(tempfile.gettempdir(), "pp_probe_root")
        old = os.environ.get("PINGPONG_DATA")
        os.environ["PINGPONG_DATA"] = probe
        try:
            importlib.reload(paths)
            self.assertEqual(os.path.normpath(paths.DATA_ROOT), os.path.normpath(probe))
        finally:
            if old is None:
                os.environ.pop("PINGPONG_DATA", None)
            else:
                os.environ["PINGPONG_DATA"] = old
            importlib.reload(paths)

    def test_is_derived_requires_angles_csv(self):
        """me/<数字> 只有在上层真有 *_angles.csv 时才算衍生骨架。"""
        tmp = tempfile.mkdtemp()
        try:
            plain = os.path.join(tmp, "video_01", "me", "3")
            os.makedirs(plain)
            self.assertFalse(paths.is_derived(plain))

            with open(os.path.join(tmp, "video_01", "joints_angles.csv"), "w") as f:
                f.write("")
            self.assertTrue(paths.is_derived(plain))
        finally:
            shutil.rmtree(tmp)

    def test_is_derived_ignores_lookalike_names(self):
        """素材子集叫 staff 但下层不是纯数字轨迹号时不能误判。"""
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "staff", "not_a_number")
            os.makedirs(p)
            with open(os.path.join(tmp, "_angles.csv"), "w") as f:
                f.write("")
            self.assertFalse(paths.is_derived(p))
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
