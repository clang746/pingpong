# -*- coding: utf-8 -*-
"""球台几何的单元测试：位姿↔四角往返、焦距反解。

需要 numpy + opencv-python。缺依赖时整类跳过，不造成 CI 假失败。
"""
import os, sys, unittest

try:
    import numpy as np
    import cv2
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "球台识别", "code"))


@unittest.skipUnless(HAS_DEPS, "需要 numpy 与 opencv-python")
class GeometryTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import tbl44_geom as g
        cls.g = g

    def test_K_of_shape_and_center(self):
        K = self.g.K_of(1000.0, 1920, 1080)
        self.assertEqual(K.shape, (3, 3))
        self.assertEqual(K[0, 2], 960.0)
        self.assertEqual(K[1, 2], 540.0)
        self.assertEqual(K[0, 0], K[1, 1])

    def test_rect3d_dimensions(self):
        r = self.g.rect3d(2.74, 1.525, 0.0)
        self.assertEqual(r.shape, (4, 3))
        self.assertAlmostEqual(r[1, 0] - r[0, 0], 2.74, places=6)
        self.assertAlmostEqual(r[2, 1] - r[1, 1], 1.525, places=6)
        self.assertTrue((r[:, 2] == 0).all())

    def test_pose_quad_roundtrip(self):
        """同一尺寸的位姿↔四角往返应落在亚像素级。

        注意：pose_from_quad 默认反解白带内沿(2.70×1.485)，
        quad_from_pose 默认投台面外沿(2.74×1.525)。2cm 差在近处就是几百像素，
        所以往返必须用同一组尺寸，否则测的是"内沿外沿不一致"而非几何正确性。
        """
        g = self.g
        w, h, f = 960, 544, 900.0
        rvec = np.array([-0.42, 0.0, 0.0], dtype=np.float64)
        tvec = np.array([0.0, 1.4, -3.0], dtype=np.float64)
        pose = {"rvec": rvec, "tvec": tvec}

        # 用同一个尺寸：内沿 2.70 × 1.485
        q = g.project_rect(pose, f, w, h, g.L_INNER, g.W_INNER)
        self.assertEqual(q.shape, (4, 2))

        cands = g.pose_candidates(q, f, w, h, g.L_INNER, g.W_INNER, top_n=4)
        self.assertTrue(cands, "没有物理合理的 PnP 候选")
        best = cands[0]
        # 契约 1：最优解的重投影残差应接近 0
        self.assertLess(best["rms"], 1.0, f"最优候选 rms={best['rms']:.2f}px")

        # 契约 2：四角作为**集合**要重合。pose_candidates 枚举 4 起点 × 2 镜像，
        # 返回的解可能把同一组四角换成另一种编号顺序（项目里踩过"改四角编号口径"的坑），
        # 所以不能逐点相减，要按最近邻配对。
        q2 = g.project_rect(best, f, w, h, g.L_INNER, g.W_INNER)
        errs = [np.min(np.linalg.norm(q2 - p, axis=1)) for p in q]
        self.assertLess(max(errs), 2.0,
                        f"四角集合最大偏差 {max(errs):.2f}px 超过 2px")

    def test_inner_outer_differ(self):
        """内沿比外沿小：台面尺寸常量必须保持标准值，防止被误改。"""
        g = self.g
        self.assertAlmostEqual(g.L_TABLE, 2.74, places=3)
        self.assertAlmostEqual(g.W_TABLE, 1.525, places=3)
        self.assertAlmostEqual(g.L_INNER, 2.70, places=3)
        self.assertAlmostEqual(g.W_INNER, 1.485, places=3)
        self.assertLess(g.L_INNER, g.L_TABLE)
        self.assertLess(g.W_INNER, g.W_TABLE)

    def test_focal_from_quad_sanity(self):
        """平行四边形四角应能反出正焦距；退化输入不能抛异常。"""
        g = self.g
        q = np.array([[300., 350.], [660., 350.], [660., 450.], [300., 450.]])
        f = g.focal_from_quad(q, 960, 544)
        if f is not None:
            self.assertGreater(f, 0)
            self.assertLess(f, 100000)
        # 全零点不应抛异常（允许返回 None）
        self.assertIn(g.focal_from_quad(np.zeros((4, 2)), 960, 544), (None,))


if __name__ == "__main__":
    unittest.main()
