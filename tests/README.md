# 自动化测试

## 跑法

```bash
python -m unittest discover -s tests -v     # 单元测试
python verify_repo.py                        # 静态自检（结构/路径/配置）
python verify_repo.py --deep                 # 再加 torch/CUDA 探测
```

两条都返回 0 才算通过。GitHub Actions 在每次 push / PR 时自动跑（`.github/workflows/test.yml`）。

## 测什么

| 文件 | 覆盖 | 依赖 |
|---|---|---|
| `test_paths.py` | `PINGPONG_DATA` 覆盖、`under()` 拼接、`is_derived()` 衍生骨架判定 | 无 |
| `test_repo.py` | 全仓语法、硬编码路径 0 残留、模块/文档齐全、58 个任务、球台模型唯一 | 无 |
| `test_geometry.py` | 内参矩阵、标准台尺寸、位姿↔四角往返、焦距反解 | numpy + opencv |

几何测试缺依赖时**自动跳过**（不报假失败）；CI 第二步装了 numpy/opencv 后会真正执行。

## 两条契约（写测试时踩过的坑）

1. **内沿 ≠ 外沿**：`pose_from_quad()` 默认反解白带内沿 2.70×1.485，`quad_from_pose()` 默认投台面外沿 2.74×1.525。2 cm 的差在近处就是几百像素——位姿往返测试必须用同一组尺寸。

2. **四角编号不固定**：`pose_candidates()` 枚举 4 个起点 × 2 个镜像，反解出的四角可能和输入是同一组点但编号顺序不同（`rms=0` 也可能顺序不同）。判断几何正确性要用**最近邻配对后的集合误差**，不能逐点下标相减；否则会把编号差异误报成 900px 的"bug"。
