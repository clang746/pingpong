# tools/ — 工具脚本说明

所有脚本都在 `Pose2Sim` conda 环境里运行。打开 Anaconda Prompt 或先执行:

```
C:\Users\23108\Miniconda3\Scripts\activate.bat Pose2Sim
```

| 脚本 | 作用 | 对应方案章节 |
|---|---|---|
| `find_sync_flash.py` | 找视频里的同步闪光帧,输出多机位帧偏移表 | Tier 0 时间同步 |
| `make_test_flash_video.py` | 生成已知闪光帧的合成测试视频,验证上面的脚本 | Tier 0 验证 |
| `gen_calibration_board.py` | 生成棋盘格标定板打印文件(PNG+PDF) | Tier 0 相机标定 |

## 重要约定

**视频等数据文件一律放纯英文路径**(如 `E:\pingpong_data\`)。
Windows 下 OpenCV 打不开含中文的文件路径——这是已知坑,脚本遇到会明确报错提示。
