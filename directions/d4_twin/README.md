# Slim 运动员回放（半成品）

把单人连续片段的三维骨架导出数据套到指定人物模板，生成可在 Blender 旋转观看、逐帧播放的工程。当前只提供回放阶段，尚无方向四正式 run.py 视频重建、叠回评估和格式验收接口。

## 安装与准备

1. 准备 Python 3.10 和 Blender 5.0.1。批处理只用标准库，Blender 自带所需模块，无须 pip 安装。确认 python --version 和 blender --version 可用，或在命令中用 --blender 指定程序绝对路径。
2. 向项目负责人单独申请受限模板 v73-refined.blend 和已导出的动作 JSON。仓库没有这些文件，脚本不会下载。仅使用可信且获准的工程。以下命令均在 directions/d4_twin 执行，假定获准文件放在本机 private/ 下。
3. 没有资产时可先运行 python src/slim/batch.py --help 检查入口。预检也需要模板。

## 试跑

先预检 v73，再实际构建。第三行单独演示无手拍数据的 v22。

~~~sh
python src/slim/batch.py --template private/v73-refined.blend --out outputs --dry-run private/v73-13-201-input.json
python src/slim/batch.py --template private/v73-refined.blend --out outputs --resume private/v73-13-201-input.json
python src/slim/batch.py --template private/v73-refined.blend --out outputs --resume --allow-body private/v22-blender-input.json
~~~

预检只检查基本字段，不启动 Blender。按终端打印的子目录名替换下方 NAME，第一行重开检查，第二行交互回放，空格播放。

~~~sh
blender -b outputs/NAME/player.blend --python-exit-code 1 -P src/slim/check.py
blender outputs/NAME/player.blend
~~~

可在命令末尾传多个 JSON，逐个执行。单项失败后继续，最终返回非零，查看对应 build.log。--resume 仅复用哈希匹配的已有工程，成品或回执不完整时换新 --out。不要并发写同一目录。详见[输入输出格式](docs/格式说明.md)。

## 本地实测与已知问题

|片段|原帧范围|构建与独立重开检查|
|---|---|---|
|v73|13–201，共 189 帧|带双手和右手拍，细分前人体顶点与基准最大差 0.000606 mm|
|v22|240–390，共 151 帧|固定手型随前臂，无拍|

两个工程重开后顶点数值有限，非流形边均为 0。基准差衡量重算一致性，不能衡量真人贴合。未完成人工验收或跨机复测。每帧一个形态键，长片段内存占用增加。仅测过右手拍，地面为显示用途，接地、穿插和手腕观感需人核。

## 失败清单

暂无人工确认的逐帧失败记录。人核后在[检查点记录](docs/检查点记录.md)登记片段、原帧、秒数、现象、可能原因与 outputs/失败清单/ 下的图名。图片留在获准环境。

## 来源与许可

五个脚本来自项目组 Slim 本地试验版。运行环境使用 [Python](https://docs.python.org/3/license.html)（PSF）、[Blender](https://www.blender.org/about/license/)（GNU GPL）及其内置 [NumPy](https://numpy.org/doc/stable/license.html)（BSD 三条款）。
模板使用 PolyOne Studio Free Pack - Male Base Mesh，署名与来源见模板 CREDIT 文本，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[MANO](https://mano.is.tue.mpg.de/) 受专门许可限制，须另核授权。组内动作数据无公开下载地址。模板、输入、输出工程均可能内嵌受限数据，不得随代码分发。

## 无私有数据的快速检查

在本目录执行 python3 -B src/slim/smoke.py 即可检查合成输入及两个拒绝用例。Windows 可将 python3 换成 python。已持有授权模板时可以继续以下步骤，无需真实视频。合成数据只用于验证管线，不代表人体运动质量。写入命令不会覆盖已有文件。

~~~sh
python3 -B src/slim/smoke.py --write outputs/demo.json
python3 src/slim/batch.py --template private/v73-refined.blend --out outputs --allow-body outputs/demo.json
~~~

请反馈操作系统、Blender 版本、片段帧数、耗时和首个报错，勿贴真实坐标、凭据或私有图像。
