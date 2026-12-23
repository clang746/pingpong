# 在线JupyterLab

> 原文：https://ks1.sufe.edu.cn/gemini/v1/gemini_doc/02-%E9%A1%B9%E7%9B%AE/04-%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83/02-%E5%9C%A8%E7%BA%BFJupyterLab.html

平台可在初始化开发环境时为您自动注入 JupyterLab 工具，您无需自行在开发环境中安装。参考本节进入并使用 JupyterLab。

## 前提条件

  - [初始化开发环境](02-初始化开发环境.md) 时在 **高级设置 > 开发者工具** 中勾选了 JupyterLab 工具。
  - 开发环境状态为 **运行中** 。

## 进入平台JupyterLab页面

  1. 在平台首页，左侧导航栏中选择 **项目** 。
  2. 单击目标项目卡片，进入该项目的 **代码预览** 页。
  3. 在左侧导航栏中选择 **开发** ，进入 **开发环境实例** 页面。
![jobenv_detail](../../../assets/envDetail.545c1985.png)
  4. 单击右上角的 **进入开发环境** 按钮，进入调试窗口后随即切换到 **JupyterLab** 页签。

> **说明** ：也可通过 **开发环境实例** 页右边栏的 **开发者工具** 中的 **JupyterLab** 直接进入 JupyterLab 页面。

## JupyterLab使用说明

进入后 JupyterLab 默认打开 `/gemini/code/` 目录。
您需进入到 code 目录后，在该目录下进行代码的新增和调试，放在其他目录下您的代码有丢失的风险。 ![](../../../assets/jobenv_jupyterlab.569709fc.png)

  - 多 python 内核场景。
如您需要切换多个 python 内核来调试模型，您可参考 [多 python 环境搭建](03-工具安装/05-多python环境搭建.md)。
  - 任务报错不提示缺少的库。
JupyterLab 跑任务时，如果没有 pip 库文件会不提示而直接报错，但使用 **网页终端** 跑任务时会提示缺少库。
  - 上传文件最大支持 100MB。

### jupyterLab已知问题

您需关注 JupyterLab 自身的已知问题如下：

  1. 命名特殊的目录不可访问。
JupyterLab 不支持名为 `checkpoints` 和 `trust` 的目录访问，建议您不要将目录命名为 `checkpoints` 或 `trust`。
如果已经使用，且不方便修改，可换用 网页终端 工具进行调试。

  2. 文件数超量易出现浏览卡顿。
JupyterLab 支持正常显示的文件数量级别在一万以内。如需大批量浏览文件，建议您控制数量不超出一万条，否则将出现卡顿情况。

  3. 跑任务时内核崩溃。
JupyterLab 只适合调试代码和测试，不适合跑正式任务，建议提交[离线训练](../05-训练/01-离线训练概述.md)跑正式任务。
