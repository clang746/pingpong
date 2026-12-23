# JupyterLab使用

> 原文：https://ks1.sufe.edu.cn/gemini/v1/gemini_doc/07-%E5%B8%B8%E8%A7%81%E9%97%AE%E9%A2%98/05-%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83/06-JupyterLab%E4%BD%BF%E7%94%A8.html

本节为您介绍使用在线 JupyterLab 时的常见问题。

##### Q：jupyterlab最大支持上传多少mb文件？

JupyterLab 默认支持最大 100MB 文件。

##### Q：为什么用jupyterlab跑任务会报错，没有什么提示，而用终端可以提示出来缺少pip库？

如果环境缺少 pip 库，JupyterLab 并不会提示，会直接报错。建议在终端上跑任务，会有缺少 pip 库的信息提示。

##### Q：为什么用jupyterlab跑任务，会出现jupyterlab内核崩溃的情况？

JupyterLab 适合调试代码和测试，不适合跑正式任务，推荐提交训练任务跑正式任务。

##### Q：使用 jupyterLab 运行任务时报错OOM，怎么办？

确认您是否在 JupyterLab 中还开了其他终端执行任务，如果有，您需将其他终端关闭。
