# JupyterLab注入失败

> 原文：https://ks1.sufe.edu.cn/gemini/v1/gemini_doc/02-%E9%A1%B9%E7%9B%AE/08-%E5%BC%82%E5%B8%B8%E5%A4%84%E7%90%86/01-JupyterLab%E6%B3%A8%E5%85%A5%E5%A4%B1%E8%B4%A5.html

## 现象描述

开发环境初始化时，运行记录中显示 JupyterLab 注入失败。
![](../../../assets/envInit_jypyterlab.fe06aa18.png)

## 可能原因

您使用的镜像为非标准组合，即如下组合。会导致系统无法找到对应版本的 python 来安装 JupyterLab。

  - ubuntu-18.04 + python3.6
  - ubuntu-20.04 + python3.8

## 处理方法

您需确认您的镜像中操作系统和 python 的版本号：

  - 如果不是上述搭配，建议您自行在镜像中安装好 JupyterLab 后，再将镜像推送至平台使用。 用于初始化开发环境时，**开发者工具** 处不勾选 JupyterLab。

  - 如果是上述搭配，则可能是其他原因，建议技术支持人员解决。
