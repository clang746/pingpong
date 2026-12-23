# VSCode连接开发环境

> 原文：https://ks1.sufe.edu.cn/gemini/v1/gemini_doc/02-%E9%A1%B9%E7%9B%AE/04-%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83/04-%E8%BF%9E%E6%8E%A5%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83/03-VSCode%E8%BF%9E%E6%8E%A5%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83.html

您设置本地 VSCode 远程连接已创建的开发环境，然后在本地 VSCode 上进行远程开发，远程开发环境上会实时同步您在 VSCode 上保存的代码。

本节为您介绍如何使用 VSCode 连接远程开发环境，您也可参考视频 [使用 VSCode 连接开发环境](../../../08-视频专区/使用指导.md#使用-vscode-连接开发环境)。

## 前提条件

已通过 [下载链接](https://code.visualstudio.com/Download)，下载并安装了 VSCode。

## 连接开发环境

### 1.安装 Remote-SSH 插件

![vscode_remotessh](../../../../assets/vscode_remotessh.a88a7d4c.png)

  1. 进入 VSCode 应用商店。
  2. 在搜索框输入 remote。
  3. 找到 **Remote-SSH** 插件并单击 **安装** 按钮。 等待安装完成。

### 2.添加 SSH 配置

  1. 在 VSCode 的 **远程资源管理器** ，单击 **+** ，随后填写获取的开发环境的 ssh 连接并回车。 ![](../../../../assets/vscode_sshconfig_icon.6aaef793.png)

  2. 选择形如 `C:\Users\xxx\.ssh\config` 的配置文件。 ![](../../../../assets/vscode_sshconfig_cmd.e5b5f710.png) 右下角出现如下信息时，该远程环境已添加成功。 ![](../../../../assets/inline_894964d8c349.png)

  3. 连接开发环境。

     - **方法一** ：单击右下角如上图的 **连接** 按钮，随后输入 ssh 密码（即[管理密码凭证](../../../04-用户指南/05-管理SSHKey.md#管理密码凭证)中设置的密码），可连接开发环境。 ![](../../../../assets/inline_646f45351899.png) ![](../../../../assets/vscode_connect.7a92a892.png)
     - **方法二** ：单击左侧刷新按钮即可展示已添加的开发环境。 ![](../../../../assets/vscode_sshconfig_refresh.22b07979.png) 随后单击红框中的任一按钮。 ![](../../../../assets/vscode_sshconnect_icon.8cdf0a2e.png) 输入 ssh 密码（即[管理密码凭证](../../../04-用户指南/05-管理SSHKey.md#管理密码凭证)中设置的密码）。 ![](../../../../assets/vscode_sshconnect_pwd2.27929ac6.png)



**Tips** ： 添加多个开发环境的远程连接，需修改 `C:\Users\xxx\.ssh\config` 中的 Host 字段，确保 Host 字段无重名。 该字段仅用于标识，建议与项目名保持一致，便于识别。

> 说明：您如果配置了多个开发环境的远程连接，Host 字段与其他环境的重复可能会无法连接该环境。

修改方法：

  1. 顶部搜索栏搜索 `C:\Users\xxx\.ssh\config`。
  2. 单击搜索结果，进入配置文件。
  3. 修改 Host 字段，保证无重名。

![](../../../../assets/vscode_sshconfig-modify.a00d3b38.png)

### 4.验证连接效果

  1. VSCode 连接的远程开发环境中，在 `/gemini/code` 目录下新建一个 `test.py` 文件。
  2. 到平台的开发环境列表中找到该开发环境，并单击 **网页终端** 按钮。
  3. 在网页终端中输入 bash 命令并回车。
  4. 随后在命令行中输入 `ll /gemini/code/` 命令，查看目录下是否有 `test.py` 文件。

### 5.保存连接

VSCode 在连接您的远程开发环境时，会在您的远程开发环境上安装vscode-server 并配置相关数据。为了加快下次 IDE 的启动速度，您需[将当前开发环境保存为镜像](../10-保存工作镜像.md)，则在下次重启后，您无需再次添加 SSH 配置，即可使用 VSCode 直接访问您的开发环境。

## 使用VSCode

VSCode 默认无法打开 jupyterlab 格式的代码文件即 `.ipynb` 格式的文件，需要安装 jupyter 插件。 安装方法：

  - 直接在 VSCode 拓展商店搜索 Jupyter 插件并安装。
  - 在 VSCode 运行这个 `.ipynb` 文件，此时 VSCode 会提示你安装相关插件，点击安装即可。
