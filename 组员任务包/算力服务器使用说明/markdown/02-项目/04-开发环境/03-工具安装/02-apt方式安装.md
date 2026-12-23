# apt方式安装

> 原文：https://ks1.sufe.edu.cn/gemini/v1/gemini_doc/02-%E9%A1%B9%E7%9B%AE/04-%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83/03-%E5%B7%A5%E5%85%B7%E5%AE%89%E8%A3%85/02-apt%E6%96%B9%E5%BC%8F%E5%AE%89%E8%A3%85.html

## 简介

apt 是 ubuntu 操作系统的包管理工具，用于在 Ubuntu、Debian 和相关 Linux 发行版上安装、更新、删除和管理 deb 软件包。其源是 ubuntu 仓库，安装的包是系统化的包。

## 安装

您需手动安装该工具之后，再使用该工具安装其他工具。

## 镜像源

apt 安装时默认从国外镜像源拉取包，会出现不稳定的情况（即下载包的速度非常慢），可在 `/etc/apt/sources.list` 中添加国内镜像源后再用 apt 安装其他软件。

#### 镜像源更改

  1. 打开开发环境网页终端。

  2. 执行如下命令备份。

```text
sudo cp /etc/apt/sources.list /etc/apt/sources.listBak
```

  3. 用清华的镜像源配置替换 /etc/apt/sources.list 中的全部内容。 打开 [清华大学开源软件镜像站](https://mirrors.tuna.tsinghua.edu.cn/) 找到 Ubuntu，并单击旁边的 **？** ，进入如下界面。 ![](../../../../assets/tinghuaSource.71da4746.png) 复制上述代码块中的内容，并用其将 `/etc/apt/sources.list` 中的内容全部替换。

  4. 执行如下命令，使配置生效。

```text
sudo apt-get update
```

## 其他注意事项

对于相同 python 包，命名可能会不同。如对于python2 来说，包的名称可能是 `python-<package_name>`，对于python3 来说，包的名称可能是 `python3-<package_name>`。

## 常用命令

命令 | 描述
---|---
`apt list --installed` | 列出所有已安装的包。
`apt list --all-versions` | 列出可更新的软件包及版本信息。
`apt update` | apt 更新。
`sudo apt update <package_name>` | 更新指定的软件。
`apt upgrade` | 升级软件包。
`apt install package_name` | 安装第三方工具包。
`apt install <package_1> <package_2> <package_3>` | 安装多个软件包。
`apt remove package_name` | 卸载第三方工具包。
`sudo apt autoremove` | 清理不再使用的依赖和库文件。
`apt search <package_name>` | 查找第三方工具包。
`sudo apt show <package_name>` | 显示软件包具体信息,例如：版本号，安装大小，依赖关系等等。
