# miniconda搭建多python环境

> 原文：https://ks1.sufe.edu.cn/gemini/v1/gemini_doc/02-%E9%A1%B9%E7%9B%AE/04-%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83/03-%E5%B7%A5%E5%85%B7%E5%AE%89%E8%A3%85/05-%E5%A4%9Apython%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA.html

当您需要在开发环境上使用不同的 python 内核调试模型时，可参考本节搭建多 python 内核的开发环境。

## 前提条件

已完成 [初始化开发环境](../02-初始化开发环境.md)。

## 操作步骤

### 1.下载安装 miniconda

  1. 登录已创建的开发环境。

  2. 执行如下命令，下载 miniconda 安装脚本。

```text
wget -c https://repo.continuum.io/miniconda/Miniconda3-latest-Linux-x86_64.sh
```

![download_miniconda](../../../../assets/multiKer_download_miniconda.c973f873.png)

  3. 为安装脚本添加可执行权限

```text
chmod +x Miniconda3-latest-Linux-x86_64.sh
```

  4. 执行脚本安装 miniconda

```text
sh Miniconda3-latest-Linux-x86_64.sh
```

     1. 按回车开始安装。 ![miniconda_install1](../../../../assets/inline_cc3d79b8e7c4.png)
     2. 安装提示阅读用户许可协议，按“Enter”继续，并输入“yes”继续安装。 ![miniconda_install2](../../../../assets/multiKer_miniconda_install2.f4f60565.png)
     3. 选择安装路径，按回车选择默认安装路径。 ![miniconda_install3](../../../../assets/multiKer_miniconda_install3.e701b740.png)
     4. 安装完成后，输入“no”退出安装程序。 ![miniconda_install4](../../../../assets/inline_62769f6885bb.png)
     5. 编辑.bashrc文件，在最后一行添加环境变量。

```text
export PATH="/root/miniconda3/bin:" $PATH
```

![miniconda_install5](../../../../assets/multiKer_miniconda_install5.9cf4f71d.png)

### 2.创建新的python环境

  1. 通过 conda 指令创建虚拟环境，指定 python 版本，并命名虚拟环境：

```text
conda create -n  py3 python=3.6 ipykernel
source ~/.bashrc
conda activate py3
```

![virtual_env](../../../../assets/inline_c60b295db29b.png)

  2. 将 conda 环境写入 jupyterLab

```text
python -m ipykernel install --user --name py3 --display-name="py3"
```

  3. 回到 jupyterLab 界面刷新，可以看到新建的kernel环境 ![virtual_env](../../../../assets/multiKer_virtual_env2.f9bb0d68.png)

  4. 点击 JupyterLab 下方 python 按钮，即可切换环境。 ![virtual_env](../../../../assets/multiKer_virtual_env3.1d979e84.png)

### 3.保存环境

您需参考 [保存环境镜像](../10-保存工作镜像.md) 将当前开发环境保存为镜像，避免开发环境重启导致上述工作。
