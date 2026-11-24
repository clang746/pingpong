# GitHub 协作使用说明

> 本仓库：**clang746/pingpong**（私有）。**组员只用 `members` 分支**：它是专门给组员的任务包，不带项目主线和历史。

---

## 一、仓库信息

- 仓库名：`pingpong`
- 完整路径：`clang746/pingpong`
- 地址：`https://github.com/clang746/pingpong.git`
- 可见性：**私有（Private）**，仅受邀成员可见

---

## 二、分支策略（多人协作）

- **`members`**：组员的任务包分支（规范、参考代码、参考资料、四个方向的文件夹）。它**不是项目主线**，不带项目主线的代码和历史，和主线也没有共同历史。组员只用这一个分支。
- **功能分支**：每个组员从 `members` 拉出 `feature/dX-xxx` 分支开发（名字见《组员四个方向规范》第八节），完成后用 Pull Request（PR）合并回 `members`。

> 约定：**不要直接 push 到 members**，一律走功能分支 + PR 合并。

---

## 三、首次使用（新成员）

```bash
# 1. 克隆仓库（一定要带 -b members --single-branch，只拉组员的任务包分支）
git clone -b members --single-branch https://github.com/clang746/pingpong.git

# 2. 进入目录
cd pingpong

# 3. 配置身份（英文名 + 英文邮箱，避免暴露个人信息）
git config user.name "你的英文名"
git config user.email "你的英文邮箱"

# 4. 检查拉对了没有：git branch 应该只看到 members；目录里应该有 directions/、参考代码/
#    看到 backend/、webapp/ 就是拉错了分支，删掉整个文件夹重新克隆
git branch
```

**代理（可选）**：GitHub 直连不通时才需要，而且**只有本机开着代理软件才配**。

1. 在代理软件的设置里查它的 HTTP 端口（Clash 系常见 7890 或 7897，v2rayN 常见 10809，以你自己软件里显示的为准）。
2. 只对本仓库设置（**不要加 `--global`**，免得影响你别的项目）：

```bash
git config http.proxy http://127.0.0.1:<你的端口>
```

3. 代理关了、或者设了以后反而连不上，就取消：

```bash
git config --unset http.proxy
```

---

## 四、日常协作流程

```bash
# 1. 拉取 members 分支最新内容
git pull origin members

# 2. 创建功能分支（名字和《组员四个方向规范》第八节一致：feature/dX-xxx）
git checkout -b feature/d2-ball-contact      # 方向一、三、四同理：d1 / d3 / d4 开头

# 3. 开发后，提交（只加自己方向目录下的具体文件，禁止 add -A）
git add directions/d2_ball_contact/src/xxx.py
git commit -m "feat: 一句话说明改了什么"

# 4. 推送到远程功能分支
git push -u origin feature/d2-ball-contact

# 5. 到 GitHub 网页提 Pull Request，合并到 members
```

---

## 五、⚠️ 硬性规则（务必遵守）

1. **永远不要 `git add -A`** —— 会卷走别人未提交的文件。用 `git add <具体文件>`。
2. **永远不要 force push 到 members**（`--force` / `--force-with-lease` 都禁止）。
3. **提交前先 `git pull origin members`**，减少冲突。
4. **提交信息写「为什么改」**，不要只写「改了哪些文件」。
5. **只改 `directions/<自己的方向>/`**，别的目录（包括根目录的 `.gitignore`、`参考代码/`、`参考资料/`）不要动。
6. **不提交视频、图片、权重、真值 csv、环境目录**。训练出来的权重只放服务器 `/gemini/code/weights/`，不上传到 GitHub 或任何公开的地方。

> members 分支上**没有** `CLAUDE.md`、`backend/`、`webapp/`、`work_claim`、`session_log` 这些东西。参考资料或别处提到它们，一律忽略，不要去找。

---

## 六、算力服务器：怎么连、怎么用 ⚠️

> 服务器（`ks1.sufe.edu.cn` → 匡时一号 → 乒乓球模拟 → 开发环境）是**全组共用的同一个容器**：
> 所有人登录都是 `root`，看得见彼此的文件和进程，**没有个人隔离**。
> 完整版在服务器上：`/gemini/code/COORD.md`。
>
> **SSH 密码私聊管理员获取**，任何文档里都不写。

### 0. 怎么连进来

**前提**：连**学校 VPN 或校园网**。`ks2.sufe.edu.cn` 只在校园网内可达，用手机流量连不上。

Windows 10/11 自带 ssh，打开 PowerShell 输入：

```bash
ssh -p 30022 "<用户名>@ks2.sufe.edu.cn"
```

- `<用户名>` 形如 `<你的用户名>@root@ssh-xxxxx.default`，**管理员会私聊发你完整的一条命令**，直接整条粘贴，别自己拆
- 第一次会问 `Are you sure you want to continue connecting?`，输 `yes` 回车
- 输密码时屏幕不显示内容，是正常的，输完直接回车
- Mac / Linux 命令完全一样

登不上时按顺序查：VPN 连没连 → 用户名有没有被拆开 → 密码对不对。

### 1. 动手前先看一眼

```bash
bash /gemini/code/who.sh
```

一条命令看清：GPU 锁被谁占着、显存剩多少、现在有哪些任务在跑、各自心跳。**动手前先跑，比事后道歉便宜。**

### 2. 目录归属

| 放什么 | 放哪 |
| --- | --- |
| 你的代码 / 脚本 | `/gemini/code/<你的名字>/` |
| 你的输出 / 结果 | `/gemini/code/<你的名字>/out/` |
| 你的 conda 环境 | `/gemini/code/envs/<你的名字>` |
| 训练权重 | `/gemini/code/weights/` |
| 共享数据（只读） | `/gemini/data-1/` |

- 只往 `/gemini/code` 下放东西，容器根盘（`/root`、`/tmp`）重启就没了。
- 不进别人的目录改东西，只读可以。

### 3. 跑 GPU 必须套锁

GPU 只有一块（A40 整卡，可用显存 **44.41 GB**），两个大任务同时跑**一定 OOM**。

```bash
flock -w 7200 /gemini/code/zoo/gpu_big.lock python 你的脚本.py
```

`-w 7200` 是排队最多等 2 小时，等不到就退出，别死等。

### 4. Python 在哪、怎么装包

**Python 不在 PATH 里**，命令要写全路径：

| 用哪个 | 路径 |
| --- | --- |
| 主环境（torch 2.8 + CUDA 12.6） | `/root/miniconda3/bin/python` |
| 已有的别人建的环境 | `/root/miniconda3/envs/pub017/bin/python` |
| 7 个持久环境 | `/gemini/code/envs/<名字>/bin/python` |

装自己的包：

```bash
/root/miniconda3/bin/python -m pip install --user 包名
```

**不要**在别人的环境或 base 里直接 `pip install`，会把大家的环境装坏。

### 5. 传文件

本机传到服务器（`<用户名>` 换成私聊给你的那串）：

```bash
scp -P 30022 本地文件 "<用户名>@ks2.sufe.edu.cn:/gemini/code/<你的名字>/"
```

从服务器拉回本机，把两个路径反过来。没有 scp 也可以用：

```bash
ssh -p 30022 "<用户名>@ks2.sufe.edu.cn" "cat > /gemini/code/<你的名字>/文件"
```

然后把文件内容从标准输入喂进去。

### 6. 长任务三件套

跑超过十分钟的活，三件事同时做，否则 SSH 一断就前功尽弃：

1. **用 tmux**：`tmux new -s <你的名字>`，断开 `Ctrl+B` 再按 `D`，回来 `tmux attach -t <你的名字>`
2. **日志写文件**：`... 2>&1 | tee /gemini/code/<你的名字>/out/run.log`
3. **写心跳**：

   ```python
   import sys; sys.path.insert(0, "/gemini/code")
   import hb
   b = hb.Beat("d2-ball-contact", owner="你的名字")
   b.set(阶段="推理中", 进度="120/240", 当前="v65.mp4")
   b.done("完成")
   ```

### 7. 三件不要做

1. **不要 kill 不认识进程** —— 别人的活可能已经跑了几十小时，先 `who.sh` 看清是谁的。
2. **不要停 / 重启实例** —— 只有管理员做。一停所有人的任务全断，容器 IP 也会变。
3. **不要在 base 或别人的环境里 `pip install`** —— 装坏一个环境，所有人都受影响。

### 8. 三个必知的坑

1. **`nvidia-smi` 显示 `N/A` 是正常的，不是卡坏了。** 2026-11-08 扩容后容器里就查不到卡了，但 `torch` 完全正常。查显存要用：

   ```bash
   /root/miniconda3/bin/python -c "import torch;print(torch.cuda.mem_get_info())"
   ```

2. **容器 IP 每次重启都变**，但上面那条 ssh 命令不用改（路由 ID 和 30022 端口是固定的）。脚本里别写死 IP。

3. **`/root`、`/tmp` 是容器盘，重启可能被清空。** 代码、结果、环境都放 `/gemini/code` 或 `/gemini/data-1`。

---

## 七、常见问题

- **push 报 403 / 认证失败**：检查是否已受邀加入仓库；Windows 凭据管理器里确认 GitHub 登录态有效。
- **pull 报冲突**：先 `git stash` 暂存本地改动，`git pull` 后再 `git stash pop`，手动解决冲突。
- **clone 超时**：先确认本机代理软件开着、端口对，再按第三节只对本仓库配 http.proxy；clone 之前还没有仓库，可以临时这样：`git -c http.proxy=http://127.0.0.1:<你的端口> clone -b members --single-branch https://github.com/clang746/pingpong.git`。
- **设了代理后全都连不上**：多半是代理软件没开或端口不对，`git config --unset http.proxy` 取消后再试。
