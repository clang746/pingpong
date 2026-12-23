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

## 六、常见问题

- **push 报 403 / 认证失败**：检查是否已受邀加入仓库；Windows 凭据管理器里确认 GitHub 登录态有效。
- **pull 报冲突**：先 `git stash` 暂存本地改动，`git pull` 后再 `git stash pop`，手动解决冲突。
- **clone 超时**：先确认本机代理软件开着、端口对，再按第三节只对本仓库配 http.proxy；clone 之前还没有仓库，可以临时这样：`git -c http.proxy=http://127.0.0.1:<你的端口> clone -b members --single-branch https://github.com/clang746/pingpong.git`。
- **设了代理后全都连不上**：多半是代理软件没开或端口不对，`git config --unset http.proxy` 取消后再试。
