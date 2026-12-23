# 变更记录

只记**对组员有影响的版本级变化**（结构、跑法、模型换代）。日常脚本修改不记在这里，看 git log。

格式：日期 — 改了什么 / 删了什么 / 组员注意事项什么。

---

## 2026-12-23 — H 模型批量封装 + 片段视频逐帧同步（30fps 时间轴统一）+ 三条线重建并入求解器

**新增**
- `人体3D识别/code/h_model_select.py`：自动选段选人（ks2 上跑，pose 在 ks2）。平台口径 人高≥0.25 / 腕动≥0.30 / 跨度≥200 帧 + 校验 肩宽≥8px / 采样密度≥0.80 / 骨架覆盖≥0.80 / 帧数≥30；严格档无候选才放宽到 0.15 / 0.10
- `h_model.py` 批量模式：`--batch <json|txt>`、`--all-missing`、`--select`；阶段优先批跑（选段→标定→一次 ks2 GVHMR→F 合集→H 逐段→手部批量 tar→下游逐段→上页）；断点续跑；ssh/run/mesh/upload 自动重试；台账 `_wb_040/_h_model/_ledger.json`
- `table_pnp_solve.py` 两条拖线兜底：四线环序外推（extrap4，四边齐全一角出画）+ 三线两角透视重建（tri2corner，只拍到台面一半）；每帧优先级 quad4 → extrap4 → tri2corner；输出带 `method` 与 `tri` 诊断
- `h_model.py stage_clip` 改**逐帧切、固定 30fps**（cv2 取源帧 f0..f0+n-1 → rawvideo 管道喂 ffmpeg，620 宽 libx264）；`_clip_meta`/`_clip_expect` 先验 30fps+帧数，不匹配就重切；截断段只切有骨架的帧

**修改**
- `h_model.py stage_calib`：把各 run 目录的 pnp.json 并入 pnp_full（F 会归组 `_wb_032/npz` 全部 M2 轨迹场次，缺场次会走 plane_fit 报「点太少」）
- `h_model.py stage_page`：`--force` 时先在页面里查该段，不在页上就按追加提交（原位替换贴不到也不新增）；成功判定改「守规自检通过 + 新增/原位/已存在」

**组员注意事项**
- 片段视频（`_wb_032/clips/web/v*.mp4`）必须是 **30fps、帧数 = 骨架帧数**；不能用 `ffmpeg -ss/-t` 按时间切（会沿用源视频 60/50/25/24fps，核对台按 `item.fps=30` 找视频帧，60fps 源骨架会看起来像慢动作）。2026-12-23 修了 57 段历史片段并重写了 `stage_clip`
- 批量跑用 `python h_model.py --batch list.txt` 或 `--all-missing`，不要再手工拼分步命令
- 球台拖线三条边是**合法标注**（2 角 + 2 条延长边），不必让标注员补第 4 条边；程序会自动重建缺角

---

## 2026-12-21 — H 模型顶层入口 + 四角 PnP + 边缘页说明

**新增**
- `人体3D识别/code/h_model.py`：一条命令按顺序跑全链（`calib → motion → ground → body → hand → hand3d → racket → mesh → wrist → clip → page`），阶段只对外叫「H 模型」
- `人体3D识别/code/table_pnp_solve.py`：球台四角 + 已知台面 2.74×1.525 m 解焦距/位姿（越靠下的边越近；不用区分近远边）
- `人体3D识别/code/hum40_view_template.html`、`ks2_page_add_items.py`：页面模板（顶部 H 上页规矩黄条）与 p032 追加条目脚本

**修改**
- `hum40_hamer.py` / `hand43_track.py` / `racket45_grip.py` / `hum40_racket45_prep.py` / `hum40_hand43_prep.py` / `hum40_mesh_export.py` / `hum40_wrist_metrics.py`：加 `--only/--one` 单段通道，单段不覆盖全量 CSV/manifest/tar
- 以上脚本与 `hum40_batch_f.py` / `hum40_view.py`：`DATA_ROOT` 拼接路径的反斜杠改成正斜杠（原来 `"/_wb_040\npz"` 会被转义成换行）
- `标注平台/webapp/edge_ui.html`：去掉 065 结构补标脚本引用；页面写明拖线**不用区分近边/远边**（程序按图像位置自动认）

**注意**
- 单段跑用 `h_model.py --stages ...`；全量仍按原脚本默认参数跑

---

## 2026-12-16 — 权重外置与公开仓库清理

**删除**
- `球台识别/models/tbl50a_self3_best.pt`（94 MB）移出仓库，统一放到 ks2 的 `/srv/pingpong/data/models/tbl50a_self3_best.pt`（sha256 `c2511fb6…`），使用前用 `scp` 取回
- `人体3D识别/models/MANO_RIGHT.pkl`（第三方许可禁止再分发）移出仓库，改从 ks2 或 MANO 官网获取

**更新**
- README / 球台识别 / 人体3D识别 / 模型管理规范：权重获取方式改为 ks2，数据目录统一说明为 `PINGPONG_DATA=/srv/pingpong/data`
- 文档与脚本里的个人机器路径改为 `~/` 或占位符
- LICENSE / NOTICE 改为与公开仓库一致的说明
- `verify_repo.py` 不再要求权重文件在仓库内

---

## 2026-11-24 — 全量同步与规范收尾

当前 `main`：结构定型后的第二个版本。

**新增**
- `任务集群/` 从 16 个任务补到 **58 个**，每个任务一份 README（结论 + 源码 + 产物索引）
- `verify_repo.py`：仓库自检，无 GPU 无权重可跑，`python verify_repo.py` 退出码 0 即完整
- `LICENSE`、`模型管理规范.md`、三份 `requirements.txt`、`.gitattributes`
- 两个工作副本里比主线新的 **87 个脚本**按任务归位：
  - 任务-049（帧率/选人/impact 代理）15 个
  - 任务-055（用标注检验模型）3 个
  - 任务-056（相机标定 v5）19 个
  - 任务-060（框选实体角）14 个
  - 任务-061（多模型 A–I + §11.3 三条路线诊断，`tbl62`～`tbl95`）36 个
- 任务-061 的 §11.3 产物（四方法对照、连续性、窗口、门槛分析）

**删除**
- `球台识别/models/tbl50a_self_best.pt`（11-16 旧版）。当前只留 `tbl50a_self3_best.pt`（11-17）。
  旧版可用 `git show <旧提交>:球台识别/models/tbl50a_self_best.pt` 取回。

**重要变化：数据路径统一**
- 所有模块现在只读一个环境变量 `PINGPONG_DATA`；不设时 Windows 用 `E:\pingpong_data`，Linux 用 `/srv/pingpong/data`
- 标注平台原来的 `PINGPONG_DB` / `PINGPONG_UPLOADS` 保留为细粒度覆盖
- 全仓 1125 个脚本已改造，硬编码路径 0 残留
- 组员换机器后先跑 `python verify_repo.py`，PASS 再开始工作

---

## 2026-11-24 — 自动化测试上线

**新增**
- `tests/`：14 个单元测试，覆盖数据路径配置、仓库完整性、球台几何（内参/尺寸/PnP 往返/焦距反解）
- `.github/workflows/test.yml`：每次 push / PR 自动跑静态自检 + 单元测试；第二步装 numpy/opencv 让几何测试真正执行
- `tests/README.md`：跑法与两条契约（内沿≠外沿、四角编号不固定）

**变更**
- `LICENSE` 改成**项目组内部私有**：仅限组内本项目使用，不得对外发布或用于项目外用途

**验证**：Pose2Sim 环境（numpy 1.25 / cv2 4.11）14/14 通过；无依赖的系统 Python 下 10 通过 4 跳过（不假失败）。

---

## 2026-11-23 — 仓库按功能重组（v1）

从平铺 11 份 Markdown 的根目录，重排为五个模块：

```
任务集群/  球台识别/  人体3D识别/  标注平台/  组员资料/
```

- 删掉所有 `.bat`、`AGENTS.md`、`CLAUDE.md`、任务单与结果 md（都是内部材料，不进仓库）
- 任务集群只放当时任务的源码与小产物，结果结论写进 `任务集群/README.md`
- 人体 3D 模块补齐 M2 阶段脚本，README 写清"本机 + 服务器"8 步分工
- 球台模块补上训练在服务器（`/gemini/code/envs/tbl36`）的说明
- 权重路径写进 README：GVHMR / HMR2 / HaMeR / SMPL / FlowHMR 都在学校服务器，不用重传
- MANO 文件按用户决定保留在仓库，许可风险由用户承担（见 `NOTICE.md`）
- 旧 PR #7 关闭（被本次重排取代）

---

更早的历史（任务级改动）见 `任务集群/<编号>/README.md` 与项目内部的 `交接/任务单与结果/`；不进本仓库。
