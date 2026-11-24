# 标注平台（pingponglable.xyz）

给组员用的网页平台：上传视频 → 自动质检 → 自动跑骨架 → 授权用户标注 → 入库 → 数据攒够自动重训。

## 目录

```
backend/    平台后端（FastAPI + SQLite），40 个 py
  server.py        主服务：上传、鉴权、标注接口、页面路由（默认 8620）
  db.py            数据层 + _GUARDS 触发器（保护组员标注成果）
  worker.py        处理队列：质检通过 → 自动跑骨架
  intake.py        入库质检：机位是否移动、有没有人、人够不够大
  retrain.py       重训触发（新增条数与新增场次同时达标）
  admin_cli.py     账号管理命令行后路
  tunnel.py        Cloudflare 命名隧道
  label_guard.py   写库改动后的回归检查
webapp/     网页（9 个 html + 公共 js）
  home_ui / upload_ui / label_ui / growth_ui / table_ui / my_video / account_ui / admin_ui / edge_ui
```

## 跑起来

```bash
python -m pip install fastapi uvicorn
python backend/server.py          # http://127.0.0.1:8620
```

前提：需要一个数据目录（默认 `E:/pingpong_data`，可用环境变量 `PINGPONG_DATA` 覆盖），里面放 SQLite 库和 uploads；没有数据目录能起界面，但列表为空。

页面：`/` 首页、`/upload` 上传、`/label` 标注台、`/growth` 成长记录、`/table` 球台、`/myvideo` 我的视频、`/account` 账号、`/admin` 管理。

## 两条铁律

1. **不能删组员的标注成果**。硬删标注、改写已存标注、删有标注的视频，`db._GUARDS` 触发器会直接拒绝。重复标注以新的为准（0.25 s 内算同一拍，旧的软删进回收站）。
2. **按过「标完了」才算标好**，记进只增不删的 `label_done_log`；平台怎么改都不回未标注列表。

## 说明

- 仓库里的 `.py` 是通用代码；`E:\pingpong_data` 这类路径按需改成本机路径。
- 启动脚本（`.bat`）含个人机器路径，没有放进仓库；用上面的命令启动即可。
- 小程序对接说明见 `小程序对接文档.md`。
