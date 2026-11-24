#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
平台后端 —— 上传、质检、鉴权、标注入库。

用户 2026-08-30 定的产品形态:
    任意用户上传 → 自动质检(不合格拒收,但别太严格) → 自动骨架处理
    → 授权工作人员标注 → 入库 → 数据攒够自动重训。

角色:
    uploader   任何人,只能上传自己的视频、看自己的质检结果
    annotator  **经授权的工作人员**,才能标注
    admin      发放/撤销授权,看全局

标注界面复用 `webapp/label_ui.html`,一行前端代码都不用改 ——
本服务实现了和 label_server 完全相同的路由契约,只是数据从 CSV 换成了数据库。

将来上服务器:把 DB_PATH / UPLOAD_DIR 指到服务器磁盘,
用 `uvicorn backend.server:app --host 0.0.0.0` 起即可;
数据层换 PostgreSQL 只需改 db.py。

启动: python backend/server.py   (默认 http://127.0.0.1:8620)
"""
import json
import os
import shutil
import sqlite3
import sys
import re
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

from fastapi import FastAPI, Request, UploadFile, File, Form, Header
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse, Response, FileResponse

import db as D

app = FastAPI(title="乒乓动作分析平台")

# 开放到局域网后必须有的上限。取 500MB:手机拍的几十秒 1080p 视频远低于此。
MAX_UPLOAD_BYTES = int(os.environ.get("PINGPONG_MAX_UPLOAD_MB", "500")) * 1024 * 1024
MIN_FREE_BYTES = int(os.environ.get("PINGPONG_MIN_FREE_GB", "2")) * 1024**3
HOST = os.environ.get("PINGPONG_HOST", "0.0.0.0")   # 0.0.0.0 = 局域网可访问
PORT = int(os.environ.get("PINGPONG_PORT", "8620"))
_W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "webapp")
UI_LABEL = os.path.join(_W, "label_ui.html")
UI_UPLOAD = os.path.join(_W, "upload_ui.html")
UI_HOME = os.path.join(_W, "home_ui.html")
UI_ACCOUNT = os.path.join(_W, "account_ui.html")
UI_ADMIN = os.path.join(_W, "admin_ui.html")


def _con():
    return D.init()


def _who(token):
    """→ (用户行 或 None)。先按登录会话查,查不到再兼容旧式固定令牌。"""
    if not token:
        return None
    con = _con()
    return D.user_by_session(con, token) or D.user_by_token(con, token)


def _need(token, roles):
    u = _who(token)
    if u is None or u["role"] not in roles:
        return None
    return u


def _viewable(u, vid):
    """这个人能不能看这段视频。→ (视频行, 状态码)

        200  能看(上传者本人,或工作人员)
        401  没登录
        403  不是他的,他也不是工作人员
        404  视频不存在(**只对工作人员这么说**)

    **只认登录态里的 id**,从不接受前端传 user_id —— 否则改个参数就能看
    别人的训练视频。视频里是真人。

    非工作人员请求一个**不存在**的 id,返回的是 403 不是 404:
    回 404 等于告诉他"这个编号没人用",按编号一个个试就能摸清库里有多少视频。

    **视频流、质检结果、骨架、上传者查看页这四处都走这一个函数。**
    以前前两处各自内联写了一遍同样的判断,再给后两处各抄一遍就是四份,
    早晚有一处漏改 —— 那一处就是能看别人视频的口子。
    """
    if not u:
        return None, 401
    con = _con()
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    if u["role"] in ("annotator", "admin"):
        return (v, 200) if v else (None, 404)
    if not v or v["uploader_id"] != u["id"]:
        return None, 403
    return v, 200


def _deny(msg="需要工作人员权限。请联系管理员授权后再操作。"):
    return JSONResponse({"error": msg}, status_code=403)


def _busy(msg="数据库正忙，请几秒后再按一次回车。"):
    """库被别的连接占住(sqlite3.OperationalError: database is locked)。

    原来这种时候返回 500,组员看到的是"保存失败（500）" —— 既不知道是不是
    自己的错,也不知道该不该重标。给 503 + 一句人话:等几秒再按一次回车,
    那条标注不会丢(没写进去就是没写进去,重按即可)。
    """
    return JSONResponse({"error": msg}, status_code=503)


# ---------------------------------------------------------------- 限流 --
# 实测过:不限流的话每秒能试 7 次密码,一夜就能把弱口令跑完。
# 内存计数够用了 —— 重启清零不是问题,攻击是连续的。
# 真正要抗分布式爆破得靠反向代理(nginx limit_req),这里是最后一道。
_HITS = {}
# (次数, 窗口秒)。**登录分两个维度,门槛不同:**
#   login_ip —— 按出口 IP,放宽到 60:一队人(办公室、校园网)常常共用一个出口 IP,
#                原来跟账号维度一样卡 10 次,5 个人一起登录、再各错一次密码就会
#                在第 10 次上把整队人一起挡在门外 5 分钟。2026-10-23 实测出来的。
#   login    —— 按账号,保持收紧到 10:这才是真正挡爆破的那一道。
# 注册按 IP,从 5 放宽到 30:原来 5 个人正好卡死在上限(第 6 个就 429),
# 而注册出来的只是普通用户(要标注还得管理员审批),放宽风险很低。
RATE = {"login_ip": (60, 300), "login": (10, 300), "register": (30, 3600)}


def _rate_ok(kind, who):
    import time as _t
    n, win = RATE[kind]
    now = _t.time()
    key = (kind, who)
    hits = [t for t in _HITS.get(key, []) if now - t < win]
    if len(hits) >= n:
        _HITS[key] = hits
        return False
    hits.append(now)
    _HITS[key] = hits
    if len(_HITS) > 10000:          # 别让它无限长大
        for k in list(_HITS)[:5000]:
            _HITS.pop(k, None)
    return True


def _client_ip(req):
    # 上服务器后前面会有 nginx,真实 IP 在 X-Forwarded-For 里
    fwd = req.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return req.client.host if req.client else "?"


# ------------------------------------------------------------ 账号与授权 --
@app.post("/api/register")
async def api_register(req: Request):
    """任何人都能注册。默认是普通用户(只能上传),标注要另行申请。"""
    if not _rate_ok("register", _client_ip(req)):
        return JSONResponse({"error": "注册太频繁了,过一会儿再试。"},
                            status_code=429)
    b = await req.json()
    con = _con()
    try:
        u = D.register(con, b.get("username", ""), b.get("password", ""))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "token": D.new_session(con, u["id"]),
            "username": u["username"], "role": u["role"]}


@app.post("/api/login")
async def api_login(req: Request):
    b = await req.json()
    ip = _client_ip(req)
    name = (b.get("username") or "")[:64]
    # 三个维度各限一次:
    #   login_ip  按出口 IP —— 挡一个 IP 海量试不同账号(门槛放宽到 60,见上面 RATE)
    #   login     按账号   —— 挡换 IP 打同一个账号,收紧到 10
    # 只留"账号"维度会被人拿来锁死别人的号,只留"IP"维度会连累共用出口的一队人。
    if not _rate_ok("login_ip", ip) or not _rate_ok("login", "u:" + name):
        return JSONResponse({"error": "尝试次数过多,请过几分钟再试。"},
                            status_code=429)
    con = _con()
    u = D.verify_password(con, b.get("username", ""), b.get("password", ""))
    if not u:
        return JSONResponse({"error": "用户名或密码不对"}, status_code=401)
    return {"ok": True, "token": D.new_session(con, u["id"]),
            "username": u["username"], "role": u["role"]}


@app.post("/api/logout")
async def api_logout(x_token: str = Header(default="")):
    D.logout(_con(), x_token)
    return {"ok": True}


@app.post("/api/change_password")
async def api_change_password(req: Request, x_token: str = Header(default="")):
    """改密码。必须先验旧密码 —— 否则谁捡到令牌都能改掉密码把号占了。"""
    u = _who(x_token)
    if not u:
        return JSONResponse({"error": "请先登录"}, status_code=401)
    b = await req.json()
    con = _con()
    if u["pw_hash"] and not D.verify_password(con, u["username"],
                                              b.get("old", "")):
        return JSONResponse({"error": "原密码不对"}, status_code=400)
    new_pw = b.get("new", "")
    if len(new_pw) < 6:
        return JSONResponse({"error": "新密码至少 6 位"}, status_code=400)
    D.set_password(con, u["username"], new_pw)
    return {"ok": True, "message": "密码已修改。"}


@app.get("/api/me")
def api_me(x_token: str = Header(default="")):
    u = _who(x_token)
    if not u:
        return {"logged_in": False}
    con = _con()
    r = D.my_request(con, u["id"])
    out = {"logged_in": True, "username": u["username"], "role": u["role"],
           "request": ({"status": r["status"], "want_role": r["want_role"],
                        "note": r["decision_note"]} if r else None)}
    # 管理员额外带上待办数,顶栏才能显示红点提示 ——
    # 否则申请提交了没人知道,得靠管理员主动去翻管理台。
    if u["role"] == "admin":
        out["pending"] = con.execute(
            "SELECT COUNT(*) c FROM role_requests WHERE status='pending'"
        ).fetchone()["c"]
    return out


@app.get("/api/growth")
def api_growth(x_token: str = Header(default="")):
    """本人的成长记录:按周聚合 + 本地模型总结。

    **只返回自己的数据。** 用登录态里的 id,不接受前端传 user_id ——
    否则改个参数就能看别人的训练记录。

    模型没装时照常返回数据,`summary` 为 null 并在 `summary_note` 说明原因。
    数据是本体,总结是可选层。
    """
    u = _who(x_token)
    if not u:
        return JSONResponse({"error": "请先登录"}, status_code=401)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "analysis"))
    import growth_metrics as G
    import llm_summary as L
    import stroke_technique as ST
    con = _con()
    rows = [dict(r) for r in D.growth_rows(con, u["id"])]
    trows = [dict(r) for r in D.growth_tech_rows(con, u["id"])]

    # 每个视频的技术构成 —— **周聚合必须拿到它**。
    # 正手弧圈的腕速本来就高于反手搓球,用户这周多拍了几段搓球,
    # 平均腕速就掉了 —— 那不是退步,是内容变了。构成变了就不报"水平变化"。
    # (以前这里硬写 {},所以那条防线一直是空转的。)
    comp = {}
    for t in trows:
        comp.setdefault(t["video_id"], {})[t["technique"]] = t["n_strokes"]
    weeks = G.weekly_aggregate(
        [{"week": r["week"], "metrics": r,
          "techs": comp.get(r["video_id"], {})} for r in rows])

    techs = G.technique_summary(trows)
    # 分技术只覆盖了多少拍。**这个比例要显示出来** —— 模型只在有把握时才
    # 表态,实测新素材上只有 5.5% 的拍够格,卡片上那几个数字背后可能只是
    # 一小撮拍。不说清楚的话用户会以为那是他全部的训练。
    n_all = sum(int(r.get("n_swings") or 0) for r in rows)
    n_tech = sum(t["n_strokes"] for t in techs)

    # **总结和数据分开返回**,前端也要分开显示:
    # 数据是测出来的,总结是生成的。混在一起用户会把幻觉当诊断。
    summary, note = (L.summarize(u["username"], weeks, techs) if weeks
                     else (None, "还没有数据"))
    # 哪些视频按本人选的人重新分析过/正在分析(任务 6),或者因为工作人员排除了人
    # 而不计入(任务 7,以工作人员为准)。**曲线不能无声无息地跳** —— 数据变了
    # 要照实告诉他为什么变了,免得以为是自己退步。
    import self_pick as SP
    me_notes = []
    for v in con.execute("SELECT * FROM videos WHERE uploader_id=? AND status='processed'"
                         " ORDER BY id", (u["id"],)).fetchall():
        s = SP.state(con, v)
        if s["status"] in ("queued", "running", "done", "failed", "blocked", "uncounted"):
            me_notes.append({"id": v["id"], "status": s["status"], "note": s["note"],
                             "name": (v["title"] if "title" in v.keys() and v["title"]
                                      else v["orig_name"]) or ("视频 %d" % v["id"])})
    return {"weeks": weeks, "n_videos": len(rows), "me_notes": me_notes,
            "metric_names": {k: v[0] for k, v in G.METRIC_CN.items()},
            "metric_units": {k: v[1] for k, v in G.METRIC_CN.items()},
            # **提醒由代码算,不经过模型。** 模型漏说过"样本少"(n=1 那次
            # 一个字没提),而这正是最不能漏的一句。前端照原样显示。
            "caveats": (L.caveats(weeks, techs, n_tech, n_all)
                        if weeks else []),
            # 雷达图的五个轴,每周一份。分数是"在平台已有素材里的位置",
            # **不是水平评分** —— 前端必须照这个说法写。
            "radar": {w: G.radar(b) for w, b in weeks.items()},
            # 分技术的卡片。可能是空的:模型没把握、又没人工标注时,
            # 界面要照实说"还认不出技术种类",不要显示一张空卡。
            "techniques": techs,
            "tech_cover": {"n_strokes": n_tech, "n_all": n_all,
                           "model": ST.model_info()},
            "summary": summary, "summary_note": note}


@app.post("/api/request_role")
async def api_request_role(req: Request, x_token: str = Header(default="")):
    """申请成为工作人员 —— **自动通过**(用户 2026-11-01 定)。

    仍然先记一条 role_requests 再当场批准,保留"谁、什么时候、为什么申请"
    的痕迹(decided_by=0 表示系统自动),管理员台不再需要人工点通过。
    """
    u = _who(x_token)
    if not u:
        return JSONResponse({"error": "请先登录"}, status_code=401)
    if u["role"] in ("annotator", "admin"):
        return JSONResponse({"error": "你已经是工作人员了"}, status_code=400)
    b = await req.json()
    con = _con()
    r, is_new = D.request_role(con, u["id"], "annotator",
                               (b.get("reason") or "").strip()[:400])
    # 老版本留下的待审申请也一并放行,避免"申请过但没批"的账号卡在普通用户。
    if r["status"] == "pending":
        D.decide_request(con, int(r["id"]), True, 0, "自动通过(系统)")
    return {"ok": True, "new": is_new, "role": "annotator",
            "message": "已自动通过,你现在是工作人员,可以进标注台了。"}


@app.get("/api/admin/requests")
def api_admin_requests(x_token: str = Header(default="")):
    if not _need(x_token, ("admin",)):
        return _deny("需要管理员权限")
    return [{"id": r["id"], "username": r["username"], "cur_role": r["cur_role"],
             "want_role": r["want_role"], "reason": r["reason"],
             "created_at": r["created_at"]}
            for r in D.pending_requests(_con())]


@app.post("/api/admin/decide")
async def api_admin_decide(req: Request, x_token: str = Header(default="")):
    u = _need(x_token, ("admin",))
    if not u:
        return _deny("需要管理员权限")
    b = await req.json()
    ok = D.decide_request(_con(), int(b["id"]), bool(b.get("approve")),
                          u["id"], (b.get("note") or "")[:200])
    return {"ok": bool(ok)}


@app.get("/api/admin/activity")
def api_admin_activity(x_token: str = Header(default="")):
    """团队这周标了多少。**有人名,只给管理员。**

    只算人手标的(labeler 不为空);脚本写进去的单独给一个数,不算进展 ——
    2026-09-24 查出过一周库里新增 147 条、其实一个人都没动的情况。
    """
    if not _need(x_token, ("admin",)):
        return _deny()
    import team_activity as TA
    return TA.summary(_con())


@app.get("/api/admin/health")
def api_admin_health(x_token: str = Header(default="")):
    """后台处理卡住了吗。**只读,只给管理员**(任务-005)。

    worker 卡在某个视频里的时候心跳仍在跳(每 20 秒一次),"多久没更新"
    看不出问题,所以这里同时返回「这一段已经处理了多久 / 上限多久」,
    由 heartbeat.alerts 统一判。
    """
    if not _need(x_token, ("admin",)):
        return _deny("需要管理员权限")
    try:
        import heartbeat as HB
        rows = HB.read_all()
        jobs = [{"名字": n, "状态": st, "阶段": d.get("阶段"),
                 "进度": d.get("进度"), "当前": d.get("当前"),
                 "心跳": d.get("心跳"), "已运行秒": d.get("已运行秒"),
                 "当前视频秒": d.get("当前视频秒"),
                 "当前视频上限秒": d.get("当前视频上限秒")}
                for n, d, st in rows]
        al = [{"级别": lv, "说明": msg} for lv, msg in HB.alerts(rows)]
    except Exception as e:
        return {"jobs": [], "alerts": [
            {"级别": "warn", "说明": "心跳读不到:%s" % str(e)[:80]}]}
    return {"jobs": jobs, "alerts": al}


@app.get("/api/admin/users")
def api_admin_users(x_token: str = Header(default="")):
    if not _need(x_token, ("admin",)):
        return _deny("需要管理员权限")
    return [dict(r) for r in D.list_users(_con())]


@app.post("/api/admin/set_role")
async def api_admin_set_role(req: Request, x_token: str = Header(default="")):
    """管理员直接改身份 —— 身份可以随时变更,包括撤销。"""
    if not _need(x_token, ("admin",)):
        return _deny("需要管理员权限")
    b = await req.json()
    if b.get("role") not in ("uploader", "annotator", "admin"):
        return JSONResponse({"error": "角色不对"}, status_code=400)
    D.set_role(_con(), b["username"], b["role"])
    return {"ok": True}


@app.get("/account", response_class=HTMLResponse)
def account_page():
    with open(UI_ACCOUNT, encoding="utf-8") as f:
        return f.read()


@app.get("/admin", response_class=HTMLResponse)
def admin_page():
    with open(UI_ADMIN, encoding="utf-8") as f:
        return f.read()


# ------------------------------------------------------------------ 上传 --
#
# 一次上传里各段视频归到哪个场次:{(用户id, 批次id): (场次名, 时间戳)}。
# **"场次"是模型评估的地基**:同一次拍摄的十段算一个场次,十次拍摄才是十个。
# 老的默认值方向是反的 —— 留空存 NULL,而缺口统计把 NULL 当成"每段各自一个
# 场次";一次拍摄传 8 段全留空,首页立刻显示"这个技术够了",模型却一拍都认不出。
# 2026-09-20 刚修完"多机位裁剪虚高场次"(208 → 136),自拍素材不能从另一头
# 再把这个洞捅开,而且这次是真人上传的新数据,错了就长在库里。
_BATCH_SESS = {}
_BATCH_TTL = 6 * 3600


def _batch_session(con, user, batch_id, path):
    """这段视频该归到哪个场次 → (场次名, 给上传者的话)。

    顺序(前面的优先):
      ① 上传者自己填了 —— 听他的;
      ② 同一次上传里已经定过场次 —— 跟着走(一次上传默认就是一次拍摄);
      ③ 文件里有拍摄时间 —— 用「上传者-拍摄日期」,同一人同一天自动归一起;
      ④ 读不到拍摄时间 —— **不拿上传时间凑**(补传十天前的素材会全错),
         按这次上传给一个「待定」场次并告诉他补填。
         注意这仍然是"一次上传 = 一个场次",不是"每段各自一个"。
    """
    now = time.time()
    for k in [k for k, v in _BATCH_SESS.items() if now - v[1] > _BATCH_TTL]:
        _BATCH_SESS.pop(k, None)
    key = (user["id"], (batch_id or "").strip())
    if key[1] and key in _BATCH_SESS:
        return _BATCH_SESS[key][0], ""
    who = re.sub(r"[^\w\u4e00-\u9fff-]", "", user["username"])[:16] or "u%d" % user["id"]
    try:
        import shot_time
        d = shot_time.shot_date(path)
    except Exception:
        d = None
    if d:
        sess = "%s-%s" % (who, d)
        note = "已归到场次「%s」(按文件里的拍摄日期 %s-%s-%s)" % (
            sess, d[:4], d[4:6], d[6:])
    else:
        sess = "%s-待定-%s" % (who, (key[1] or str(int(now)))[:6])
        note = ("这段视频里读不到拍摄日期,先按**这次上传**归成一个场次「%s」。"
                "如果这几段不是同一次拍的,请在「我的记录」里改过来 —— "
                "场次算错会让模型的成绩虚高。" % sess)
    if key[1]:
        _BATCH_SESS[key] = (sess, now)
    return sess, note


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...),
                     session_key: str = Form(""),
                     view_hint: str = Form(""),
                     batch_id: str = Form(""),
                     x_token: str = Header(default="")):
    """注册用户都能传。质检不通过就拒收,并说明**具体怎么改**。

    要求登录:视频要能追溯到人,否则出了问题(拍错、传错、重复刷量)
    既找不到人问,也没法整批撤下。
    """
    con = _con()
    user = _who(x_token)
    if not user:
        return JSONResponse(
            {"ok": False, "need_login": True,
             "message": "请先注册或登录再上传。"}, status_code=401)
    os.makedirs(D.UPLOAD_DIR, exist_ok=True)
    # 磁盘满了不只是这个服务挂 —— SQLite 写不进去会连数据一起坏。
    # 留 2GB 余量,到线就停止收视频。
    free = shutil.disk_usage(D.UPLOAD_DIR).free
    if free < MIN_FREE_BYTES:
        return JSONResponse(
            {"ok": False, "message": "服务器磁盘快满了,暂时不能收新视频。"
                                     "请联系管理员。"}, status_code=507)
    safe = f"{int(time.time()*1000)}_{os.path.basename(file.filename)}"
    # 存成 ASCII 名:OpenCV 在 Windows 打不开非 ASCII 路径(本项目老坑)
    safe = "".join(c if ord(c) < 128 and c not in '\\/:*?"<>|' else "_"
                   for c in safe)
    dst = os.path.join(D.UPLOAD_DIR, safe)
    # 边写边计大小:服务开放到局域网后,不限大小等于把硬盘交出去。
    # 不能先读进内存再判断 —— 那样一个大文件就能把内存吃光。
    written = 0
    too_big = False
    with open(dst, "wb") as f:
        while True:
            chunk = file.file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                too_big = True
                break
            f.write(chunk)
    if too_big:
        os.remove(dst)
        return {"ok": False, "message":
                f"文件太大(超过 {MAX_UPLOAD_BYTES // (1024*1024)} MB)。"
                "请裁剪成短片段再传 —— 我们只需要有挥拍动作的那几十秒。"}

    import intake
    ok, why, checks, meta = intake.check(dst)
    sess_note = ""
    sess = (session_key or "").strip()
    if not sess:
        sess, sess_note = _batch_session(con, user, batch_id, dst)
    row, is_new = D.add_video(con, file.filename, dst,
                              uploader_id=user["id"],
                              session_key=sess or None,
                              view_hint=view_hint or None, meta=meta)
    if not is_new:
        os.remove(dst)
        return {"ok": False, "duplicate": True, "video_id": row["id"],
                "message": "这段视频已经在库里了(按内容判重,改文件名也认得出)。"}
    for c in checks:
        D.add_check(con, row["id"], c["name"], c["passed"], c["detail"])
    D.set_status(con, row["id"], "accepted" if ok else "rejected", why)
    return {"ok": ok, "video_id": row["id"], "checks": checks,
            # 把归到哪个场次告诉上传者。**别闷声定**:场次算错模型成绩会虚高,
            # 而上传者是唯一知道"这几段是不是同一次拍的"的人。
            "session_key": row["session_key"] or sess or "",
            "session_note": sess_note,
            "message": "已接收,排队做骨架处理。" if ok else why}


@app.get("/api/upload_result/{vid}")
def api_upload_result(vid: int, x_token: str = Header(default="")):
    """质检结果里有拍摄细节,只给上传者本人和工作人员看。"""
    v, code = _viewable(_who(x_token), vid)
    if code != 200:
        return JSONResponse({"error": {401: "请先登录", 403: "只能看自己上传的",
                                       404: "没有这个视频"}[code]},
                            status_code=code)
    con = _con()
    ck = con.execute("SELECT name,passed,detail FROM intake_checks"
                     " WHERE video_id=?", (vid,)).fetchall()
    return {"status": v["status"], "reason": v["reject_reason"],
            "checks": [dict(c) for c in ck]}


# ------------------------------------------------- 上传者看自己的视频 --
#
# 上传者以前只拿得到两样:质检过没过,和成长页上的聚合数字。
# **他从来看不到自己的挥拍画上骨架、系统检出了哪几拍** ——
# 而成长数据准不准,取决于骨架跟的是不是他本人。他得有机会亲眼核对。

_STATUS_CN = {"accepted": "排队中", "processing": "分析中",
              "processed": "完成", "rejected": "不合格", "failed": "分析失败"}


def _track_level(con, vid):
    """骨架跟踪的结论:'严重' / '可疑' / ''。取最新一条。"""
    r = con.execute("SELECT detail FROM intake_checks WHERE video_id=?"
                    " AND name='骨架跟踪' ORDER BY id DESC LIMIT 1",
                    (vid,)).fetchone()
    d = (r["detail"] or "") if r else ""
    return "严重" if d.startswith("严重") else ("可疑" if d.startswith("可疑") else "")


@app.get("/api/my/videos")
def api_my_videos(x_token: str = Header(default="")):
    """我上传的视频,新的在前。**只列登录者本人的**,工作人员也一样 ——
    这是"我上传的",看全部视频是标注台的事。"""
    u = _who(x_token)
    if not u:
        return JSONResponse({"error": "请先登录"}, status_code=401)
    con = _con()
    rows = con.execute(
        "SELECT * FROM videos WHERE uploader_id=?"
        " ORDER BY uploaded_at DESC, id DESC", (u["id"],)).fetchall()
    out = []
    for v in rows:
        st = v["status"] or ""
        out.append({
            "id": v["id"],
            "name": (v["title"] if "title" in v.keys() and v["title"]
                     else v["orig_name"]) or ("视频 %d" % v["id"]),
            "uploaded_at": v["uploaded_at"],
            "status": st, "status_cn": _STATUS_CN.get(st, st),
            # 不合格/失败时给原因。**原因要让上传者看得懂** —— 他得知道
            # 下次该怎么拍,光说"不合格"等于没说。
            "reason": (v["reject_reason"] or "") if st in ("rejected", "failed") else "",
            "duration": v["duration"],
            "n_strokes": v["n_strokes"] if "n_strokes" in v.keys() else None,
            "track": _track_level(con, v["id"]) if st == "processed" else "",
            "can_view": st == "processed",
        })
    return {"videos": out}


@app.get("/api/my/video/{vid}")
def api_my_video(vid: int, x_token: str = Header(default="")):
    """单段查看页要的东西,**只有这些**:系统检出的挥拍时刻、没通过的质检项。

    **故意不复用 /api/meta。** 那个接口返回人工标注和分类体系,是工作人员的产出、
    而且可能有错 —— 上传者看到"正手攻球"会当成系统下的结论。
    v1 只给系统检出的挥拍**位置**,不给任何技术名、规范与否。
    """
    v, code = _viewable(_who(x_token), vid)
    if code != 200:
        return JSONResponse({"error": {401: "请先登录", 403: "只能看自己上传的",
                                       404: "没有这个视频"}[code]},
                            status_code=code)
    con = _con()
    import self_pick as SP
    st = v["status"] or ""
    warn = [{"name": c["name"], "detail": c["detail"] or "",
             "level": ("严重" if (c["detail"] or "").startswith("严重") else
                       "可疑" if (c["detail"] or "").startswith("可疑") else "")}
            for c in con.execute("SELECT name, detail FROM intake_checks"
                                 " WHERE video_id=? AND passed=0 ORDER BY id",
                                 (vid,)).fetchall()]
    return {
        "id": v["id"],
        "name": (v["title"] if "title" in v.keys() and v["title"]
                 else v["orig_name"]) or ("视频 %d" % v["id"]),
        "uploaded_at": v["uploaded_at"],
        "status": st, "status_cn": _STATUS_CN.get(st, st),
        "reason": (v["reject_reason"] or "") if st in ("rejected", "failed") else "",
        "duration": v["duration"],
        # 灰柱:上传者选了"我"并且重跑完了,就用"我"那副骨架检出的挥拍
        # (标注台仍用原骨架 —— 标注锚在那上面)
        "strokes": (_hints(v, SP.growth_source(con, v)[0]) if st == "processed" else []),
        "warnings": warn,
        # "我"的现状和要给上传者看的那句话(正在重新分析 / 已重新分析,数据有变化)
        "me": SP.state(con, v) if (st == "processed" and v["uploader_id"]) else None,
    }


def _my_video_or_error(u, vid):
    """上传者页面的写/读门:上传者本人或工作人员。→ (视频行, None) 或 (None, 错误响应)"""
    v, code = _viewable(u, vid)
    if code != 200:
        return None, JSONResponse({"error": {401: "请先登录", 403: "只能看自己上传的",
                                             404: "没有这个视频"}[code]}, status_code=code)
    return v, None


@app.get("/api/my/persons/{vid}")
def api_my_persons(vid: int, x_token: str = Header(default="")):
    """上传者看自己视频里检出的每个人,好点"这是我"(任务 6)。
    auto_track = 系统现在分析的是哪一个(自动挑的单人骨架落在哪条轨迹上)。"""
    v, err = _my_video_or_error(_who(x_token), vid)
    if err:
        return err
    con = _con()
    d = _persons_payload(con, v, staff=False)
    if d.get("has"):
        import self_pick as SP
        tid, frac = SP.auto_track(_work_dir(v))
        d["auto_track"] = tid
        d["auto_frac"] = round(frac, 3)
        d["me"] = SP.state(con, v)
        d["can_pick"] = bool(v["uploader_id"])
    return d


@app.post("/api/my/me/{vid}")
async def api_my_me(vid: int, req: Request, x_token: str = Header(default="")):
    """上传者说"这是我"(track_id 为空 = 撤销)。**只有上传者本人和工作人员能设**。

    选的就是系统原来分析的人:只记录,数据不变;不是:按他选的轨迹逐帧重跑
    (worker,GPU),重跑完成长数据改用他本人的骨架。见 backend/self_pick.py。
    """
    u = _who(x_token)
    v, err = _my_video_or_error(u, vid)
    if err:
        return err
    if not v["uploader_id"]:
        return JSONResponse({"error": "这段视频不是用户上传的,没有'本人'可选"},
                            status_code=400)
    if v["status"] != "processed":
        return JSONResponse({"error": "这段视频还没分析完,分析完才能选"}, status_code=400)
    b = await req.json()
    tid = b.get("track_id")
    import self_pick as SP
    con = _con()
    try:
        r = SP.choose(con, v, None if tid is None else int(tid), u["id"])
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "me": r["state"], "queued": r["queued"]}


@app.get("/myvideo", response_class=HTMLResponse)
def my_video_page():
    """上传者看自己一段视频:骨架叠加 + 系统检出的挥拍。只读。"""
    with open(os.path.join(_W, "my_video.html"), encoding="utf-8") as f:
        return f.read()


# ------------------------------------------------- 标注(需工作人员授权) --
@app.get("/api/videos")
def api_videos(x_token: str = Header(default="")):
    if not _need(x_token, ("annotator", "admin")):
        return _deny()
    con = _con()
    # n      = 这段视频上所有生效标注
    # n_hand = 其中**真有人逐拍看过**的(出处不是「整段」)。
    #   「整段」是按文件夹名给整段视频铺的,一拍都没人看过 —— 拿它当"已开工"
    #   会让这种视频插到缺口素材前面。2026-09-20 补导 131 条整段标注之后
    #   立刻会撞上:那 8 段全是反手推挡(最不缺的类),却会排在最前面。
    rows = con.execute(
        "SELECT v.*, (SELECT COUNT(*) FROM labels l WHERE l.video_id=v.id"
        "  AND l.deleted_at IS NULL) n,"
        " (SELECT COUNT(*) FROM labels l LEFT JOIN label_provenance p"
        "   ON p.label_id=l.id WHERE l.video_id=v.id AND l.deleted_at IS NULL"
        "   AND COALESCE(p.kind,'') <> ?) n_hand"
        " FROM videos v WHERE v.status='processed' ORDER BY v.id",
        (D.PROV_WHOLE,)).fetchall()
    # 标题提示 + 缺口分数 + 素材质量。**一次算完整批**,
    # 不要逐个视频调 —— 那会为每个视频查一遍 wanted()。
    try:
        import title_hint as TH
        hints = TH.video_hints(con, rows)
    except Exception:
        hints = {}          # 提示是锦上添花,算不出不该让整个列表挂掉
    # 占用锁:一次性查所有未过期的锁,别每个视频查一遍
    locks = {r["video_id"]: r["username"] for r in con.execute(
        "SELECT video_id, username FROM label_locks WHERE expires_at >= ?",
        (D.now(),)).fetchall()}
    out = []
    for r in rows:
        # 以前这里写死 True,不管有没有关键点都说"有骨架" ——
        # 结果标注台那个"只看已画骨架的"过滤器形同虚设,
        # 标注者点开才发现叠不出骨架,白费一次点击。
        wd = _work_dir(r)
        has_skel = False
        try:
            has_skel = any(f.endswith("_keypoints.npz") for f in os.listdir(wd))
        except OSError:
            pass
        # **能不能播。** 2026-10-23 查出 18 段(共 270)的 stored_path 指向
        # `dataset\_ascii_cache\*`,那个缓存目录早被清掉了,原件在磁盘上也找不回来
        # (按体积全盘搜过,0 命中)。以前列表照样列出来,学生点开是个空播放器。
        # 这里只标记,不删 —— 视频行和它上面的标注(6 段上有 11 条)一条都不动。
        #
        # **必须是文件,不是目录。** 2026-10-30 排查查出另外 8 段(223–230)的
        # stored_path 指向的是分析目录:`os.path.exists` 对目录也返回 True,
        # 于是列表判成"能播"、点开时 `open(目录)` 抛异常,只剩半截 200。
        # 这 8 段上挂着 131 条标注,组员想核对都打不开。
        playable = bool(r["stored_path"]) and os.path.isfile(r["stored_path"])
        # **duration 为空 = 没处理完。** 261–271 这 11 段是补导进来的空壳
        # (status 已是 processed,但没有时长/帧数/骨架)。以前也能点开、也能标,
        # 而同名同素材的原片已经在库里 —— 会被算成两份。现在列表不列、保存也拦。
        ready = bool(r["duration"]) and float(r["duration"]) > 0
        out.append({"name": str(r["id"]),
                    "subset": r["session_key"] or "未分场次",
                    "skeleton": has_skel, "labeled": r["n"],
                    # 真有人逐拍看过的条数。队列排序用它判断"开没开工" ——
                    # 整段铺的标注不算开工(见上面那段查询的注释)
                    "labeled_hand": (r["n_hand"] if "n_hand" in r.keys()
                                     else r["n"]),
                    # 自动检出的总拍数,用来显示「标了 N/M 拍」。
                    # 实测 46 个"有标注"的视频里只有 4 个真标完了 ——
                    # 光看"有没有标注"会把一堆半成品当成已完成。
                    "strokes": (r["n_strokes"] if "n_strokes" in r.keys()
                                and r["n_strokes"] else 0),
                    "orig": r["orig_name"],
                    "lstatus": (r["label_status"] or ""),
                    "lnote": (r["label_note"] or ""),
                    # 下面四个都是**提示**,不是判定:
                    #   title   视频原标题(网上爬的才有)
                    #   want    为什么该先标这个(缺口),给人看的一句话
                    #   score   缺口分数,列表按它排序
                    #   quality 素材质量提示(盘点判据的结论,可能是误判)
                    # **guess(标题猜的技术)故意不返回** —— 见 title_hint 文档:
                    # 它绝不能出现在标注环节,否则会诱导标注者顺着提示误标。
                    "title": (hints.get(r["id"], {}).get("title") or ""),
                    "want": (hints.get(r["id"], {}).get("why") or ""),
                    "score": (hints.get(r["id"], {}).get("score") or 0),
                    # prio:该标红置顶。门槛在 title_hint.PRIO_MIN,
                    # **别在前端再判一次分数**,两处的门槛早晚会对不上。
                    "prio": bool(hints.get(r["id"], {}).get("prio")),
                    "quality": (hints.get(r["id"], {}).get("quality") or ""),
                    "locked_by": locks.get(r["id"]),
                    # 列表里给同名视频加「#编号 · 37.7 秒」,人眼才分得清
                    # (排查 2-3:同名不同片 10 组,以前只显示文件名)
                    "duration": (float(r["duration"]) if r["duration"] else None),
                    # False = 没处理完(duration 为空),列表不列、保存也拦
                    "ready": ready,
                    # False = 源文件不是文件(丢失或指向目录),标不了,前端别让点开
                    "playable": playable})
    return out


@app.get("/api/meta/{vid}")
def api_meta(vid: str, x_token: str = Header(default="")):
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    con = _con()
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    if not v:
        return JSONResponse({"error": "找不到该视频"}, status_code=404)
    # 占用锁:别人正在标这段就不让打开;自己打开不拦(锁在 /api/label_lock 里续期)。
    holder = D.video_lock(con, int(vid))
    if holder and holder != u["username"]:
        return JSONResponse({"error": "这段视频正在被 %s 标注,暂时不能打开。" % holder,
                             "locked_by": holder}, status_code=409)
    from technique_taxonomy import TAXONOMY
    import build_label_batch as blb
    labs = D.labels_of(con, v["id"])
    times = _stroke_times(v)
    over = _label_overrides(con, v, labs, times)
    return {
        "name": str(v["id"]),
        "hints": [round(t - 0.12, 2) for t in times],
        # id:前端删除时按 id 删,不按时间点(同一时间点可能不止一条)
        "labels": [{"id": r["id"], "视频文件名": str(v["id"]), "时间点秒": r["t_sec"],
                    "动作类型": r["technique"] or "",
                    "身体动作是否规范": r["quality"] or "",
                    "主要姿态缺陷": r["defect"] or "",
                    "非姿态问题": r["nonpose"] or "",
                    "备注": r["note"] or "",
                    # 被更晚的一条盖住了（任务-010）。**只是算出来的显示**，
                    # 库里这条照旧在、照旧能删。null = 没被覆盖。
                    "覆盖": over.get(int(r["id"])),
                    "标的是谁": (r["track_id"] if "track_id" in r.keys() else None)}
                   for r in labs],
        "taxonomy": {g: [[s, cn] for s, cn, _a in items]
                     for g, items in TAXONOMY.items()},
        "defects": {"posture": [n for n, _d in blb.POSTURE_DEFECTS],
                    "nonpose": list(blb.NON_POSTURE)},
        # 质检里没通过的项 → 标注台顶部显示警告。
        # 存了不显示等于没存:跟错人的视频标得越多错得越多。
        "warnings": [f"{c['name']}:{c['detail']}" for c in con.execute(
            "SELECT name,detail FROM intake_checks WHERE video_id=? AND passed=0",
            (v["id"],)).fetchall()],
    }


# ---------------------------------------------------------------- 占用锁 -----
@app.post("/api/label_lock")
async def api_label_lock(req: Request, x_token: str = Header(default="")):
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    con = _con()
    ok, holder = D.lock_video(con, int(b["video"]), u["id"], u["username"])
    if not ok:
        return JSONResponse({"error": "这段视频正在被 %s 标注。" % holder,
                             "locked_by": holder}, status_code=409)
    return {"ok": True}


@app.delete("/api/label_lock/{vid}")
def api_label_unlock(vid: str, x_token: str = Header(default="")):
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    con = _con()
    D.unlock_video(con, int(vid), u["id"])
    return {"ok": True}


@app.get("/api/label_count")
def api_label_count(x_token: str = Header(default="")):
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    con = _con()
    return {"count": D.label_count(con, u["id"]), "username": u["username"]}


@app.get("/api/track_status/{vid}/{track}")
def api_track_status(vid: str, track: str, x_token: str = Header(default="")):
    """某个人(K 号轨迹)的逐帧重算骨架是什么状态。标注台选人那一排下面轮询用。"""
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    con = _con()
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    if not v:
        return JSONResponse({"error": "找不到该视频"}, status_code=404)
    import self_pick as SP
    import label_person as LP
    wd = _work_dir(v)
    k = int(track)
    need = (float(LP.auto_overlap(wd).get(k, 0.0)) < SP.SAME_FRAC
            and not LP.me_result_ok(wd, k))
    j = D.me_job(con, v["id"], k)
    status = j["status"] if j else "none"
    ahead = 0
    if j and j["status"] == "queued":
        ahead = con.execute(
            "SELECT COUNT(*) FROM me_jobs WHERE status='queued' AND id < ?",
            (j["id"],)).fetchone()[0]
    return {"need": need, "status": status, "ahead": ahead,
            "note": (j["note"] if j else None)}


@app.post("/api/track_retry")
async def api_track_retry(req: Request, x_token: str = Header(default="")):
    """重算失败的任务,让工作人员手动重试一次。只有 failed 才能重试。"""
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    con = _con()
    v = con.execute("SELECT * FROM videos WHERE id=?", (int(b["video"]),)).fetchone()
    if not v:
        return JSONResponse({"error": "找不到该视频"}, status_code=404)
    k = int(b["track"])
    j = D.me_job(con, v["id"], k)
    if not (j and j["status"] == "failed"):
        return JSONResponse({"error": "只有重算失败的任务才能重试"}, status_code=400)
    D.queue_me_job(con, v["id"], k, why="label")
    return {"ok": True}


@app.get("/api/hints/{vid}/{track}")
def api_hints(vid: str, track: str, x_token: str = Header(default="")):
    """某个人(K 号轨迹)自己的挥拍提示。系统原来跟的那个人用原骨架的提示,
    别人等他的 me/<K>/ 算好后用那份;没好就返回 has=False。"""
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    con = _con()
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    if not v:
        return JSONResponse({"error": "找不到该视频"}, status_code=404)
    import self_pick as SP
    import label_person as LP
    wd = _work_dir(v)
    k = int(track)
    if float(LP.auto_overlap(wd).get(k, 0.0)) >= SP.SAME_FRAC:
        return {"has": True, "hints": _hints(v)}
    if LP.me_result_ok(wd, k):
        return {"has": True, "hints": _hints(v, wd=SP.me_dir(wd, k))}
    return {"has": False, "hints": []}


def _work_dir(v):
    """分析结果目录。迁移进来的老视频有 work_dir,指向原来的分析目录;
    新上传的按 id 放在 processed/ 下。"""
    try:
        if v["work_dir"]:
            return v["work_dir"]
    except (KeyError, IndexError):
        pass
    return os.path.join(D.UPLOAD_DIR, "..", "processed", str(v["id"]))


# 单次批量标注的条数上限。**防的是手滑选中整片**:
# 最长的一个视频检出 277 拍,一次误操作就能造出 277 条错标注。
# 定 120 是因为实测单段多球最多也就几十拍,超过说明选过头了。
MAX_BATCH = 120


def _stroke_times(v, wd=None):
    """检出的挥拍时刻（秒，**不做视觉偏移**）。→ [float]

    判"两条标注是不是同一拍"必须用原始值：标注台画灰柱时会把时刻减 0.12 秒
    （见 `_hints`），拿那个去判分组，和训练那边差 0.12 秒，边界上的标注就会
    分到不同的组里 —— 平台显示"没被覆盖"、训练却按"被覆盖"处理。
    """
    import glob
    try:
        from compare_to_reference import (read_angle_csv, find_contacts,
                                          infer_fps)
        ac = glob.glob(os.path.join(wd or _work_dir(v), "*_angles.csv"))
        if not ac:
            return []
        cols = read_angle_csv(ac[0])
        f = infer_fps(cols)
        return [c / f for c in find_contacts(cols["wrist_speed_px_s"], f)]
    except Exception:
        return []


def _hints(v, wd=None):
    """系统检测到的挥拍时刻(只作提示,标注者可无视)。
    wd:用哪份单人骨架,默认原来那份(标注台永远用原来那份)。"""
    return [round(t - 0.12, 2) for t in _stroke_times(v, wd)]


# ---- 谁被谁覆盖了（任务-010）-------------------------------------------------
# 用户 2026-10-31：「任何位置的标记以时间最靠后的为准，如果覆盖了之前的标记，
# 平台会显示已覆盖。」
#
# 判法在 `backend/label_override.py`，训练那边（retrain_with_labels.harvest_db）
# 调的是同一个函数 —— 两边各写一套判法，最后一定对不上（这个项目栽过）。
# 这里**只算、不写库**：被覆盖的那条照旧在库里、照旧显示，只是多一行灰字。
_DUP_MAP = [None]


def _dup_map():
    """重复视频 ↔ 原视频。→ {视频id: {对面视频id, ...}}

    表由 `analysis/find_duplicate_videos.py` 产出（训练侧靠它避免重复计样本）。
    文件不在就是空表：平台照常显示，只是没有"跨视频的已覆盖"。
    """
    if _DUP_MAP[0] is not None:
        return _DUP_MAP[0]
    out = {}
    try:
        import csv as _csv
        import paths as _P
        with open(_P.under("platform", "训练重复视频.csv"),
                  encoding="utf-8-sig", newline="") as fh:
            for row in _csv.DictReader(fh):
                d = int(str(row.get("重复视频id")).strip())
                o = int(str(row.get("代表视频id")).strip())
                if d == o:
                    continue
                out.setdefault(d, set()).add(o)
                out.setdefault(o, set()).add(d)
    except Exception:
        out = {}
    _DUP_MAP[0] = out
    return out


def _label_people(con, v, labs, times):
    """每条标注算在谁身上 + 每个人的拍时刻。→ (person_of, times_of)

    人的口径和训练**同一套**（`label_person.resolve_skeleton`）：
      - 没记人的、以及记的 K 就是系统原来跟的那个人 → "main"
      - 记了 K 号、K 有自己重算骨架的 → "me/K"
      - K 的骨架还没算好（排队/在算/失败/轨迹号失效）→ 仍然算 "me/K"，
        只是**没有拍时刻**，`label_override` 里只剩"0.25 秒内算同一拍"兜底。
        **绝不拿 main 的拍去判 K 的标注** —— 那又会把两个人并成一拍。
    """
    import label_person as LP
    import label_override as LO
    wd = _work_dir(v)
    vid = int(v["id"])
    jobs = LP.latest_me_jobs(con)
    person = {}
    times_of = {"main": times}
    cols = labs[0].keys() if labs else ()
    for r in labs:
        k = r["track_id"] if "track_id" in cols else None
        try:
            res = LP.resolve_skeleton(
                wd, k,
                r["track_npz"] if "track_npz" in cols else None,
                r["track_box"] if "track_box" in cols else None,
                r["t_sec"],
                jobs.get((vid, int(k))) if k is not None else None)
            key = LO.person_key(k, res.get("skel"))
            if key not in times_of:
                times_of[key] = (_stroke_times(v, res.get("dir"))
                                 if res.get("dir") else [])
        except Exception:              # 骨架文件坏了也不能让整页打不开
            key = LO.person_key(k, None)
            times_of.setdefault(key, [])
        person[int(r["id"])] = key
    return (lambda r: person[int(r["id"])]), (lambda key: times_of.get(key))


def _label_overrides(con, v, labs, times):
    """这条视频上"谁被谁覆盖了"。→ {输家id: {id, who, at, video}}"""
    if not labs:
        return {}
    import label_override as LO
    vid = int(v["id"])
    over = {}
    # **只让有技术的标注参与覆盖判定。** 训练只收有技术的标注，平台上却拿
    # 没填技术的去盖别人，就会出现"平台说已覆盖、训练照旧用那条"的两套说法。
    # 核对退回时点名的 #773（13.67s，没填技术）就是这种。
    tech = [r for r in labs if (r["technique"] or "").strip()]
    if not tech:
        return {}
    try:
        person_of, times_of = _label_people(con, v, tech, times)
        over.update(LO.overridden(tech, person_of, times_of))
    except Exception:
        pass
    # 复制品 ↔ 原视频：0.25 秒内的算同一拍（任务-007 的配对表就是这么判的）。
    # 同视频那套判法更精确，所以 `setdefault` —— 两边都算得出来时听同视频的。
    others = []
    for ov in _dup_map().get(vid, ()):
        others += con.execute(
            "SELECT id, t_sec, created_at FROM labels WHERE video_id=?"
            " AND deleted_at IS NULL AND technique IS NOT NULL"
            " AND technique<>''", (ov,)).fetchall()
    if others:
        try:
            for k, win in LO.overridden_by_other(tech, others).items():
                over.setdefault(int(k), int(win))
        except Exception:
            pass
    if not over:
        return {}
    ids = sorted({int(x) for x in over.values()})
    info = {}
    if ids:
        q = ",".join("?" * len(ids))
        for r in con.execute(
                "SELECT l.id, l.created_at, l.video_id, u.username"
                "  FROM labels l LEFT JOIN users u ON u.id=l.labeler_id"
                " WHERE l.id IN (%s)" % q, tuple(ids)):
            info[int(r["id"])] = {"id": int(r["id"]),
                                  "who": r["username"] or "（脚本/没记人）",
                                  "at": (r["created_at"] or "")[:16],
                                  "video": int(r["video_id"])}
    return {int(k): info.get(int(v), {"id": int(v)})
            for k, v in over.items()}


def _resolve_track(con, v, track, t_sec):
    """服务端把前端传来的 track(轨迹号)算成 labels 三列。三列**由服务端算好再填**,
    不信前端传来的值。→ (track_id, track_npz, track_box, error)
    error 非空 = 拒绝存;track 为 None = 旧页面/单人视频,存 NULL,行为不变。"""
    import label_person as LP
    if track is None:
        return None, None, None, None
    wd = _work_dir(v)
    if LP.persons_npz(wd) is None:
        return None, None, None, "这段视频没有多人骨架,不能选人"
    k = int(track)
    if k not in LP.track_ids(wd):
        return None, None, None, "这段视频里没有 %d 号轨迹" % k
    box = LP.box_at(wd, k, t_sec)
    if box is None:
        return None, None, None, "%.2f 秒前后画面里没认出 %d 号,换个时刻或换个人" % (
            float(t_sec), k)
    return k, LP.persons_fp(wd), box, None


@app.post("/api/label")
async def api_label(req: Request, x_token: str = Header(default="")):
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    # **坏请求要 400,不能 500。** 以前直接 await req.json():坏 JSON 和缺字段
    # 都会抛出去变成 500「Internal Server Error」,前端只能说"保存失败（500）"。
    try:
        b = await req.json()
    except Exception:
        return JSONResponse({"error": "请求格式不对（不是合法的 JSON），没保存。"},
                            status_code=400)
    if not isinstance(b, dict) or b.get("video") in (None, ""):
        return JSONResponse({"error": "缺少必要字段：video，没保存。"},
                            status_code=400)
    try:
        vid = int(b["video"])
        t = float(b.get("t", 0))
    except (TypeError, ValueError):
        return JSONResponse({"error": "video 和时间点要是数字，没保存。"},
                            status_code=400)
    # 负数时间在库里对应不到任何一拍,存进去只会在训练时被静默丢掉。
    if t < 0:
        return JSONResponse({"error": "时间点不能是负数，没保存。"},
                            status_code=400)
    con = _con()
    # 时间戳不能超出视频时长。实测迁移数据里出现过"31 秒的标注,视频只有 28.3 秒"
    # —— 同名不同长的两个文件被按文件名匹配,标注挂错了视频。
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    # **没处理完的视频不许标。** 261–271 这 11 段 status 写着 processed,
    # 但 duration/帧数/骨架全空(补导时只写了行,没跑处理)。它们和库里已有的
    # 原片同名同素材,标进去等于同一段被算两遍。以前的校验只看"超没超时长",
    # duration 为空时整段校验被跳过 —— 正好放行。
    if v and not (v["duration"] or 0):
        return JSONResponse(
            {"error": "这段视频还没处理完（没有时长信息），不能标。换一段标吧。"},
            status_code=400)
    if v and v["duration"] and t > v["duration"] + 0.5:
        return JSONResponse(
            {"error": "时间点 %.1fs 超出视频时长 %.1fs,没有保存。"
                      % (t, v["duration"])}, status_code=400)
    # 记人:服务端算三列,不信前端。人在画面外就拒存,不偷偷换成别人。
    track_id, track_npz, track_box, err = _resolve_track(
        con, v, b.get("track"), t)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    # 没选技术、而这一拍(0.25 秒内)已有一条带技术的生效标注 → 拒存。
    # 不拦的话"以新为准"会拿这条没技术的把原来的技术挤进回收站,训练从此看不到这一拍
    # 是什么技术(只补"规范/不规范"时最容易这样)。全平台排查查出,用户 2026-10-29 同意修。
    # 标注台那边会先把原来的技术选回去再存;这里兜住没刷新的旧页面。
    if not (b.get("tech") or "").strip():
        old = con.execute(
            "SELECT technique FROM labels WHERE video_id=? AND deleted_at IS NULL"
            " AND technique IS NOT NULL AND technique<>'' AND ABS(t_sec-?) < ?"
            " LIMIT 1", (vid, t, D.DUP_TOL)).fetchone()
        if old:
            return JSONResponse(
                {"error": "这一拍原来标的是「%s」。只补规范的话，先把技术选回「%s」再保存，"
                          "不然原来的技术会被挤进回收站。" % (old[0], old[0]),
                 "keep_tech": old[0]}, status_code=400)
    # **保存前确认这段视频还归我。** 锁 30 分钟到期后别人可以接手;以前保存
    # 根本不看锁,A 存的标注会被 B 在同一拍上的标注顶进回收站,A 那边毫无提示。
    # 这里顺手续期(lock_video 对同一个人就是刷新),被别人占着就拒 —— 绝不覆盖。
    try:
        got, holder = D.lock_video(con, vid, u["id"], u["username"])
    except sqlite3.OperationalError:
        return _busy()
    if not got:
        return JSONResponse(
            {"error": "这段视频现在由 %s 在标，你这条没存。" % holder,
             "locked_by": holder}, status_code=409)
    # 同一拍已有的标注以新的为准(用户定的规矩),被替换的 id 返回给前端 ——
    # 前端据此把旧的从列表里拿掉,不用猜。
    try:
        lid, replaced = D.add_label_replacing(
            con, vid, t,
            labeler_id=u["id"], technique=b.get("tech"),
            quality=b.get("ok"), defect=b.get("defect"),
            nonpose=b.get("nonpose"), note=b.get("note"),
            track_id=track_id, track_npz=track_npz, track_box=track_box)
    except sqlite3.OperationalError:
        return _busy()
    # 某人第一次被标:排重跑骨架(K 不是系统原来跟的人才排)。存成功后调。
    if track_id is not None:
        import self_pick as SP
        SP.ensure_track_skeleton(con, v, track_id)
    return {"ok": True, "id": lid, "replaced": replaced}


@app.post("/api/label_batch")
async def api_label_batch(req: Request, x_token: str = Header(default="")):
    """把一段区间内系统检出的所有拍,一次标成同一个技术。

    ## 为什么要有这个

    爬来的素材绝大多数是**多球训练** —— 一个人把同一个动作重复 30~60 次
    (视频标题里就写着 "COMBINED MULTIBALL + BLOCK"、"2-Ball Drill" 之类)。
    逐拍点 50 次和点 1 次得到的是同一份信息,前者纯属浪费。
    实测:网上爬的 63 个视频检出 2984 拍,逐拍标注按峰值速度也要好几天。

    ## 边界

    - 只展开到**系统已检出的拍**(`_hints`),不凭空造时间点
    - 区间里**已有标注的跳过**,人工逐拍的证据不被批量冲掉
    - 写入时打上 `source='batch'` 和 `batch_id`,可整批撤销、可事后降权
    - 一次最多 `MAX_BATCH` 条,防手滑选中整片
    """
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    # 和 /api/label 一样:坏 JSON / 缺字段给 400,别抛成 500
    try:
        b = await req.json()
    except Exception:
        return JSONResponse({"error": "请求格式不对（不是合法的 JSON），没保存。"},
                            status_code=400)
    if not isinstance(b, dict) or b.get("video") in (None, ""):
        return JSONResponse({"error": "缺少必要字段：video，没保存。"},
                            status_code=400)
    try:
        vid = int(b["video"])
        t0, t1 = float(b.get("t0", 0)), float(b.get("t1", 0))
    except (TypeError, ValueError):
        return JSONResponse({"error": "video 和区间要是数字，没保存。"},
                            status_code=400)
    if t1 < t0:
        t0, t1 = t1, t0
    tech = (b.get("tech") or "").strip()
    if not tech:
        return JSONResponse({"error": "没有选技术"}, status_code=400)
    con = _con()
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    if not v:
        return JSONResponse({"error": "找不到该视频"}, status_code=404)
    # 同 /api/label:没处理完的空壳(duration 为空)不许批量,否则一次能刷出几十条
    if not (v["duration"] or 0):
        return JSONResponse(
            {"error": "这段视频还没处理完（没有时长信息），不能标。换一段标吧。"},
            status_code=400)
    if v["duration"] and t1 > v["duration"] + 0.5:
        return JSONResponse(
            {"error": "区间终点 %.1fs 超出视频时长 %.1fs" % (t1, v["duration"])},
            status_code=400)
    # 记人:批量只给当前选中的人标。K 不是系统原来跟的人,要用他的重算骨架取拍点,
    # 没好就拒(绝不拿 A 的挥拍时刻给 B 造标注)。
    track_id, track_npz, track_box, err = _resolve_track(
        con, v, b.get("track"), (t0 + t1) / 2)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    if track_id is None:
        times = [t for t in _hints(v) if t0 - 0.01 <= t <= t1 + 0.01]
    else:
        import self_pick as SP
        import label_person as LP
        wd = _work_dir(v)
        if LP.auto_overlap(wd).get(track_id, 0.0) >= SP.SAME_FRAC:
            times = [t for t in _hints(v) if t0 - 0.01 <= t <= t1 + 0.01]
        elif LP.me_result_ok(wd, track_id):
            times = [t for t in _hints(v, wd=SP.me_dir(wd, track_id))
                     if t0 - 0.01 <= t <= t1 + 0.01]
        else:
            return JSONResponse(
                {"error": "%d 号的逐帧骨架还没算好,算好后才能批量(逐拍标照常能存)"
                          % track_id}, status_code=400)
    if not times:
        return JSONResponse(
            {"error": "这段区间里系统没有检出挥拍。批量标注只展开到已检出的拍,"
                      "不会凭空造时间点 —— 请逐拍标注,或换一段。"},
            status_code=400)
    if len(times) > MAX_BATCH:
        return JSONResponse(
            {"error": "这段有 %d 拍,超过单次上限 %d。请分几段标 —— "
                      "上限是防手滑选中整片。" % (len(times), MAX_BATCH)},
            status_code=400)
    # 和逐拍保存同一个规矩:批量也要确认这段还归我 —— 一次能写几十条,
    # 更不能在锁易主之后闷头盖掉别人的。
    try:
        got, holder = D.lock_video(con, vid, u["id"], u["username"])
    except sqlite3.OperationalError:
        return _busy()
    if not got:
        return JSONResponse(
            {"error": "这段视频现在由 %s 在标，这批没写。" % holder,
             "locked_by": holder}, status_code=409)
    try:
        bid, n_add, n_skip = D.add_labels_batch(
            con, vid, times, labeler_id=u["id"], technique=tech,
            quality=b.get("ok"), defect=b.get("defect"), nonpose=b.get("nonpose"),
            note=b.get("note"),
            track_id=track_id, track_npz=track_npz, track_box=track_box)
    except sqlite3.OperationalError:
        return _busy()
    if track_id is not None:
        import self_pick as SP
        SP.ensure_track_skeleton(con, v, track_id)
    return {"ok": True, "batch_id": bid, "added": n_add, "skipped": n_skip,
            "times": times}


@app.post("/api/label_batch_undo")
async def api_label_batch_undo(req: Request, x_token: str = Header(default="")):
    """整批撤销。一次误操作能造出几十条错标注,必须能一键收回。"""
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    bid = (b.get("batch_id") or "").strip()
    if not bid:
        return JSONResponse({"error": "没给 batch_id"}, status_code=400)
    n = D.delete_batch(_con(), bid, user_id=u["id"])
    return {"ok": True, "removed": n}


@app.post("/api/delete")
async def api_delete(req: Request, x_token: str = Header(default="")):
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    con = _con()
    # **优先按标注 id 删。** 按时间点删有歧义:同一时间点有多条时
    # (以前真库里 #4 的 10.17s 有 22 条),删的是哪条前端不知道。
    # 没带 id 的是还开着旧页面的组员,照旧按时间点删一条,别让他们的删除失效。
    if b.get("id"):
        rows = [r for r in D.labels_of(con, int(b["video"]))
                if r["id"] == int(b["id"])]
    else:
        rows = [r for r in D.labels_of(con, int(b["video"]))
                if abs(r["t_sec"] - float(b.get("t", -1))) < 0.01]
    # 软删除:标记而不真删。误删可恢复,也留下谁在什么时候删的。
    for r in rows[:1]:
        D.delete_label(con, r["id"], user_id=u["id"])
    return {"ok": True, "removed": len(rows[:1]),
            "ids": [r["id"] for r in rows[:1]]}


@app.get("/api/trash/{vid}")
def api_trash(vid: str, x_token: str = Header(default="")):
    """这段视频最近被删掉的标注。**误删要能自己撤销。**

    今天发生过两次误删:标注者点错删掉一条,以及清理测试数据时按时间
    一刀切删掉 50 条真实标注。两次都得跑脚本才恢复得了 ——
    软删除的数据一直都在,只是**没有界面入口**。
    """
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    con = _con()
    rows = con.execute(
        "SELECT id, t_sec, technique, quality, track_id, deleted_at, deleted_by"
        " FROM labels WHERE video_id=? AND deleted_at IS NOT NULL"
        " ORDER BY deleted_at DESC LIMIT 50", (int(vid),)).fetchall()
    return [{"id": r["id"], "t": r["t_sec"], "tech": r["technique"] or "",
             "q": r["quality"], "track": r["track_id"], "at": r["deleted_at"]}
            for r in rows]


@app.post("/api/restore")
async def api_restore(req: Request, x_token: str = Header(default="")):
    """把误删的标注恢复回来。"""
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    con = _con()
    lid = int(b.get("id", 0))
    r = con.execute("SELECT video_id FROM labels WHERE id=? AND"
                    " deleted_at IS NOT NULL", (lid,)).fetchone()
    if not r:
        return JSONResponse({"error": "这条标注不在回收站里"}, status_code=404)
    # 恢复也以新为准:这一拍已有的生效标注改由恢复的这条替换(进回收站)
    replaced = D.restore_label(con, lid, user_id=u["id"])
    return {"ok": True, "video": r["video_id"], "replaced": replaced}


@app.post("/api/video_status")
async def api_video_status(req: Request, x_token: str = Header(default="")):
    """标注者把一段视频标记为"标完了"或"作废"。

    和处理状态 `status` 是两回事:那个说骨架跑没跑,这个说人标没标完。
    作废不删数据 —— 只是不再出现在待标列表里,理由记在 label_note,
    以后想翻出来还能翻。
    """
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    st = (b.get("status") or "").strip()
    if st not in ("", "done", "void"):
        return JSONResponse({"error": "状态只能是 空/done/void"}, status_code=400)
    con = _con()
    D.set_label_status(con, int(b["video"]), st, b.get("note", ""), u["id"])
    return {"ok": True, "status": st}


@app.get("/api/keypoints/{vid}")
def api_keypoints(vid: str, x_token: str = Header(default="")):
    # 以前只给工作人员。现在上传者本人也能看自己视频的骨架 ——
    # 成长数据准不准取决于骨架跟的是不是他,他得有机会亲眼核对。
    # 骨架坐标里没有标注、没有分类体系,给本人看不泄露工作人员的东西。
    v, code = _viewable(_who(x_token), vid)
    if code != 200:
        return JSONResponse({"error": {401: "请先登录", 403: "只能看自己上传的",
                                       404: "找不到"}[code]}, status_code=code)
    from skeleton_sequence import load_keypoints
    got = load_keypoints(_work_dir(v))
    if got is None:
        return {"has": False}
    kp, sc, frames, fps = got
    import analyze_reference_video as arv
    keep = sorted({i for pair in arv.SKELETON for i in pair})
    idx = {j: k for k, j in enumerate(keep)}
    return {"has": True, "fps": fps, "min_score": arv.MIN_SCORE,
            "frames": [int(f) for f in frames], "joints": keep,
            "bones": [[idx[a], idx[b]] for a, b in arv.SKELETON],
            "pts": [[[round(float(kp[i, j, 0]), 1),
                      round(float(kp[i, j, 1]), 1),
                      round(float(sc[i, j]), 2)] for j in keep]
                    for i in range(len(frames))]}


@app.get("/api/persons/{vid}")
def api_persons(vid: str, x_token: str = Header(default="")):
    """这个视频里所有人的骨架 + 每个人的摘要 + 已有的选择。

    用户要求「让程序生成多个人的骨架,让工作人员来选择应该被关注的人,
    以免骨架对象错误」。本项目实测吃过亏:骨架跟到旁观者身上,
    连累一整批标注作废,而机器选错了人还看不出来。
    """
    if not _need(x_token, ("annotator", "admin")):
        return _deny()
    con = _con()
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    if not v:
        return JSONResponse({"error": "找不到"}, status_code=404)
    d = _persons_payload(con, v, staff=True)
    # 有没有上传者。标注台据此决定要不要显示「这段视频里有哪些人」那个人员框 ——
    # 它现在只剩"上传者的成长记录算哪个人"这一个作用(2026-10-23)。
    d["has_uploader"] = bool(v["uploader_id"])
    if d.get("has"):
        # 上传者本人说了"我是哪一个"的话,标注台上要标出来(任务 6);
        # 系统自动挑的那个人是谁也给出来:工作人员排除他,这段就不计入上传者的成长记录
        import self_pick as SP
        d["me"] = SP.state(con, v) if v["uploader_id"] else {"track": None}
        # 对所有有 persons.npz 的视频都返回系统自动挑的人(和重合比例),
        # 不只对有上传者的:标注台选人默认值、泳道、时间轴都要它(规划 §2.7)。
        at = SP._auto_track_cached(_work_dir(v))
        d["auto_track"] = at[0]
        d["auto_frac"] = at[1]
    return d


def _persons_payload(con, v, staff):
    """一段视频里所有人的骨架 + 摘要。staff=False(给上传者)时**不带工作人员的
    勾选** —— 那是工作人员的产出,上传者看到会当成系统结论(同 /api/my/video)。"""
    import glob
    wd = _work_dir(v)
    hit = glob.glob(os.path.join(wd, "*_persons.npz"))
    if not hit:
        return {"has": False, "reason": "这段视频还没跑多人骨架"}
    import multi_person as MP
    import analyze_reference_video as arv
    tracks, fps = MP.load(hit[0])
    W = v["width"] or 1920
    H = v["height"] or 1080
    keep = sorted({i for pair in arv.SKELETON for i in pair})
    idx = {j: k for k, j in enumerate(keep)}
    chosen = {r["track_id"]: r for r in D.get_subjects(con, v["id"])} if staff else {}
    out = []
    for t in tracks:
        kp, sc, fr = t["kp"], t["sc"], t["frames"]
        # 摘要用 multi_person 的同一套算法,免得两处口径不一致
        info = MP.summarize(t["tid"], kp, sc, fr, fps, W, H)
        c = chosen.get(t["tid"])
        out.append({
            "track_id": t["tid"], "info": info,
            "chosen": (bool(c["chosen"]) if c else None),   # None = 还没人选过
            "frames": [int(x) for x in fr],
            "pts": [[[round(float(kp[i, j, 0]), 1),
                      round(float(kp[i, j, 1]), 1),
                      round(float(sc[i, j]), 2)] for j in keep]
                    for i in range(len(fr))],
        })
    return {"has": True, "fps": fps, "w": W, "h": H,
            "joints": keep, "min_score": arv.MIN_SCORE,
            "bones": [[idx[a], idx[b]] for a, b in arv.SKELETON],
            "persons": out}


@app.post("/api/persons/{vid}")
async def api_set_persons(vid: str, req: Request,
                          x_token: str = Header(default="")):
    """记录该分析哪些人。**多选** —— 两个对打的人可能都要分析。"""
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    picks = b.get("picks") or []
    con = _con()
    # 每次保存整份记进 subject_log(只增不删,能恢复)。**冲突以工作人员为准**
    # (用户 2026-09-19 定):这里怎么选就怎么存。上传者说了"我是 N 号"而这里把
    # N 号排除了的,他的"我"随之不生效 —— me_excluded 告诉前端,好跟工作人员说清楚
    n, me_excluded = D.set_subjects_logged(con, int(vid), picks, user_id=u["id"])
    _after_staff_pick(con, int(vid))
    return {"ok": True, "chosen": n, "me_excluded": me_excluded}


def _after_staff_pick(con, vid):
    """工作人员改了选人:上传者的"我"可能失效/恢复,自动挑的人可能刚被排除/勾回,
    成长记录跟着按当前状态重算(见 self_pick.refresh)。"""
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    if v and v["uploader_id"]:
        import self_pick as SP
        SP.refresh(con, v)


@app.get("/api/persons/{vid}/log")
def api_persons_log(vid: int, x_token: str = Header(default="")):
    """选人的历次记录:工作人员每次保存的整份选择 + 上传者每次说"我是哪一个"。"""
    if not _need(x_token, ("annotator", "admin")):
        return _deny()
    con = _con()
    return {"staff": D.subject_history(con, vid), "self": D.self_pick_history(con, vid)}


@app.post("/api/persons/{vid}/restore")
async def api_persons_restore(vid: int, req: Request, x_token: str = Header(default="")):
    """把工作人员之前某一次的选择整份恢复成当前的(恢复本身也记一笔)。"""
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    con = _con()
    r = D.restore_subjects(con, vid, int(b.get("log_id", 0)), user_id=u["id"])
    if r is None:
        return JSONResponse({"error": "没有这条记录"}, status_code=404)
    _after_staff_pick(con, vid)
    return {"ok": True, "chosen": r[0], "me_excluded": r[1]}


@app.get("/video/{vid}")
def api_video(vid: str, request: Request, x_token: str = Header(default=""),
              t: str = ""):
    """带 Range 支持 —— 没有它浏览器拖不动进度条。

    **必须鉴权**:视频里是真人。不挡的话,任何人按 id 从 1 数到 N
    就能把所有人上传的训练视频全部拉走。
    <video src> 发不出自定义头,所以这里额外接受 ?t= 查询参数里的令牌。
    """
    import re
    # 上传者能看自己的;标注要看全部,那是工作人员的活
    v, code = _viewable(_who(x_token) or _who(t), vid)
    if code != 200:
        return Response(status_code=code)
    # **必须是文件。** 以前用 os.path.exists:目录也算"存在",于是 223–230
    # 这 8 段(源文件其实是分析目录)能通过这里,open(目录) 抛异常,
    # 浏览器收到的是半截 200 —— 看着在加载,永远是黑的。
    if not v["stored_path"] or not os.path.isfile(v["stored_path"]):
        return Response("这段视频的源文件找不到了", status_code=404,
                        media_type="text/plain; charset=utf-8")
    path, size = v["stored_path"], os.path.getsize(v["stored_path"])
    rng = request.headers.get("range")
    if not rng:
        def whole():
            with open(path, "rb") as f:
                while True:
                    ch = f.read(512 * 1024)
                    if not ch:
                        break
                    yield ch
        return StreamingResponse(whole(), media_type="video/mp4",
                                 headers={"Accept-Ranges": "bytes",
                                          "Content-Length": str(size)})
    m = re.match(r"bytes=(\d*)-(\d*)", rng)
    start = int(m.group(1)) if m and m.group(1) else 0
    end = min(int(m.group(2)) if m and m.group(2) else size - 1, size - 1)

    def part():
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                ch = f.read(min(512 * 1024, left))
                if not ch:
                    break
                left -= len(ch)
                yield ch
    return StreamingResponse(part(), status_code=206, media_type="video/mp4",
                             headers={"Content-Range":
                                      f"bytes {start}-{end}/{size}",
                                      "Accept-Ranges": "bytes",
                                      "Content-Length": str(end - start + 1)})


# ------------------------------------------------------------ 管理与状态 --
# ---------------- 球台标定 + 落点 ----------------
#
# **为什么要人来点四个角。** 落点组扫了 100 个视频,自动检测报"找到"69 个,
# 从里面抽 6 个逐帧核对**6 个全错**,其中两个的置信分数还是满分 ——
# 所以那三个分数不能用来判对错,自动结果只能当"提议"。
# 平台这边的规矩:**只有人眼确认过的标定(src='human')才拿去算落点。**
#
# 标定按**场次**存不按视频存:session_key 的定义就是同一机位,
# 球台在画面里的位置只取决于机位,标一次管一整批。

def _analysis_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "analysis")


@app.get("/api/table/sessions")
def api_table_sessions(x_token: str = Header(default="")):
    """有哪些场次、标定到哪一步了。→ 按"还没标的排前面"给。"""
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    con = _con()
    rows = con.execute(
        "SELECT session_key, COUNT(*) n, MIN(id) ref, SUM(duration) dur"
        " FROM videos WHERE status='processed' AND session_key IS NOT NULL"
        " GROUP BY session_key").fetchall()
    unus = D.all_unusable(con)
    out = []
    for r in rows:
        c = D.get_calib(con, r["session_key"])
        n_land = con.execute(
            "SELECT COUNT(*) c FROM landings l JOIN videos v ON v.id=l.video_id"
            " WHERE v.session_key=?", (r["session_key"],)).fetchone()["c"]
        out.append({"session_key": r["session_key"], "n_videos": r["n"],
                    "ref_video_id": r["ref"],
                    "dur": round(float(r["dur"] or 0), 1),
                    "calib": (None if not c else
                              {"src": c["src"], "at": c["at"],
                               "center_score": c["center_score"],
                               "ref_video_id": c["ref_video_id"]}),
                    # 标不了(没有球台/台角被挡/没拍全)。**字段一直在**,没记就是 None ——
                    # 页面靠"有没有这个字段"判断服务器支不支持存这个记号
                    "unusable": unus.get(r["session_key"]),
                    "n_landings": n_land})
    # 没标的排前面,再按视频多的排 —— 标一次管一整批,先标大的最划算
    out.sort(key=lambda d: (d["calib"] is not None, -d["n_videos"]))
    return {"sessions": out}


@app.get("/api/table/bg/{vid}")
def api_table_bg(vid: int, x_token: str = Header(default=""), t: str = ""):
    """背景帧(中位数合成,人被抹掉)。**标定就在这张图上点。**

    用它而不是随便一帧:一是人挡不住台角,二是它和 ball_landing 内部
    用的是同一张图、同一套像素坐标,点出来的角不用做任何换算。
    算一次要读 25 帧,所以缓存到磁盘。

    **必须鉴权**:画面里是真人。和 /video 一样,`<img src>` 发不出自定义头,
    所以这里也额外接受 ?t= 查询参数里的令牌。
    """
    u = _who(x_token) or _who(t)
    if not u or u["role"] not in ("annotator", "admin"):
        return _deny()
    con = _con()
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    if not v or not v["stored_path"] or not os.path.exists(v["stored_path"]):
        return JSONResponse({"error": "视频文件不在"}, status_code=404)
    # 缓存放数据盘,不放项目目录 —— 数据在 PINGPONG_DATA 指定的目录,
    # 项目目录里不该长出二进制产物
    cache_dir = os.path.join(os.path.dirname(D.DB_PATH), "table_bg")
    os.makedirs(cache_dir, exist_ok=True)
    fp = os.path.join(cache_dir, "%d.jpg" % vid)
    if not os.path.exists(fp):
        sys.path.insert(0, _analysis_path())
        import cv2
        import table_detect as TD
        bg = TD.background(v["stored_path"])
        if bg is None:
            return JSONResponse({"error": "读不出视频"}, status_code=400)
        cv2.imwrite(fp, bg)
    return FileResponse(fp, media_type="image/jpeg")


@app.get("/api/table/propose/{vid}")
def api_table_propose(vid: int, x_token: str = Header(default="")):
    """自动检测给的**提议**四个角。→ {corners, why}

    **返回里没有置信分数,是故意的。** 落点组实测那三个分数和对错无关
    (满分的两个照样只框住半张台),给出来只会让人照着分数点"确认"。
    要判断对不对只能看图 —— 所以前端把提议画在背景帧上让人核对。
    """
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    con = _con()
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    if not v or not v["stored_path"] or not os.path.exists(v["stored_path"]):
        return JSONResponse({"error": "视频文件不在"}, status_code=404)
    sys.path.insert(0, _analysis_path())
    import table_detect as TD
    try:
        bg = TD.background(v["stored_path"])
        res = TD.detect_table(bg) if bg is not None else None
    except Exception as e:
        return {"corners": None, "why": "自动检测出错:" + str(e)[:80]}
    if res is None:
        return {"corners": None,
                "why": "自动检测做不了:" + (TD.last_reason() or "没找到球台")}
    return {"corners": [[float(x), float(y)] for x, y in res["corners"]],
            "why": ""}


@app.post("/api/table/calib")
async def api_table_calib(req: Request, x_token: str = Header(default="")):
    """人工确认四个角。**这是落点唯一的入口。**

    朝向(flip)不问人:由中线判据算出来 —— 让人去想"哪条边是 2.74 米"
    是把几何问题推给用户,他答错了还不知道自己错了。
    """
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    sk = (b.get("session_key") or "").strip()
    vid = b.get("video_id")
    pts = b.get("corners") or []
    if not sk or not vid or len(pts) != 4:
        return JSONResponse({"error": "要有场次、参考视频和四个角"},
                            status_code=400)
    con = _con()
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    if not v or not v["stored_path"] or not os.path.exists(v["stored_path"]):
        return JSONResponse({"error": "视频文件不在"}, status_code=404)
    sys.path.insert(0, _analysis_path())
    import numpy as np
    import table_detect as TD
    bg = TD.background(v["stored_path"])
    if bg is None:
        return JSONResponse({"error": "读不出视频"}, status_code=400)
    try:
        quad = TD._order_quad(np.array([[float(p[0]), float(p[1])] for p in pts],
                                       float))
    except Exception:
        return JSONResponse({"error": "四个角的坐标不对"}, status_code=400)
    s0 = TD.center_line_score(bg, quad, False)
    s1 = TD.center_line_score(bg, quad, True)
    flip = bool(s1 > s0)
    score = float(max(s0, s1))
    # 点角时看的是哪一张画面(页面传来;老页面不传就记「不知道」)。
    # 镜头会动的场次,四个角只对这一刻有效,事后要靠它找回那一帧。
    ref_view = (b.get("ref_view") or "").strip()[:20] or None
    try:
        ref_t = None if b.get("ref_t") is None else float(b.get("ref_t"))
    except (TypeError, ValueError):
        ref_t = None
    D.save_calib(con, sk, quad, flip, score, "human", int(vid), u["id"],
                 ref_t=ref_t, ref_view=ref_view)
    # 中线得分低 = 四个角很可能点偏了。**照实说,不拦着** ——
    # 判断权在人(也可能这段视频中线本来就看不清),但要让他知道。
    warn = ("" if score >= TD.CENTER_MIN else
            "中线得分只有 %.2f(低于 %.2f)—— 四个角可能点偏了,"
            "先看一眼落点图对不对得上再用。" % (score, TD.CENTER_MIN))
    return {"ok": True, "flip": flip, "center_score": round(score, 3),
            "warn": warn}


@app.post("/api/table/calib_clear")
async def api_table_calib_clear(req: Request, x_token: str = Header(default="")):
    """删掉一个场次的标定,重新标。点错了要能重来 —— 不能重来的话人不敢点。"""
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    sk = (b.get("session_key") or "").strip()
    if not sk:
        return JSONResponse({"error": "要有场次"}, status_code=400)
    D.clear_calib(_con(), sk)
    return {"ok": True}


@app.post("/api/table/unusable")
async def api_table_unusable(req: Request, x_token: str = Header(default="")):
    """把一个场次记成「标不了」,附原因(没有球台 / 台角被挡 / 没拍全)。

    用户 2026-11-02:台角被人挡住、台没拍全,他也点这个 —— 所以存原因,
    以后 3D 对齐、落点查这张表跳过这些场次时,知道是哪种标不了。
    只是一个记号:视频、标注、已有标定都不动。
    """
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    sk = (b.get("session_key") or "").strip()
    reason = (b.get("reason") or "").strip()
    if not sk or not reason:
        return JSONResponse({"error": "要有场次和原因"}, status_code=400)
    con = _con()
    if not con.execute("SELECT 1 FROM videos WHERE session_key=? LIMIT 1",
                       (sk,)).fetchone():
        return JSONResponse({"error": "没有这个场次"}, status_code=404)
    D.set_unusable(con, sk, reason[:40], u["id"])
    return {"ok": True}


@app.post("/api/table/unusable_clear")
async def api_table_unusable_clear(req: Request, x_token: str = Header(default="")):
    """标错了,撤掉「标不了」。"""
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    sk = (b.get("session_key") or "").strip()
    if not sk:
        return JSONResponse({"error": "要有场次"}, status_code=400)
    D.clear_unusable(_con(), sk)
    return {"ok": True}


@app.get("/api/table/landings/{session_key}")
def api_table_landings(session_key: str, x_token: str = Header(default="")):
    """这个场次算出来的落点 + **覆盖率**。

    覆盖率必须一起给:实测一段 33 拍的对练只解出 7 个落点(21%),
    而且只有近端那次落台被检出来。不说清楚的话,用户会把这 7 个点
    当成"我这一段所有的落点",据此得出的"我总往中路打"是假的。
    """
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    con = _con()
    vids = con.execute(
        "SELECT id, orig_name, n_strokes FROM videos"
        " WHERE session_key=? AND status='processed' ORDER BY id",
        (session_key,)).fetchall()
    pts, n_str, per = [], 0, []
    for v in vids:
        rows = [dict(r) for r in D.landings_of(con, v["id"])]
        n_str += int(v["n_strokes"] or 0)
        per.append({"video_id": v["id"], "name": v["orig_name"],
                    "n_landings": len(rows), "n_strokes": v["n_strokes"]})
        for r in rows:
            pts.append({"video_id": v["id"], "t": r["t_sec"], "x": r["x_m"],
                        "y": r["y_m"], "half": r["half"], "zone": r["zone"]})
    sys.path.insert(0, _analysis_path())
    import table_detect as TD
    return {"landings": pts, "per_video": per, "n_strokes": n_str,
            "table": {"L": TD.TABLE_L, "W": TD.TABLE_W}}


@app.post("/api/table/compute")
async def api_table_compute(req: Request, x_token: str = Header(default="")):
    """给这个场次算落点。**脱离会话跑** —— 一个视频约 15 秒,别占着请求。"""
    u = _need(x_token, ("annotator", "admin"))
    if not u:
        return _deny()
    b = await req.json()
    sk = (b.get("session_key") or "").strip()
    if not sk:
        return JSONResponse({"error": "要有场次"}, status_code=400)
    c = D.get_calib(_con(), sk)
    if not c or c["src"] != "human":
        # 这一层不是多余的:landing_jobs 里也挡了一道,但用户是从这里点的,
        # 错误要在他点的地方说,不能只写进后台日志。
        return JSONResponse({"error": "这个场次还没有人工确认过的球台"},
                            status_code=400)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import run_detached
    try:
        run_detached.start("landing", ["--session", sk, "--all"])
    except Exception as e:
        return JSONResponse({"error": "启动失败:" + str(e)[:80]},
                            status_code=500)
    return {"ok": True, "message": "已在后台开算,一个视频约 15 秒。"
                                   "算完刷新这一页就能看到。"}

@app.get("/table", response_class=HTMLResponse)
def table_page():
    """球台标定台。落点算不算得出来,全看这一步有没有人确认过。"""
    with open(os.path.join(_W, "table_ui.html"), encoding="utf-8") as f:
        return f.read()

@app.get("/api/status")
def api_status():
    con = _con()
    cnt = {r["status"]: r["c"] for r in con.execute(
        "SELECT status, COUNT(*) c FROM videos GROUP BY status").fetchall()}
    # **文件实况。** 首页的"可标注视频"以前直接拿 processed 的数,把 26 段
    # 打不开的(18 段源文件丢了、8 段 stored_path 指向目录)也算进去了;
    # 另外 11 段补导空壳没处理完(duration 为空),同样标不了。
    # 三个数分开报,首页才能照实说"能标 N 段、另有 M 段源文件找不到"。
    files = {"ok": 0, "missing": 0, "not_ready": 0}
    for r in con.execute("SELECT stored_path, duration FROM videos"
                         " WHERE status='processed'"):
        if not r["stored_path"] or not os.path.isfile(r["stored_path"]):
            files["missing"] += 1
        elif not (r["duration"] or 0):
            files["not_ready"] += 1
        else:
            files["ok"] += 1
    return {"videos": cnt,
            "files": files,
            "wanted": D.wanted(con, limit=10),
            "labels": con.execute("SELECT COUNT(*) c FROM labels"
                                  " WHERE deleted_at IS NULL"
                                  ).fetchone()["c"],
            "coverage": D.coverage(con),
            # 门槛给前端用。**别在页面里再写死一个数** —— 两处早晚对不上,
            # 这个数会随实测曲线调(见 db.TARGET_MINUTES 的注释)。
            # 2026-11-03 起「素材够不够」按**累计分钟**算,不再按场次数
            # (用户原话:「不按场次计数,按累计时间」);total_minutes 是
            # 首页顶上那个素材总量统计(只数源文件还在的,和"可标注视频"同口径)。
            "target_minutes": D.TARGET_MINUTES,
            "total_minutes": D.total_minutes(con, only_playable=True),
            "since_last_train": D.since_last_train(con)}


@app.get("/topbar.js")
def topbar_js():
    """全站共用顶栏。单独一个文件,免得五个页面各写一份再改不同步。"""
    with open(os.path.join(_W, "topbar.js"), encoding="utf-8") as f:
        return Response(f.read(), media_type="application/javascript")


@app.get("/ui/tokens.css")
def ui_tokens_css():
    """全站设计变量(颜色/圆角/字号)。改这一个文件 = 改全站外观。

    页面里写的是 `var(--text, #eee)` —— **带回退值**。所以这条路由挂了、
    或者服务没重启,页面也只是"变量没生效",外观和原来一模一样,不会白屏。
    改完跑 `python analysis/check_tokens.py` 核对。
    """
    with open(os.path.join(_W, "ui", "tokens.css"), encoding="utf-8") as f:
        return Response(f.read(), media_type="text/css")


@app.get("/skel.js")
def skel_js():
    """骨架叠加的插值和绘制。标注台那套修过卡顿(rAF + 二分 + 插值),
    上传者查看页直接复用,不再写第二份。"""
    with open(os.path.join(_W, "skel.js"), encoding="utf-8") as f:
        return Response(f.read(), media_type="application/javascript")


@app.get("/growth", response_class=HTMLResponse)
def growth_page():
    """我的成长记录。"""
    with open(os.path.join(_W, "growth_ui.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/ui_smoke.js")
def ui_smoke_js():
    """界面冒烟检查。在浏览器控制台里 `await uiSmoke()` 跑。

    不是给终端用户用的,是改完前端自查用的 —— 今天连着发现三类问题
    (整页 SyntaxError、缺 viewport meta、桌面表格挤进 375px 导致文字竖排),
    **都只有在浏览器里真正打开才看得见**,node --check 和读代码都发现不了。
    """
    with open(os.path.join(_W, "ui_smoke.js"), encoding="utf-8") as f:
        return Response(f.read(), media_type="application/javascript")


@app.get("/", response_class=HTMLResponse)
def index():
    """首页 = 导航页。用户反馈"没看懂怎么用、没有启动页面",
    所以给一个能看到平台现状、并指向下一步的入口。"""
    with open(UI_HOME, encoding="utf-8") as f:
        return f.read()


@app.get("/upload", response_class=HTMLResponse)
def upload_page():
    with open(UI_UPLOAD, encoding="utf-8") as f:
        return f.read()


@app.get("/label", response_class=HTMLResponse)
def label_page():
    """标注台。页面本身谁都能打开,但里面所有接口都要工作人员令牌。"""
    with open(UI_LABEL, encoding="utf-8") as f:
        return f.read()


def _lan_ips():
    """本机在局域网里的地址。

    返回 [(ip, 是不是主网卡)]。机器上常有 WSL / Hyper-V / VMware 的虚拟网卡,
    它们的 IP 手机根本连不上 —— 必须把真正的出口网卡排在第一个并标出来,
    否则用户照着虚拟网卡的地址试半天连不通。
    """
    import socket
    primary = None
    try:
        sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sk.connect(("8.8.8.8", 80))      # 不真的发包,只为让系统选出出口网卡
        primary = sk.getsockname()[0]
        sk.close()
    except OSError:
        pass
    others = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None,
                                       socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip != primary:
                others.add(ip)
    except OSError:
        pass
    out = ([(primary, True)] if primary else []) +           [(ip, False) for ip in sorted(others)]
    return out


def _warn_weak_admin():
    """启动时检查有没有管理员在用弱口令。

    管理员能改任何人的身份,这个号被爆开就等于整个平台被接管。
    只试很少几个最常见的弱口令 —— 目的是提醒粗心,不是穷举。
    """
    WEAK = ["admin888", "admin123", "123456", "12345678", "password",
            "admin", "888888", "qwerty123"]
    try:
        con = D.init()
        bad = []
        for r in con.execute("SELECT username FROM users WHERE role='admin'"):
            for pw in WEAK:
                if D.verify_password(con, r["username"], pw):
                    bad.append(r["username"])
                    break
        if bad:
            print()
            print("  [警告] 这些管理员在用常见弱口令:%s" % "、".join(bad))
            print("         管理员能改任何人的身份,请立刻改密码:")
            print("         python backend/admin_cli.py --passwd <用户名>")
        if not con.execute("SELECT 1 FROM users WHERE role='admin'").fetchone():
            print()
            print("  [提示] 还没有管理员,后台进不去。先创建一个:")
            print("         python backend/admin_cli.py --create-admin <用户名>")
    except Exception:
        pass


# ------------------------------------------------------------ 备份 -----
#
# **为什么改成"每分钟看表"**(2026-10-30 查清):
# 原来是 `while True: time.sleep(30*60); once("auto")`。`time.sleep` 用的是
# **相对计时器**,Windows 的 Modern Standby(睡眠)期间它**不走**:
#   10-28 09:12 存完一份 → 09:29 进睡眠(那次 sleep 还剩约 13 分钟)
#   → 10-29 05:01 醒来 → 一直到 **05:16** 才补上下一份(正好是"剩下的 13 分钟")。
# 也就是说:**醒来之后最长要等 30 分钟才有第一份备份**,这段时间组员标的东西
# 一份都没落盘。现在每分钟醒一次,拿**墙上时钟**跟"上次成功备份的时间"比,
# 超过 30 分钟就补 —— 醒来 1 分钟内就会补上,睡多久、中间时间怎么跳都不影响。
#
# 另外两道保险:
#   - 循环体整体 try/except BaseException:线程不会因为一次异常悄悄死掉
#     (以前 once() 只兜了备份和导出,外面的打印/写文件出事就把线程带走了)
#   - 每轮打一行心跳 + 把时间写进 .last_backup.json,status.py 拿它报警

BACKUP_EVERY = 30 * 60      # 多久该有一份(秒)
BACKUP_TICK = 60            # 每轮醒来的间隔(秒)—— 只用来"看表",不靠它计时
BACKUP_RETRY = 300          # 失败后至少隔这么久再试,别每 60 秒硬撞一次


def _backup_state_path():
    return os.path.join(D.BACKUP_DIR, ".last_backup.json")


def backup_last_at():
    """上次**成功**备份的时间(墙上时钟 epoch)。没记录/读坏了 → None。

    status.py 和 autostart.py 的 status 也读这个文件,键名别随便改。
    """
    try:
        with open(_backup_state_path(), encoding="utf-8") as f:
            d = json.load(f)
        at = float(d.get("at") or 0)
        return at or None
    except Exception:
        return None


def _write_backup_state(at, why, path):
    """把"上次备份时间"落盘。写失败只打印 —— 不能因此把备份循环搞死。"""
    try:
        os.makedirs(D.BACKUP_DIR, exist_ok=True)
        dst = _backup_state_path()
        tmp = dst + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"at": at, "why": why, "file": path,
                       "at_text": time.strftime("%Y-%m-%d %H:%M:%S",
                                                time.localtime(at))},
                      f, ensure_ascii=False)
        os.replace(tmp, dst)
    except Exception as e:
        print("  [警告] 备份状态写不进去:%s: %s" % (type(e).__name__, e),
              flush=True)


def _newest_backup_mtime():
    """备份目录里最新那份 .db 的时间。→ epoch / None(没有状态文件时拿它兜底)"""
    try:
        best = None
        for f in os.listdir(D.BACKUP_DIR):
            if f.endswith(".db"):
                m = os.path.getmtime(os.path.join(D.BACKUP_DIR, f))
                best = m if best is None else max(best, m)
        return best
    except Exception:
        return None


def _start_backups():
    """启动时备份一次,之后"距上次成功备份超过 30 分钟"就补一份(见 db.backup)。

    **组员的标注是这个平台最贵的东西**(用户 2026-09-19:"不能删掉组员的
    工作成果")。库里的触发器挡得住硬删和改写,挡不住磁盘坏、误操作整个
    文件、有人拿旧副本覆盖真库 —— 那些只能靠备份找回。
    启动这一份最要紧:服务重启几乎都是因为刚改了代码,改坏了就回到这里。
    备份失败只打印、不拦启动 —— 不能因为备份目录写不进去就让组员标不了。
    """
    import threading

    def once(reason):
        """备份 + 导出 Excel。→ True=备份成功(成功的才更新"上次备份时间")。"""
        t0 = time.time()
        ok, path = True, ""
        try:
            path = D.backup(reason)
            print("  备份:", path, flush=True)
        except Exception as e:
            ok = False
            print("  [警告] 备份失败(%s):%s: %s"
                  % (reason, type(e).__name__, e), flush=True)
        # 顺手把全部标注导出成 Excel(用户 2026-10-21:"标好的数据应该是实际储存在
        # 本地的",选了「加,自动导出」)。和备份分开兜:备份失败照样导;
        # 导出出任何错都只打印 —— 不拦启动、不让备份循环停掉(见 label_export.py)。
        try:
            import label_export
            r = label_export.export()
            print("  标注表: %s(%d 条)" % (r["主文件"] or r["每日"] or "这次没写成",
                                          r["行数"]["全部标注"]), flush=True)
            if r["提示"]:
                print("    [注意] " + r["提示"], flush=True)
        except Exception as e:
            print("  [警告] 标注表导出失败(%s):%s: %s"
                  % (reason, type(e).__name__, e), flush=True)
        if ok:
            _write_backup_state(t0, reason, path)
        return ok

    once("启动")

    def loop():
        last_try = 0.0
        tick = 0
        while True:
            try:
                time.sleep(BACKUP_TICK)
                now = time.time()
                last = backup_last_at()
                if last is None:                    # 没有状态文件(刚升级/被删)
                    last = _newest_backup_mtime()
                    if last:
                        _write_backup_state(last, "沿用目录里最新的那份", "")
                if last and last > now + 300:
                    # 系统时间被往回调过(校时/手动改时间)—— 以现在为准,
                    # 否则会"等 N 小时"才备份
                    last = now
                # 没有"上次备份"就当从来没备份过(而不是拿 0 去减,那会算出几千万分钟)
                due = (last is None) or ((now - last) >= BACKUP_EVERY)
                if due and (now - last_try) >= BACKUP_RETRY:
                    last_try = now
                    once("auto")
                    last = backup_last_at()
                # 心跳:每 10 轮(约 10 分钟)一行 —— server.log 没有轮转,每分钟一行
                # 一天 1440 行太多;10 分钟一行照样看得出"待机醒来后线程还在不在"
                tick += 1
                if tick % 10 == 1:
                    print("[backup] %s 在跑 · %s"
                          % (time.strftime("%H:%M:%S"),
                             "还没有成功备份过" if last is None else
                             "上次成功备份 %d 分钟前"
                             % max(0, int((now - last) // 60))),
                          flush=True)
            except BaseException as e:
                # 线程**绝不能死**:记一笔,睡一轮再来
                print("[警告] 备份循环出错(不退出):%s: %s"
                      % (type(e).__name__, e), flush=True)
                time.sleep(BACKUP_TICK)

    threading.Thread(target=loop, name="db-backup", daemon=True).start()


# 任务-032 曾在这里加过 3 个不用登录的批注接口(/api/hum32_notes)和全平台跨域设置,
# 11-08 按用户「标注平台和 3D 对比不互通」去掉:批注改由本机核对网页小程序(review35_server.py)
# 存成文件(任务-040 第 1 步)。库里的 hum32_notes 表和已存的数据留着不删。别再往平台里加这类接口。


# 任务-048(另一件)球台边缘批量标注(用户 11-13 定、11-14 同意上线):页面 /edge + /api/edge/*,
# 全部接口 _need(annotator, admin);帧图走 ?t= 令牌(和 /api/table/bg 一样)。
# **存进独立库** <数据目录>/_wb_048/edge_labels.db,不碰 pingpong.db / 标注总表。
# 挂在这里(最后、启动之前):前面没有 app.mount("/") 之类会把 /edge 截走的东西。
# 挂不上(模块缺了、清单坏了)只打印警告,**平台照常起** —— 别让一个附加页面拖垮整个标注平台。
try:
    sys.path.insert(0, _analysis_path())
    import tbl48_api as _api48
    _api48.mount(app, _need, _who, _deny, _W, _analysis_path)
except Exception as _e48:
    print("[警告] 球台边缘标注页没挂上(平台其余部分照常):%s: %s"
          % (type(_e48).__name__, _e48), flush=True)


if __name__ == "__main__":
    import uvicorn
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    D.init()
    print("=" * 62)
    print("乒乓动作分析平台 后端")
    print("=" * 62)
    print("数据库:", D.DB_PATH)
    print("上传目录:", D.UPLOAD_DIR)
    print()
    print("  本机访问:      http://127.0.0.1:%d" % PORT)
    if HOST == "0.0.0.0":
        for ip, main in _lan_ips():
            print("  同一WiFi的手机/电脑: http://%s:%d%s"
                  % (ip, PORT, "   <-- 用这个" if main else "  (虚拟网卡,一般连不上)"))
    else:
        # 只听 127.0.0.1 时别报局域网地址 —— 那些地址根本连不上,
        # 会让部署的人白折腾。这种情况通常是前面有 nginx。
        print("  (只监听 %s,外部访问请走前面的 nginx)" % HOST)
    print()
    print("    首页   /        看平台现状,选下一步做什么")
    print("    上传   /upload  注册登录后即可上传")
    print("    标注   /label   需要工作人员权限")
    print("    账号   /account 注册 / 登录 / 改密码 / 申请成为工作人员")
    print("    管理   /admin   审批申请、变更身份(管理员)")
    if HOST == "0.0.0.0":
        print()
        print("  [注意] 现在**同一局域网内任何人**都能访问这个地址。")
        print("         如果连的是公共WiFi,建议用完就关掉本窗口。")
    _warn_weak_admin()
    _start_backups()
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")

