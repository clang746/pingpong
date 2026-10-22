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
import os
import shutil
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


# ---------------------------------------------------------------- 限流 --
# 实测过:不限流的话每秒能试 7 次密码,一夜就能把弱口令跑完。
# 内存计数够用了 —— 重启清零不是问题,攻击是连续的。
# 真正要抗分布式爆破得靠反向代理(nginx limit_req),这里是最后一道。
_HITS = {}
RATE = {"login": (10, 300), "register": (5, 3600)}   # (次数, 窗口秒)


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
    # 按 IP 和按账号各限一次:只按 IP 挡不住换 IP 打同一个管理员账号,
    # 只按账号又会被人拿来锁死别人的号(所以账号维度放宽一些)。
    if not _rate_ok("login", ip) or not _rate_ok("login", "u:" + name):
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
    """申请成为工作人员 —— 交给管理员审批。"""
    u = _who(x_token)
    if not u:
        return JSONResponse({"error": "请先登录"}, status_code=401)
    if u["role"] in ("annotator", "admin"):
        return JSONResponse({"error": "你已经是工作人员了"}, status_code=400)
    b = await req.json()
    r, is_new = D.request_role(_con(), u["id"], "annotator",
                               (b.get("reason") or "").strip()[:400])
    return {"ok": True, "new": is_new,
            "message": "申请已提交,等管理员审批。" if is_new
                       else "你已经提交过申请了,请等管理员处理。"}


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
                    "locked_by": locks.get(r["id"])})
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
    return {
        "name": str(v["id"]),
        "hints": _hints(v),
        # id:前端删除时按 id 删,不按时间点(同一时间点可能不止一条)
        "labels": [{"id": r["id"], "视频文件名": str(v["id"]), "时间点秒": r["t_sec"],
                    "动作类型": r["technique"] or "",
                    "身体动作是否规范": r["quality"] or "",
                    "主要姿态缺陷": r["defect"] or "",
                    "非姿态问题": r["nonpose"] or "",
                    "备注": r["note"] or "",
                    "标的是谁": (r["track_id"] if "track_id" in r.keys() else None)}
                   for r in D.labels_of(con, v["id"])],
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


def _hints(v, wd=None):
    """系统检测到的挥拍时刻(只作提示,标注者可无视)。
    wd:用哪份单人骨架,默认原来那份(标注台永远用原来那份)。"""
    import glob
    try:
        from compare_to_reference import (read_angle_csv, find_contacts,
                                          infer_fps)
        ac = glob.glob(os.path.join(wd or _work_dir(v), "*_angles.csv"))
        if not ac:
            return []
        cols = read_angle_csv(ac[0])
        f = infer_fps(cols)
        return [round(c / f - 0.12, 2)
                for c in find_contacts(cols["wrist_speed_px_s"], f)]
    except Exception:
        return []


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
    b = await req.json()
    con = _con()
    # 时间戳不能超出视频时长。实测迁移数据里出现过"31 秒的标注,视频只有 28.3 秒"
    # —— 同名不同长的两个文件被按文件名匹配,标注挂错了视频。
    v = con.execute("SELECT * FROM videos WHERE id=?",
                    (int(b["video"]),)).fetchone()
    if v and v["duration"] and float(b.get("t", 0)) > v["duration"] + 0.5:
        return JSONResponse(
            {"error": "时间点 %.1fs 超出视频时长 %.1fs,没有保存。"
                      % (float(b["t"]), v["duration"])}, status_code=400)
    # 记人:服务端算三列,不信前端。人在画面外就拒存,不偷偷换成别人。
    track_id, track_npz, track_box, err = _resolve_track(
        con, v, b.get("track"), float(b.get("t", 0)))
    if err:
        return JSONResponse({"error": err}, status_code=400)
    # 同一拍已有的标注以新的为准(用户定的规矩),被替换的 id 返回给前端 ——
    # 前端据此把旧的从列表里拿掉,不用猜。
    lid, replaced = D.add_label_replacing(
        con, int(b["video"]), float(b.get("t", 0)),
        labeler_id=u["id"], technique=b.get("tech"),
        quality=b.get("ok"), defect=b.get("defect"),
        nonpose=b.get("nonpose"), note=b.get("note"),
        track_id=track_id, track_npz=track_npz, track_box=track_box)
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
    b = await req.json()
    vid = int(b["video"])
    t0, t1 = float(b.get("t0", 0)), float(b.get("t1", 0))
    if t1 < t0:
        t0, t1 = t1, t0
    tech = (b.get("tech") or "").strip()
    if not tech:
        return JSONResponse({"error": "没有选技术"}, status_code=400)
    con = _con()
    v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
    if not v:
        return JSONResponse({"error": "找不到该视频"}, status_code=404)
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
    bid, n_add, n_skip = D.add_labels_batch(
        con, vid, times, labeler_id=u["id"], technique=tech,
        quality=b.get("ok"), defect=b.get("defect"), nonpose=b.get("nonpose"),
        note=b.get("note"),
        track_id=track_id, track_npz=track_npz, track_box=track_box)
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
    if not v["stored_path"] or not os.path.exists(v["stored_path"]):
        return Response(status_code=404)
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
    # 缓存放数据盘,不放项目目录 —— 数据在 E:\pingpong_data,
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
    D.save_calib(con, sk, quad, flip, score, "human", int(vid), u["id"])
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
    return {"videos": cnt,
            "wanted": D.wanted(con, limit=10),
            "labels": con.execute("SELECT COUNT(*) c FROM labels"
                                  " WHERE deleted_at IS NULL"
                                  ).fetchone()["c"],
            "coverage": D.coverage(con),
            # 门槛给前端用。**别在页面里再写死一个数** —— 两处早晚对不上,
            # 而这个数是会随实测曲线调的(见 db.TARGET_SESSIONS 的注释)。
            "target_sessions": D.TARGET_SESSIONS,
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


def _start_backups():
    """启动时备份一次,之后每 30 分钟备份一次(见 db.backup)。

    **组员的标注是这个平台最贵的东西**(用户 2026-09-19:"不能删掉组员的
    工作成果")。库里的触发器挡得住硬删和改写,挡不住磁盘坏、误操作整个
    文件、有人拿旧副本覆盖真库 —— 那些只能靠备份找回。
    启动这一份最要紧:服务重启几乎都是因为刚改了代码,改坏了就回到这里。
    备份失败只打印、不拦启动 —— 不能因为备份目录写不进去就让组员标不了。
    """
    import threading

    def once(reason):
        try:
            print("  备份:", D.backup(reason))
        except Exception as e:
            print("  [警告] 备份失败(%s):%s" % (reason, e))
        # 顺手把全部标注导出成 Excel(用户 2026-10-21:"标好的数据应该是实际储存在
        # 本地的",选了「加,自动导出」)。和备份分开兜:备份失败照样导;
        # 导出出任何错都只打印 —— 不拦启动、不让备份循环停掉(见 label_export.py)。
        try:
            import label_export
            r = label_export.export()
            print("  标注表: %s(%d 条)" % (r["主文件"] or r["每日"] or "这次没写成",
                                          r["行数"]["全部标注"]))
            if r["提示"]:
                print("    [注意] " + r["提示"])
        except Exception as e:
            print("  [警告] 标注表导出失败(%s):%s: %s" % (reason, type(e).__name__, e))

    once("启动")

    def loop():
        while True:
            time.sleep(30 * 60)
            once("auto")
    threading.Thread(target=loop, name="db-backup", daemon=True).start()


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

