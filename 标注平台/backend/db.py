#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据层 —— 平台的唯一事实来源。

为什么现在需要数据库(以前一直用 CSV):
    产品形态变了。以前是"一批固定素材 + 几张表",现在是**任意用户持续上传**,
    要同时管:谁传的、质检过没过、骨架跑没跑、谁标的、标了多少、
    什么时候该重训。CSV 撑不住并发写入,也答不了"距上次训练新增了多少条"。

选 SQLite 的理由:
    零配置、单文件、跟着项目走,本机和租来的服务器都能跑。
    数据层收在这一个文件里,将来换 PostgreSQL 只改这里,上层不动。

**核心设计:一切按"拍摄场次"(session)组织。**
    本项目栽过的最大跟头就是"技术与拍摄场次共线"——每个技术只来自一个场次,
    模型分不清认动作还是认机位。所以 videos 表从第一天就有 session_key,
    并提供 coverage() 直接回答"这个技术来自几个不同场次"。
    规模再大,共线了也是白搭。
"""
import hashlib
import os
import sys as _sys

# 让 db 自己也能找到 analysis/(wanted() 要用 technique_taxonomy)。
# 不能指望调用方都设好 sys.path —— admin_cli 就是单独跑的。
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "..", "analysis"))
import secrets
import sqlite3
import time

# 数据根目录统一从 paths 读(PINGPONG_DATA),与人体/球台模块同一套配置。
# PINGPONG_DB / PINGPONG_UPLOADS 仍可单独覆盖,用于把库或上传目录挪到别处。
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_ROOT as _DATA_ROOT

_ROOT = os.path.join(_DATA_ROOT, "platform")
DB_PATH = os.environ.get("PINGPONG_DB", os.path.join(_ROOT, "pingpong.db"))
UPLOAD_DIR = os.environ.get("PINGPONG_UPLOADS", os.path.join(_ROOT, "uploads"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY,
    username    TEXT UNIQUE NOT NULL,
    role        TEXT NOT NULL DEFAULT 'uploader',   -- uploader / annotator / admin
    token_hash  TEXT,                  -- 旧版的固定令牌,保留兼容
    pw_hash     TEXT,                  -- PBKDF2-HMAC-SHA256,**绝不存明文**
    pw_salt     TEXT,
    pw_iters    INTEGER,
    created_at  TEXT NOT NULL
);

-- 登录会话。一人可多设备,登出只失效当前这条。
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY,
    user_id     INTEGER NOT NULL,
    token_hash  TEXT UNIQUE NOT NULL,
    created_at  TEXT NOT NULL,
    expires_at  TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id)
);

-- 申请成为工作人员。用户提交 → 管理员审批 → 身份变更。
CREATE TABLE IF NOT EXISTS role_requests (
    id            INTEGER PRIMARY KEY,
    user_id       INTEGER NOT NULL,
    want_role     TEXT NOT NULL,
    reason        TEXT,
    status        TEXT NOT NULL DEFAULT 'pending',  -- pending/approved/rejected
    created_at    TEXT NOT NULL,
    decided_at    TEXT,
    decided_by    INTEGER,
    decision_note TEXT,
    FOREIGN KEY(user_id) REFERENCES users(id)
);

CREATE INDEX IF NOT EXISTS idx_sess_token ON sessions(token_hash);
CREATE INDEX IF NOT EXISTS idx_req_status ON role_requests(status);

CREATE TABLE IF NOT EXISTS videos (
    id            INTEGER PRIMARY KEY,
    orig_name     TEXT NOT NULL,
    stored_path   TEXT NOT NULL,
    content_hash  TEXT NOT NULL,          -- 大小+前8MB;查重靠它,不靠文件名
    uploader_id   INTEGER,
    session_key   TEXT,                   -- 拍摄场次:同一天同一机位同一场地
    view_hint     TEXT,                   -- 上传者声明的机位(可空)
    status        TEXT NOT NULL,          -- pending/rejected/accepted/processed/failed
    reject_reason TEXT,
    work_dir      TEXT,                   -- 分析结果所在目录;迁移进来的老视频指向原处
    width INTEGER, height INTEGER, fps REAL, n_frames INTEGER, duration REAL,
    uploaded_at   TEXT NOT NULL,
    processed_at  TEXT,
    UNIQUE(content_hash)
);

CREATE TABLE IF NOT EXISTS intake_checks (
    id        INTEGER PRIMARY KEY,
    video_id  INTEGER NOT NULL,
    name      TEXT NOT NULL,
    passed    INTEGER NOT NULL,
    detail    TEXT,
    FOREIGN KEY(video_id) REFERENCES videos(id)
);

CREATE TABLE IF NOT EXISTS labels (
    id           INTEGER PRIMARY KEY,
    video_id     INTEGER NOT NULL,
    t_sec        REAL NOT NULL,           -- 标注者暂停的时刻,精确到 0.01s
    technique    TEXT,
    quality      TEXT,                    -- 规范 / 不规范 / 拿不准
    defect       TEXT,
    nonpose      TEXT,                    -- 球路/旋转/战术等,与姿态分开存
    note         TEXT,
    labeler_id   INTEGER,
    created_at   TEXT NOT NULL,
    FOREIGN KEY(video_id) REFERENCES videos(id)
);

-- 一个视频里被选中要分析的人。用户要求:「让程序生成多个人的骨架,
-- 让工作人员来选择应该被关注的人,以免骨架对象错误」,并指出
-- 「可能两个打球的人都是要被分析的,会不止一副骨架,这是多选题」。
--
-- 所以是 (视频, 轨迹) 的多对一:一个视频可以选中多个人。
-- **注意 session_key 不变** —— 同一个视频里的两个人是同一机位、不同人,
-- 是同一个场次下的两个 subject,不是两个场次。
CREATE TABLE IF NOT EXISTS subjects (
    id          INTEGER PRIMARY KEY,
    video_id    INTEGER NOT NULL REFERENCES videos(id),
    track_id    INTEGER NOT NULL,     -- multi_person.py 给的轨迹号
    chosen      INTEGER DEFAULT 1,    -- 1=该分析 0=明确排除(观众/裁判)
    racket_hand TEXT,                 -- right / left,从挥拍位移推出
    facing      TEXT,                 -- left / right,**只作元数据,不拿来镜像**
    note        TEXT,
    chosen_by   INTEGER REFERENCES users(id),
    chosen_at   TEXT,
    UNIQUE(video_id, track_id)
);
CREATE INDEX IF NOT EXISTS idx_subj_video ON subjects(video_id);

CREATE TABLE IF NOT EXISTS model_runs (
    id           INTEGER PRIMARY KEY,
    trained_at   TEXT NOT NULL,
    n_labels     INTEGER NOT NULL,        -- 训练时库里有多少条标注
    n_sessions   INTEGER,
    classes      TEXT,
    cv_accuracy  REAL,
    chance       REAL,
    note         TEXT
);

-- 用户成长记录:每个视频算出来的五个可比指标。
--
-- **存在服务器上**(用户已确认):既给用户看成长曲线,也兼作标注素材来源。
-- 手机上只缓存**周聚合结果**(几十个数字),不缓存这张表。
--
-- 指标含义和为什么是这五个,见 analysis/growth_metrics.py 的文档。
-- 一句话:技术分类器现在还不可信,所以只用不依赖分类的直接测量量。
CREATE TABLE IF NOT EXISTS growth_metrics (
    video_id        INTEGER PRIMARY KEY REFERENCES videos(id),
    uploader_id     INTEGER REFERENCES users(id),
    week            TEXT NOT NULL,        -- ISO 周 'YYYY-Www',边界固定可复现
    swings_per_min  REAL,
    wrist_speed_med REAL,                 -- 已按躯干长归一化,跨机位可比
    wrist_speed_p90 REAL,
    hip_speed_med   REAL,
    rhythm_cv       REAL,
    elbow_rom       REAL,
    n_swings        INTEGER,
    dur_s           REAL,
    computed_at     TEXT
);
CREATE INDEX IF NOT EXISTS idx_growth_user ON growth_metrics(uploader_id, week);

-- 分技术的动作评价。一个视频里练了几种技术就有几行。
--
-- **为什么不塞进 growth_metrics 一行里**:一个视频的技术数是不定的,
-- 塞进去就要拿 JSON 存,那样没法按技术查"这个用户的正手弧圈这几周怎么样"。
--
-- source/conf_mean 必须存:同一张卡片可能来自人工标注(真值)也可能来自
-- 模型推断(跨视频准确率 69%),界面上要说清楚是哪种,不能混着展示。
CREATE TABLE IF NOT EXISTS growth_technique (
    video_id        INTEGER NOT NULL REFERENCES videos(id),
    technique       TEXT NOT NULL,        -- 分类表里的英文代号
    uploader_id     INTEGER REFERENCES users(id),
    week            TEXT NOT NULL,
    source          TEXT,                 -- human / classifier / mixed
    conf_mean       REAL,                 -- 人工恒 1.0;模型是平均置信度
    n_strokes       INTEGER,              -- 这个技术进了统计的拍数
    wrist_speed_med REAL,
    elbow_rom       REAL,
    recover_s       REAL,
    contact_spread  REAL,
    repeat_sim      REAL,
    rhythm_cv       REAL,
    form_sd         REAL,                 -- 触球肘角段内离散度(不受机位影响)
    form_dev        REAL,                 -- 和基准的偏差,**要机位才有**
    form_tol        REAL,
    form_note       TEXT,                 -- 判不了的原因,照实显示给用户
    computed_at     TEXT,
    PRIMARY KEY (video_id, technique)
);
CREATE INDEX IF NOT EXISTS idx_gtech_user ON growth_technique(uploader_id, week);

-- 球台标定:**按场次存,不按视频存**。
--
-- session_key 的定义就是"同一机位"(同一场次里换人不换机位),
-- 而球台在画面里的位置只取决于机位 —— 所以标一次管一整批,
-- 用户不必对着 18 个视频点 72 下。
--
-- **只有 src='human' 的标定才拿来算落点。** 自动检测实测靠不住:
-- 落点组扫了 100 个视频,报"找到"69 个,从里面抽 6 个逐帧核对
-- **6 个全错**,其中两个的置信分数还是满分。所以自动结果只当"提议",
-- 必须人眼确认过才落库成 human。
CREATE TABLE IF NOT EXISTS table_calib (
    session_key  TEXT PRIMARY KEY,
    corners      TEXT NOT NULL,     -- json [[x,y],...] 共 4 个,背景帧像素坐标
    flip         INTEGER DEFAULT 0, -- 长边朝向,由中线判据算,不由人选
    center_score REAL,              -- 中线得分,太低说明角点可能点偏了
    src          TEXT,              -- 'human'(人工确认)/ 'auto'(仅提议)
    ref_video_id INTEGER REFERENCES videos(id),   -- 在哪个视频的背景帧上标的
    by_user      INTEGER REFERENCES users(id),
    at           TEXT,
    note         TEXT
);

-- 逐个落点。X/Y 是台面坐标(米),原点在球台一角。
-- 一个视频可能一个落点都没有(轨迹太碎),那就没有行 —— **不要写零行占位**,
-- 那会让"没测出来"和"落在原点"分不开。
CREATE TABLE IF NOT EXISTS landings (
    video_id    INTEGER NOT NULL REFERENCES videos(id),
    frame       INTEGER NOT NULL,
    t_sec       REAL,
    x_m         REAL,
    y_m         REAL,
    half        TEXT,               -- 近端半区 / 远端半区
    zone        TEXT,               -- 九宫格里的哪一格
    computed_at TEXT,
    PRIMARY KEY (video_id, frame)
);
CREATE INDEX IF NOT EXISTS idx_landing_video ON landings(video_id);

-- 视频级占用锁:一个工作人员打开某段视频标注时,别人不能同时标。
-- 防的是两个人同时标同一段,互相覆盖/冲突。锁带超时,离开页面一段时间后自动失效。
CREATE TABLE IF NOT EXISTS label_locks (
    video_id    INTEGER PRIMARY KEY,
    user_id     INTEGER NOT NULL,
    username    TEXT NOT NULL,
    locked_at   TEXT NOT NULL,
    expires_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_labels_video ON labels(video_id);
CREATE INDEX IF NOT EXISTS idx_videos_status ON videos(status);
CREATE INDEX IF NOT EXISTS idx_videos_session ON videos(session_key);

-- 任务-032 评审页的批注。页面上一按回车就落库,不用手动导出。
-- 每条都钉在「哪个方案的哪个片段的哪一帧」上,回头能直接定位回画面。
CREATE TABLE IF NOT EXISTS hum32_notes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    client      TEXT,               -- 写批注的机器/浏览器标识,方便区分谁写的
    method      TEXT,               -- M0 / M2 / M3
    video_id    INTEGER,
    clip_start  INTEGER,
    clip_end    INTEGER,
    src_frame   INTEGER,            -- 源视频帧号
    clip_frame  INTEGER,            -- 片段内第几帧(0 起)
    item_name   TEXT,
    text        TEXT NOT NULL,
    deleted_at  TEXT                -- 软删,不物理删
);
CREATE INDEX IF NOT EXISTS idx_hum32_notes_video ON hum32_notes(video_id, clip_start);
"""


def connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")   # 允许边写边读,标注与处理可并行
    con.execute("PRAGMA foreign_keys=ON")
    _ensure_soft_delete(con)
    _ensure_label_status(con)
    _ensure_label_batch(con)
    _ensure_quality_note(con)
    _ensure_growth_technique(con)
    _ensure_landing(con)
    _ensure_label_person(con)     # 要在 _ensure_label_guard 之前:先加列,再装引用这些列的触发器
    _ensure_label_guard(con)      # 要在 _ensure_label_batch 之后:触发器引用 source/batch_id
    return con


def init():
    con = connect()
    with con:
        con.executescript(SCHEMA)
    migrate_columns(con)
    return con


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def file_hash(path, nbytes=8 * 1024 * 1024):
    """内容指纹 = 大小 + 前 8MB 的 MD5。

    为什么不用文件名/路径:本项目实测 189 个文件里 79 个是重复副本,
    而且硬链接会让 realpath 失效(见 项目现状.md 第五节第 8 条)。
    """
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read(nbytes))
    return f"{os.path.getsize(path)}-{h.hexdigest()}"


# ---------------------------------------------------------------- 用户 -----
def _tok_hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_user(con, username, token, role="uploader"):
    with con:
        con.execute("INSERT INTO users(username,role,token_hash,created_at)"
                    " VALUES(?,?,?,?)",
                    (username, role, _tok_hash(token), now()))
    return con.execute("SELECT * FROM users WHERE username=?",
                       (username,)).fetchone()


def user_by_token(con, token):
    if not token:
        return None
    return con.execute("SELECT * FROM users WHERE token_hash=?",
                       (_tok_hash(token),)).fetchone()


def set_role(con, username, role):
    with con:
        con.execute("UPDATE users SET role=? WHERE username=?", (role, username))


# ------------------------------------------------------------ 账号与密码 -----
# 密码**绝不存明文**,也不用裸 SHA-256(那挡不住字典攻击)。
# 用 PBKDF2-HMAC-SHA256 + 每人独立盐 + 高迭代次数 —— 标准库自带,不引依赖。
# 诚实边界:比 bcrypt/argon2 略弱,但对本项目这个量级是站得住的选择;
# 真要开放公网注册,还需要 HTTPS、登录失败限流、令牌轮换(见 项目现状.md)。
PW_ITERS = 200_000


def hash_password(password, salt=None, iters=PW_ITERS):
    salt = salt or secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                            bytes.fromhex(salt), iters).hex()
    return h, salt, iters


def register(con, username, password, role="uploader"):
    """注册新账号。用户名已存在则抛 ValueError。"""
    username = (username or "").strip()
    if len(username) < 2:
        raise ValueError("用户名至少 2 个字符")
    if len(password or "") < 6:
        raise ValueError("密码至少 6 位")
    if con.execute("SELECT 1 FROM users WHERE username=?",
                   (username,)).fetchone():
        raise ValueError("这个用户名已经有人用了")
    h, salt, iters = hash_password(password)
    with con:
        con.execute("INSERT INTO users(username,role,pw_hash,pw_salt,pw_iters,"
                    "created_at) VALUES(?,?,?,?,?,?)",
                    (username, role, h, salt, iters, now()))
    return con.execute("SELECT * FROM users WHERE username=?",
                       (username,)).fetchone()


def verify_password(con, username, password):
    """→ 用户行 或 None。"""
    u = con.execute("SELECT * FROM users WHERE username=?",
                    ((username or "").strip(),)).fetchone()
    if not u or not u["pw_hash"]:
        return None
    h, _s, _i = hash_password(password, u["pw_salt"], u["pw_iters"])
    return u if secrets.compare_digest(h, u["pw_hash"]) else None


def set_password(con, username, password):
    h, salt, iters = hash_password(password)
    with con:
        con.execute("UPDATE users SET pw_hash=?,pw_salt=?,pw_iters=?"
                    " WHERE username=?", (h, salt, iters, username))


# ---------------------------------------------------------------- 会话 -----
SESSION_DAYS = 30


def new_session(con, user_id, days=SESSION_DAYS):
    """→ 明文令牌(只在此刻可见,库里只存哈希)。"""
    token = secrets.token_urlsafe(32)
    exp = time.strftime("%Y-%m-%d %H:%M:%S",
                        time.localtime(time.time() + days * 86400))
    with con:
        con.execute("INSERT INTO sessions(user_id,token_hash,created_at,"
                    "expires_at) VALUES(?,?,?,?)",
                    (user_id, _tok_hash(token), now(), exp))
    return token


def user_by_session(con, token):
    if not token:
        return None
    r = con.execute(
        "SELECT u.* FROM sessions s JOIN users u ON u.id=s.user_id"
        " WHERE s.token_hash=? AND s.expires_at > ?",
        (_tok_hash(token), now())).fetchone()
    return r


def logout(con, token):
    with con:
        con.execute("DELETE FROM sessions WHERE token_hash=?",
                    (_tok_hash(token),))


# ------------------------------------------------------------ 角色申请 -----
def request_role(con, user_id, want_role="annotator", reason=""):
    """提交申请。已有待审的就不重复提交。"""
    old = con.execute("SELECT * FROM role_requests WHERE user_id=?"
                      " AND status='pending'", (user_id,)).fetchone()
    if old:
        return old, False
    with con:
        cur = con.execute("INSERT INTO role_requests(user_id,want_role,reason,"
                          "created_at) VALUES(?,?,?,?)",
                          (user_id, want_role, reason, now()))
    return con.execute("SELECT * FROM role_requests WHERE id=?",
                       (cur.lastrowid,)).fetchone(), True


def pending_requests(con):
    return con.execute(
        "SELECT r.*, u.username, u.role AS cur_role FROM role_requests r"
        " JOIN users u ON u.id=r.user_id WHERE r.status='pending'"
        " ORDER BY r.id").fetchall()


def my_request(con, user_id):
    return con.execute("SELECT * FROM role_requests WHERE user_id=?"
                       " ORDER BY id DESC LIMIT 1", (user_id,)).fetchone()


def decide_request(con, req_id, approve, admin_id, note=""):
    r = con.execute("SELECT * FROM role_requests WHERE id=?",
                    (req_id,)).fetchone()
    if not r or r["status"] != "pending":
        return None
    with con:
        con.execute("UPDATE role_requests SET status=?,decided_at=?,"
                    "decided_by=?,decision_note=? WHERE id=?",
                    ("approved" if approve else "rejected", now(),
                     admin_id, note, req_id))
        if approve:
            con.execute("UPDATE users SET role=? WHERE id=?",
                        (r["want_role"], r["user_id"]))
    return True


def list_users(con):
    return con.execute(
        "SELECT id,username,role,created_at,"
        " (SELECT COUNT(*) FROM labels l WHERE l.labeler_id=users.id"
        "  AND l.deleted_at IS NULL) n_labels"
        " FROM users ORDER BY id").fetchall()


# ---------------------------------------------------------------- 视频 -----
def add_video(con, orig_name, stored_path, uploader_id=None,
              session_key=None, view_hint=None, meta=None, content_hash=None):
    """登记一个上传。内容重复时返回 (已有记录, False)。

    `content_hash`:**只给源文件已经不在盘上的历史素材用**(补导那批,
    见 backend/import_missing_videos.py)。正常上传一律留空、由这里按文件算 ——
    传进来的那种身份不是文件指纹,同一段视频将来真被上传时会是另一行。
    """
    h = content_hash or file_hash(stored_path)
    old = con.execute("SELECT * FROM videos WHERE content_hash=?",
                      (h,)).fetchone()
    if old:
        return old, False
    m = meta or {}
    with con:
        cur = con.execute(
            "INSERT INTO videos(orig_name,stored_path,content_hash,uploader_id,"
            "session_key,view_hint,status,width,height,fps,n_frames,duration,"
            "uploaded_at) VALUES(?,?,?,?,?,?,'pending',?,?,?,?,?,?)",
            (orig_name, stored_path, h, uploader_id, session_key, view_hint,
             m.get("width"), m.get("height"), m.get("fps"),
             m.get("n_frames"), m.get("duration"), now()))
    return con.execute("SELECT * FROM videos WHERE id=?",
                       (cur.lastrowid,)).fetchone(), True


def set_work_dir(con, video_id, path):
    with con:
        con.execute("UPDATE videos SET work_dir=? WHERE id=?", (path, video_id))


def migrate_columns(con):
    """老库补列(SQLite 没有 IF NOT EXISTS COLUMN,只能查了再加)。"""
    cols = {r["name"] for r in con.execute("PRAGMA table_info(videos)")}
    if "work_dir" not in cols:
        with con:
            con.execute("ALTER TABLE videos ADD COLUMN work_dir TEXT")
    info = list(con.execute("PRAGMA table_info(users)"))
    ucols = {r["name"] for r in info}
    for c, t in (("pw_hash", "TEXT"), ("pw_salt", "TEXT"),
                 ("pw_iters", "INTEGER")):
        if c not in ucols:
            with con:
                con.execute(f"ALTER TABLE users ADD COLUMN {c} {t}")
    # 老库把 token_hash 建成了 NOT NULL,而新的密码注册不产生旧式令牌。
    # SQLite 改不了列约束,只能重建表(数据原样搬过去)。
    if any(r["name"] == "token_hash" and r["notnull"] for r in info):
        # 坑:SQLite 的 RENAME TO 会把**别的表里的外键引用**一起改成 users_old,
        # 删掉 users_old 后 sessions/role_requests 的外键就断了
        # (报 "no such table: main.users_old")。
        # legacy_alter_table=ON 让 RENAME 不去动别处的引用。
        con.execute("PRAGMA foreign_keys=OFF")
        con.execute("PRAGMA legacy_alter_table=ON")
        with con:
            con.execute("ALTER TABLE users RENAME TO users_old")
            con.execute("""CREATE TABLE users (
                id INTEGER PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                role TEXT NOT NULL DEFAULT 'uploader',
                token_hash TEXT, pw_hash TEXT, pw_salt TEXT, pw_iters INTEGER,
                created_at TEXT NOT NULL)""")
            con.execute("""INSERT INTO users(id,username,role,token_hash,
                pw_hash,pw_salt,pw_iters,created_at)
                SELECT id,username,role,token_hash,pw_hash,pw_salt,pw_iters,
                       created_at FROM users_old""")
            con.execute("DROP TABLE users_old")
        con.execute("PRAGMA legacy_alter_table=OFF")
        con.execute("PRAGMA foreign_keys=ON")


def set_status(con, video_id, status, reason=None):
    with con:
        con.execute("UPDATE videos SET status=?, reject_reason=?,"
                    " processed_at=? WHERE id=?",
                    (status, reason,
                     now() if status in ("processed", "failed") else None,
                     video_id))


def add_check(con, video_id, name, passed, detail=""):
    with con:
        con.execute("INSERT INTO intake_checks(video_id,name,passed,detail)"
                    " VALUES(?,?,?,?)", (video_id, name, int(bool(passed)),
                                         str(detail)[:500]))


def videos_by_status(con, status):
    return con.execute("SELECT * FROM videos WHERE status=? ORDER BY id",
                       (status,)).fetchall()


# ---------------------------------------------------------------- 标注 -----
# 同一段视频里相差不到这么多秒的两条标注,算**同一拍**。
# 和批量标注"这拍已经标过就跳过"用的是同一个口径(add_labels_batch)。
# 一个人挥拍一个来回至少 0.5 秒以上,0.25 秒内不可能是两拍。
DUP_TOL = 0.25

# 标注出处的四种口径(label_provenance.kind)。整段 = 按文件夹名给整段视频铺的,
# 没有逐拍看过;逐拍 = 有人对着这一拍看过。**规则:同一拍冲突时逐拍优先于整段**
# (用户 2026-09-20 定)。
PROV_WHOLE, PROV_PER_STROKE = "整段", "逐拍"
PROV_PLATFORM, PROV_PLATFORM_BATCH = "平台逐拍", "平台批量"
PROV_UNKNOWN = "来源不明"      # 四张源表里都找不到、又不是平台上标的


def _mark_provenance(con, label_id, kind):
    """在已经打开的事务里记一条出处(平台上新标的)。表是 _ensure_label_guard 建的。"""
    con.execute(
        "INSERT INTO label_provenance(label_id, kind, src_file, src_row, src_note, at)"
        " VALUES(?,?,NULL,NULL,NULL,?)"
        " ON CONFLICT(label_id) DO UPDATE SET kind=excluded.kind, at=excluded.at",
        (label_id, kind, now()))


def add_label(con, video_id, t_sec, labeler_id=None, **kw):
    """存一条标注。→ 新标注的 id。同一拍的旧标注按"以新为准"替换,见 add_label_replacing。"""
    return add_label_replacing(con, video_id, t_sec, labeler_id, **kw)[0]


def add_label_replacing(con, video_id, t_sec, labeler_id=None,
                        track_id=None, track_npz=None, track_box=None, **kw):
    """存一条标注,**同一拍已有的标注以新的为准**。→ (新 id, [被替换的旧 id])

    用户 2026-09-19 定的规矩:"如果有重复的标注以新的为准"。
    以前同一拍能存下任意多条 —— 真库里 #4 的 10.17s 存了 22 条一样的
    (界面卡住看不到保存成功,组员反复点),#19 的 10.0s 两条技术还互相矛盾,
    训练时不知道信哪条。

    旧的**不硬删**:软删(进回收站,能恢复),并记下 superseded_by = 新 id,
    事后能查"这条是被哪条替换的"。和新的写在同一个事务里 ——
    不会出现"新的存上了、旧的没替换"的中间状态。

    批量标注不走这里:批量是"这拍已有标注就跳过"(add_labels_batch),
    人工逐拍的证据不被整段批量冲掉 —— 那样也不会产生重复。
    """
    t = round(float(t_sec), 2)
    with con:
        cur = con.execute(
            "INSERT INTO labels(video_id,t_sec,technique,quality,defect,"
            "nonpose,note,labeler_id,created_at,track_id,track_npz,track_box)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (video_id, t, kw.get("technique"),
             kw.get("quality"), kw.get("defect"), kw.get("nonpose"),
             kw.get("note"), labeler_id, now(), track_id, track_npz, track_box))
        lid = cur.lastrowid
        _mark_provenance(con, lid, PROV_PLATFORM)     # 平台标注台上逐拍标的
        old = [r["id"] for r in con.execute(
            "SELECT id FROM labels WHERE video_id=? AND id<>? AND deleted_at IS NULL"
            " AND ABS(t_sec-?) < ?", (video_id, lid, t, DUP_TOL))]
        for oid in old:
            con.execute("UPDATE labels SET deleted_at=?, deleted_by=?, superseded_by=?"
                        " WHERE id=?", (now(), labeler_id, lid, oid))
    return lid, old


def labels_of(con, video_id):
    return con.execute("SELECT * FROM labels WHERE video_id=? AND deleted_at IS NULL ORDER BY t_sec",
                       (video_id,)).fetchall()


def delete_label(con, label_id, user_id=None):
    with con:
        # 不再硬删。标注是几个月积累的资产,误删要能恢复、也要留下痕迹。
        con.execute("UPDATE labels SET deleted_at=?, deleted_by=?"
                    " WHERE id=?", (now(), user_id, label_id))


# ---------------------------------------------------------------- 占用锁 -----
# 视频级锁:一个工作人员打开某段视频标注时,别人不能同时标。超时自动失效。
LOCK_MINUTES = 30


def _lock_expiry():
    return time.strftime("%Y-%m-%d %H:%M:%S",
                         time.localtime(time.time() + LOCK_MINUTES * 60))


def video_lock(con, video_id):
    """当前这个视频被谁锁着。→ username 或 None。过期锁顺手清掉。

    **清过期锁必须 with con 当场提交。** 以前这里裸 DELETE、不提交,
    /api/meta(每次切视频都调)就留下一个没提交的写事务,攥着整个库的写锁,
    直到连接被回收。下一次切视频的请求等锁等满 30 秒,报 database is locked,
    页面表现为"切几次视频就卡住、加载不出来"(用户 2026-11-02 撞上,
    库副本实测 19 号视频的 /api/meta 卡 32.8 秒后 500)。任务-010 时 WorkBuddy 报过。
    """
    with con:
        con.execute("DELETE FROM label_locks WHERE expires_at < ?", (now(),))
    r = con.execute("SELECT username FROM label_locks WHERE video_id=?",
                    (video_id,)).fetchone()
    return r["username"] if r else None


def lock_video(con, video_id, user_id, username):
    """锁视频。→ (ok, 占用者)。ok=False 表示被别人占着。"""
    with con:
        con.execute("DELETE FROM label_locks WHERE expires_at < ?", (now(),))
        r = con.execute("SELECT user_id, username FROM label_locks WHERE video_id=?",
                        (video_id,)).fetchone()
        if r and r["user_id"] != user_id:
            return False, r["username"]
        con.execute("INSERT OR REPLACE INTO label_locks"
                    " (video_id,user_id,username,locked_at,expires_at)"
                    " VALUES(?,?,?,?,?)",
                    (video_id, user_id, username, now(), _lock_expiry()))
        return True, None


def unlock_video(con, video_id, user_id):
    """释放锁。只能释放自己锁的。"""
    with con:
        con.execute("DELETE FROM label_locks WHERE video_id=? AND user_id=?",
                    (video_id, user_id))


def label_count(con, user_id):
    """这个工作人员的有效标注总数(奖励兑换用)。软删的不算。"""
    return con.execute(
        "SELECT COUNT(*) c FROM labels WHERE labeler_id=? AND deleted_at IS NULL",
        (user_id,)).fetchone()["c"]


# ------------------------------------------------------------ 训练触发 -----
def _ensure_label_status(con):
    """视频的标注状态:'' / 'done'(标完了) / 'void'(作废)。

    和 `status`(处理流水线状态)分开:那个说的是"骨架跑没跑",
    这个说的是"人标没标完"。混在一个字段里迟早出乱子。
    """
    cols = [r["name"] for r in con.execute("PRAGMA table_info(videos)")]
    with con:
        if "label_status" not in cols:
            con.execute("ALTER TABLE videos ADD COLUMN label_status TEXT DEFAULT ''")
        if "label_note" not in cols:
            con.execute("ALTER TABLE videos ADD COLUMN label_note TEXT")
        # 这段视频自动检出多少拍 —— 用来算「标了 N/M 拍」。
        # **不在列表接口里现算**:那要为每个视频读一遍 angles.csv,
        # 一百多个视频就是一百多次磁盘读,列表会卡住。分析完存一次就够。
        if "n_strokes" not in cols:
            con.execute("ALTER TABLE videos ADD COLUMN n_strokes INTEGER")


def _ensure_label_batch(con):
    """批量标注的来源标记。

    **为什么要记这个**:批量标注是"看了整段、认为里面都是同一个动作",
    人工逐拍标注是"每一拍都看过"。两者的证据强度不一样。

      - `source`:'manual' 逐拍 / 'batch' 整段展开
      - `batch_id`:同一次批量操作共用一个 id

    有了这两列才能:①一次误操作整批撤销(一次能造出几十条错标注);
    ②将来发现批量标注拖累模型时**单独降权或剔除**,而不是全部推倒;
    ③事后追查是谁哪一批标的。
    """
    cols = [r["name"] for r in con.execute("PRAGMA table_info(labels)")]
    with con:
        if "source" not in cols:
            con.execute("ALTER TABLE labels ADD COLUMN source TEXT DEFAULT 'manual'")
        if "batch_id" not in cols:
            con.execute("ALTER TABLE labels ADD COLUMN batch_id TEXT")
        con.execute("CREATE INDEX IF NOT EXISTS idx_labels_batch"
                    " ON labels(batch_id)")


def add_labels_batch(con, video_id, times, labeler_id=None,
                     track_id=None, track_npz=None, track_box=None, **kw):
    """把一段区间内的多拍一次性标成同一个技术。→ (batch_id, 写入数, 跳过数)

    **区间里已经有标注的拍会跳过,不覆盖。** 人工逐拍标注是更强的证据,
    不能被一次批量操作冲掉 —— 这条是硬规则,不给开关。
    """
    import uuid
    bid = uuid.uuid4().hex[:12]
    have = [r["t_sec"] for r in labels_of(con, video_id)]
    n_add = n_skip = 0
    with con:
        for t in times:
            t = round(float(t), 2)
            if any(abs(t - h) < DUP_TOL for h in have):
                n_skip += 1
                continue
            con.execute(
                "INSERT INTO labels(video_id,t_sec,technique,quality,defect,"
                "nonpose,note,labeler_id,created_at,source,batch_id,"
                "track_id,track_npz,track_box)"
                " VALUES(?,?,?,?,?,?,?,?,?,'batch',?,?,?,?)",
                (video_id, t, kw.get("technique"), kw.get("quality"),
                 kw.get("defect"), kw.get("nonpose"), kw.get("note"),
                 labeler_id, now(), bid, track_id, track_npz, track_box))
            _mark_provenance(con, con.execute("SELECT last_insert_rowid()").fetchone()[0],
                             PROV_PLATFORM_BATCH)    # 平台上整段批量标的
            have.append(t)
            n_add += 1
    return bid, n_add, n_skip


def delete_batch(con, batch_id, user_id=None):
    """整批撤销(软删除)。→ 撤掉几条"""
    with con:
        cur = con.execute(
            "UPDATE labels SET deleted_at=?, deleted_by=?"
            " WHERE batch_id=? AND deleted_at IS NULL",
            (now(), user_id, batch_id))
    return cur.rowcount


def _ensure_quality_note(con):
    """盘点判据的结论落库,供界面显示。

    `audit_queue` 原来只把结论打印出来,跑完就没了 —— 标注者在界面上
    看不到"这个视频可能是讲解片"。而**批量标注一次能造出几十条标注**,
    在动手前多看一眼比事后清理省事得多。

    存的是**提示不是判定**:门槛附近的判据准确率只有 50%
    (人工复核 8 个,4 个是误判),所以界面上必须写明"仅供参考"。
    """
    cols = [r["name"] for r in con.execute("PRAGMA table_info(videos)")]
    with con:
        if "quality_note" not in cols:
            con.execute("ALTER TABLE videos ADD COLUMN quality_note TEXT")
        if "quality_at" not in cols:
            con.execute("ALTER TABLE videos ADD COLUMN quality_at TEXT")


def set_quality_note(con, video_id, note):
    """写入素材质量提示。空串表示"查过了,没问题"。"""
    with con:
        con.execute("UPDATE videos SET quality_note=?, quality_at=? WHERE id=?",
                    (note or "", now(), video_id))


def set_n_strokes(con, video_id, n):
    """记下自动检出的挥拍数。分析完成时写一次。"""
    with con:
        con.execute("UPDATE videos SET n_strokes=? WHERE id=?", (int(n), video_id))


def set_label_status(con, video_id, status, note="", user_id=None):
    """status: '' / 'done' / 'void'。作废时最好写明原因。

    **「标完了」只能由人点上、由人撤回**(用户 2026-09-19 定的规矩):
    视频是否标好了,只看组员有没有按「这个视频标完了」,
    平台怎么改、判据怎么变、标注标准怎么更新,都不能让它回到未标注列表。

    - 进出 done 都先往 label_done_log 追加一行(谁、什么时候、做了什么),
      再改 label_status。记录表只增不改不删,库里的触发器兜着
      (见 _ensure_label_guard),绕过这个函数直接 UPDATE 会被库拒绝。
    - user_id 为空(自动脚本,比如 analysis/audit_queue.py 的自动作废)
      碰到 done 的视频**直接报错**,不静默跳过 —— 调用方要自己先筛掉。
    """
    if status not in ("", "done", "void"):
        raise ValueError("状态只能是 ''/done/void")
    with con:
        r = con.execute("SELECT label_status FROM videos WHERE id=?",
                        (video_id,)).fetchone()
        old = (r["label_status"] if r else "") or ""
        if (old == "done") != (status == "done"):
            if user_id is None:
                raise PermissionError(
                    "视频 %s 的「标完了」只能由人来点或撤回,自动程序不许改" % video_id)
            con.execute(
                "INSERT INTO label_done_log(video_id, action, user_id, at, note)"
                " VALUES(?,?,?,?,?)",
                (video_id, "done" if status == "done" else "undone", user_id, now(),
                 "" if status == "done" else ("改成" + (status or "待标"))))
        con.execute("UPDATE videos SET label_status=?, label_note=? WHERE id=?",
                    (status, note or "", video_id))


def save_growth(con, video_id, uploader_id, week, m):
    """存一个视频的成长指标。m 是 growth_metrics.video_metrics() 的返回。

    **指标算不出来时不要调这个函数**(video_metrics 返回 None 就跳过) ——
    写一行全 NULL 进去,聚合时会被当成"有这个视频但表现为空",
    n 被撑大而均值不变,可信度就被高估了。宁可这个视频不在记录里。
    """
    import time
    if not m:
        return False
    with con:
        con.execute(
            "INSERT OR REPLACE INTO growth_metrics"
            " (video_id, uploader_id, week, swings_per_min, wrist_speed_med,"
            "  wrist_speed_p90, hip_speed_med, rhythm_cv, elbow_rom,"
            "  n_swings, dur_s, computed_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (video_id, uploader_id, week, m.get("swings_per_min"),
             m.get("wrist_speed_med"), m.get("wrist_speed_p90"),
             m.get("hip_speed_med"), m.get("rhythm_cv"), m.get("elbow_rom"),
             m.get("_n_swings"), m.get("_dur_s"),
             time.strftime("%Y-%m-%d %H:%M:%S")))
    return True


def growth_rows(con, uploader_id):
    """某个用户的全部逐视频指标,按周排序。→ [sqlite3.Row]"""
    return con.execute(
        "SELECT g.*, v.orig_name, v.uploaded_at FROM growth_metrics g"
        " JOIN videos v ON v.id = g.video_id"
        " WHERE g.uploader_id = ? ORDER BY g.week, v.uploaded_at",
        (uploader_id,)).fetchall()

TECH_COLS = ("wrist_speed_med", "elbow_rom", "recover_s",
             "contact_spread", "repeat_sim", "rhythm_cv")


def clear_growth(con, video_id):
    """这段视频不计入成长记录(按上传者选的人算不出指标时用,见 self_pick.save_growth)。
    成长记录是从骨架算出来的,随时能重算,删掉不丢任何人的成果。"""
    with con:
        con.execute("DELETE FROM growth_metrics WHERE video_id=?", (video_id,))
        con.execute("DELETE FROM growth_technique WHERE video_id=?", (video_id,))


def save_growth_tech(con, video_id, uploader_id, week, techs):
    """存一个视频的分技术评价。techs 是 growth_metrics.by_technique 的返回。

    **先删后插**:重算时这个视频的技术构成可能变了(模型换代、有人补了
    人工标注),留着旧行会让"这个用户练过哪些技术"里混进已经不成立的条目。
    """
    import time
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    with con:
        con.execute("DELETE FROM growth_technique WHERE video_id=?", (video_id,))
        for slug, d in (techs or {}).items():
            f = d.get("_form") or {}
            con.execute(
                "INSERT INTO growth_technique"
                " (video_id, technique, uploader_id, week, source, conf_mean,"
                "  n_strokes, wrist_speed_med, elbow_rom, recover_s,"
                "  contact_spread, repeat_sim, rhythm_cv, form_sd, form_dev,"
                "  form_tol, form_note, computed_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (video_id, slug, uploader_id, week, d.get("_source"),
                 d.get("_conf"), d.get("_n"),
                 *[d.get(k) for k in TECH_COLS],
                 d.get("_form_sd"), f.get("dev"), f.get("tol"),
                 f.get("reason"), now))
    return len(techs or {})


def growth_tech_rows(con, uploader_id):
    """某个用户的全部分技术行,按周排序。→ [sqlite3.Row]"""
    return con.execute(
        "SELECT t.*, v.uploaded_at FROM growth_technique t"
        " JOIN videos v ON v.id = t.video_id"
        " WHERE t.uploader_id = ? ORDER BY t.week, v.uploaded_at",
        (uploader_id,)).fetchall()


def _ensure_landing(con):
    """老库没有这两张表 —— SCHEMA 只在 init() 跑,已建好的库不会补。"""
    con.execute("""CREATE TABLE IF NOT EXISTS table_calib (
        session_key TEXT PRIMARY KEY, corners TEXT NOT NULL,
        flip INTEGER DEFAULT 0, center_score REAL, src TEXT,
        ref_video_id INTEGER, by_user INTEGER, at TEXT, note TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS landings (
        video_id INTEGER NOT NULL, frame INTEGER NOT NULL, t_sec REAL,
        x_m REAL, y_m REAL, half TEXT, zone TEXT, computed_at TEXT,
        PRIMARY KEY (video_id, frame))""")
    con.execute("CREATE INDEX IF NOT EXISTS idx_landing_video"
                " ON landings(video_id)")
    # 标不了的场次:画面里没有球台、台角被人挡住、或者球台没拍全。
    # 用户 2026-11-02 定:这几种他都点「标不了」—— 意思是**这个场次不能用球台定尺度**,
    # 不等于"画面里真没有台"。3D 对齐、落点要据此跳过这些场次。
    con.execute("""CREATE TABLE IF NOT EXISTS table_unusable (
        session_key TEXT PRIMARY KEY, reason TEXT NOT NULL,
        by_user INTEGER, at TEXT)""")
    # 点角时看的是哪一张画面(用户 2026-11-03 同意加):
    #   ref_t = NULL  → 合成背景帧(25 帧中位数,人被抹掉)
    #   ref_t = 秒数  → 参考视频里这一秒的真实画面(标定页「换下一张画面」的备用帧)
    # 镜头会动的场次,四个角只对这一刻有效;以前没记,8 个动镜头场次里 7 个是在备用帧上点的,
    # 事后分不清是哪一刻。老行没有这一列的值 = 不知道(不是"背景帧")。
    cols = {r[1] for r in con.execute("PRAGMA table_info(table_calib)").fetchall()}
    if "ref_t" not in cols:
        con.execute("ALTER TABLE table_calib ADD COLUMN ref_t REAL")
    if "ref_view" not in cols:
        con.execute("ALTER TABLE table_calib ADD COLUMN ref_view TEXT")


def save_calib(con, session_key, corners, flip, center_score, src,
               ref_video_id, by_user, note="", ref_t=None, ref_view=None):
    """存/更新一个场次的球台标定。→ True

    src 只有 'human' 会被 landing 计算采纳,'auto' 仅作提议留档。
    ref_t / ref_view:点角时看的画面(见 _ensure_landing 里的说明);不传 = 不知道。
    """
    import json as _json
    import time
    with con:
        con.execute(
            "INSERT OR REPLACE INTO table_calib"
            " (session_key, corners, flip, center_score, src, ref_video_id,"
            "  by_user, at, note, ref_t, ref_view) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (session_key, _json.dumps([[float(x), float(y)] for x, y in corners]),
             1 if flip else 0,
             None if center_score is None else float(center_score),
             src, ref_video_id, by_user,
             time.strftime("%Y-%m-%d %H:%M:%S"), note or "",
             None if ref_t is None else float(ref_t), ref_view))
    return True


def get_calib(con, session_key):
    """→ dict 或 None。corners 已经解析成 [[x,y],...]。"""
    import json as _json
    r = con.execute("SELECT * FROM table_calib WHERE session_key=?",
                    (session_key,)).fetchone()
    if not r:
        return None
    d = dict(r)
    try:
        d["corners"] = _json.loads(d["corners"])
    except Exception:
        return None
    return d


def clear_calib(con, session_key):
    """删掉一个场次的标定。点错了要能重来 —— 不能重来的话人不敢点。"""
    with con:
        con.execute("DELETE FROM table_calib WHERE session_key=?", (session_key,))
    return True


# 「标不了」的三种原因。存中文原话,查库的人一眼看得懂
UNUSABLE_REASONS = ("没有球台", "台角被挡", "没拍全")


def set_unusable(con, session_key, reason, by_user):
    """把一个场次记成标不了(重复记以新的为准)。→ True"""
    import time
    with con:
        con.execute(
            "INSERT OR REPLACE INTO table_unusable (session_key, reason, by_user, at)"
            " VALUES (?,?,?,?)",
            (session_key, reason, by_user, time.strftime("%Y-%m-%d %H:%M:%S")))
    return True


def clear_unusable(con, session_key):
    """标错了,撤掉「标不了」。只是个记号,撤掉不影响视频和标注。"""
    with con:
        con.execute("DELETE FROM table_unusable WHERE session_key=?", (session_key,))
    return True


def all_unusable(con):
    """→ {场次: {reason, by_user, at}}"""
    return {r["session_key"]: {"reason": r["reason"], "by_user": r["by_user"],
                               "at": r["at"]}
            for r in con.execute("SELECT * FROM table_unusable").fetchall()}


def save_landings(con, video_id, rows):
    """存一个视频的全部落点(先删后插)。rows: [{frame,t,X,Y,half,zone}]

    **算不出落点时不要调它写零行。** 没有行 = 没测出来;
    写一行 (0,0) 会被当成"落在球台角上",而且事后分不出是哪种。
    """
    import time
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    with con:
        con.execute("DELETE FROM landings WHERE video_id=?", (video_id,))
        for L in rows or []:
            con.execute(
                "INSERT OR REPLACE INTO landings"
                " (video_id, frame, t_sec, x_m, y_m, half, zone, computed_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (video_id, int(L["frame"]), float(L.get("t") or 0),
                 float(L["X"]), float(L["Y"]), L.get("half"), L.get("zone"), now))
    return len(rows or [])


def landings_of(con, video_id):
    return con.execute("SELECT * FROM landings WHERE video_id=? ORDER BY frame",
                       (video_id,)).fetchall()


def _ensure_growth_technique(con):
    """老库没有这张表 —— SCHEMA 只在 init() 跑,已经建好的库不会补。

    这个项目已经因为"新表只加进 SCHEMA、没写迁移"栽过:代码里查得好好的,
    到了用户那台机器上直接 no such table。凡是新表都要在这里补一句。
    """
    con.execute("""CREATE TABLE IF NOT EXISTS growth_technique (
        video_id INTEGER NOT NULL REFERENCES videos(id),
        technique TEXT NOT NULL,
        uploader_id INTEGER REFERENCES users(id),
        week TEXT NOT NULL,
        source TEXT, conf_mean REAL, n_strokes INTEGER,
        wrist_speed_med REAL, elbow_rom REAL, recover_s REAL,
        contact_spread REAL, repeat_sim REAL, rhythm_cv REAL,
        form_sd REAL, form_dev REAL, form_tol REAL, form_note TEXT,
        computed_at TEXT,
        PRIMARY KEY (video_id, technique))""")
    con.execute("CREATE INDEX IF NOT EXISTS idx_gtech_user"
                " ON growth_technique(uploader_id, week)")


def _ensure_soft_delete(con):
    """给 labels 加软删除列。标注是本项目最贵的资产 ——
    几个月积累的东西不该被一次点击永久抹掉。
    """
    cols = [r["name"] for r in con.execute("PRAGMA table_info(labels)")]
    with con:
        if "deleted_at" not in cols:
            con.execute("ALTER TABLE labels ADD COLUMN deleted_at TEXT")
        if "deleted_by" not in cols:
            con.execute("ALTER TABLE labels ADD COLUMN deleted_by INTEGER")


# ---------------------------------------------------- 组员标注成果保护 -----
# 用户 2026-09-19 定的硬规矩(组员已经在真库上标注):
#   1. 平台怎么优化,都不能删掉组员的成果、不能让标好的东西变成空白
#   2. 重复标注以新的为准(add_label_replacing)
#   3. 按过「标完了」的视频永久记在表里,平台和标准怎么变都不回未标注列表
#
# **规矩写在库里(触发器),不靠代码自觉。** 代码会被别的会话改、
# 脚本会被临时写 —— 这个项目已经出过"清理测试数据时一刀切删掉 50 条
# 真实标注"。触发器挡在最底层:谁绕过 db.py 直接写 SQL,库也会拒绝。
#
# 允许的:新增标注、软删(deleted_at)、恢复、被新标注替换(superseded_by)。
# 不允许的:硬删标注、改写已存标注的内容、删有标注的视频、
#          改删「标完了」记录、不留记录就把视频移进/移出「标完了」。
_GUARDS = {
    "guard_labels_no_delete": """
        CREATE TRIGGER IF NOT EXISTS guard_labels_no_delete BEFORE DELETE ON labels
        BEGIN SELECT RAISE(ABORT,
          '标注不许硬删:用 db.delete_label 软删(deleted_at),误删才能恢复'); END""",
    # 改标注 = 存一条新的(以新为准会把旧的替换掉、旧的进回收站),不是原地改。
    # 原地改的话,改之前是什么就永远查不到了。
    "guard_labels_frozen": """
        CREATE TRIGGER IF NOT EXISTS guard_labels_frozen BEFORE UPDATE ON labels
        WHEN OLD.video_id IS NOT NEW.video_id OR OLD.t_sec IS NOT NEW.t_sec
          OR OLD.technique IS NOT NEW.technique OR OLD.quality IS NOT NEW.quality
          OR OLD.defect IS NOT NEW.defect OR OLD.nonpose IS NOT NEW.nonpose
          OR OLD.note IS NOT NEW.note OR OLD.labeler_id IS NOT NEW.labeler_id
          OR OLD.created_at IS NOT NEW.created_at OR OLD.source IS NOT NEW.source
          OR OLD.batch_id IS NOT NEW.batch_id
        BEGIN SELECT RAISE(ABORT,
          '已存的标注内容不许改写:要改就存一条新的,以新为准会替换旧的'); END""",
    # "标的是谁"三列和上面的内容列是同一套冻住规矩:要改人,在同一时刻重新存一条。
    "guard_labels_track_frozen": """
        CREATE TRIGGER IF NOT EXISTS guard_labels_track_frozen
        BEFORE UPDATE OF track_id, track_npz, track_box ON labels
        WHEN OLD.track_id IS NOT NEW.track_id
          OR OLD.track_npz IS NOT NEW.track_npz
          OR OLD.track_box IS NOT NEW.track_box
        BEGIN SELECT RAISE(ABORT,
          '标注记的是哪个人不能改:要改人,在同一时刻重新存一条(旧的进回收站)'); END""",
    "guard_videos_keep_labeled": """
        CREATE TRIGGER IF NOT EXISTS guard_videos_keep_labeled BEFORE DELETE ON videos
        WHEN EXISTS (SELECT 1 FROM labels WHERE video_id=OLD.id)
        BEGIN SELECT RAISE(ABORT, '这个视频上有标注,不许删'); END""",
    "guard_done_log_no_update": """
        CREATE TRIGGER IF NOT EXISTS guard_done_log_no_update
        BEFORE UPDATE ON label_done_log
        BEGIN SELECT RAISE(ABORT, '「标完了」记录只增不改'); END""",
    "guard_done_log_no_delete": """
        CREATE TRIGGER IF NOT EXISTS guard_done_log_no_delete
        BEFORE DELETE ON label_done_log
        BEGIN SELECT RAISE(ABORT, '「标完了」记录只增不删'); END""",
    "guard_done_enter": """
        CREATE TRIGGER IF NOT EXISTS guard_done_enter
        BEFORE UPDATE OF label_status ON videos
        WHEN NEW.label_status = 'done' AND OLD.label_status IS NOT 'done'
         AND COALESCE((SELECT action FROM label_done_log WHERE video_id=NEW.id
                       ORDER BY id DESC LIMIT 1), '') <> 'done'
        BEGIN SELECT RAISE(ABORT,
          '「标完了」要先记进 label_done_log:用 db.set_label_status'); END""",
    # 选人的两份记录也只增不删:"工作人员之前的选择能恢复"、"上传者每次选
    # '这是我'都留记录"(任务 6),删了改了就恢复不了、也追溯不了。
    "guard_subject_log_no_update": """
        CREATE TRIGGER IF NOT EXISTS guard_subject_log_no_update
        BEFORE UPDATE ON subject_log
        BEGIN SELECT RAISE(ABORT, '选人记录只增不改'); END""",
    "guard_subject_log_no_delete": """
        CREATE TRIGGER IF NOT EXISTS guard_subject_log_no_delete
        BEFORE DELETE ON subject_log
        BEGIN SELECT RAISE(ABORT, '选人记录只增不删'); END""",
    # 标注的出处(来自哪张表哪一行 / 整段还是逐拍)只增不删:迁移时把这个丢了一次,
    # 库里就再也分不出"文件夹名整段铺的"和"逐拍看过的",整段标注会被当成逐拍用。
    "guard_provenance_no_delete": """
        CREATE TRIGGER IF NOT EXISTS guard_provenance_no_delete
        BEFORE DELETE ON label_provenance
        BEGIN SELECT RAISE(ABORT, '标注出处只增不删'); END""",
    "guard_self_pick_no_update": """
        CREATE TRIGGER IF NOT EXISTS guard_self_pick_no_update
        BEFORE UPDATE ON self_pick_log
        BEGIN SELECT RAISE(ABORT, '「这是我」记录只增不改'); END""",
    "guard_self_pick_no_delete": """
        CREATE TRIGGER IF NOT EXISTS guard_self_pick_no_delete
        BEFORE DELETE ON self_pick_log
        BEGIN SELECT RAISE(ABORT, '「这是我」记录只增不删'); END""",
    "guard_done_leave": """
        CREATE TRIGGER IF NOT EXISTS guard_done_leave
        BEFORE UPDATE OF label_status ON videos
        WHEN OLD.label_status = 'done' AND NEW.label_status IS NOT 'done'
         AND COALESCE((SELECT action FROM label_done_log WHERE video_id=OLD.id
                       ORDER BY id DESC LIMIT 1), '') <> 'undone'
        BEGIN SELECT RAISE(ABORT,
          '标完了的视频只能由组员自己撤回(db.set_label_status 带 user_id),自动程序和脚本不许改');
        END""",
}


def _ensure_label_person(con):
    """给 labels 加"标的是谁"三列、me_jobs 加 why 列。要放在 _ensure_label_guard 之前:
    guard_labels_track_frozen 引用这三列,列不齐就装,labels 上每个 UPDATE 都会报
    no such column(软删、恢复、替换全失效)。只在列缺时 ALTER,不碰已存的行。
    """
    tabs = {r["name"] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    if "labels" not in tabs:
        return                       # 全新的库:init() 建完表后下次再装
    cols = [r["name"] for r in con.execute("PRAGMA table_info(labels)")]
    with con:
        if "track_id" not in cols:
            con.execute("ALTER TABLE labels ADD COLUMN track_id INTEGER")
        if "track_npz" not in cols:
            con.execute("ALTER TABLE labels ADD COLUMN track_npz TEXT")
        if "track_box" not in cols:
            con.execute("ALTER TABLE labels ADD COLUMN track_box TEXT")
        # me_jobs 的 why:NULL 或 'self'(上传者"这是我")/ 'label'(标注要用)。
        # me_jobs 表是 _ensure_label_guard 建的,老库里可能已经有。
        if "me_jobs" in tabs:
            mcols = [r["name"] for r in con.execute("PRAGMA table_info(me_jobs)")]
            if "why" not in mcols:
                con.execute("ALTER TABLE me_jobs ADD COLUMN why TEXT")


def _ensure_label_guard(con):
    """建「标完了」记录表、替换关系列,并装上 _GUARDS 里的触发器。

    每次 connect 都会走到(server 每个请求都 connect)。所以先查已有的,
    齐了就直接返回,不重复建。表被重建(DROP 再建)时触发器会跟着没掉,
    下一次 connect 会自动补回来。
    """
    tabs = {r["name"] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    if "labels" not in tabs or "videos" not in tabs:
        return                       # 全新的库:init() 建完表后下次再装
    have = {r["name"] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='trigger'")}
    cols = [r["name"] for r in con.execute("PRAGMA table_info(labels)")]
    if ({"label_done_log", "subject_log", "self_pick_log", "me_jobs",
         "label_provenance"} <= tabs
            and "superseded_by" in cols and "deleted_reason" in cols
            and set(_GUARDS) <= have):
        return
    with con:
        if "superseded_by" not in cols:
            # 被哪条新标注替换掉的(以新为准)。和人手删的区分开:
            # 人手删的 superseded_by 为空。
            con.execute("ALTER TABLE labels ADD COLUMN superseded_by INTEGER")
        if "deleted_reason" not in cols:
            # 不是在标注台上点删、也不是被替换,而是按决定成批清理的,写明为什么。
            # 例:2026-09-19 用户定的 #31 连点残留清理。不填 superseded_by ——
            # 那些不是被哪条替换的,是本来就不该存在;填了会被误读成去重。
            con.execute("ALTER TABLE labels ADD COLUMN deleted_reason TEXT")
        # 「标完了」的永久记录。一行一次操作,只增不改不删。
        # 视频现在是不是标完了 = 这个视频最后一行的 action。
        con.execute("""CREATE TABLE IF NOT EXISTS label_done_log (
            id        INTEGER PRIMARY KEY,
            video_id  INTEGER NOT NULL REFERENCES videos(id),
            action    TEXT NOT NULL CHECK(action IN ('done','undone')),
            user_id   INTEGER NOT NULL REFERENCES users(id),
            at        TEXT NOT NULL,
            note      TEXT)""")
        con.execute("CREATE INDEX IF NOT EXISTS idx_done_log_video"
                    " ON label_done_log(video_id, id)")
        # 工作人员"分析哪几个人"的每一次提交(整份快照,json)。subjects 表
        # 只是"当前这份";以前改一次就 DELETE 掉上一份,之前的选择找不回来。
        con.execute("""CREATE TABLE IF NOT EXISTS subject_log (
            id        INTEGER PRIMARY KEY,
            video_id  INTEGER NOT NULL REFERENCES videos(id),
            picks     TEXT NOT NULL,
            user_id   INTEGER REFERENCES users(id),
            at        TEXT NOT NULL,
            note      TEXT)""")
        con.execute("CREATE INDEX IF NOT EXISTS idx_subject_log_video"
                    " ON subject_log(video_id, id)")
        # 上传者回答"我是哪一个"。和工作人员的选人**分开存**:工作人员在对打
        # 视频里可能两个人都勾,上传者只回答自己是哪个。当前的"我" = 最后一行,
        # track_id 为空表示撤销了。overlap = 这条轨迹和系统自动挑的单人骨架
        # 重合的比例(>=0.9 就是同一个人,不用重跑)。
        con.execute("""CREATE TABLE IF NOT EXISTS self_pick_log (
            id        INTEGER PRIMARY KEY,
            video_id  INTEGER NOT NULL REFERENCES videos(id),
            track_id  INTEGER,
            user_id   INTEGER NOT NULL REFERENCES users(id),
            at        TEXT NOT NULL,
            overlap   REAL,
            note      TEXT)""")
        con.execute("CREATE INDEX IF NOT EXISTS idx_self_pick_video"
                    " ON self_pick_log(video_id, id)")
        # 按"我"那条轨迹逐帧重跑单人骨架的任务。一条 (视频, 轨迹) 只跑一次:
        # 结果存在 work_dir/me/<轨迹>/,来回切换直接用,不再占 GPU。
        con.execute("""CREATE TABLE IF NOT EXISTS me_jobs (
            id          INTEGER PRIMARY KEY,
            video_id    INTEGER NOT NULL REFERENCES videos(id),
            track_id    INTEGER NOT NULL,
            status      TEXT NOT NULL,        -- queued / running / done / failed
            created_at  TEXT NOT NULL,
            started_at  TEXT,
            finished_at TEXT,
            note        TEXT,
            why         TEXT)""")
        con.execute("CREATE INDEX IF NOT EXISTS idx_me_jobs_status ON me_jobs(status)")
        # 每条标注的出处:来自哪张表的哪一行,技术是"文件夹名整段铺的"还是"逐拍看过的"。
        # **按 label id 挂在旁边,不改 labels 的行**(标注内容是冻住的)。
        # 为什么非要有:2026-08-31 迁移时,打分表 489 行里 488 行的备注
        # "文件夹名整段标注(未逐拍复核)"被统一改写成"迁移自历史标注",
        # 库里从此分不出哪条是整段铺的 —— 整段标注会被当成逐拍标注喂给模型。
        con.execute("""CREATE TABLE IF NOT EXISTS label_provenance (
            label_id  INTEGER PRIMARY KEY REFERENCES labels(id),
            kind      TEXT NOT NULL,     -- 整段 / 逐拍 / 平台逐拍 / 平台批量
            src_file  TEXT,              -- 来自哪张表;平台上标的为空
            src_row   INTEGER,           -- 那张表的第几行(数据行,1 起)
            src_note  TEXT,              -- 原表备注原话
            at        TEXT NOT NULL)""")
        for name, sql in _GUARDS.items():
            if name not in have:
                if name == "guard_labels_track_frozen" and not (
                        "track_id" in cols and "track_npz" in cols
                        and "track_box" in cols):
                    continue    # 三列还没加上,装了这个触发器 labels 上每个 UPDATE 都会 no such column
                con.execute(sql)


# 备份放在库文件旁边的 backups/ 里。测试库副本的备份也就落在测试目录,
# 不会和真库的混在一起。
BACKUP_DIR = os.environ.get("PINGPONG_BACKUPS",
                            os.path.join(os.path.dirname(DB_PATH), "backups"))
AUTO_KEEP = 96          # 自动备份留最近 96 份(半小时一份 = 两天);其余的永久留


def backup(reason="手动"):
    """把整个库在线备份成一个独立文件。→ 备份文件路径。

    用 SQLite 自带的 backup:组员边标边备份也是一致的快照(WAL 下直接拷文件
    可能拷到写了一半的状态)。备份转成普通单文件,不带 -wal/-shm,拿走就能用。
    reason='auto' 的按 AUTO_KEEP 轮换;启动、迁移前、手动的永久保留。
    """
    import re
    os.makedirs(BACKUP_DIR, exist_ok=True)
    tag = re.sub(r'[\\/:*?"<>|\s]+', "_", reason)
    dst = os.path.join(BACKUP_DIR, "pingpong_%s_%s.db"
                       % (time.strftime("%Y%m%d_%H%M%S"), tag))
    src = sqlite3.connect(DB_PATH, timeout=30)
    try:
        out = sqlite3.connect(dst)
        try:
            src.backup(out)
            out.execute("PRAGMA journal_mode=DELETE")
        finally:
            out.close()
    finally:
        src.close()
    if reason == "auto":
        autos = sorted(f for f in os.listdir(BACKUP_DIR) if f.endswith("_auto.db"))
        for f in autos[:-AUTO_KEEP]:
            os.remove(os.path.join(BACKUP_DIR, f))
    return dst


def suspect_labels(con):
    """找出时间戳超出视频时长的标注 —— 这类几乎肯定是错配。

    实测查出一条:`ball_trajectory__side__003` 这个名字在磁盘上有**两个不同长度**
    的版本(28.3s 和 113.0s),迁移时按文件名匹配,把 113s 那版上的标注
    挂到了 28.3s 这版上,于是出现"31.0 秒的标注,视频只有 28.3 秒"。
    这条标注指向的动作根本不在当前视频里,拿去训练就是污染。
    """
    out = []
    for r in con.execute(
            "SELECT l.id, l.video_id, l.t_sec, l.technique, v.orig_name,"
            " v.duration FROM labels l JOIN videos v ON v.id=l.video_id"
            " WHERE l.deleted_at IS NULL AND v.duration IS NOT NULL"
            "   AND l.t_sec > v.duration + 0.5"):
        out.append(dict(r))
    return out


# `soft_delete_label` 已删:它和上面的 `delete_label` 是同一件事
# (都是 UPDATE deleted_at)。我加它的时候没注意 delete_label 本来就是软删,
# 结果两份实现并存 —— 以后改一个忘另一个必出事。
def restore_label(con, label_id, user_id=None):
    """从回收站恢复一条。→ [被它替换掉的标注 id]

    恢复也是组员**最新的决定**,所以同样以新为准:这一拍如果已经有别的
    生效标注(比如恢复的正是被新标注替换掉的那条),那条改由恢复的这条替换。
    不然同一拍又会有两条生效,训练时不知道信哪条。
    """
    with con:
        r = con.execute("SELECT video_id, t_sec FROM labels WHERE id=?",
                        (label_id,)).fetchone()
        con.execute("UPDATE labels SET deleted_at=NULL, deleted_by=NULL,"
                    " superseded_by=NULL, deleted_reason=NULL WHERE id=?", (label_id,))
        if not r:
            return []
        old = [x["id"] for x in con.execute(
            "SELECT id FROM labels WHERE video_id=? AND id<>? AND deleted_at IS NULL"
            " AND ABS(t_sec-?) < ?", (r["video_id"], label_id, r["t_sec"], DUP_TOL))]
        for oid in old:
            con.execute("UPDATE labels SET deleted_at=?, deleted_by=?, superseded_by=?"
                        " WHERE id=?", (now(), user_id, label_id, oid))
    return old


def set_subjects(con, video_id, picks, user_id=None):
    """记录这个视频里该分析哪些人。→ 选中人数。详见 set_subjects_logged。"""
    return set_subjects_logged(con, video_id, picks, user_id)[0]


def set_subjects_logged(con, video_id, picks, user_id=None, note=""):
    """记录该分析哪些人,并把这一次整份记进 subject_log。
    → (选中人数, 这次排除掉的上传者本人轨迹 或 None)

    picks = [{track_id, chosen, racket_hand, facing, note}]

    subjects 表仍是整体替换(标注者取消勾选的人要真的变成"明确排除"),
    但**替换前这一份先进 subject_log**(只增不删)—— 以前 DELETE 了就找不回来,
    和"不丢组员成果"的规矩冲突(任务 6)。恢复见 restore_subjects。

    **冲突以工作人员为准**(用户 2026-09-19 定)。工作人员的选择原样存,一个都不改;
    上传者说"我是 N 号"而这里把 N 号排除了的,上传者的"我"随之不生效
    (见 self_pick.state 的 blocked)。第二个返回值告诉调用方这件事,好跟用户说清楚。
    任务 6 原来是反过来"以本人为准、把 N 号改回要分析",已推翻。
    """
    import json
    picks = [dict(p) for p in picks]
    me = current_self_pick(con, video_id)
    me_excluded = None
    for p in picks:
        if me is not None and int(p["track_id"]) == me and not p.get("chosen", True):
            me_excluded = me
    if me_excluded is not None:
        note = ((note + ";") if note else "") + (
            "排除了上传者本人说的 %d 号,以工作人员为准" % me_excluded)
    with con:
        con.execute("INSERT INTO subject_log(video_id, picks, user_id, at, note)"
                    " VALUES(?,?,?,?,?)",
                    (video_id, json.dumps(picks, ensure_ascii=False), user_id,
                     now(), note or ""))
        con.execute("DELETE FROM subjects WHERE video_id=?", (video_id,))
        for p in picks:
            con.execute(
                "INSERT INTO subjects(video_id,track_id,chosen,racket_hand,"
                "facing,note,chosen_by,chosen_at) VALUES(?,?,?,?,?,?,?,?)",
                (video_id, int(p["track_id"]), 1 if p.get("chosen", True) else 0,
                 p.get("racket_hand"), p.get("facing"), p.get("note", ""),
                 user_id, now()))
    n = con.execute("SELECT COUNT(*) c FROM subjects WHERE video_id=? AND chosen=1",
                    (video_id,)).fetchone()["c"]
    return n, me_excluded


def get_subjects(con, video_id):
    return [dict(r) for r in con.execute(
        "SELECT * FROM subjects WHERE video_id=? ORDER BY track_id", (video_id,))]


def subject_history(con, video_id):
    """工作人员选人的历次提交,新的在前。→ [{id, picks(list), username, at, note}]"""
    import json
    return [dict(r, picks=json.loads(r["picks"])) for r in con.execute(
        "SELECT l.id, l.picks, l.at, l.note, u.username FROM subject_log l"
        " LEFT JOIN users u ON u.id=l.user_id WHERE l.video_id=? ORDER BY l.id DESC",
        (video_id,))]


def restore_subjects(con, video_id, log_id, user_id=None):
    """把某一次提交的选人整份恢复成当前的。恢复本身也记一笔(不是改旧记录)。
    → (选中人数, 排除掉的上传者本人轨迹 或 None);记录不存在返回 None。"""
    import json
    r = con.execute("SELECT picks FROM subject_log WHERE id=? AND video_id=?",
                    (log_id, video_id)).fetchone()
    if not r:
        return None
    return set_subjects_logged(con, video_id, json.loads(r["picks"]), user_id,
                               note="恢复第 %d 次记录的选择" % log_id)


# ---------------------------------------------------- 「这是我」(任务 6) -----
def current_self_pick(con, video_id):
    """上传者现在说"我"是哪条轨迹。→ track_id 或 None(没选过/撤销了)"""
    r = con.execute("SELECT track_id FROM self_pick_log WHERE video_id=?"
                    " ORDER BY id DESC LIMIT 1", (video_id,)).fetchone()
    return None if (r is None or r["track_id"] is None) else int(r["track_id"])


def self_pick_history(con, video_id):
    return [dict(r) for r in con.execute(
        "SELECT l.id, l.track_id, l.overlap, l.at, l.note, u.username FROM self_pick_log l"
        " LEFT JOIN users u ON u.id=l.user_id WHERE l.video_id=? ORDER BY l.id DESC",
        (video_id,))]


def add_self_pick(con, video_id, track_id, user_id, overlap=None, note=""):
    """记一次"我是哪一个"(只增不删)。

    **不动工作人员的选人**:冲突以工作人员为准(用户 2026-09-19 定)。
    工作人员已经把这条轨迹排除了的,记录照留,但"我"不生效(self_pick.state)。
    """
    with con:
        con.execute("INSERT INTO self_pick_log(video_id, track_id, user_id, at, overlap, note)"
                    " VALUES(?,?,?,?,?,?)",
                    (video_id, track_id, user_id, now(), overlap, note or ""))


def me_job(con, video_id, track_id):
    """这条轨迹最近一次重跑任务。→ 行 或 None"""
    return con.execute("SELECT * FROM me_jobs WHERE video_id=? AND track_id=?"
                       " ORDER BY id DESC LIMIT 1", (video_id, track_id)).fetchone()


def queue_me_job(con, video_id, track_id, why=None):
    """排一个重跑任务。同一 (视频, 轨迹) 已经排着、在跑或跑完的不重复排。→ 任务行
    why:NULL 或 'self'(上传者"这是我")/ 'label'(标注要用)。"""
    j = me_job(con, video_id, track_id)
    if j and j["status"] in ("queued", "running", "done"):
        return j
    with con:
        con.execute("INSERT INTO me_jobs(video_id, track_id, status, created_at, why)"
                    " VALUES(?,?,'queued',?,?)", (video_id, track_id, now(), why))
    return me_job(con, video_id, track_id)


def claim_me_job(con):
    """worker 领一个排着的任务(领不到返回 None)。两个 worker 不会领到同一个。
    上传者的"这是我"优先,标注触发的靠后。"""
    for j in con.execute(
            "SELECT * FROM me_jobs WHERE status='queued'"
            " ORDER BY CASE WHEN COALESCE(why,'self')='self' THEN 0 ELSE 1 END, id").fetchall():
        with con:
            cur = con.execute("UPDATE me_jobs SET status='running', started_at=?"
                              " WHERE id=? AND status='queued'", (now(), j["id"]))
        if cur.rowcount:
            return con.execute("SELECT * FROM me_jobs WHERE id=?", (j["id"],)).fetchone()
    return None


def finish_me_job(con, job_id, ok, note=""):
    with con:
        con.execute("UPDATE me_jobs SET status=?, finished_at=?, note=? WHERE id=?",
                    ("done" if ok else "failed", now(), note[:400], job_id))


def recover_me_jobs(con):
    """worker 上次被杀时在跑的任务放回队列。→ 放回几个"""
    with con:
        return con.execute("UPDATE me_jobs SET status='queued' WHERE status='running'").rowcount


_CAM_SUFFIX = __import__("re").compile(r"^((?:web|ok)_[A-Za-z0-9_-]{11})_cam\d+$")


def session_group(session_key):
    """算"独立素材来源"时用的场次 —— 同一段源视频的多个机位裁剪算**一个**。

    网上爬来的素材命名是 `web_<11位编号>_cam3`:同一段视频裁出好几路,
    `session_key` 每路一个。**做标定时这是对的**(每路机位参数不同),
    但算"这个技术来自几个独立场次"时不能这么算:230 段视频里 124 段是这种,
    其中 91 段其实只来自 33 段源视频。照原样数,场次数会虚高三倍,
    于是一个技术明明只有几个来源,却被判成"够用了"。

    这正是这个项目反复栽的那类坑:**拿代理特征(有几行 session_key)
    冒充要测的东西(有几份彼此独立的素材)**。2026-09-20 加的,
    当时那 124 段还一条标注都没有 —— 赶在标进去之前堵上。
    """
    m = _CAM_SUFFIX.match(session_key or "")
    return m.group(1) if m else (session_key or "")


def coverage(con):
    """每个技术:多少条标注、来自多少视频、**累计多少分钟**。

    素材够不够的单位 2026-11-03 起从「场次数」改成**累计时长**(用户原话:
    「不按场次计数,按累计时间。如果一个视频切镜头,我们也把他切开,
    每段是一个小素材」)。算法(定死,见 交接/任务-024):

    - 一个技术的累计分钟 = 带有这个技术**生效标注**(deleted_at IS NULL,
      技术名按 technique_taxonomy 归并别名)的**视频**的时长之和,单位分钟;
    - **同一段视频只算一次**(不管它有几条标注、几个技术);
    - **不再用 session_group() 合并视频** —— 用户定了「禁止私自认为同一场球
      不同机位,禁止多机位分析」,不同视频一律当互不相关的素材。
    - 以后有了切镜头的分段(组员方向一做),改成按「含这个技术标注的小段」
      的时长之和;在那之前先按整段视频算。入口就是本函数的 `minutes` 字段,
      将来分段了只需要把这里的「视频时长」换成「小段时长」,调用方不用动。

    `n_sess` 字段**保留没删**(旧代码 retrain.py / migrate_existing.py 还在读),
    还是原来 session_group 的口径 —— 但它**不再是任何门槛的依据**,
    门槛看下面的 TARGET_MINUTES。
    """
    rows = con.execute(
        "SELECT l.technique AS tech,"
        " COALESCE(v.session_key, 'v'||v.id) AS sess, v.id AS vid,"
        " COALESCE(v.duration, 0) AS dur"
        " FROM labels l JOIN videos v ON v.id=l.video_id"
        " WHERE l.technique IS NOT NULL AND l.technique<>'' "
        "   AND l.deleted_at IS NULL").fetchall()
    # **按分类表的规范名归并,不按标注里写的那个字符串。**
    # "反手攻球" 是 "反手快攻" 的别名(technique_taxonomy 里写着),
    # 按原字符串分组会把同一个技术劈成两行:43 条/3 场次 + 36 条/3 场次,
    # 于是缺口算出来比实际严重,队列也会把已经够用的技术往前排。
    # 2026-09-20 查出来的,和"按名字判断视频"是同一类毛病。
    try:
        import sys as _s
        import os as _o
        _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)),
                                       "..", "analysis"))
        from technique_taxonomy import CN2SLUG, SLUG2CN
    except Exception:
        CN2SLUG, SLUG2CN = {}, {}
    agg = {}
    for r in rows:
        raw = r["tech"]
        canon = SLUG2CN.get(CN2SLUG.get(raw), raw)
        a = agg.setdefault(canon, {"tech": canon, "n": 0, "sess": set(),
                                   "vids": set(), "raw": set(), "dur": {}})
        a["n"] += 1
        a["sess"].add(session_group(r["sess"]))   # 旧口径,只给 n_sess 用,不再当门槛
        a["vids"].add(r["vid"])
        a["raw"].add(raw)
        if r["dur"]:
            a["dur"][r["vid"]] = float(r["dur"])  # 同一段视频只记一次时长
    out = [{"tech": a["tech"], "n": a["n"], "n_sess": len(a["sess"]),
            "n_videos": len(a["vids"]),
            # 累计分钟,**保留一位小数,门槛判断也用这个同一位小数的值** ——
            # 显示和闸门必须同一个数,不然会出现"显示 30.0 却说不够"的分裂。
            "minutes": round(sum(a["dur"].values()) / 60.0, 1),
            "别名": sorted(a["raw"] - {a["tech"]})}
           for a in agg.values()]
    out.sort(key=lambda x: -x["n"])
    return out


def total_minutes(con, only_playable=False):
    """库里 processed 视频的**累计分钟数**(整库素材量,不分技术)。

    首页原来那个「拍摄场次」统计换的就是它。only_playable=True 时只数
    stored_path 真实存在的(给首页用,和「可标注视频」一个口径 —— 源文件
    丢了的视频不该被算成手里的素材)。
    """
    sql = ("SELECT COALESCE(v.duration,0) dur, v.stored_path sp FROM videos v"
           " WHERE v.status='processed'")
    tot = 0.0
    for r in con.execute(sql):
        if only_playable and not (r["sp"] and os.path.isfile(r["sp"])):
            continue
        tot += float(r["dur"] or 0)
    return round(tot / 60.0, 1)


# 一个技术要多少条标注、累计多少分钟素材才算"够用"。
#
# **门槛单位 2026-11-03 起从「场次数」改成「累计分钟」**(用户 11-03 原话:
# 「不按场次计数,按累计时间」「每种技术至少 8 个场次这条:改掉,按我说的来」)。
#
# TARGET_MINUTES = 30 是**临时值**,11-03 的实测依据:
#     反手推挡 55.7 分钟 / 22 场次 / 425 条 → 该类召回 97%(全库唯一学得会的)
#     正手攻球 14.6 分钟 / 41 条           → 该类召回 0%
#     其余技术都不到 10 分钟。
# 和原来的「8 个场次」一样,它是"确定不够"和"确定够"之间的临时值:
# 每轮重训把 (累计分钟, 条数, 该类召回) 追加进
# analysis/models/baselines/场次与召回.csv 的新列(**列不删、只加**),
# 攒够几轮再按曲线定,别再拍。
TARGET_N = 30
TARGET_MINUTES = 30
# 旧门槛,已不再是任何判断的依据(2026-11-03 改按分钟)。
# 留着只因为个别旧脚本还会引用;新代码一律用 TARGET_MINUTES。
TARGET_SESSIONS = 8


def wanted(con, limit=8):
    """现在最缺哪些技术的视频。

    被动等上传解决不了问题:实测 505 条标注里 69% 是同一个技术(反手推挡),
    随机基线 68.5% 而模型 68.9% —— 模型其实什么也没学到。
    而反手推挡又恰好是最常见的入门练习,放任不管只会越传越偏。

    所以平台必须**明说自己缺什么**,把"随便传点"变成"照着这个清单拍"。
    2026-11-03 起缺口按**累计分钟**算(不再按场次数,见 coverage())。
    """
    import technique_taxonomy as T
    have = {r["tech"]: r for r in coverage(con)}
    out = []
    for grp, items in T.TAXONOMY.items():
        for slug, cn, _alias in items:
            r = have.get(cn)
            n = r["n"] if r else 0
            mins = r["minutes"] if r else 0.0
            ns = r["n_sess"] if r else 0        # 旧字段,只留着给兼容的调用方
            if n >= TARGET_N and mins >= TARGET_MINUTES:
                continue
            # 排序键:**2026-11-03 起按累计分钟排**,分钟最少的排最前。
            # (原来按场次数排;场次数这个口径本身被用户否了 —— 不同视频
            # 互不相关,同一段裁几路也算几份素材,场次数已经说明不了什么。)
            if n == 0:
                pri, why = 0, "一条都没有"
            elif mins < 1:
                pri, why = 1, "累计才 %.1f 分钟,学不出泛化" % mins
            elif mins < TARGET_MINUTES:
                pri, why = 2, "累计 %.1f 分钟,至少要 %d 分钟(条数不是瓶颈,时长才是)" % (
                    mins, TARGET_MINUTES)
            else:
                pri, why = 3, "只有 %d 条,至少要 %d 条" % (n, TARGET_N)
            out.append({"tech": cn, "group": grp, "n": n, "n_sess": ns,
                        "minutes": mins, "priority": pri, "why": why})
    out.sort(key=lambda x: (x["priority"], x["minutes"]))
    return out[:limit]


def since_last_train(con):
    """距上次训练,新增了多少条标注、多少个新场次。"""
    last = con.execute("SELECT * FROM model_runs ORDER BY id DESC"
                       " LIMIT 1").fetchone()
    n_now = con.execute("SELECT COUNT(*) c FROM labels"
                        " WHERE deleted_at IS NULL").fetchone()["c"]
    # **按独立素材来源数,不按 session_key 行数**:同一段源视频裁出的
    # cam1/cam2/… 是同一批素材(见 session_group)。按行数数出来是 208,
    # 归并后只有 136 —— 首页那个数是给人判断"素材够不够"的,虚高一半会误导。
    s_now = len({session_group(r["k"]) for r in con.execute(
        "SELECT COALESCE(session_key,'v'||id) k FROM videos"
        " WHERE status='processed'")})
    if not last:
        return {"first_run": True, "n_labels": n_now, "new_labels": n_now,
                "n_sessions": s_now, "new_sessions": s_now}
    return {"first_run": False, "n_labels": n_now,
            "new_labels": n_now - last["n_labels"],
            "n_sessions": s_now,
            "new_sessions": s_now - (last["n_sessions"] or 0),
            "last_trained": last["trained_at"],
            "last_acc": last["cv_accuracy"]}


def record_train(con, n_labels, n_sessions, classes, acc, chance, note=""):
    with con:
        con.execute(
            "INSERT INTO model_runs(trained_at,n_labels,n_sessions,classes,"
            "cv_accuracy,chance,note) VALUES(?,?,?,?,?,?,?)",
            (now(), n_labels, n_sessions, ",".join(classes), acc, chance, note))


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    con = init()
    print("数据库已就绪:", DB_PATH)
    for t in ("users", "videos", "labels", "model_runs"):
        n = con.execute(f"SELECT COUNT(*) c FROM {t}").fetchone()["c"]
        print(f"  {t:<12}{n} 行")
    cov = coverage(con)
    if cov:
        print("\n技术覆盖(拍数 / 累计分钟 —— 门槛看 TARGET_MINUTES):")
        for r in cov:
            print(f"  {r['tech']:<14}{r['n']:>5} 拍 / {r['minutes']:.1f} 分钟")
