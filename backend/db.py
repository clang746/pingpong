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

# 默认值跟着系统走:Windows 开发机保持原样(不用改任何配置),
# Linux 服务器退到 /srv/pingpong/data。两者都可用环境变量覆盖。
_ROOT = (r"E:\pingpong_data\platform" if os.name == "nt"
         else "/srv/pingpong/data")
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

CREATE INDEX IF NOT EXISTS idx_labels_video ON labels(video_id);
CREATE INDEX IF NOT EXISTS idx_videos_status ON videos(status);
CREATE INDEX IF NOT EXISTS idx_videos_session ON videos(session_key);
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
              session_key=None, view_hint=None, meta=None):
    """登记一个上传。内容重复时返回 (已有记录, False)。"""
    h = file_hash(stored_path)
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
def add_label(con, video_id, t_sec, labeler_id=None, **kw):
    with con:
        cur = con.execute(
            "INSERT INTO labels(video_id,t_sec,technique,quality,defect,"
            "nonpose,note,labeler_id,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (video_id, round(float(t_sec), 2), kw.get("technique"),
             kw.get("quality"), kw.get("defect"), kw.get("nonpose"),
             kw.get("note"), labeler_id, now()))
    return cur.lastrowid


def labels_of(con, video_id):
    return con.execute("SELECT * FROM labels WHERE video_id=? AND deleted_at IS NULL ORDER BY t_sec",
                       (video_id,)).fetchall()


def delete_label(con, label_id, user_id=None):
    with con:
        # 不再硬删。标注是几个月积累的资产,误删要能恢复、也要留下痕迹。
        con.execute("UPDATE labels SET deleted_at=?, deleted_by=?"
                    " WHERE id=?", (now(), user_id, label_id))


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


def add_labels_batch(con, video_id, times, labeler_id=None, **kw):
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
            if any(abs(t - h) < 0.25 for h in have):
                n_skip += 1
                continue
            con.execute(
                "INSERT INTO labels(video_id,t_sec,technique,quality,defect,"
                "nonpose,note,labeler_id,created_at,source,batch_id)"
                " VALUES(?,?,?,?,?,?,?,?,?,'batch',?)",
                (video_id, t, kw.get("technique"), kw.get("quality"),
                 kw.get("defect"), kw.get("nonpose"), kw.get("note"),
                 labeler_id, now(), bid))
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
    """status: '' / 'done' / 'void'。作废时最好写明原因。"""
    if status not in ("", "done", "void"):
        raise ValueError("状态只能是 ''/done/void")
    with con:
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


def save_calib(con, session_key, corners, flip, center_score, src,
               ref_video_id, by_user, note=""):
    """存/更新一个场次的球台标定。→ True

    src 只有 'human' 会被 landing 计算采纳,'auto' 仅作提议留档。
    """
    import json as _json
    import time
    with con:
        con.execute(
            "INSERT OR REPLACE INTO table_calib"
            " (session_key, corners, flip, center_score, src, ref_video_id,"
            "  by_user, at, note) VALUES (?,?,?,?,?,?,?,?,?)",
            (session_key, _json.dumps([[float(x), float(y)] for x, y in corners]),
             1 if flip else 0,
             None if center_score is None else float(center_score),
             src, ref_video_id, by_user,
             time.strftime("%Y-%m-%d %H:%M:%S"), note or ""))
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
def restore_label(con, label_id):
    with con:
        con.execute("UPDATE labels SET deleted_at=NULL, deleted_by=NULL"
                    " WHERE id=?", (label_id,))


def set_subjects(con, video_id, picks, user_id=None):
    """记录这个视频里该分析哪些人。picks = [{track_id, chosen, racket_hand, facing, note}]

    整体替换而不是增量更新 —— 标注者改主意时,取消勾选的人也要真的变成
    "明确排除",而不是留在库里继续被当成要分析的。
    """
    with con:
        con.execute("DELETE FROM subjects WHERE video_id=?", (video_id,))
        for p in picks:
            con.execute(
                "INSERT INTO subjects(video_id,track_id,chosen,racket_hand,"
                "facing,note,chosen_by,chosen_at) VALUES(?,?,?,?,?,?,?,?)",
                (video_id, int(p["track_id"]), 1 if p.get("chosen", True) else 0,
                 p.get("racket_hand"), p.get("facing"), p.get("note", ""),
                 user_id, now()))
    return con.execute("SELECT COUNT(*) c FROM subjects WHERE video_id=? AND chosen=1",
                       (video_id,)).fetchone()["c"]


def get_subjects(con, video_id):
    return [dict(r) for r in con.execute(
        "SELECT * FROM subjects WHERE video_id=? ORDER BY track_id", (video_id,))]


def coverage(con):
    """每个技术:多少条标注、来自多少个**不同拍摄场次**。

    第二列才是关键。一个技术哪怕有一千条标注,若全来自一个场次,
    模型仍然分不清"认动作"和"认机位" —— 本项目所有失败实验的根因。
    """
    rows = con.execute(
        "SELECT l.technique AS tech, COUNT(*) AS n,"
        " COUNT(DISTINCT COALESCE(v.session_key, 'v'||v.id)) AS n_sess"
        " FROM labels l JOIN videos v ON v.id=l.video_id"
        " WHERE l.technique IS NOT NULL AND l.technique<>'' "
        "   AND l.deleted_at IS NULL"
        " GROUP BY l.technique ORDER BY n DESC").fetchall()
    return [dict(r) for r in rows]


# 一个技术要多少条、多少个场次才算"够用"。
# 场次比条数重要:全来自一个机位的话,条数再多也学不出泛化。
TARGET_N = 30
TARGET_SESSIONS = 3


def wanted(con, limit=8):
    """现在最缺哪些技术的视频。

    被动等上传解决不了问题:实测 505 条标注里 69% 是同一个技术(反手推挡),
    随机基线 68.5% 而模型 68.9% —— 模型其实什么也没学到。
    而反手推挡又恰好是最常见的入门练习,放任不管只会越传越偏。

    所以平台必须**明说自己缺什么**,把"随便传点"变成"照着这个清单拍"。
    """
    import technique_taxonomy as T
    have = {r["tech"]: r for r in coverage(con)}
    out = []
    for grp, items in T.TAXONOMY.items():
        for slug, cn, _alias in items:
            r = have.get(cn)
            n = r["n"] if r else 0
            ns = r["n_sess"] if r else 0
            if n >= TARGET_N and ns >= TARGET_SESSIONS:
                continue
            # 排序键:一条都没有的最急,其次是场次不够的
            if n == 0:
                pri, why = 0, "一条都没有"
            elif ns < 2:
                pri, why = 1, "只来自 1 个机位,学不出泛化"
            elif n < TARGET_N:
                pri, why = 2, "只有 %d 条,至少要 %d 条" % (n, TARGET_N)
            else:
                pri, why = 3, "只来自 %d 个机位,至少要 %d 个" % (ns, TARGET_SESSIONS)
            out.append({"tech": cn, "group": grp, "n": n, "n_sess": ns,
                        "priority": pri, "why": why})
    out.sort(key=lambda x: (x["priority"], x["n"]))
    return out[:limit]


def since_last_train(con):
    """距上次训练,新增了多少条标注、多少个新场次。"""
    last = con.execute("SELECT * FROM model_runs ORDER BY id DESC"
                       " LIMIT 1").fetchone()
    n_now = con.execute("SELECT COUNT(*) c FROM labels"
                        " WHERE deleted_at IS NULL").fetchone()["c"]
    s_now = con.execute(
        "SELECT COUNT(DISTINCT COALESCE(session_key,'v'||id)) c FROM videos"
        " WHERE status='processed'").fetchone()["c"]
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
        print("\n技术覆盖(拍数 / 独立场次数 —— 第二列才是关键):")
        for r in cov:
            print(f"  {r['tech']:<14}{r['n']:>5} 拍 / {r['n_sess']} 个场次")
