# -*- coding: utf-8 -*-
"""每个页面测什么、为什么测它、怎么造坏版本。

执行器(harness.js)只负责"跑",页面的知识全在这里 —— 改页面只动这个文件。

## 挑测哪些函数的依据

**挑"写数据的路径"和"加载后必跑的路径"**,不是挑函数多的。理由:

- 写数据的路径出错最贵:标注台那次是**标注已经存进库了**才报错,
  界面不刷新,组员以为没存上又重复点 —— 数据已经脏了才发现。
- 加载后必跑的路径决定"页面能不能用":它一炸,整页就是白的/空的,
  但**静态检查看不出来**,因为语法完全合法。

按这两条,每页挑的是:

    首页        加载时那两个请求(/api/me、/api/status)的回调
    上传        选文件 -> 填场次 -> 提交 这条主线
    账号        登录态刷新、申请成为工作人员(会写库)
    管理台      活动卡(任务18A 新加的)、通过申请、改角色(后两个会写库)
    标注台      保存一拍、批量确认、删除、bumpLabeled(历史事故的那条链路)
    我的视频    加载、选人(写库)、关键点时间轴
    成长报告    切换动作、切换视频
    球台标定    选场次、自动检测、保存标定(写库)、落点回放

## 为什么每页都要有"坏版本"

**抓不住的测试等于没有。** 每页造一个和历史事故同形的坏版本
(把一个顶层函数嵌进另一个函数里),确认这一页的探针真的会红。
"""

# 页面共用的外部脚本(按浏览器里的顺序)
COMMON_EXTERNALS = ["topbar.js"]

# 每页:(文件名, 说明, 额外外部脚本, 必须在顶层的函数, 造前提的 JS, 探针)
#
# 探针写成 JS 片段而不是函数名,是因为有些入口要带参数、要先设状态。
# 片段在页面自己的全局里跑,和真实点击走的是同一条路径。
PAGES = [
    {
        "file": "home_ui.html",
        "title": "首页",
        "externals": [],
        "required": ["esc"],
        # 首页只有一个函数,主体是两个顶层 fetch 的回调。
        # 回调里出错在浏览器里只会进控制台,页面看着是空的 —— 所以要真跑一次。
        "seed": "",
        "probes": [
            {"name": "esc(转义)", "js": "esc('<b>&\"x\"</b>')"},
        ],
    },
    {
        "file": "upload_ui.html",
        "title": "上传",
        "externals": [],
        "required": ["q", "tok", "mb", "esc", "isVideo", "setFiles", "render",
                     "setState", "applyMe", "newBatch", "sessSummary",
                     "showBatch", "showSingle"],
        # 造一批假文件:上传页整条主线都从 setFiles 开始
        "seed": """
          var FAKE = [
            {name: '训练1.mp4', size: 12 * 1024 * 1024, type: 'video/mp4'},
            {name: '训练2.mov', size: 8 * 1024 * 1024, type: 'video/quicktime'},
            {name: '说明.txt', size: 1024, type: 'text/plain'}
          ];
        """,
        "probes": [
            {"name": "isVideo(认文件类型)", "js": "isVideo(FAKE[0]) && isVideo(FAKE[2]) === false"},
            {"name": "mb(体积文案)", "js": "mb(12 * 1024 * 1024)"},
            {"name": "setFiles(选文件)", "js": "setFiles(FAKE)"},
            {"name": "render(列表)", "js": "render()"},
            {"name": "sessSummary(场次汇总)", "js": "sessSummary()"},
            {"name": "showBatch(批量视图)", "js": "showBatch()"},
            {"name": "showSingle(单个视图)", "js": "showSingle()"},
            {"name": "applyMe(登录态)", "js": "applyMe({logged_in: true, role: 'annotator', username: 'tester'})"},
        ],
    },
    {
        "file": "account_ui.html",
        "title": "账号",
        "externals": [],
        "required": ["q", "esc", "tok", "setTok", "api", "refresh",
                     "showAuth", "showMe", "msg"],
        "seed": "",
        "probes": [
            {"name": "refresh(拉登录态)", "js": "refresh()"},
            {"name": "showMe(已登录视图)",
             "js": "showMe({logged_in: true, username: 'tester', role: 'annotator', "
                   "pending: false, n_labels: 12})"},
            {"name": "showAuth(未登录视图)", "js": "showAuth()"},
            {"name": "msg(提示)", "js": "msg('测试提示', true)"},
        ],
    },
    {
        "file": "admin_ui.html",
        "title": "管理台",
        "externals": [],
        "required": ["q", "esc", "tok", "api", "refresh", "activityCard",
                     "decide", "setRole"],
        "seed": "",
        "probes": [
            # activityCard 是任务18A 刚加的,最新的东西最该有网
            {"name": "refresh(拉申请和用户)", "js": "refresh()"},
            {"name": "activityCard(活动卡)", "js": "activityCard()"},
        ],
    },
    {
        "file": "label_ui.html",
        "title": "标注台",
        "externals": ["skel.js"],
        "required": ["q", "esc", "prog", "renderList", "fillList", "showVideoTag",
                     "bumpLabeled", "setLabeled", "save", "del", "render", "flash",
                     "batchStart", "batchStop", "batchApply", "toast", "seek",
                     "personNo", "allTracks", "presentTracks", "candidateTracks",
                     "currentTrack", "inFrame", "laneTracks", "renderTsel", "setTrack",
                     "switchToNo", "renderTrackStatus", "fetchTrackHints"],
        # 造出"链路能走到底"的前提:ALL 里有这段视频、labeled 非 0
        # (prog 只在 labeled 为真时被调)、#vid 的值等于这段视频名
        # (showVideoTag 只在相等时才调)。少一样都走不到出事故的那一步。
        # 2026-10-22 加"两个人都能标":PERSONS 用夹具里的真数据(3 个人),
        # 这里把 0、1 两个都勾上,逼候选 >= 2,选人/泳道/换人路径真跑一遍。
        "seed": """
          // **不要覆盖 meta。** 它由页面自己从夹具加载,里面有 defects /
          // taxonomy / warnings —— 手写一个只有几个字段的 meta 会把它们抹掉,
          // 然后 pick() 读 meta.defects.posture 就炸,看着像页面坏了,其实是我造错了前提。
          var VID = SMOKE_VID;
          ALL = [{name: VID, subset: '测试场次', skeleton: true,
                  labeled: 3, labeled_hand: 3, strokes: 10, lstatus: '',
                  duration: 30.0}];
          document.getElementById('vid').value = VID;
          document.getElementById('note').value = '冒烟测试';
          labels = [{id: 501, '视频文件名': VID, '时间点秒': 1.5,
                     '动作类型': '反手推挡', '身体动作是否规范': '规范',
                     '主要姿态缺陷': '', '非姿态问题': '', '备注': '', '标的是谁': 0}];
          cur = {tech: '反手推挡', ok: '规范'};
          // **夹具视频(id=16)实测:11 条轨迹,9.0 秒时仍有 4 条"在场",
          // 但按显眼度(_人高 ≥ 在场最高的一半_)只留 2 个。** 用这个真实前提,
          // 下面两条断言才抓得住"把全部轨迹返回来"和"去掉显眼度筛选"这两个回归
          // —— 取一段干净的两三人视频当前提,好坏两种写法结果一样,断言形同虚设。
          V.currentTime = 9.0; V.duration = 30.0;
          VMODE = 'todo';
          // 候选 >= 2:0、1 都勾上(夹具里 PERSONS 有 3 个人,0 已勾、1/2 没勾)
          PSEL = {0: true, 1: true};
          SEL_TRACK = 0;
        """,
        "probes": [
            # 放最前面:历史上第三类坑就死在这条链路
            # (bumpLabeled -> setLabeled -> showVideoTag -> prog)
            {"name": "bumpLabeled(事故链路)", "js": "bumpLabeled(SMOKE_VID, 1)"},
            {"name": "prog(进度文案)", "js": "prog({labeled: 3, strokes: 10})"},
            {"name": "prog(超 100% 封顶)", "js": "prog({labeled: 27, strokes: 5})"},
            {"name": "setLabeled", "js": "setLabeled(SMOKE_VID, 4)"},
            {"name": "candidateTracks", "js": "candidateTracks()"},
            {"name": "allTracks", "js": "allTracks()"},
            # 2026-10-23:候选改成"此刻在画面里的人"。这两条探针**真的断言**,
            # 不只是"调一下不抛错" —— 否则哪天又把全部轨迹返回来,测试照样全绿。
            {"name": "候选只在场(不撑爆)",
             "js": "(function(){var all=allTracks(),pres=presentTracks(),cand=candidateTracks();"
                   "if(pres.length>all.length)throw new Error('在场人数比全部轨迹还多');"
                   "var bad=cand.filter(function(t){return pres.indexOf(t)<0&&t!==SEL_TRACK;});"
                   "if(bad.length)throw new Error('候选里混进不在场的人:'+bad.join(','));"
                   "if(cand.length>pres.length+1)throw new Error('候选数超过在场+1:'+cand.length);"
                   "return cand.length;})()"},
            # 只列"在场"还不够 —— 碎片轨迹时间上互相重叠,在场仍可能十几个。
            # 这条断言盯住"按显眼度筛"这一步别被去掉。
            {"name": "候选按显眼度筛过",
             "js": "(function(){var cand=candidateTracks().filter(function(t){return t!==SEL_TRACK;});"
                   "var p=presentTracks();if(!p.length)return cand.length;"
                   "var mx=0;p.forEach(function(t){var o=personByTrack(t);"
                   "if(o&&o.info)mx=Math.max(mx,o.info['人高占画面']||0);});"
                   "var thr=Math.max(0.15,0.5*mx);"
                   "var bad=cand.filter(function(t){var o=personByTrack(t);"
                   "return !o||!o.info||(o.info['人高占画面']||0)<thr;});"
                   "if(bad.length)throw new Error('候选没按显眼度筛,混进人高不足的 '+bad.join(','));"
                   "return cand.length;})()"},
            {"name": "泳道数不随轨迹数膨胀",
             "js": "(function(){var n=laneTracks().length;"
                   "if(n>labels.length+2)throw new Error('泳道 '+n+' 超过标注人数+2');"
                   "return n;})()"},
            {"name": "currentTrack", "js": "currentTrack()"},
            # 数字键换人:先挪到"另一个号",再按"1号",断言真的切回了 1 号。
            # **挪开的那个必须保证不是 1 号**(按 track_id 过滤出来),否则挪过去
            # 就已经落在 1 号上,"切没切"根本看不出来 —— 这一版是改过的:
            # 第一版按"不等于当前选中"过滤,在 SEL_TRACK 不在 1 号时会挪到 1 号上,
            # 造坏版本实测照样全绿,等于没测。
            {"name": "数字键换人(switchToNo)",
             "js": "(function(){var want=PERSONS.persons[0].track_id;"
                   "var other=PERSONS.persons.filter(function(p){return p.track_id!==want;})[0];"
                   "if(!other)throw new Error('只有一个人,测不了换人');"
                   "SEL_TRACK=other.track_id;"
                   "if(!switchToNo(1))throw new Error('switchToNo(1) 没生效');"
                   "if(SEL_TRACK!==want)throw new Error('没切到 1 号:'+SEL_TRACK+' != '+want);"
                   "return SEL_TRACK;})()"},
            # 光标和柱子必须在**同一个坐标系**里。柱子画在 .lane-body 里(左边被
            # 32px 号码列顶开),光标若挂在 .tl 下,同一时刻就会偏右 32*(1-x) 像素
            # —— 2026-10-23 用户实测报的"标完柱子没落在光标上"就是这个。
            # 假 DOM 不做布局,只能查生成的 HTML:光标所在的 #tlpos 必须带号码列占位。
            {"name": "光标与柱子同一坐标系",
             "js": """(function(){
  if(!(PERSONS&&PERSONS.persons&&PERSONS.persons.length>=2)) return 'skip';
  render();
  var h=document.getElementById('tl').innerHTML;
  var i=h.indexOf('id="tlpos"');
  if(i<0) throw new Error('.tl 里没有 #tlpos');
  // 只查"在 #tlpos 之后出现过"是不够的 —— 光标被挪到 #tlpos 外面照样满足。
  // 取 #tlpos 那一段(它的第一个 </div> 就是它自己的闭合,里面没有嵌套 div)。
  var seg=h.slice(i), end=seg.indexOf('</div>');
  if(end<0) throw new Error('#tlpos 没有闭合');
  var inner=seg.slice(0,end);
  if(inner.indexOf('<span class="lane-tag">')<0)
    throw new Error('#tlpos 少了号码列占位:光标会比柱子偏左');
  if(inner.indexOf('id="cursor"')<0) throw new Error('光标不在 #tlpos 里面');
  return 'ok';
})()"""},
            {"name": "inFrame", "js": "inFrame(0, 1.5)"},
            {"name": "laneTracks", "js": "laneTracks()"},
            {"name": "renderTsel(选人排)", "js": "renderTsel()"},
            {"name": "renderTrackStatus", "js": "renderTrackStatus()"},
            {"name": "save(保存一拍)", "js": "save()"},
            {"name": "del(删除一条,按id)", "js": "del(501)"},
            {"name": "batchStart(开批量)", "js": "batchStart()"},
            {"name": "batchApply(批量确认)", "js": "batchApply()"},
            {"name": "renderList(列表)", "js": "renderList(ALL, [])"},
            {"name": "showVideoTag(顶部)", "js": "showVideoTag()"},
            # 源文件缺失的视频(后端 playable=false)不该出现在列表/下拉/【】顺序里
            # —— 2026-10-23 实测有 18 段指向被清掉的 _ascii_cache,点开是空播放器。
            {"name": "源文件缺失的不进列表",
             "js": """(function(){
  var keep = ALL.slice();
  var dead = '__dead__';
  ALL = ALL.concat([{name: dead, subset: 'x', skeleton: true, labeled: 0,
                     labeled_hand: 0, strokes: 5, lstatus: '', duration: 30,
                     playable: false}]);
  try {
    fillList();
    var inSel = document.getElementById('vid').innerHTML.indexOf(dead) >= 0;
    var inTodo = LIST_TODO.some(function(v){ return v.name === dead; });
    var inDone = LIST_DONE.some(function(v){ return v.name === dead; });
    if (inSel || inTodo || inDone)
      throw new Error('源文件缺失的视频没被滤掉: 下拉=' + inSel +
                      ' 待标=' + inTodo + ' 已标=' + inDone);
    return 'ok';
  } finally { ALL = keep; fillList(); }
})()"""},
        ],
    },
    {
        "file": "my_video.html",
        "title": "我的视频",
        "externals": ["skel.js"],
        "required": ["q", "tok", "esc", "api", "warnHtml", "load",
                     "showMeNote", "loadPersons", "renderMe", "setMe",
                     "loadKp", "renderTl", "moveCursor"],
        "seed": "",
        "probes": [
            {"name": "load(拉我的视频)", "js": "load()"},
            {"name": "warnHtml(质检提示)", "js": "warnHtml(['画面里人太小'])"},
            {"name": "renderTl(时间轴)", "js": "renderTl()"},
            {"name": "moveCursor(光标)", "js": "moveCursor(1.0)"},
        ],
    },
    {
        "file": "growth_ui.html",
        "title": "成长报告",
        "externals": [],
        "required": ["q", "tok", "esc", "delta", "radarSVG", "leadText",
                     "axRow", "techSection", "load", "loadMine"],
        "seed": "",
        "probes": [
            {"name": "load(拉成长数据)", "js": "load()"},
            {"name": "loadMine(拉我的视频)", "js": "loadMine()"},
            {"name": "delta(涨跌文案)", "js": "delta(3.2, 2.1)"},
            {"name": "radarSVG(雷达图)",
             "js": "radarSVG([{name:'肘角',v:0.8},{name:'躯干',v:0.6},{name:'膝',v:0.7}])"},
        ],
    },
    {
        "file": "table_ui.html",
        "title": "球台标定",
        "externals": [],
        "required": ["q", "tok", "esc", "api", "load", "pick", "landSVG",
                     "stopLandings", "playLandings", "loadLandings",
                     "compute", "draw", "save", "del",
                     "noTable", "chooseReason", "videoFrame", "prepare",
                     "renderList", "nextPending"],
        "seed": "",
        "probes": [
            {"name": "load(拉场次)", "js": "load()"},
            {"name": "draw(画标定点)", "js": "draw()"},
            {"name": "landSVG(落点图)", "js": "landSVG([{x:0.3,y:0.4},{x:0.6,y:0.7}])"},
            {"name": "stopLandings(停回放)", "js": "stopLandings()"},
        ],
    },
]


def by_file(name):
    for p in PAGES:
        if p["file"] == name:
            return p
    return None
