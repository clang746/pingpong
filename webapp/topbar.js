/* 全站统一顶栏。每个页面只要引一行 <script src="/topbar.js"></script>。
   账号入口固定在右上角 —— 它是全站导航,不是某个页面里的一块内容。 */
(function(){
  var ROLE_CN = {uploader:'普通用户', annotator:'工作人员', admin:'管理员'};

  function esc(s){ return String(s == null ? '' : s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;').replace(/'/g,'&#39;'); }

  function tok(){ try { return localStorage.getItem('pp_token')||''; } catch(e){ return ''; } }

  var css = document.createElement('style');
  css.textContent =
   '#tb{position:sticky;top:0;z-index:99;display:flex;align-items:center;' +
   'overflow:hidden;' +
   'justify-content:space-between;gap:14px;padding:10px 20px;background:#1a1a1a;' +
   'border-bottom:1px solid #2a2a2a;font:14px/1.5 system-ui,"Microsoft YaHei",sans-serif}' +
   '#tb a{color:#bbb;text-decoration:none;margin-right:16px}' +
   '#tb a:hover{color:#7ab7ff}' +
   '#tb .brand{color:#eee;font-weight:600;margin-right:22px}' +
   /* 左块不收缩:被挤成 0 宽时,里面的链接会溢出到容器外,
      视觉上和右块撞在一起(实测 321px 宽时就这样)。让右块去让位。 */
   '#tb .left{display:flex;align-items:center;flex:0 0 auto;min-width:0}' +
   '#tb .right{display:flex;align-items:center;gap:12px;margin-left:auto;' +
   'flex:1 1 auto;justify-content:flex-end;min-width:0;overflow:hidden}' +
   /* 用户名可能很长,窄屏时截断而不是把整条顶栏撑破 */
   '#tb .who{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:9em}' +
   '#tb .right a{margin:0}' +
   '#tb .btn{background:#2d6cdf;color:#fff;padding:6px 14px;border-radius:6px}' +
   '#tb .btn:hover{background:#3d7cef;color:#fff}' +
   '#tb .role{padding:2px 9px;border-radius:20px;font-size:12px}' +
   /* 待办红点:有申请没处理时,管理员在任何页面都能看见 */
   '#tb .dot{display:inline-block;min-width:18px;height:18px;line-height:18px;' +
   'text-align:center;background:#e5484d;color:#fff;border-radius:9px;' +
   'font-size:11px;font-weight:700;padding:0 5px;margin-left:4px;' +
   'vertical-align:1px}' +
   '.r-uploader{background:#333;color:#bbb}' +
   '.r-annotator{background:#1d4a2c;color:#8fe0ab}' +
   '.r-admin{background:#4a3a12;color:#ffd88a}' +
   '#tb a,#tb .role{white-space:nowrap}' +
   '#tb .brand{overflow:hidden;text-overflow:ellipsis}' +
   '#tb .bshort{display:none}' +
   /* 窄屏(手机)砍掉身份徽章,站名换成短标签。
      **不能整个隐藏站名** —— 那是回首页的常规入口,手机上砍掉之后
      用户没有明确的"回首页"可点。换成"首页"两个字,省下大部分宽度
      又保住功能。 */
   '@media(max-width:560px){#tb{padding:8px 10px;font-size:13px;gap:8px}' +
   '#tb .bfull{display:none}#tb .bshort{display:inline}' +
   '#tb .brand{margin-right:14px}#tb a{margin-right:12px}' +
   /* 手机上按钮的有效点击区做到 40px。**用 min-height 定死,不靠 padding 凑**
      —— padding 要和内容行高相加才是最终高度,算 padding 是碰运气
      (标注台那边同样的 padding:9px 有的到 40px 有的只有 38px)。
      这个按钮登录后就不显示了(换成用户名+登出),所以只在**未登录**时
      能看见 —— 界面冒烟以登录态跑了很久都没发现,退登才暴露出来。 */
   '#tb .role{display:none}' +
   '#tb .btn{padding:5px 11px;min-height:40px;display:inline-flex;' +
   'align-items:center}}';
  document.head.appendChild(css);

  // 这些页面没有显式的 <body> 标签,脚本又在内容之前,
  // 执行时 document.body 还是 null —— 必须等 DOM 就绪再插。
  function ready(fn){
    if (document.body) fn();
    else document.addEventListener('DOMContentLoaded', fn);
  }

  // ---- 按角色显示的链接 ----
  //
  // **这只是"不给用不了的人看见入口",不是权限控制。**
  // 真正的门在服务端各接口的 _need —— 前端藏起来的链接谁都绕得过
  // (直接敲地址就行),所以别以为"链接藏了就安全了"。服务端的判断一个都不能省。
  //
  // 以前对所有人都显示"标注""球台",普通用户点进去就是 403。
  //
  // 角色是**照着服务端接口实际要求的角色填的**(2026-09-19 逐个查过),
  // 新加页面照这张表登记,别凭印象:
  //   标注   /api/videos /api/meta /api/label*   -> _need(annotator, admin)
  //   球台   /api/table/*(bg 是 _who + 内联判角色,因为要接 ?t=)-> annotator, admin
  //   管理台 /api/admin/*                        -> _need(admin)   (在右侧,见下)
  //   上传、我的记录:登录即可;没登录点进去页面会提示登录,所以对所有人显示
  var ROLE_LINKS = [
    {href: '/label', text: '标注', roles: ['annotator', 'admin']},
    {href: '/table', text: '球台', roles: ['annotator', 'admin']}
  ];

  var bar = document.createElement('div');
  bar.id = 'tb';
  // 一开始只放所有人都能用的。按角色的那几个等 /api/me 回来再补 ——
  // 反过来(先全显示、再删)的话,普通用户每次开页面都会看到链接闪一下又消失。
  bar.innerHTML =
    '<div class="left" id="tbl">' +
    '<a class="brand" href="/">' +
    '<span class="bfull">乒乓动作分析</span><span class="bshort">首页</span></a>' +
    '<a href="/upload">上传</a><a href="/growth">我的记录</a>' +
    '</div><div class="right" id="tbr"></div>';
  ready(function(){ document.body.insertBefore(bar, document.body.firstChild); });

  fetch('/api/me', {headers:{'X-Token': tok()}})
    .then(function(r){ return r.json(); })
    .then(function(m){
      var r = bar.querySelector('#tbr');
      if (m.logged_in){
        var l = bar.querySelector('#tbl');
        ROLE_LINKS.forEach(function(k){
          if (k.roles.indexOf(m.role) >= 0)
            l.insertAdjacentHTML('beforeend',
              '<a href="' + k.href + '">' + esc(k.text) + '</a>');
        });
        r.innerHTML =
          (m.role === 'admin'
             ? '<a href="/admin">管理台' +
               (m.pending ? '<span class="dot">' + m.pending + '</span>' : '') +
               '</a>'
             : '') +
          '<a class="who" href="/account">' + esc(m.username) + '</a>' +
          '<span class="role r-' + m.role + '">' + (ROLE_CN[m.role]||m.role) + '</span>';
      } else {
        r.innerHTML = '<a href="/account">登录</a>' +
                      '<a class="btn" href="/account?reg=1">注册</a>';
      }
      window.PP_ME = m;
      ready(function(){
        document.dispatchEvent(new CustomEvent('pp-me', {detail: m}));
      });
    })
    .catch(function(){});
})();
