/* 全站统一顶栏。每个页面只要引一行 <script src="/topbar.js"></script>。
   账号入口固定在右上角 —— 它是全站导航,不是某个页面里的一块内容。 */
(function(){
  var ROLE_CN = {uploader:'普通用户', annotator:'工作人员', admin:'管理员'};

  function esc(s){ return String(s == null ? '' : s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;').replace(/'/g,'&#39;'); }

  function tok(){ try { return localStorage.getItem('pp_token')||''; } catch(e){ return ''; } }

  // ---- 纸张皮（宣纸米黄） ----
  //
  // 页面 <html> 上写了 data-skin="paper" 才走纸张这一支。**没写的页面走原来的代码，
  // 插进页面的样式和顶栏 HTML 和以前逐字节一样**（下面 css.textContent 的后半截、
  // bar.innerHTML 都是原样，纸张分支只在前面多一个判断）。
  //
  // 换皮的页面要把 <html data-skin="paper"> 写在这个脚本之前（紧跟 <!doctype html>）：
  // 这里是边解析边执行的，写在后面就读不到，顶栏会是深色的。
  //
  // 纸张这一支的颜色全部从 tokens.css 的纸张皮变量取。回退值 = 纸张皮的定义值
  // （python analysis/check_tokens.py 会逐个核对），所以 tokens.css 万一没加载上，
  // 顶栏也还是纸张的样子，不会半深半浅。
  //
  // 和深色那一支的区别只有外观：
  //   1. 站名前加球拍标志（红胶皮那面朝外，露一圈木色底板，旁边一个球）；
  //      窄屏 ≤560px 不显示 —— 站名换成「首页」时宽度要和原来一样，
  //      390px 宽管理员一行要放下 首页 上传 我的记录 标注 球台 + 管理台（红点） + 用户名。
  //   2. 底边换成拍面的侧边：红胶皮 1px / 底板 2px / 黑胶皮 1px，所以下内边距多 4px。
  //   3. 身份胶囊的规则限定在 #tb 里。深色那一支的 .r-uploader/.r-annotator/.r-admin
  //      是不带 #tb 的全局规则，排在 <head> 最后，会盖掉账号页、管理台自己的同名胶囊；
  //      纸张这一支不再盖，页面里的胶囊归页面自己的规则管。
  //      胶囊的描边用 inset 阴影画，不占尺寸，顶栏高度不会因此变。
  //   4. 窄屏 ≤560px：文字链接的点击区扩到 40px 高（样子和位置不变，见 paperCss 末尾）；
  //      注册按钮按边框盒算 40px 高（原来实际 50px），未登录时顶栏从 70px 回到 60px。
  // 导航项、按身份补链接的顺序和时机、红点、窄屏规则、字体字号全部照旧。
  var de = document.documentElement;
  var PAPER = !!(de && de.dataset && de.dataset.skin === 'paper');

  // 品牌标志。颜色由下面 #tb .brand .rk-* 的规则给（CSS 压得过 SVG 的属性）
  var BRAND_SVG =
    '<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">' +
    '<circle class="rk-ball" cx="5" cy="5.4" r="2.3" stroke-width=".9"/>' +
    '<g transform="rotate(45 12 12)">' +
    '<ellipse class="rk-wood" cx="12" cy="8.6" rx="6.9" ry="7.4"/>' +
    '<ellipse class="rk-red" cx="12" cy="8.6" rx="6.1" ry="6.6"/>' +
    '<path class="rk-wood" d="M10.3 14.4h3.4l-.5 1.8h-2.4z"/>' +
    '<path class="rk-wood" d="M10.8 15.9h2.4l.6 6.7q-1.8 .9-3.6 0z"/>' +
    '<path class="rk-ply" d="M11.6 16.4v6.3M12.4 16.4v6.3" fill="none" stroke-width=".5"/>' +
    '</g></svg>';

  function paperCss(){
    return '#tb{position:sticky;top:0;z-index:99;display:flex;align-items:center;' +
     'overflow:hidden;' +
     'justify-content:space-between;gap:14px;padding:10px 20px 14px;' +
     'background-color:var(--surface, #f9f4e7);' +
     'background-image:linear-gradient(var(--racket-red, #c8322b),var(--racket-red, #c8322b)),' +
     'linear-gradient(var(--racket-wood, #c99a62),var(--racket-wood, #c99a62)),' +
     'linear-gradient(var(--racket-black, #1c1c1e),var(--racket-black, #1c1c1e));' +
     'background-size:100% 1px,100% 2px,100% 1px;background-repeat:no-repeat;' +
     'background-position:0 calc(100% - 3px),0 calc(100% - 1px),0 100%;' +
     'font:14px/1.5 system-ui,"Microsoft YaHei",sans-serif}' +
     '#tb a{color:var(--text-3, #4f4535);text-decoration:none;margin-right:16px}' +
     '@media (hover:hover){#tb a:hover{color:var(--accent-text-3, #244d88)}}' +
     '#tb .brand{display:inline-flex;align-items:center;gap:6px;' +
     'color:var(--text, #2a2419);font-weight:600;margin-right:22px}' +
     '#tb .brand svg{width:20px;height:20px;flex:none}' +
     '#tb .brand .rk-ball{fill:#fffdf6;stroke:var(--text-3, #4f4535)}' +
     '#tb .brand .rk-wood{fill:var(--racket-wood, #c99a62)}' +
     '#tb .brand .rk-red{fill:var(--racket-red, #c8322b)}' +
     '#tb .brand .rk-ply{stroke:var(--racket-wood-2, #8c5f33)}' +
     '#tb .left{display:flex;align-items:center;flex:0 0 auto;min-width:0}' +
     '#tb .right{display:flex;align-items:center;gap:12px;margin-left:auto;' +
     'flex:1 1 auto;justify-content:flex-end;min-width:0;overflow:hidden}' +
     '#tb .who{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:9em}' +
     '#tb .right a{margin:0}' +
     '#tb .btn{background:var(--accent, #2b5797);color:var(--on-accent, #ffffff);' +
     'padding:6px 14px;border-radius:6px}' +
     '@media (hover:hover){#tb .btn:hover{background:var(--accent-hover, #21467b);color:var(--on-accent, #ffffff)}}' +
     '#tb .role{padding:2px 9px;border-radius:20px;font-size:12px}' +
     '#tb .dot{display:inline-block;min-width:18px;height:18px;line-height:18px;' +
     'text-align:center;background:var(--danger-3, #a5221c);color:var(--on-accent, #ffffff);' +
     'border-radius:9px;font-size:11px;font-weight:700;padding:0 5px;margin-left:4px;' +
     'vertical-align:1px}' +
     '#tb .r-uploader{background:var(--hover, #eeebe2);color:var(--text-3, #4f4535);' +
     'box-shadow:inset 0 0 0 1px var(--border-strong, #c8b994)}' +
     '#tb .r-annotator{background:var(--ok-bg, #e2e8d9);color:var(--ok, #2a6637);' +
     'box-shadow:inset 0 0 0 1px var(--ok-border, #93af91)}' +
     '#tb .r-admin{background:var(--warn-bg-3, #e7e1d0);color:var(--warn, #6b5300);' +
     'box-shadow:inset 0 0 0 1px var(--warn-border, #ab9c75)}' +
     '#tb a,#tb .role{white-space:nowrap}' +
     '#tb .brand{overflow:hidden;text-overflow:ellipsis}' +
     '#tb .bshort{display:none}' +
     '@media(max-width:560px){#tb{padding:8px 10px 12px;font-size:13px;gap:8px}' +
     '#tb .bfull{display:none}#tb .bshort{display:inline}' +
     '#tb .brand{margin-right:14px}#tb a{margin-right:12px}' +
     '#tb .brand svg{display:none}' +
     '#tb .role{display:none}' +
     // 注册按钮：原来的本意是「点击区做到 40px」（见深色那一支的注释），但 min-height 只管内容区，
     // 再加上下各 5px 内边距实际是 50px 高，未登录时顶栏被撑到 70px。纸张这一支按边框盒算，正好 40px
     '#tb .btn{padding:5px 11px;min-height:40px;display:inline-flex;' +
     'align-items:center;box-sizing:border-box}' +
     // 手机上文字链接的点击区扩到 40px 高，**样子和位置一像素都不动**：
     // 链接自己加内边距、再用同样大的负外边距抵掉，占的位置不变，能点的范围变大。
     // 上 8px 正好够到顶栏顶边（顶栏上内边距 8px），下 12.5px：登录后顶栏只有 39.5px 高，
     // 要到 40px 得伸出顶栏底边 0.5px，所以顶栏和右块竖直方向不再裁切，横向照旧裁（clip）。
     // 左右各 6px 正好填满链接之间 12px 的空隙，相邻两个不重叠。
     // 不认识 overflow:clip 的旧浏览器整段跳过，和原来一样。
     '@supports (overflow:clip){' +
     '#tb,#tb .right{overflow-x:clip;overflow-y:visible}' +
     '#tb .left a,#tb .right a:not(.btn){padding:8px 6px 12.5px;' +
     'margin-top:-8px;margin-bottom:-12.5px}' +
     '#tb .left a{margin-left:-6px;margin-right:6px}' +
     '#tb .left .brand{margin-right:8px}' +
     '#tb .right a:not(.btn){margin-left:-6px;margin-right:-6px}}}';
  }

  var css = document.createElement('style');
  css.textContent = PAPER ? paperCss() :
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
    '<a class="brand" href="/">' + (PAPER ? BRAND_SVG : '') +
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
