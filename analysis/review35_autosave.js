/* 任务-035 共用脚本：一勾选就存进文件（不打开任何图，只处理数据）
 *
 * 由 review35_patch.py 插到三个网页 <head> 最前面，同步执行。
 * 不改网页原来的逻辑，只做三件事：
 *   1) 从本机小程序打开时，同步取回已存的判断塞进 localStorage，网页照常读；
 *   2) 包住 localStorage.setItem，网页每次存浏览器就顺手 POST 给小程序；
 *   3) 还是用 file:// 双击打开时，顶部黄条提醒，但若小程序开着照样把旧数据搬过去。
 */
(function () {
  'use strict';

  // 页名 → localStorage 键。以后加页只加一行。
  var CFG = {
    p025: { key: 'pp025_cmp' },
    p027: { key: 'pp_depth27_judge' },
    p028: { key: 'sam28_judge_v1' },
    p032: { key: 'pp040_notes' },
    p036: { key: 'pp036_table' },
    p036r2: { key: 'pp036_r2' }
  };

  var href = location.href;
  // 捕获组要含完整的三位编号：/p025/… 或 file://…/_wb_025/…
  var m = href.match(/\/p(025|027|028|032|036r2|036)\//);
  var PAGE = m ? 'p' + m[1] : null;
  if (!PAGE) {
    // 任务-040 的对比页放在 _wb_040/对比页 下（目录号 040，页名 p032，两者不同）
    var m2 = href.match(/_wb_(025|027|028|036|040)/);
    if (m2) { PAGE = (m2[1] === '040') ? 'p032' : ('p' + m2[1]); }
  }
  // 036 的两页在同一个目录里：文件名是「第二轮.html」的是 p036r2（11-08 值班合并时补，
  // 不补的话第二轮页会被认成 p036，用错存储键，判断存不进文件）
  if (PAGE === 'p036') {
    var dh = href; try { dh = decodeURIComponent(href); } catch (e) {}
    if (/第二轮\.html/.test(dh)) { PAGE = 'p036r2'; }
  }
  var KEY = (PAGE && CFG[PAGE]) ? CFG[PAGE].key : null;

  // ---- 任务-041（只加，不改上面的表和页名识别）：核对台登记的页 ----
  // 核对台 iframe 地址形如 /p029/核对页.html?hub41=p029&hub41_key=<编码后的键>；
  // 从 file:// 双击打开旧页时，参数写在 <script src="...?hub41=..."> 上，同样认得出来，
  // 这样旧浏览器里的判断还能自动搬进文件。以后新页只要在 hub41_pages.json 加一条，
  // 不必再改这个共用文件。
  function hub41_query(u) {
    var out = {}, s = String(u || '').split('?')[1] || '', i, kv;
    var arr = s.split('&');
    for (i = 0; i < arr.length; i++) {
      kv = arr[i]; var j = kv.indexOf('=');
      if (j > 0) { out[kv.slice(0, j)] = kv.slice(j + 1); }
    }
    return out;
  }
  var HQ = hub41_query(href);
  try {
    var HQ2 = hub41_query(document.currentScript && document.currentScript.src);
    for (var hk in HQ2) {
      if (Object.prototype.hasOwnProperty.call(HQ2, hk) && !(hk in HQ)) { HQ[hk] = HQ2[hk]; }
    }
  } catch (e) {}
  if (!PAGE && HQ.hub41 && /^p[0-9a-z]+$/i.test(HQ.hub41)) { PAGE = HQ.hub41; }
  if (HQ.hub41_key) {
    try { KEY = decodeURIComponent(HQ.hub41_key); } catch (e) { KEY = HQ.hub41_key; }
  }
  if (PAGE && KEY && !CFG[PAGE]) { CFG[PAGE] = { key: KEY }; }

  // 从本机小程序打开（正式是 8765；测试实例可能显式用别的端口，照样同源）
  var VIA = /^http:\/\/127\.0\.0\.1(:\d+)?\//.test(href);
  // 还是双击 file:// 打开时：小程序正好开着也照样把旧数据发过去存
  var BASE = VIA ? '' : 'http://127.0.0.1:8765';
  var API = BASE + '/api/';

  if (!PAGE) { return; }   // 认不出是哪一页就完全不插手，绝不动用户数据

  var _origSet = Storage.prototype.setItem;
  var _origGet = Storage.prototype.getItem;
  var booting = true;      // 启动期间写 localStorage 不算用户点击，不触发保存
  var clearFlag = false;   // 用户确认「清空」后才升起，服务端才允许变少

  function parse(s) {
    try {
      var d = JSON.parse(s || '{}');
      return (d && typeof d === 'object' && !Array.isArray(d)) ? d : {};
    } catch (e) { return {}; }
  }

  function raw() {
    try { return _origGet.call(window.localStorage, KEY) || ''; } catch (e) { return ''; }
  }

  // 只增不减：以 base 为准，把 extra 里 base 没有的行、以及空着的字段补上。
  function merge(base, extra) {
    var out = {}, k, i;
    for (k in base) { if (Object.prototype.hasOwnProperty.call(base, k)) out[k] = base[k]; }
    for (k in extra) {
      if (!Object.prototype.hasOwnProperty.call(extra, k)) continue;
      if (!(k in out)) { out[k] = extra[k]; continue; }
      var a = out[k], b = extra[k];
      if (a && b && typeof a === 'object' && typeof b === 'object') {
        var mm = {}, j;
        for (j in a) { if (Object.prototype.hasOwnProperty.call(a, j)) mm[j] = a[j]; }
        for (j in b) {
          if (!Object.prototype.hasOwnProperty.call(b, j)) continue;
          if (!mm[j] && b[j]) mm[j] = b[j];
        }
        out[k] = mm;
      }
    }
    return out;
  }

  function xhr(method, url, body, sync) {
    var x = new XMLHttpRequest();
    // open 的第三参数是 async：要同步就传 false（以前写反过，导致读不到响应）
    x.open(method, url, !sync);
    // text/plain 是 CORS 简单请求，file:// (来源 null) 不用预检
    x.setRequestHeader('Content-Type', 'text/plain;charset=utf-8');
    if (!sync) { try { x.timeout = 3000; } catch (e) {} }
    x.send(body === null ? null : body);
    if (x.status === 0) { throw new Error('连不上本机小程序'); }
    return x.responseText;
  }

  // 页面右上角的状态条（绿=已存，红=没存）
  var box = null;
  function onReady(fn) {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', fn);
    } else { fn(); }
  }
  function tip(text, ok) {
    onReady(function () {
      if (!document.body) return;
      if (!box) {
        box = document.createElement('div');
        box.id = 'review35_tip';
        box.style.cssText = 'position:fixed;top:8px;right:8px;z-index:2147483647;' +
          'font:600 13px/1.5 "Microsoft YaHei",sans-serif;padding:7px 12px;' +
          'border-radius:6px;box-shadow:0 2px 8px rgba(0,0,0,.18);max-width:60vw';
        document.body.appendChild(box);
      }
      box.style.background = ok ? '#dff5e5' : '#ffe0e0';
      box.style.color = ok ? '#0a7a3d' : '#b00020';
      box.style.border = '1px solid ' + (ok ? '#8fd3a6' : '#f3a6a6');
      box.textContent = text;
      box.style.display = text ? 'block' : 'none';
    });
  }

  function postSave(obj, isMerge, isClear) {
    var body = JSON.stringify({ page: PAGE, data: obj,
                                merge: !!isMerge, clear: !!isClear });
    try {
      var txt = xhr('POST', API + 'save?page=' + PAGE, body, true);  // 同步，保证顺序不乱
      var r = JSON.parse(txt);
      if (!r.ok) {
        tip(r.error || '这次没存：小程序返回了失败', false);
      } else {
        var t = new Date();
        var hh = ('0' + t.getHours()).slice(-2) + ':' + ('0' + t.getMinutes()).slice(-2) +
                 ':' + ('0' + t.getSeconds()).slice(-2);
        var extra = r.merged ? ('　已从旧数据搬过来 ' + r.merged + ' 条') : '';
        tip('已存 ✓ ' + hh + extra, true);
      }
    } catch (e) {
      if (VIA) {
        tip('没存进文件：' + (e && e.message ? e.message : e) + '（浏览器里这份还在）', false);
      }
      // file:// 且小程序没开：静默，黄条已经在提醒
    }
  }

  // ---- 启动：把已存的判断和浏览器里旧的数据合到一起，一条都不丢 ----
  var before = parse(raw());
  var serverData = {};
  if (VIA) {
    try {
      var t = xhr('GET', API + 'load?page=' + PAGE, null, true);   // 同步，网页原来的代码还没跑
      var r = JSON.parse(t);
      if (r.ok && r.data) serverData = r.data;
    } catch (e) {
      tip('读不到已存的判断：' + (e && e.message ? e.message : e), false);
    }
  }
  // 以服务端（含 csv 导入）为准，把浏览器里独有的行补进来
  var all = merge(serverData, before);
  try { _origSet.call(window.localStorage, KEY, JSON.stringify(all)); } catch (e) {}

  booting = false;

  // 包住 setItem：网页每存一次浏览器，就立刻同步存进文件
  Storage.prototype.setItem = function (k, v) {
    var ret = _origSet.apply(this, arguments);
    if (!booting && this === window.localStorage && k === KEY) {
      // 页面也可以主动升起 window.__review35_clear（例如 028 的「清空这一段」），
      // 明确表示这是用户要清空，服务端才允许已判行数变少。
      postSave(parse(v), false, clearFlag || !!window.__review35_clear);
    }
    return ret;
  };

  onReady(function () {
    // 黄条：还是双击 file:// 打开的，提醒换用 bat（但不禁止，下面照样发）
    if (!VIA) {
      var bar = document.createElement('div');
      bar.id = 'review35_bar';
      bar.style.cssText = 'position:fixed;top:0;left:0;right:0;z-index:2147483646;' +
        'background:#ffe680;color:#5c4300;border-bottom:2px solid #d9b400;' +
        'padding:9px 14px;font:600 14px/1.6 "Microsoft YaHei",sans-serif;text-align:center';
      bar.textContent = '现在不会自动存，请双击项目里的「核对网页.bat」打开';
      document.body.insertBefore(bar, document.body.firstChild);
      document.body.style.paddingTop = '46px';
    }

    // 把浏览器里旧的内容主动搬一次（同一行两边都有，服务端已有的为准，只增不减）
    var keys = Object.keys(before);
    if (keys.length || VIA) {
      postSave(all, true, false);
    }

    // 025 的「清空」按钮：先弹确认，确认后才带明确标记，服务端才允许变少
    if (PAGE === 'p025' && typeof window.clr === 'function') {
      var _clr = window.clr;
      window.clr = function () {
        if (!window.confirm('确定清空这一页的全部判断吗？\n' +
                            '清空前的内容已经存在文件里，可以从「判断_记录.jsonl」找回。')) return;
        clearFlag = true;
        try { _clr(); } finally { clearFlag = false; }
      };
    }
  });
})();
