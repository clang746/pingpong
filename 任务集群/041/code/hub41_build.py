# -*- coding: utf-8 -*-
"""任务-041 第 1 步：生成单文件「核对台.html」（顶上切换各主题，iframe 装原页）。

读同一个 hub41_pages.json，写到 E:\\pingpong_data\\_wb_041\\核对台.html。
旧页一个字不改地装在 iframe 里；判断照旧存进各页原来的文件。
"""
from __future__ import unicode_literals

import io
import json
import os
from urllib.parse import quote

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = r"E:\pingpong_data"
OUT = os.path.join(DATA, "_wb_041", "核对台.html")
CFG = os.path.join(HERE, "hub41_pages.json")

TPL = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<link rel="icon" href="data:,">
<title>核对台 · 所有要你判的都在这里</title>
<style>
  *{box-sizing:border-box}
  html,body{height:100%;margin:0}
  body{font:14px/1.6 system-ui,"Microsoft YaHei",sans-serif;background:#f5f6f8;color:#1f2329;
       overflow:hidden}
  button{font:inherit;cursor:pointer;border:1px solid #d5d9e0;background:#fff;color:#1f2329;
         border-radius:6px;padding:3px 10px}
  button:hover{background:#f0f4ff;border-color:#9db8f0}

  /* 左侧窄栏：常驻只有 34px，不再吃掉页面的纵向视野 */
  #rail{position:fixed;left:0;top:0;bottom:0;width:34px;z-index:30;background:#eef2f9;
        border-right:1px solid #dbe1ec;display:flex;flex-direction:column;align-items:center;
        gap:10px;padding:8px 0;user-select:none}
  #rail:hover{background:#e6edfa}
  #railBtn{width:26px;height:30px;padding:0;border:1px solid #c9d5ea;background:#fff;
           border-radius:6px;font-size:15px;line-height:1;flex:none}
  .rlabel{writing-mode:vertical-rl;letter-spacing:2px;font-size:11px;color:#5b6b86;
          cursor:pointer;white-space:nowrap;flex:none}
  .rcur{writing-mode:vertical-rl;font-size:11px;color:#8792a6;white-space:nowrap;
        max-height:42vh;overflow:hidden;text-overflow:ellipsis}

  /* 抽屉是浮层：展开时盖在页面上，不改变 iframe 的尺寸和滚动位置 */
  #drawer{position:fixed;left:34px;top:0;bottom:0;width:340px;max-width:calc(100vw - 50px);
          z-index:50;background:#fff;border-right:1px solid #d5d9e0;
          box-shadow:6px 0 20px rgba(0,0,0,.12);display:flex;flex-direction:column;
          transform:translateX(calc(-100% - 40px));transition:transform .18s ease}
  body.drawer-open #drawer{transform:translateX(0)}
  #shade{position:fixed;left:34px;right:0;top:0;bottom:0;z-index:40;
         background:rgba(15,23,42,.16);display:none}
  body.drawer-open #shade{display:block}
  .dhead{display:flex;align-items:center;gap:8px;padding:8px 10px;flex:none;
         border-bottom:1px solid #e1e4e9}
  .dhead b{font-size:14px;white-space:nowrap}
  .dsub{font-size:11px;color:#6b7280;flex:1}
  #tabs{padding:8px 10px 16px;overflow:auto;flex:1;min-height:0}
  .grp{display:flex;flex-direction:column;gap:5px;margin:6px 0 12px}
  .glabel{color:#6b7280;font-size:12px;padding:2px 0 0;text-align:left;
          border-bottom:1px solid #eef0f4}
  .tab{display:flex;flex-direction:column;align-items:flex-start;gap:1px;width:100%;
       padding:5px 10px;border-radius:8px;text-align:left;
       background:#fafbfc;border:1px solid #e1e4e9}
  .tab .n{font-size:13px;font-weight:500;white-space:nowrap;overflow:hidden;
          text-overflow:ellipsis;max-width:100%}
  .tab .m{font-size:11px;color:#6b7280;white-space:nowrap;overflow:hidden;
          text-overflow:ellipsis;max-width:100%}
  .tab.on{background:#e8f0ff;border-color:#4d7fe0;box-shadow:inset 0 0 0 1px #4d7fe0}
  .tab.done{border-color:#8fd3a6;background:#f0faf3}
  .tab.doing{border-color:#efb257;background:#fff9ec}
  .tab.hist{opacity:.72}
  .tick{color:#0a7a3d;font-weight:600}
  .doing-c{color:#a35c00}
  .zero{color:#8b95a5}

  /* 右侧：一条 38px 的细顶栏 + 占满剩余的核对页面 */
  #wrap{margin-left:34px;height:100%;display:flex;flex-direction:column;min-width:0}
  .bar{display:flex;align-items:center;gap:10px;padding:4px 12px;height:38px;flex:none;
       background:#fff;border-bottom:1px solid #e1e4e9;overflow:hidden}
  h1{font-size:15px;margin:0;font-weight:600;white-space:nowrap}
  .cur{font-size:12px;color:#3d6ac9;background:#eef4ff;padding:1px 9px;border-radius:10px;
       max-width:34vw;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  #stat{margin-left:auto;color:#6b7280;font-size:12px;white-space:nowrap;
        max-width:36vw;overflow:hidden;text-overflow:ellipsis}
  main{flex:1;min-height:0;position:relative;background:#fff}
  #frame{width:100%;height:100%;border:0;display:block;background:#fff}
  #placeholder{position:absolute;inset:0;display:none;padding:32px;overflow:auto;background:#fff}
  #placeholder h2{font-size:16px;margin:0 0 12px}
  #placeholder code{background:#f1f3f5;padding:2px 6px;border-radius:4px;font-size:12px}
  #helpbox{display:none;flex:none;background:#fffbe8;border-bottom:1px solid #e8d68a;
           padding:10px 20px;font-size:13px;color:#5c4300;line-height:1.8}
  .warn{color:#a35c00}
</style>
</head>
<body>
<div id="rail" title="点一下展开核对页列表">
  <button id="railBtn" title="展开 / 收起核对页列表" aria-label="展开核对页列表">☰</button>
  <div class="rlabel" title="点一下展开">核对页 <span id="railCount">…</span></div>
  <div class="rcur" id="railCur"></div>
</div>
<div id="shade" title="点一下收起"></div>
<aside id="drawer">
  <div class="dhead">
    <b>核对页</b><span class="dsub">点一个切过去，选完自动收起</span>
    <button id="btnClose" title="收起（Esc）">收起 ‹</button>
  </div>
  <div id="tabs"></div>
</aside>
<div id="wrap">
  <div class="bar">
    <h1>核对台</h1>
    <span class="cur" id="cur">…</span>
    <span id="stat">读取进度…</span>
    <button id="btnRefresh">刷新进度</button>
    <button id="btnHelp">旧判断怎么搬</button>
  </div>
  <div id="helpbox">
    <b>点一下就存进文件，不用导出</b> · 只在本机 127.0.0.1:8765 · 关掉再开判断还在 ·
    左边那条窄栏点一下展开所有核对页。<br>
    <b>第一次用，请注意：</b>以前用「双击 html」方式判过的页面，判断存在浏览器里。<br>
    想把它们搬进文件，<b>用原来的方式把那些页面各打开一次</b>（小程序开着就行），页面会自动搬过来，
    一条都不会少；不用点导出。搬过一次以后，就一直从核对台用即可。<br>
    <span class="warn">别清浏览器数据。</span>已经存进文件的判断（骨架判断.csv、各页的 判断_自动保存.json）
    一个字都不会被覆盖或删掉。
  </div>
  <main>
    <iframe id="frame" title="核对页面"></iframe>
    <div id="placeholder"></div>
  </main>
</div>
<script>
const PAGES = __PAGES_JSON__;
const HISTORY_TAB = '__history__';
const frame = document.getElementById('frame');
const tabs = document.getElementById('tabs');
const ph = document.getElementById('placeholder');
const stat = document.getElementById('stat');
const curEl = document.getElementById('cur');
const railCur = document.getElementById('railCur');
let current = null;
let statusMap = {};

document.getElementById('railCount').textContent = PAGES.length;

/* 左侧窄栏：默认收起，点一下滑出抽屉；抽屉是浮层，不动 iframe */
function setDrawer(on) { document.body.classList.toggle('drawer-open', !!on); }
function toggleDrawer(e) {
  if (e && e.stopPropagation) e.stopPropagation();
  setDrawer(!document.body.classList.contains('drawer-open'));
}
function setCurrentLabel(name) {
  curEl.textContent = name || '…';
  curEl.title = name || '';
  railCur.textContent = name || '';
}
document.getElementById('rail').onclick = toggleDrawer;
document.getElementById('railBtn').onclick = toggleDrawer;
document.querySelector('.rlabel').onclick = toggleDrawer;
document.getElementById('btnClose').onclick = function () { setDrawer(false); };
document.getElementById('shade').onclick = function () { setDrawer(false); };
document.addEventListener('keydown', function (e) { if (e.key === 'Escape') setDrawer(false); });

function lsGet(k, d) { try { return JSON.parse(localStorage.getItem(k) || 'null') || d; } catch (e) { return d; } }
function lsSet(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} }

function urlOf(p) {
  let u = '/' + encodeURIComponent(p.id) + '/' + encodeURIComponent(p.html).replace(/%2F/g, '/');
  if (p.autosave && p.key) {
    u += '?hub41=' + encodeURIComponent(p.id) + '&hub41_key=' + encodeURIComponent(p.key);
  }
  return u;
}

function groupOrder() {
  const seen = [], out = [];
  PAGES.forEach(function (p) {
    const t = p.topic || '其它';
    if (seen.indexOf(t) < 0) { seen.push(t); out.push({ name: t, pages: [] }); }
    out[seen.indexOf(t)].pages.push(p);
  });
  return out;
}

function meta(p) {
  const s = statusMap[p.id] || {};
  const n = s.count || 0, tot = s.total || 0;
  if (!p.autosave) return { cls: 'hist', text: '只读展示' };
  if (tot && n >= tot) return { cls: 'done', text: '<span class="tick">✓ 已判完</span> ' + n + '/' + tot };
  if (n > 0) return { cls: 'doing', text: '<span class="doing-c">已判 ' + n + (tot ? '/' + tot : '') + ' 条</span>' };
  return { cls: '', text: '<span class="zero">还没判</span>' + (tot ? ' · 共 ' + tot : '') };
}

function renderTabs() {
  let html = '';
  groupOrder().forEach(function (g) {
    html += '<div class="grp"><span class="glabel">' + g.name + '</span>';
    g.pages.forEach(function (p) {
      const m = meta(p), s = statusMap[p.id] || {};
      const last = s.last ? (' · 最后 ' + s.last.slice(5, 16)) : '';
      html += '<button class="tab ' + m.cls + (current === p.id ? ' on' : '') + '" data-id="' + p.id + '">' +
        '<span class="n">' + (p.status === 'superseded' ? '（旧）' : '') + p.name + '</span>' +
        '<span class="m">' + m.text + ' · 任务 ' + p.task + last + '</span></button>';
    });
    html += '</div>';
  });
  html += '<div class="grp"><span class="glabel">全部历史</span>' +
    '<button class="tab hist" data-id="' + HISTORY_TAB + '">所有核对页（含已被替代的）</button></div>';
  tabs.innerHTML = html;
  Array.prototype.forEach.call(tabs.querySelectorAll('.tab'), function (b) {
    b.onclick = function () { open(b.dataset.id); };
  });
}

function savePos(id) {
  if (!id) return;
  const pos = lsGet('hub41_pos', {});
  try {
    const w = frame.contentWindow;
    pos[id] = { y: w.pageYOffset || 0, hash: w.location.hash || '' };
  } catch (e) { pos[id] = { y: 0, hash: '' }; }
  lsSet('hub41_pos', pos);
}

function restorePos(id) {
  const pos = lsGet('hub41_pos', {})[id];
  if (!pos) return;
  try {
    frame.contentWindow.scrollTo(0, pos.y || 0);
    if (pos.hash) frame.contentWindow.location.hash = pos.hash;
  } catch (e) {}
}

function open(id) {
  if (id === HISTORY_TAB) { showHistory(); return; }
  const p = PAGES.filter(function (x) { return x.id === id; })[0];
  if (!p) return;
  savePos(current);
  current = id;
  lsSet('hub41_last', id);
  setCurrentLabel(p.name);
  setDrawer(false);          // 选完立刻收起，把视野全还给核对页面
  ph.style.display = 'none';
  frame.style.display = 'block';
  if (p.standalone) {
    frame.removeAttribute('src');
    ph.style.display = 'block';
    frame.style.display = 'none';
    ph.innerHTML = '<h2>' + p.name + '（请单独打开）</h2>' +
      '<p>这个旧页会主动连接标注平台（8620），和核对台不互通，所以不在这里自动加载。</p>' +
      '<p>路径：<code>E:\\pingpong_data\\' + p.rel + '</code></p>' +
      '<p>' + (p.note || '') + '</p>' +
      '<button onclick="window.open(\'' + urlOf(p) + '\',\'_blank\')">仍然单独打开</button>';
  } else {
    frame.src = urlOf(p);
  }
  renderTabs();
  refresh();
}

function showHistory() {
  savePos(current);
  current = HISTORY_TAB;
  lsSet('hub41_last', HISTORY_TAB);
  setCurrentLabel('全部历史');
  setDrawer(false);
  frame.removeAttribute('src');
  frame.style.display = 'none';
  ph.style.display = 'block';
  let h = '<h2>全部历史：所有核对页都在这里，旧页一张没删</h2>' +
    '<p style="color:#6b7280">点任意一页切过去看；已被别的页替代的也留着，方便倒回去看。</p><ul>';
  PAGES.forEach(function (p) {
    const s = statusMap[p.id] || {};
    h += '<li style="margin:6px 0"><button data-go="' + p.id + '">' + p.name + '</button> ' +
      '<span style="color:#6b7280;font-size:12px">任务 ' + p.task + ' · ' +
      (p.status === 'active' ? '在用' : (p.status === 'superseded' ? '已被替代' : '历史')) +
      ' · 已判 ' + (s.count || 0) + ' 条 · <code>E:\\pingpong_data\\' + p.rel + '</code></span></li>';
  });
  h += '</ul>';
  ph.innerHTML = h;
  Array.prototype.forEach.call(ph.querySelectorAll('button[data-go]'), function (b) {
    b.onclick = function () { open(b.dataset.go); };
  });
  renderTabs();
}

function refresh() {
  fetch('/api/hub41_status', { cache: 'no-store' }).then(function (r) { return r.json(); })
    .then(function (r) {
      if (!r.ok) throw new Error('状态接口没返回');
      statusMap = r.pages || {};
      let n = 0, tot = 0;
      Object.keys(statusMap).forEach(function (k) { n += statusMap[k].count || 0; tot++; });
      stat.textContent = '共 ' + PAGES.length + ' 个页面 · 已登记存档 ' + tot + ' 页 · 合计已判 ' + n + ' 条';
      renderTabs();
    }).catch(function (e) { stat.textContent = '进度读不到：' + e.message; });
}

frame.addEventListener('load', function () { if (current && current !== HISTORY_TAB) restorePos(current); });
document.getElementById('btnRefresh').onclick = refresh;
document.getElementById('btnHelp').onclick = function () {
  const b = document.getElementById('helpbox');
  b.style.display = (b.style.display === 'block') ? 'none' : 'block';
};
window.addEventListener('beforeunload', function () { savePos(current); });

let start = lsGet('hub41_last', 'p038');
if (!PAGES.some(function (p) { return p.id === start; }) && start !== HISTORY_TAB) start = 'p038';
open(start);
refresh();
setInterval(refresh, 30000);
</script>
</body></html>
"""


def main():
    with io.open(CFG, encoding="utf-8") as f:
        pages = json.load(f)["pages"]
    # 页面里只留外壳用得到的字段，减小体积、不把内部说明塞给用户
    slim = [dict(id=p["id"], name=p["name"], topic=p["topic"], task=p["task"],
                 html=p["html"], rel=p["rel"], key=p.get("key", ""),
                 autosave=bool(p.get("autosave")), status=p.get("status", "active"),
                 standalone=bool(p.get("standalone")), note=p.get("note", ""))
            for p in pages]
    html = TPL.replace("__PAGES_JSON__", json.dumps(slim, ensure_ascii=False))
    if not os.path.isdir(os.path.dirname(OUT)):
        os.makedirs(os.path.dirname(OUT))
    with io.open(OUT, "w", encoding="utf-8", newline="") as f:
        f.write(html)
    print("写出 %s（%.1f KB，%d 页）" % (OUT, os.path.getsize(OUT) / 1024.0, len(slim)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
