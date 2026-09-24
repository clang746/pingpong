// 标注台冒烟测试的执行器:在 node 的 vm 里跑页面脚本,用假 DOM 顶着。
//
// ## 为什么不是"静态查一遍"
//
// 标注台被改坏过三次,**三次都是界面看着正常、其实什么都点不动**。
// 前两次是语法错误(整个 script 块不执行),第三次最阴:
//
//   函数 prog 被嵌套定义在 renderList 里面,而 showVideoTag 在外面调它。
//   链路是 bumpLabeled -> setLabeled -> showVideoTag -> prog,
//   而 bumpLabeled 在**接口返回之后**才跑 —— 所以**标注已经存进库了**,
//   然后报 ReferenceError,界面不刷新。组员以为没存上,重复点。
//
// 这一类只有**真的调一次**才暴露:静态扫描看不出"这个名字此刻在不在作用域里"。
// 所以这里的做法是把页面脚本真跑起来,再真调几个关键入口。
//
// ## 假 DOM 的取舍
//
// 元素按 id 记住状态(`q('vid').value = 'x'` 之后读得回来)—— 不这么做的话
// 上面那条链路走不到 prog(`showVideoTag` 只在 `name === q('vid').value` 时才调)。
//
// 未知属性返回 undefined 而不是再造一个桩:让"页面用了我没想到的 DOM API"
// 直接炸出来,而不是被桩悄悄吞掉。代价是我得把用到的 API 补全,
// 但这正是"测试能不能抓住问题"的前提。
//
// 不装 jsdom/playwright(用户环境里没有,也不为这个装)。

const fs = require('fs');
const vm = require('vm');
const path = require('path');

// ---- 假 DOM ---------------------------------------------------------------

function mkClassList() {
  const s = new Set();
  return {
    add(c) { s.add(c); },
    remove(c) { s.delete(c); },
    contains(c) { return s.has(c); },
    toggle(c, on) {
      if (on === undefined) { s.has(c) ? s.delete(c) : s.add(c); }
      else if (on) { s.add(c); } else { s.delete(c); }
      return s.has(c);
    },
  };
}

function mkEl(id, tag) {
  const store = {
    id: id || '', tagName: (tag || 'div').toUpperCase(),
    textContent: '', innerHTML: '', innerText: '', value: '',
    checked: false, disabled: false, hidden: false, className: '',
    currentTime: 0, duration: 0, paused: true, src: '',
    videoWidth: 640, videoHeight: 360,
    offsetWidth: 800, offsetHeight: 40, scrollTop: 0,
    children: [], dataset: {},
  };
  const style = new Proxy({}, {
    get: (t, k) => (k in t ? t[k] : ''),
    set: (t, k, v) => { t[k] = v; return true; },
  });
  const classList = mkClassList();
  const api = {
    style, classList,
    appendChild(x) { store.children.push(x); return x; },
    insertBefore(x) { store.children.push(x); return x; },
    removeChild() {}, remove() {}, replaceChildren() { store.children = []; },
    addEventListener() {}, removeEventListener() {}, dispatchEvent() { return true; },
    setAttribute(k, v) { store[k] = v; }, getAttribute(k) { return k in store ? store[k] : null; },
    removeAttribute(k) { delete store[k]; }, hasAttribute(k) { return k in store; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    getElementsByTagName() { return []; },
    closest() { return null; },
    contains() { return false; },
    focus() {}, blur() {}, click() {}, select() {},
    play() { return Promise.resolve(); }, pause() {}, load() {},
    scrollIntoView() {},
    getBoundingClientRect() {
      return { top: 0, left: 0, width: 800, height: 40, bottom: 40, right: 800, x: 0, y: 0 };
    },
    getContext() { return mkCanvasCtx(); },
    insertAdjacentHTML() {},
    cloneNode() { return mkEl(id, tag); },
  };
  return new Proxy(store, {
    get(t, k) {
      if (k === '__isEl') return true;
      if (k in api) return api[k];
      if (k in t) return t[k];
      return undefined;
    },
    set(t, k, v) { t[k] = v; return true; },
    has(t, k) { return (k in api) || (k in t); },
  });
}

function mkCanvasCtx() {
  const noop = () => {};
  return new Proxy({}, {
    get: (t, k) => (k in t ? t[k] : noop),
    set: (t, k, v) => { t[k] = v; return true; },
  });
}

// ---- 假接口:形状照 backend/server.py 的真返回 ------------------------------
//
// **形状对不上等于没测。** 前端是按真返回的字段写的(res.d.replaced、
// meta.labels 里的中文键名……),桩造得不像,测试会在"字段不存在"上假过,
// 真正的作用域问题反而走不到。

function fakeRoutes(state) {
  return [
    // GET /api/videos —— server.py 的 out.append({...})
    [/^\/api\/videos/, () => ([
      {
        name: state.vid, subset: '测试场次', skeleton: true,
        labeled: 3, labeled_hand: 3, strokes: 10, lstatus: '',
        duration: 30.0, quality_note: '',
      },
      {
        name: '1002', subset: '测试场次', skeleton: false,
        labeled: 0, labeled_hand: 0, strokes: 8, lstatus: 'done',
        duration: 20.0, quality_note: '',
      },
    ])],
    // GET /api/meta/{vid}
    [/^\/api\/meta\//, () => ({
      name: state.vid,
      // **是数字数组,不是对象数组。** server.py 的 _hints() 返回
      // `[round(c/f - 0.12, 2) for c in ...]`,页面直接 t.toFixed(1)。
      // 第一版按对象造,测试立刻报 t.toFixed is not a function ——
      // 桩造得不像,测的就不是真东西。
      hints: [1.5, 4.2, 8.0],
      labels: [{
        id: 501, '视频文件名': state.vid, '时间点秒': 1.5,
        '动作类型': '反手推挡', '身体动作是否规范': '规范',
        '主要姿态缺陷': '', '非姿态问题': '', '备注': '',
      }],
      duration: 30.0, width: 1280, height: 720,
      subset: '测试场次', lstatus: '', strokes: 10,
    })],
    [/^\/api\/keypoints\//, () => ({ has: false })],
    [/^\/api\/persons\/[^/]+\/log/, () => ({ staff: [], self: [] })],
    [/^\/api\/persons\//, () => ({ has: false, reason: '这段视频还没跑多人骨架' })],
    [/^\/api\/trash\//, () => ([])],
    // POST /api/label -> {"ok": True, "id": lid, "replaced": replaced}
    [/^\/api\/label_batch_undo/, () => ({ ok: true, removed: 0 })],
    [/^\/api\/label_batch/, () => ({ ok: true, batch_id: 'b1', added: 5, skipped: 1, replaced: [] })],
    [/^\/api\/label/, () => ({ ok: true, id: 777, replaced: [] })],
    // POST /api/delete -> {"ok": True, "removed": ...}
    [/^\/api\/delete/, () => ({ ok: true, removed: 1, id: 501 })],
    [/^\/api\/restore/, () => ({ ok: true, video: state.vid, replaced: [] })],
    [/^\/api\/video_status/, () => ({ ok: true, status: 'done' })],
    [/^\/api\/me/, () => ({ logged_in: true, role: 'annotator', username: 'tester' })],
  ];
}

function mkFetch(state) {
  const routes = fakeRoutes(state);
  return function fetch(url, opt) {
    state.calls.push({ url: String(url), method: (opt && opt.method) || 'GET' });
    const u = String(url);
    for (const [re, fn] of routes) {
      if (re.test(u)) {
        const body = fn();
        return Promise.resolve({
          ok: true, status: 200,
          json: () => Promise.resolve(body),
          text: () => Promise.resolve(JSON.stringify(body)),
        });
      }
    }
    // 没配到的接口**不当成功**:否则前端新加一个接口,测试会默默放过
    state.unrouted.push(u);
    return Promise.resolve({
      ok: false, status: 404,
      json: () => Promise.resolve({ error: '测试桩没有这个接口:' + u }),
      text: () => Promise.resolve(''),
    });
  };
}

// ---- 搭 vm 上下文 ----------------------------------------------------------

function buildContext(state) {
  const els = new Map();
  function getEl(id) {
    if (!els.has(id)) els.set(id, mkEl(id));
    return els.get(id);
  }
  const doc = {
    getElementById: getEl,
    createElement: (tag) => mkEl('', tag),
    createTextNode: () => mkEl('', 'text'),
    querySelector: () => null,
    querySelectorAll: () => [],
    getElementsByTagName: () => [],
    getElementsByClassName: () => [],
    addEventListener: () => {},
    removeEventListener: () => {},
    body: mkEl('body', 'body'),
    documentElement: mkEl('html', 'html'),
    head: mkEl('head', 'head'),
    readyState: 'complete',
    cookie: '',
  };
  const storage = new Map();
  const ctx = {
    console: {
      log: (...a) => state.logs.push(a.join(' ')),
      warn: (...a) => state.logs.push('WARN ' + a.join(' ')),
      error: (...a) => state.logs.push('ERROR ' + a.join(' ')),
      info: () => {}, debug: () => {},
    },
    document: doc,
    localStorage: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
      removeItem: (k) => storage.delete(k),
      clear: () => storage.clear(),
    },
    sessionStorage: {
      getItem: () => null, setItem: () => {}, removeItem: () => {}, clear: () => {},
    },
    location: { href: 'http://localhost/label', pathname: '/label', search: '', hash: '',
                origin: 'http://localhost', reload: () => {}, assign: () => {} },
    navigator: { userAgent: 'node-smoke', language: 'zh-CN', maxTouchPoints: 0 },
    fetch: mkFetch(state),
    // alert/confirm/prompt:**记下来但不阻塞**。confirm 默认返回 true ——
    // 要的是"确认之后那条路径能不能跑通",返回 false 等于整条路径没测。
    alert: (m) => state.alerts.push(String(m)),
    confirm: (m) => { state.confirms.push(String(m)); return true; },
    prompt: (m, d) => { state.prompts.push(String(m)); return d === undefined ? '1' : d; },
    setTimeout: (fn) => { if (typeof fn === 'function') state.timers.push(fn); return 0; },
    clearTimeout: () => {}, setInterval: () => 0, clearInterval: () => {},
    requestAnimationFrame: () => 0, cancelAnimationFrame: () => {},
    URLSearchParams, FormData: function () { this.append = () => {}; },
    Blob: function () {}, URL: { createObjectURL: () => 'blob:x', revokeObjectURL: () => {} },
    Math, JSON, Date, Object, Array, String, Number, Boolean, RegExp, Error,
    Promise, Map, Set, isNaN, isFinite, parseInt, parseFloat, encodeURIComponent,
    decodeURIComponent, Symbol,
    // 页面真正用到的浏览器全局。**缺一个就会假报一个"页面出错"** ——
    // 第一次跑就栽在这:CSS.escape 和 innerHeight 没搭,
    // 报出来像是 bumpLabeled/save/del 全挂了,其实是桩不全。
    // 补桩的原则:行为要像真的(CSS.escape 真的转义),不能只给个空函数,
    // 否则页面拿到的结果不对,后面的分支就走偏了。
    CSS: {
      escape: (s) => String(s).replace(/[^\w-]/g, (c) => '\\' + c),
      supports: () => true,
    },
    innerWidth: 1280, innerHeight: 800, outerWidth: 1280, outerHeight: 900,
    scrollX: 0, scrollY: 0, devicePixelRatio: 1,
    Event: function Event(type) { this.type = type; },
    CustomEvent: function CustomEvent(type, o) { this.type = type; this.detail = (o || {}).detail; },
    getComputedStyle: () => new Proxy({}, { get: (t, k) => (k in t ? t[k] : '') }),
    matchMedia: () => ({ matches: false, addListener() {}, removeListener() {},
                         addEventListener() {}, removeEventListener() {} }),
    performance: { now: () => 0 },
  };
  ctx.window = ctx;          // skel.js 靠 window.SKEL 暴露,必须让 window 就是全局
  ctx.globalThis = ctx;
  ctx.self = ctx;
  return vm.createContext(ctx);
}

// ---- 跑 ---------------------------------------------------------------------

function main() {
  const cfgPath = process.argv[2];
  const cfg = JSON.parse(fs.readFileSync(cfgPath, 'utf8'));
  const state = {
    vid: '1001', calls: [], unrouted: [], logs: [],
    alerts: [], confirms: [], prompts: [], timers: [],
  };
  const ctx = buildContext(state);
  const result = { stage: '', ok: false, errors: [], probes: [], notes: [] };

  // 先跑外部脚本(skel.js / topbar.js),再跑页内脚本 —— 和浏览器同序
  for (const ext of cfg.externals || []) {
    try {
      vm.runInContext(fs.readFileSync(ext, 'utf8'), ctx, { filename: path.basename(ext) });
    } catch (e) {
      result.stage = '外部脚本';
      result.errors.push({ where: path.basename(ext), msg: String(e && e.message || e) });
      console.log(JSON.stringify(result));
      return;
    }
  }

  // 页内脚本。padded 文件的行号已经和 html 对齐
  try {
    vm.runInContext(fs.readFileSync(cfg.inline, 'utf8'), ctx,
                    { filename: cfg.htmlName || 'label_ui.html' });
  } catch (e) {
    result.stage = '页内脚本执行';
    result.errors.push({
      where: cfg.htmlName || 'label_ui.html',
      msg: String(e && e.message || e),
      stack: String(e && e.stack || '').split('\n').slice(0, 4).join('\n'),
    });
    console.log(JSON.stringify(result));
    return;
  }

  // 顶层必须存在的函数。**少一个就说明它被嵌进别的函数里了** ——
  // 那正是第三类坑的形态。
  for (const name of cfg.required || []) {
    if (typeof ctx[name] !== 'function') {
      result.errors.push({
        where: name,
        msg: '顶层没有函数 ' + name + '(要么没定义,要么被嵌套在别的函数里面了)',
      });
    }
  }

  // ---- 真调一次:第三类坑只有这样才暴露 ----
  const probes = [];
  function probe(name, fn) {
    try {
      const r = fn();
      if (r && typeof r.then === 'function') {
        return r.then(() => { probes.push({ name, ok: true }); },
                      (e) => { probes.push({ name, ok: false, msg: String(e && e.message || e),
                                             stack: String(e && e.stack || '').split('\n').slice(0, 3).join(' | ') }); });
      }
      probes.push({ name, ok: true });
    } catch (e) {
      probes.push({ name, ok: false, msg: String(e && e.message || e),
                    stack: String(e && e.stack || '').split('\n').slice(0, 3).join(' | ') });
    }
    return Promise.resolve();
  }

  // 造出"链路能走到底"的前提条件:
  //   ALL 里有这段视频、labeled 非 0(prog 只在 labeled 为真时被调)、
  //   #vid 的值等于这段视频名(showVideoTag 只在相等时才调)
  function seed() {
    ctx.ALL = [{ name: state.vid, subset: '测试场次', skeleton: true,
                 labeled: 3, labeled_hand: 3, strokes: 10, lstatus: '',
                 duration: 30.0 }];
    ctx.document.getElementById('vid').value = state.vid;
    ctx.document.getElementById('note').value = '冒烟测试';
    ctx.document.getElementById('defect').value = '';
    ctx.document.getElementById('nonpose').value = '';
    ctx.labels = [{ id: 501, '视频文件名': state.vid, '时间点秒': 1.5,
                    '动作类型': '反手推挡', '身体动作是否规范': '规范',
                    '主要姿态缺陷': '', '非姿态问题': '', '备注': '' }];
    ctx.cur = { tech: '反手推挡', ok: '规范' };
    ctx.V.currentTime = 1.5;
    ctx.V.duration = 30.0;
    ctx.VMODE = 'todo';
    ctx.meta = { name: state.vid, labels: ctx.labels, hints: [1.5, 4.2], duration: 30.0 };
  }

  (async () => {
    try { seed(); } catch (e) {
      result.errors.push({ where: '准备数据', msg: String(e && e.message || e) });
    }
    // bumpLabeled 放在最前面:历史上第三类坑就死在这条链路
    // (bumpLabeled -> setLabeled -> showVideoTag -> prog)
    await probe('bumpLabeled(真实链路)', () => ctx.bumpLabeled(state.vid, 1));
    await probe('prog(进度文案)', () => ctx.prog({ labeled: 3, strokes: 10 }));
    await probe('setLabeled', () => ctx.setLabeled(state.vid, 4));
    await probe('save(保存一拍)', () => ctx.save());
    await probe('del(删除一条)', () => ctx.del(1.5));
    await probe('batchStart(开批量)', () => ctx.batchStart());
    await probe('batchApply(批量确认)', () => ctx.batchApply());
    await probe('renderList(列表)', () => ctx.renderList(ctx.ALL, []));
    await probe('showVideoTag(顶部)', () => ctx.showVideoTag());

    result.probes = probes;
    result.stage = '完成';
    result.unrouted = state.unrouted;
    result.alerts = state.alerts;
    result.ok = result.errors.length === 0 && probes.every((p) => p.ok);
    console.log(JSON.stringify(result));
  })();
}

main();
