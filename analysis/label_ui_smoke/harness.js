// 界面冒烟测试的执行器:在 node 的 vm 里跑页面脚本,用假 DOM 顶着。
//
// ## 为什么不是"静态查一遍"
//
// `webapp/label_ui.html` 被改坏过三次,**三次都是界面看着正常、其实点不动**。
// 前两次是语法错误(整个 script 块不执行),第三次最阴:
//
//   函数 prog 被嵌套定义在 renderList 里面,而 showVideoTag 在外面调它。
//   链路是 bumpLabeled -> setLabeled -> showVideoTag -> prog,
//   而 bumpLabeled 在**接口返回之后**才跑 —— 所以**标注已经存进库了**,
//   然后报 ReferenceError,界面不刷新。组员以为没存上,重复点。
//
// 这一类只有**真的调一次**才暴露:静态扫描看不出"这个名字此刻在不在作用域里"。
//
// ## 这个文件只负责"跑",不负责"测什么"
//
// 每页测哪些函数、怎么造前提,全在 `pages.py` 里 —— 8 个页面共用这一个执行器。
// 改页面时只动 pages.py,不动这里。
//
// ## 假 DOM 的取舍
//
// 元素按 id 记住状态(`q('vid').value = 'x'` 之后读得回来)—— 不这么做的话
// 标注台那条链路走不到 prog(showVideoTag 只在 name === q('vid').value 时才调)。
//
// 未知属性返回 undefined 而不是再造一个桩:让"页面用了我没想到的 DOM API"
// 直接炸出来,而不是被桩悄悄吞掉。代价是我得把用到的 API 补全,
// 但这正是"测试能不能抓住问题"的前提。
//
// 不装 jsdom/playwright(环境里没有,也不为这个装)。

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
    videoWidth: 640, videoHeight: 360, naturalWidth: 640, naturalHeight: 360,
    offsetWidth: 800, offsetHeight: 40, clientWidth: 800, clientHeight: 40,
    scrollTop: 0, scrollHeight: 100, selectedIndex: 0,
    children: [], options: [], files: [], dataset: {},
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
    focus() {}, blur() {}, click() {}, select() {}, submit() {}, reset() {},
    play() { return Promise.resolve(); }, pause() {}, load() {},
    scrollIntoView() {},
    getBoundingClientRect() {
      return { top: 0, left: 0, width: 800, height: 40, bottom: 40, right: 800, x: 0, y: 0 };
    },
    getContext() { return mkCanvasCtx(); },
    insertAdjacentHTML() {},
    cloneNode() { return mkEl(id, tag); },
    createSVGPoint() { return { x: 0, y: 0, matrixTransform: () => ({ x: 0, y: 0 }) }; },
    getScreenCTM() { return { inverse: () => ({}) }; },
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

// ---- 假接口:形状来自 fixtures.json(**从真服务抓的,不是手写的**) ---------
//
// 手写的桩会和服务端悄悄漂移:前端按真返回写代码,桩造得不像,
// 测试就在假形状上假过,真问题反而走不到。
// 这份夹具由 capture_fixtures.py 在**库副本 + 非 8620 端口**的真实例上抓,
// check_ui.py 每次跑之前还会比对一次"夹具的字段"和"server.py 里 return 的字段",
// 对不上直接报『桩过期』,不假过。

function mkFetch(state, fixtures) {
  // **长的排前面。** 夹具里的正则已经锚了尾部,这里再加一道:万一哪天
  // 有人手写了一条没锚尾的模式,长的先匹配也能少撞一次车。
  // (撞车的后果:页面拿到别的接口的返回,不报错,只是悄悄给错东西。)
  const routes = (fixtures.routes || [])
    .slice()
    .sort((a, b) => (b.endpoint || '').length - (a.endpoint || '').length)
    .map((r) => [new RegExp(r.pattern), r.body]);
  return function fetch(url, opt) {
    const u = String(url);
    state.calls.push({ url: u, method: (opt && opt.method) || 'GET' });
    for (const [re, body] of routes) {
      if (re.test(u)) {
        return Promise.resolve({
          ok: true, status: 200,
          headers: { get: () => 'application/json' },
          json: () => Promise.resolve(JSON.parse(JSON.stringify(body))),
          text: () => Promise.resolve(JSON.stringify(body)),
          blob: () => Promise.resolve({}),
        });
      }
    }
    // 没配到的接口**不当成功**:否则前端新加一个接口,测试会默默放过
    state.unrouted.push(u);
    return Promise.resolve({
      ok: false, status: 404,
      headers: { get: () => 'application/json' },
      json: () => Promise.resolve({ error: '夹具里没有这个接口:' + u }),
      text: () => Promise.resolve(''),
      blob: () => Promise.resolve({}),
    });
  };
}

// ---- 搭 vm 上下文 ----------------------------------------------------------

function buildContext(state, fixtures) {
  const els = new Map();
  function getEl(id) {
    if (!els.has(id)) els.set(id, mkEl(id));
    return els.get(id);
  }
  const doc = {
    getElementById: getEl,
    createElement: (tag) => mkEl('', tag),
    createElementNS: (ns, tag) => mkEl('', tag),
    createTextNode: () => mkEl('', 'text'),
    createDocumentFragment: () => mkEl('', 'fragment'),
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
    title: '',
  };
  const storage = new Map();
  storage.set('pp_token', 'test-token');     // 页面普遍靠它判断"登录了没有"
  const ctx = {
    console: {
      log: (...a) => state.logs.push(a.join(' ')),
      warn: (...a) => state.logs.push('WARN ' + a.join(' ')),
      error: (...a) => state.logs.push('ERROR ' + a.join(' ')),
      info: () => {}, debug: () => {}, table: () => {},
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
    location: { href: 'http://localhost/', pathname: '/', search: '', hash: '',
                origin: 'http://localhost', host: 'localhost', protocol: 'http:',
                reload: () => {}, assign: () => {}, replace: () => {} },
    history: { pushState: () => {}, replaceState: () => {}, back: () => {} },
    navigator: { userAgent: 'node-smoke', language: 'zh-CN', maxTouchPoints: 0,
                 clipboard: { writeText: () => Promise.resolve() } },
    fetch: mkFetch(state, fixtures),
    // alert/confirm/prompt:**记下来但不阻塞**。confirm 默认返回 true ——
    // 要的是"确认之后那条路径能不能跑通",返回 false 等于整条路径没测。
    alert: (m) => state.alerts.push(String(m)),
    confirm: (m) => { state.confirms.push(String(m)); return true; },
    prompt: (m, d) => { state.prompts.push(String(m)); return d === undefined ? '1' : d; },
    setTimeout: (fn) => { if (typeof fn === 'function') state.timers.push(fn); return 0; },
    clearTimeout: () => {}, setInterval: () => 0, clearInterval: () => {},
    requestAnimationFrame: () => 0, cancelAnimationFrame: () => {},
    URLSearchParams,
    FormData: function () { this.append = () => {}; this.get = () => null; },
    Blob: function () {}, File: function () {},
    FileReader: function () { this.readAsDataURL = () => {}; this.readAsText = () => {}; },
    URL: { createObjectURL: () => 'blob:x', revokeObjectURL: () => {} },
    XMLHttpRequest: function () {
      this.open = () => {}; this.send = () => {}; this.setRequestHeader = () => {};
      this.upload = { addEventListener: () => {} }; this.addEventListener = () => {};
      this.status = 200; this.responseText = '{"ok":true}';
    },
    Math, JSON, Date, Object, Array, String, Number, Boolean, RegExp, Error,
    Promise, Map, Set, WeakMap, isNaN, isFinite, parseInt, parseFloat,
    encodeURIComponent, decodeURIComponent, Symbol, Intl,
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
    scrollX: 0, scrollY: 0, devicePixelRatio: 1, scrollTo: () => {},
    Event: function Event(type) { this.type = type; },
    CustomEvent: function CustomEvent(type, o) { this.type = type; this.detail = (o || {}).detail; },
    getComputedStyle: () => new Proxy({}, { get: (t, k) => (k in t ? t[k] : '') }),
    matchMedia: () => ({ matches: false, addListener() {}, removeListener() {},
                         addEventListener() {}, removeEventListener() {} }),
    performance: { now: () => 0 },
    Image: function () { this.addEventListener = () => {}; },
    // **window 级的事件接口。** 页面写 window.addEventListener('focus', ...),
    // 而 window 就是这个 ctx —— ctx 上没有这个方法就会报
    // 「window.addEventListener is not a function」,看着像页面坏了,其实是桩缺。
    addEventListener: () => {}, removeEventListener: () => {},
    dispatchEvent: () => true, close: () => {}, open: () => null,
    SMOKE_VID: '1',            // 夹具里那段视频的真实 id,由 check_ui 覆盖
    Audio: function () { this.play = () => Promise.resolve(); this.pause = () => {}; },
  };
  ctx.window = ctx;          // skel.js 靠 window.SKEL 暴露,必须让 window 就是全局
  ctx.globalThis = ctx;
  ctx.self = ctx;
  return vm.createContext(ctx);
}

// ---- 跑 ---------------------------------------------------------------------

// **页面加载时的异步错误不能让执行器整个死掉。**
// 页面在顶层 load() 出来的 promise 没人 catch,一旦抛出,node 默认直接结束进程,
// 结果是「harness.js: <一大段 node 崩溃栈>」—— 看不出是哪个页面、哪一行,
// 还会把后面的探针全部吞掉。收集起来,当成这一页的错误照常报。
const UNHANDLED = [];
process.on('unhandledRejection', (e) => {
  UNHANDLED.push(String((e && e.stack) || (e && e.message) || e).split('\n').slice(0, 3).join(' | '));
});

async function main() {
  const cfg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const fixtures = cfg.fixturesFile
    ? JSON.parse(fs.readFileSync(cfg.fixturesFile, 'utf8')) : { routes: [] };
  const state = { calls: [], unrouted: [], logs: [],
                  alerts: [], confirms: [], prompts: [], timers: [] };
  const ctx = buildContext(state, fixtures);
  const result = { page: cfg.pageName, stage: '', ok: false, errors: [], probes: [] };

  // 外部脚本(topbar.js / skel.js)按浏览器同序先跑
  for (const ext of cfg.externals || []) {
    try {
      vm.runInContext(fs.readFileSync(ext, 'utf8'), ctx, { filename: path.basename(ext) });
    } catch (e) {
      result.stage = '外部脚本';
      result.errors.push({ where: path.basename(ext), msg: String((e && e.message) || e) });
      console.log(JSON.stringify(result));
      return;
    }
  }

  // 页内脚本。padded 文件的行号已经和 html 对齐
  try {
    vm.runInContext(fs.readFileSync(cfg.inline, 'utf8'), ctx,
                    { filename: cfg.pageName || 'page.html' });
  } catch (e) {
    result.stage = '页内脚本执行';
    result.errors.push({
      where: cfg.pageName, msg: String((e && e.message) || e),
      stack: String((e && e.stack) || '').split('\n').slice(0, 4).join('\n'),
    });
    console.log(JSON.stringify(result));
    return;
  }

  // 顶层必须存在的函数。**少一个就说明它被嵌进别的函数里了** —— 第三类坑的形态。
  // 但这是**弱机制**:只认列着的名字。真正通用的是下面的"真调用"。
  for (const name of cfg.required || []) {
    if (typeof ctx[name] !== 'function') {
      result.errors.push({
        where: name,
        msg: '顶层没有函数 ' + name + '(要么没定义,要么被嵌套在别的函数里面了)',
      });
    }
  }

  if (cfg.smokeVid) ctx.SMOKE_VID = String(cfg.smokeVid);

  // **页面加载时发出的请求要真正落地,再造前提。**
  // 很多页在顶层就 load(),链路是 fetch -> then -> 再 fetch -> then,
  // 一轮 setImmediate 根本走不完。走不完的后果很隐蔽:seed 先把 meta 覆盖了,
  // 页面的 then 才回来,或者反过来 —— 两种都会造出现实里不存在的状态,
  // 测出来的错也就不是真的错。这里多转几轮,并且把积压的 setTimeout 排空。
  for (let i = 0; i < 12; i++) {
    const pending = state.timers.splice(0);
    for (const fn of pending) { try { fn(); } catch (e) { /* 定时器里的错不算探针的错 */ } }
    await new Promise((r) => setImmediate(r));
  }

  if (cfg.seed) {
    try {
      vm.runInContext(cfg.seed, ctx, { filename: 'seed.js' });
    } catch (e) {
      result.errors.push({ where: '准备数据', msg: String((e && e.message) || e) });
    }
  }

  for (const p of cfg.probes || []) {
    try {
      const r = vm.runInContext(p.js, ctx, { filename: 'probe:' + p.name });
      if (r && typeof r.then === 'function') await r;
      result.probes.push({ name: p.name, ok: true });
    } catch (e) {
      result.probes.push({
        name: p.name, ok: false, msg: String((e && e.message) || e),
        stack: String((e && e.stack) || '').split('\n').slice(0, 3).join(' | '),
      });
    }
  }

  await new Promise((r) => setImmediate(r));
  for (const u of UNHANDLED) {
    result.errors.push({ where: '页面加载时的异步错误(没人 catch)', msg: u });
  }
  result.stage = '完成';
  result.unrouted = Array.from(new Set(state.unrouted));
  result.alerts = state.alerts;
  result.ok = result.errors.length === 0 && result.probes.every((p) => p.ok);
  console.log(JSON.stringify(result));
}

main().catch((e) => {
  console.log(JSON.stringify({ ok: false, stage: '执行器自身出错', probes: [],
                               errors: [{ where: 'harness.js', msg: String((e && e.stack) || e) }] }));
});
