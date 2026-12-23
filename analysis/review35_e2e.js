/* 任务-035 端到端测试：用 node 的 vm 真跑一遍 review35_autosave.js 的逻辑。
 *
 * 不打开浏览器、不加载任何图片、不截图。造一个纯文字的假 DOM / localStorage，
 * 同步 XHR 用 curl 打到测试小程序（127.0.0.1:<port>），证明：
 *   网页点一下（localStorage.setItem）→ 文件里立刻就有这一条。
 *
 * 用法：node analysis/review35_e2e.js 8766 12
 *       第三个参数是测试里那个未判行的行号。
 */
'use strict';
const fs = require('fs');
const vm = require('vm');
const path = require('path');
const { execFileSync } = require('child_process');

const PORT = process.argv[2] || '8766';
const ROW = process.argv[3] || '0';
const BASE = 'http://127.0.0.1:' + PORT;
const JS = path.join(__dirname, 'review35_autosave.js');
const KEY = 'pp025_cmp';

// 同步 XHR 的替身：curl 打给测试小程序。--data-binary @- 走 stdin，中文不乱码。
class FakeXHR {
  open(method, url) { this.m = method; this.u = url; this.status = 0; this.responseText = ''; }
  setRequestHeader() {}
  send(body) {
    const url = this.u.indexOf('http') === 0 ? this.u : BASE + this.u;
    const args = ['-s', '--noproxy', '*', '-w', '\n%{http_code}', '-X', this.m, url];
    if (body !== null && body !== undefined) {
      args.push('-H', 'Content-Type: text/plain;charset=utf-8', '--data-binary', '@-');
    }
    const out = execFileSync('curl', args, {
      input: body === null || body === undefined ? undefined : body,
      encoding: 'utf8', maxBuffer: 32 * 1024 * 1024
    });
    const i = out.lastIndexOf('\n');
    this.status = parseInt(out.slice(i + 1).trim(), 10) || 0;
    this.responseText = out.slice(0, i);
  }
}

const store = {};
function Storage() {}
Storage.prototype.getItem = function (k) {
  return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null;
};
Storage.prototype.setItem = function (k, v) { store[k] = String(v); };

const body = {
  style: {}, firstChild: null,
  appendChild: function (el) { this.children.push(el); },
  insertBefore: function (el) { this.children.push(el); },
  children: []
};
const document = {
  readyState: 'complete', body: body,
  addEventListener: function (ev, fn) { if (ev === 'DOMContentLoaded') fn(); },
  createElement: function () { return { style: {}, textContent: '', id: '' }; }
};
const win = {
  localStorage: new Storage(), document: document,
  location: { href: BASE + '/p025/%E5%AF%B9%E6%AF%94.html' },
  confirm: function () { return true; },
  clr: undefined
};
const sandbox = {
  window: win, document: document, location: win.location,
  Storage: Storage, localStorage: win.localStorage,
  XMLHttpRequest: FakeXHR, JSON: JSON, Date: Date, Object: Object,
  console: console, setTimeout: setTimeout, clearTimeout: clearTimeout
};
win.window = win;
sandbox.globalThis = sandbox;

const code = fs.readFileSync(JS, 'utf8');
vm.runInNewContext(code, sandbox, { filename: 'review35_autosave.js' });

// 脚本启动阶段已经同步 GET /api/load 并把服务端全量写进了 localStorage
const afterBoot = JSON.parse(win.localStorage.getItem(KEY) || '{}');
console.log('启动后 localStorage 里行数 =', Object.keys(afterBoot).length);
if (!afterBoot[ROW]) { console.error('启动没取回服务端数据（第 %s 行）', ROW); process.exit(2); }

// 模拟用户点一下按钮：网页把「这一页的全部判断」重新 setItem 一次
afterBoot[ROW] = { sel: 'wholebody', note: '端到端点的这一下' };
win.localStorage.setItem(KEY, JSON.stringify(afterBoot));

// 用程序读文件（不打开网页、不看图），确认这一下真的落盘了
const save = 'E:/pingpong_data/_wb_035/test_data/_wb_025/判断_自动保存.json';
const got = JSON.parse(fs.readFileSync(save, 'utf8'));
console.log('文件里第 %s 行 =', ROW, JSON.stringify(got[ROW]));
if (got[ROW] && got[ROW].note === '端到端点的这一下') {
  console.log('端到端通过：点一下 → 文件里就有');
  process.exit(0);
}
console.error('端到端失败：文件里没有这一条');
process.exit(3);
