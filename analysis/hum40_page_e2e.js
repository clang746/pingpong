/* 任务-040 第 1 步：对比页「点一下 → 数据变了」的端到端检查（纯文字，无头，不打开网页/图）
 *
 * 做法和 review35_e2e.js 一样：用 node 的 vm 把页面里的脚本跑起来，喂一个假的
 * localStorage（预置旧的 9 条批注），然后模拟：回车新增、点×删除、点一条跳帧。
 * 断言的是「localStorage 里的内容（也就是共用脚本要 POST 给小程序的那份）」。
 *
 * 用法：node analysis/hum40_page_e2e.js <compare.html> <判断_自动保存.json>
 * 退出码 0=全过，1=有失败。
 */
'use strict';
const fs = require('fs');

const PAGE = process.argv[2];
const SEED = process.argv[3];
if (!PAGE || !SEED) {
  console.log('用法：node hum40_page_e2e.js <compare.html> <判断_自动保存.json>');
  process.exit(2);
}

const results = [];
function ok(name, cond, extra) {
  results.push(!!cond);
  console.log('  [' + (cond ? '过' : '败') + '] ' + name + (extra ? '  ' + extra : ''));
}

const html = fs.readFileSync(PAGE, 'utf8');
const m = html.match(/type="application\/json">([\s\S]*?)<\/script>/);
if (!m) { console.log('页面里没有内嵌数据'); process.exit(1); }
const dataStr = m[1];
const blocks = [...html.matchAll(/<script(?:[^>]*)>([\s\S]*?)<\/script>/g)].map(x => x[1]);
const code = blocks[blocks.length - 1];
const seed = JSON.parse(fs.readFileSync(SEED, 'utf8'));

/* 2026-11-18：段数不再写死在断言里（写死 17/13，页面加到 21 段后 5 条全假报）。
   页面把「片段」按 (video_id,start,end) 分组、方案按钮按 method 前缀分组，
   期望值就从同一份数据算出来，以后加段/换档都不用改测试。 */
const Dpre = JSON.parse(dataStr);
function tagOfJs(m) {
  const s = String(m || '');
  if (s.indexOf('M3_') === 0) return 'M3';
  if (s.indexOf('M0_') === 0) return 'M0';
  if (s.indexOf('B_') === 0) return 'B';
  if (s.indexOf('F_') === 0) return 'F';
  if (s.indexOf('G_') === 0) return 'G';
  if (s.indexOf('H_') === 0) return 'H';
  return 'M2';
}
const clipKey = it => it.video_id + '_' + it.start + '_' + it.end;
const CLIP_KEYS = [...new Set(Dpre.items.map(clipKey))];
const nClipExpect = CLIP_KEYS.length;
const clipsWithTag = tag => new Set(Dpre.items.filter(it => tagOfJs(it.method) === tag)
  .map(clipKey)).size;
const nFExpect = clipsWithTag('F'), nGExpect = clipsWithTag('G'), nHExpect = clipsWithTag('H');

let onC3 = false;
function ctx() {
  return {
    clearRect() {}, fillRect() {}, strokeRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
    stroke() {}, fill() {}, arc() {}, closePath() {}, setLineDash() {}, drawImage() {}, fillText() {},
    set fillStyle(v) {}, set strokeStyle(v) {}, set lineWidth(v) {}, set lineCap(v) {},
    set globalAlpha(v) {}, set font(v) {}
  };
}
const els = {};
function el(id) {
  if (id === 'v2d') {
    return els.v2d || (els.v2d = {
      _t: 0, duration: 4, paused: true, _src: '',
      get currentTime() { return this._t; }, set currentTime(x) { this._t = x; },
      get src() { return this._src; },
      set src(u) {
        this._src = u; const s = this;
        setTimeout(() => { if (s.onloadedmetadata) s.onloadedmetadata(); }, 0);
      },
      play() { return Promise.resolve(); }, pause() {}, load() {},
      removeAttribute() { this._src = ''; },
      onloadedmetadata: null, onended: null
    });
  }
  const e = {
    id, getContext: () => { onC3 = (id === 'c3d'); return ctx(); },
    style: {}, innerHTML: '', textContent: '', className: '', value: 0, max: 0,
    _l: {}, _all: []
  };
  e.addEventListener = (k, f) => { e._l[k] = f; };
  e.setPointerCapture = () => {}; e.releasePointerCapture = () => {};
  e.classList = { add() {}, remove() {} };
  e.focus = () => {}; e.blur = () => {};
  // 假 DOM：必须认选择器，否则会把 data-i 也当成删除按钮（这个坑踩过）
  e.querySelectorAll = (sel) => {
    const attr = sel.indexOf('data-del') >= 0 ? 'del' : 'i';
    const out = [], re = new RegExp('data-' + attr + '="(\\d+)"', 'g');
    let mm;
    while ((mm = re.exec(e.innerHTML))) {
      const o = { dataset: {}, classList: { add() {}, remove() {} } };
      o.dataset[attr] = mm[1]; o._sel = sel;
      out.push(o); e._all.push(o);
    }
    return out;
  };
  Object.defineProperty(e, 'width', { get: () => (id === 'c3d' ? 900 : 620), set() {} });
  Object.defineProperty(e, 'height', { get: () => (id === 'c3d' ? 780 : 349), set() {} });
  return e;
}

const store = { pp040_notes: JSON.stringify(seed) };
let writes = 0;
global.localStorage = {
  getItem: k => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = v; writes++; }
};
global.location = {
  protocol: 'http:', port: '8765', hostname: '127.0.0.1',
  origin: 'http://127.0.0.1:8765', href: 'http://127.0.0.1:8765/p032/compare.html'
};
global.document = {
  getElementById: id => {
    if (!els[id]) els[id] = el(id);
    if (id === 'data') els[id].textContent = dataStr;
    return els[id];
  },
  createElement: () => ({ click() {}, set download(v) {}, set href(v) {} })
};
global.Image = class { set src(v) {} get src() { return ''; } };
global.Blob = class { constructor(a) { this.size = a[0].length; } };
global.URL = { createObjectURL: () => 'blob:x', revokeObjectURL: () => {} };
global.setInterval = () => 0; global.clearInterval = () => {};
global.setTimeout = f => { try { f(); } catch (e) {} return 0; };
global.clearTimeout = () => {};
global.requestAnimationFrame = () => 1;
global.cancelAnimationFrame = () => {};

try {
  // eslint-disable-next-line no-eval
  eval(code);

  // 11-13 负责人改：条数不再写死成 9（用户 11-13 又加了批注），按传进来的判断文件实际条数 N 断言
  const N = Object.keys(seed).length;
  const n0 = Object.keys(JSON.parse(store.pp040_notes)).length;
  const rows0 = (els.noteList.innerHTML.match(/class="note-item"/g) || []).length;
  ok('启动读到旧批注 ' + N + ' 条（= 判断文件条数）', N > 0 && n0 === N, '实际 ' + n0);
  ok('列表渲染 ' + N + ' 行', rows0 === N, '实际 ' + rows0);
  ok('标题写着「批注 ' + N + ' 条」', els.noteCount.textContent.indexOf(String(N)) >= 0,
     els.noteCount.textContent);
  ok('没有向平台发请求', html.indexOf('/api/hum32_notes') < 0 && html.indexOf('fetch(') < 0);

  // 新增一条
  els.sel.value = 3; els.sel.onchange();
  els.noteInput.value = 'e2e 新增一条';
  els.noteInput._l.keydown({ key: 'Enter', shiftKey: false, isComposing: false, preventDefault() {} });
  const after = JSON.parse(store.pp040_notes);
  ok('回车后变成 ' + (N + 1) + ' 条', Object.keys(after).length === N + 1, '实际 ' + Object.keys(after).length);
  ok('存的是对象（不是一个数组）', !Array.isArray(after));
  const nk = Object.keys(after).pop();
  ok('新条目带片段定位', after[nk] && after[nk].video_id !== undefined &&
     after[nk].method && after[nk].text === 'e2e 新增一条');

  // 删除
  const del = els.noteList._all.filter(o => o._sel === '[data-del]')[0];
  del.onclick({ stopPropagation() {} });
  ok('删一条后回到 ' + N + ' 条', Object.keys(JSON.parse(store.pp040_notes)).length === N,
     '实际 ' + Object.keys(JSON.parse(store.pp040_notes)).length);

  // 点一条批注要跳到对应片段
  // 2026-11-18 修：不再点写死的 rows[6]、也不写死「源帧 205」。桩里的 _all 是跨多次渲染
  // 累积的，删除真生效之后顺序就变了（旧写法有时点到别的行）。改成点「刚新增的那条」，
  // 期望值取自那条批注自己记下的片段定位与源帧。
  els.sel.value = 0; els.sel.onchange();
  const order = Object.keys(JSON.parse(store.pp040_notes));
  const iNew = order.indexOf(nk);
  const rows = els.noteList._all.filter(o => o._sel === '.note-item' &&
                                             o.dataset.i === String(iNew));
  if (rows.length) rows[rows.length - 1].onclick();
  const ciNew = CLIP_KEYS.indexOf(clipKey(after[nk]));
  ok('点批注跳回它自己的片段与帧', iNew >= 0 && rows.length > 0 && ciNew >= 0 &&
     els.pos.textContent.indexOf(String(after[nk].frame)) >= 0 && +els.sel.value === ciNew,
     '第 ' + (iNew + 1) + ' 条 → 片段 ' + els.sel.value + '（应 ' + ciNew + '），' + els.pos.textContent);

  ok('每次改动都写了 localStorage（共用脚本靠它落盘）', writes >= 2, '写入 ' + writes);

  // ---- F 档（按人体比例猜脚）在页面上的说明 ----
  // 下拉是「片段」，方案是上面那排按钮（M2/B/M3/M0/F）。逐段点 F 按钮看说明区。
  // 注意：桩的 querySelectorAll 只认 data-i，拿不到 textContent，所以标签从 innerHTML 正则读。
  const nClip = (els.sel.innerHTML.match(/<option/g) || []).length;
  let nClipF = 0, nFNote = 0, nBWarnOnF = 0;
  for (let i = 0; i < nClip; i++) {
    els.sel.value = i; els.sel.onchange();
    const tags = [];
    const re = /data-i="(\d+)"[^>]*>([^<]*)</g;
    let m;
    while ((m = re.exec(els.methods.innerHTML))) tags.push([+m[1], m[2]]);
    const pos = tags.findIndex(t => t[1] === 'F');
    if (pos < 0) continue;
    const live = els.methods._all.filter(o => typeof o.onclick === 'function').slice(-tags.length);
    if (!live[pos]) continue;
    nClipF++;
    live[pos].onclick();
    const h = els.noteDesc.innerHTML;
    if (h.indexOf('脚是按人体比例估的') >= 0) nFNote++;
    if (h.indexOf('B 档不在这种段上做') >= 0) nBWarnOnF++;
  }
  ok('片段选择器 ' + nClipExpect + ' 段', nClip === nClipExpect, '实际 ' + nClip);
  ok('每段都有 F 按钮且渲染出「按比例」说明', nClipF === nFExpect && nFNote === nFExpect,
     '有F=' + nClipF + ' 说明=' + nFNote + ' / 应有 ' + nFExpect);
  ok('F 档没有误挂「B 档不做」的旧警告', nBWarnOnF === 0, '误挂 ' + nBWarnOnF + ' 条');

  // ---- G 档（先定脚、再定胯、最后解膝）在页面上的说明 ----
  let nClipG = 0, nGNote = 0, nGJump = 0, nFNoteOnG = 0;
  for (let i = 0; i < nClip; i++) {
    els.sel.value = i; els.sel.onchange();
    const tags = [];
    const re = /data-i="(\d+)"[^>]*>([^<]*)</g;
    let m;
    while ((m = re.exec(els.methods.innerHTML))) tags.push([+m[1], m[2]]);
    const pos = tags.findIndex(t => t[1] === 'G');
    if (pos < 0) continue;
    const live = els.methods._all.filter(o => typeof o.onclick === 'function').slice(-tags.length);
    if (!live[pos]) continue;
    nClipG++;
    live[pos].onclick();
    const h = els.noteDesc.innerHTML;
    if (h.indexOf('先定脚、再定胯、最后解膝') >= 0) nGNote++;
    if (h.indexOf('踝帧间位移') >= 0) nGJump++;
    if (h.indexOf('脚是按人体比例估的') >= 0) nFNoteOnG++;
  }
  // G 只在有球台标定的段上跑过；没有 pnp 的段没有 G。期望段数从数据算。
  ok(nGExpect + ' 段有 G 按钮且渲染出 G 说明', nClipG === nGExpect && nGNote === nGExpect,
     '有G=' + nClipG + ' 说明=' + nGNote + ' / 应有 ' + nGExpect);
  ok('G 说明里有「踝帧间位移 F→G」对比', nGJump === nGExpect, '有 ' + nGJump);
  ok('G 档没有误挂 F 的说明', nFNoteOnG === 0, '误挂 ' + nFNoteOnG + ' 条');

  // ---- H 档（G3：置信度加权 + 生物力学约束）----
  let nClipH = 0, nHNote = 0, nHFlag = 0, nGNoteOnH = 0;
  for (let i = 0; i < nClip; i++) {
    els.sel.value = i; els.sel.onchange();
    const tags = [];
    const re = /data-i="(\d+)"[^>]*>([^<]*)</g;
    let m;
    while ((m = re.exec(els.methods.innerHTML))) tags.push([+m[1], m[2]]);
    const pos = tags.findIndex(t => t[1] === 'H');
    if (pos < 0) continue;
    const live = els.methods._all.filter(o => typeof o.onclick === 'function').slice(-tags.length);
    if (!live[pos]) continue;
    nClipH++;
    live[pos].onclick();
    const h = els.noteDesc.innerHTML;
    if (h.indexOf('置信度加权 + 生物力学约束') >= 0) nHNote++;
    if (h.indexOf('着地帧是等式约束') >= 0) nHFlag++;
    if (h.indexOf('先定脚、再定胯、最后解膝') >= 0) nGNoteOnH++;
  }
  ok(nHExpect + ' 段有 H 按钮且渲染出 H 说明', nClipH === nHExpect && nHNote === nHExpect,
     '有H=' + nClipH + ' 说明=' + nHNote + ' / 应有 ' + nHExpect);
  ok('H 说明里写明「着地=等式、抬脚=单边」', nHFlag === nHExpect, '有 ' + nHFlag);
  ok('H 档没有误挂 G 的说明', nGNoteOnH === 0, '误挂 ' + nGNoteOnH + ' 条');

  // ---- 手部 21 点：每帧每手都有值（检出+插值+推测=帧数），说明带图例 ----
  const D0 = JSON.parse(dataStr);
  let nHand = 0, nFull = 0, nInf = 0, nAttach = 0;
  for (const it of D0.items) {
    if (!it.hand) continue;
    nHand++;
    let full = it.j.length === it.frames && it.hand.j.length === it.frames &&
               it.hand.inf && it.hand.itp && it.hand.det;
    if (full) {
      for (let k = 0; k < 2; k++) {
        let s = 0;
        for (let t = 0; t < it.frames; t++)
          s += Math.max(it.hand.det[t][k], it.hand.itp[t][k], it.hand.inf[t][k]);
        if (s !== it.frames) full = false;
      }
    }
    if (full) nFull++;
    if (it.hand.inf.some(row => row.some(v => v))) nInf++;
    // 2026-11-10 用户抓到的 bug：手要接在手腕上（显示系坐标，体腕 9/10 vs 手腕点 0）
    let at = true;
    const step = Math.max(1, Math.floor(it.frames / 20));
    for (let t = 0; t < it.frames && at; t += step) {
      for (let k = 0; k < 2 && at; k++) {
        const hj = it.hand.j[t] && it.hand.j[t][k] && it.hand.j[t][k][0];
        if (!hj) continue;
        const bw = it.j[t][k === 0 ? 9 : 10];
        const dd = Math.hypot(hj[0] - bw[0], hj[1] - bw[1], hj[2] - bw[2]);
        if (dd > 0.02) at = false;
      }
    }
    if (at) nAttach++;
  }
  ok('13 段 H 都带手部数据', nHand === 13, '实际 ' + nHand);
  ok('每段每手每帧都有手（检出+插值+推测=帧数）', nFull === 13, '完整 ' + nFull);
  ok('推测掩码确实存在（HaMeR 全覆盖后只在个别段需要）', nInf >= 1, '带推测帧的段 ' + nInf);
  ok('手腕接在骨架腕上（抽样 ≤2cm）', nAttach === nHand, '接上 ' + nAttach + '/' + nHand);
  // 2026-11-10 「烂叶子」守卫：掌方向（腕→中指根）与前臂夹角的中位数不能野
  let nOrient = 0;
  for (const it of D0.items) {
    if (!it.hand) continue;
    const ang = [];
    const step2 = Math.max(1, Math.floor(it.frames / 20));
    for (let t = 0; t < it.frames; t += step2) {
      for (let k = 0; k < 2; k++) {
        const hj = it.hand.j[t] && it.hand.j[t][k];
        if (!hj || !hj[9] || !hj[0]) continue;
        const wr = it.j[t][k === 0 ? 9 : 10], el = it.j[t][k === 0 ? 7 : 8];
        const v = [hj[9][0] - hj[0][0], hj[9][1] - hj[0][1], hj[9][2] - hj[0][2]];
        const f = [wr[0] - el[0], wr[1] - el[1], wr[2] - el[2]];
        const nv = Math.hypot(...v), nf = Math.hypot(...f);
        if (nv < 1e-6 || nf < 1e-6) continue;
        ang.push(Math.acos(Math.max(-1, Math.min(1,
          (v[0]*f[0] + v[1]*f[1] + v[2]*f[2]) / (nv * nf)))) * 180 / Math.PI);
      }
    }
    ang.sort((a, b) => a - b);
    if (ang.length && ang[Math.floor(ang.length / 2)] < 45) nOrient++;
  }
  ok('手不是「烂叶子」（掌方向-前臂夹角中位 <45°）', nOrient === nHand, '合格 ' + nOrient + '/' + nHand);
  // 2026-11-10 「手指乱跳」守卫：指形冻结后骨长跨帧必须恒定（刚体化）
  let nSteady = 0;
  for (const it of D0.items) {
    if (!it.hand) continue;
    let steady = true;
    const bl = {};
    for (let t = 0; t < it.frames && steady; t += Math.max(1, Math.floor(it.frames / 20))) {
      for (let k = 0; k < 2 && steady; k++) {
        const hj = it.hand.j[t] && it.hand.j[t][k];
        if (!hj || !hj[0] || !hj[12]) continue;
        const L = Math.hypot(hj[12][0] - hj[0][0], hj[12][1] - hj[0][1], hj[12][2] - hj[0][2]);
        const key = 'k' + k;
        if (bl[key] != null && Math.abs(L - bl[key]) > 0.001) steady = false;  // 1mm
        bl[key] = L;
      }
    }
    if (steady) nSteady++;
  }
  ok('手指不乱跳（骨长跨帧恒定 ≤1mm）', nSteady === nHand, '稳定 ' + nSteady + '/' + nHand);
  // ---- 腕角与发力曲线（图像面内真观测；audio_hits 不可用故无击球对齐）----
  let nWrist = 0;
  for (const it of D0.items) {
    if (!it.wrist || !it.wrist.bend2d) continue;
    if (it.wrist.bend2d.length === it.frames &&
        it.wrist.omega2d.length === it.frames &&
        it.wrist.chain && it.wrist.chain.手) nWrist++;
  }
  ok('13 段 H 都带腕角时序（θ_2D+ω+发力链）', nWrist === 13, '有 ' + nWrist);
  ok('页面有腕角曲线画布', html.indexOf('c_curve') >= 0);
  // ---- C 档逐帧力矩曲线（无实测外力口径：只画上肢+躯干）----
  let nTorque = 0, nTorqueOK = 0;
  const tqNeed = ['L5_S1_Flex_Ext_moment', 'arm_flex_r_moment', 'elbow_flex_r_moment',
                  'pro_sup_r_moment', 'wrist_flex_r_moment'];
  for (const it of D0.items) {
    const T = it.torque;
    if (!T || !T.series) continue;
    nTorque++;
    const lens = Object.keys(T.series).map(k => T.series[k].length);
    const aligned = lens.length >= 5 && lens.every(L => Math.abs(L - it.frames) <= 1);
    if (aligned && tqNeed.every(k => T.series[k]) &&
        /下肢\/骨盆力矩作废/.test(T.note) && T.dom_arm) nTorqueOK++;
  }
  /* 2026-11-18：力矩不再要求「恰好 13 段」。现在 17 段都有 T（049 那 4 段顺带补了），
     但其中 4 段没有手部数据 → 没有 W → 没有握拍手，dom_arm 理应为空，不能算它不合格。 */
  const tqItems = D0.items.filter(it => it.torque && it.torque.series);
  const tqWithWrist = tqItems.filter(it => it.wrist).length;
  ok('有力矩的段都带逐帧力矩（帧数对齐 ±1、含腰/肩/肘/前臂/腕、无外力口径）',
     nTorque === tqItems.length && nTorqueOK === tqWithWrist,
     '有 ' + nTorque + '/' + tqItems.length + '，合格 ' + nTorqueOK + '/有腕角 ' + tqWithWrist);
  ok('没有手部数据的段不谎报握拍手（力矩照画，dom_arm 留空）',
     tqItems.filter(it => !it.wrist).every(it => !it.torque.dom_arm),
     '无腕角的 ' + (tqItems.length - tqWithWrist) + ' 段');
  ok('页面有力矩曲线画布与绘制调用',
     html.indexOf('c_torque') >= 0 && html.indexOf("drawTorque(q('c_torque')") >= 0);
  ok('力矩卡写明口径（下肢作废 / 绝对值待单标 / 脏帧待剔）',
     html.indexOf('下肢/骨盆力矩作废') >= 0 &&
     html.indexOf('绝对值待单标') >= 0 && html.indexOf('P4 待剔') >= 0);
  // ---- MANO 手掌网格（升级档）：13 段都有 vL/vR/f，主视图带开关 ----
  let nMesh = 0;
  for (const it of D0.items) {
    if (it.hand && it.hand.mesh && it.hand.mesh.f && it.hand.mesh.f.length &&
        it.hand.mesh.vL && it.hand.mesh.vR && it.hand.mesh.TL && it.hand.mesh.TR) nMesh++;
  }
  ok('13 段都带 MANO 手掌网格（778 顶点模板）', nMesh === 13, '有 ' + nMesh);
  ok('网格开关按钮存在', html.indexOf('btnMesh') >= 0);
  // ---- 2026-11-10 用户抓到「手画的偏离手腕骨架」：网格顶点必须也以腕为原点 ----
  // 旧 bug：meshraw 顶点没减原始腕，整只网格相对骨架腕漂 5-9 cm；
  // 修好后腕部皮肤顶点到腕关节中心 ≤3 cm（MANO 网格自身分辨率）。
  let nMeshAttach = 0, meshMaxD = 0;
  for (const it of D0.items) {
    const M = it.hand && it.hand.mesh;
    if (!M) continue;
    let good = true;
    for (const k of ['L','R']) {
      const v = M['v'+k], T = M['T'+k];
      if (!v || !T || !v.length || !T[0]) { good = false; break; }
      let dmin = Infinity;
      for (const p of v) {
        const d = Math.hypot(p[0]-T[0][0], p[1]-T[0][1], p[2]-T[0][2]);
        if (d < dmin) dmin = d;
      }
      meshMaxD = Math.max(meshMaxD, dmin);
      if (dmin > 0.03) good = false;
    }
    if (good) nMeshAttach++;
  }
  ok('13 段手掌网格都锚在腕原点（腕部顶点 ≤3cm）',
     nMeshAttach === 13, '合格 ' + nMeshAttach + ' / 最大 ' + meshMaxD.toFixed(3) + 'm');
  ok('手部渲染有对比度下限（HAND_ALPHA_MIN = 0.85）',
     html.indexOf('HAND_ALPHA_MIN = 0.85') >= 0);
  // ---- 2026-11-10 23:27 用户「手像木板」：朝向必须逐帧活着，且不能翻面 ----
  let nAlive = 0, minSpan = 999, maxMed = 0;
  for (const it of D0.items) {
    if (!it.hand) continue;
    const angs = [], normals = [];
    const stp = Math.max(1, Math.floor(it.frames / 20));
    for (let t = 0; t < it.frames; t += stp) {
      for (let k = 0; k < 2; k++) {
        const hj = it.hand.j[t] && it.hand.j[t][k];
        const wr = it.j[t][k === 0 ? 9 : 10], el = it.j[t][k === 0 ? 7 : 8];
        if (!hj || !hj[0] || !hj[9] || !hj[5] || !hj[17] || !wr || !el) continue;
        const v = [hj[9][0]-hj[0][0], hj[9][1]-hj[0][1], hj[9][2]-hj[0][2]];
        const f = [wr[0]-el[0], wr[1]-el[1], wr[2]-el[2]];
        const q = [hj[5][0]-hj[17][0], hj[5][1]-hj[17][1], hj[5][2]-hj[17][2]];
        const n = [q[1]*v[2]-q[2]*v[1], q[2]*v[0]-q[0]*v[2], q[0]*v[1]-q[1]*v[0]];
        const nv = Math.hypot(...v), nf = Math.hypot(...f), nn = Math.hypot(...n);
        if (nv < 1e-6 || nf < 1e-6 || nn < 1e-6) continue;
        angs.push(Math.acos(Math.max(-1, Math.min(1,
          (v[0]*f[0]+v[1]*f[1]+v[2]*f[2])/(nv*nf))))*180/Math.PI);
        normals.push(n.map(x => x/nn));
      }
    }
    angs.sort((a,b) => a-b);
    const med = angs.length ? angs[Math.floor(angs.length/2)] : 0;
    const p90 = angs.length ? angs[Math.floor(angs.length*0.9)] : 0;
    let span = 0;
    if (normals.length) {
      const n0 = normals[0];
      for (const n of normals)
        span = Math.max(span, Math.acos(Math.max(-1, Math.min(1,
          n[0]*n0[0]+n[1]*n0[1]+n[2]*n0[2])))*180/Math.PI);
    }
    minSpan = Math.min(minSpan, span);
    maxMed = Math.max(maxMed, med);
    if (p90 >= 25 && span >= 25 && med < 45) nAlive++;
  }
  ok('手不是「木板」（掌-前臂夹角 p90 ≥25°、掌法向跨度 ≥25°、中位 <45°）',
     nAlive === 13, '合格 ' + nAlive + ' / 最小跨度 ' + minSpan.toFixed(1) + '° / 最大中位 ' + maxMed.toFixed(1) + '°');
  ok('网格用完整三轴刚体对齐（不丢掌心翻转）',
     html.indexOf('function frameRotation') >= 0 && html.indexOf('frameRotation(handFrame(Tk)') >= 0);
  // ---- 2026-11-11 用户反馈：手性/白点/透明度/左手诊断/缩放弹回 ----
  let nRawL = 0, nChiral = 0;
  for (const it of D0.items) {
    if (it.hand && it.hand.jRawL && it.hand.jRawL.length === it.frames) nRawL++;
    if (it.hand && it.hand.mesh && it.hand.mesh.TL && it.hand.mesh.TR) {
      const chi = P => {
        const a=[P[5][0]-P[0][0],P[5][1]-P[0][1],P[5][2]-P[0][2]];
        const b=[P[17][0]-P[0][0],P[17][1]-P[0][1],P[17][2]-P[0][2]];
        const c=[P[4][0]-P[0][0],P[4][1]-P[0][1],P[4][2]-P[0][2]];
        return Math.sign(a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0])
                       + a[2]*(b[0]*c[1]-b[1]*c[0]));
      };
      const hj = it.hand.j[0];
      if (chi(it.hand.mesh.TL) === chi(hj[0]) && chi(it.hand.mesh.TR) === chi(hj[1])) nChiral++;
    }
  }
  ok('13 段网格与骨架手性一致（不套反左右手）', nChiral === 13, '合格 ' + nChiral);
  ok('13 段带左手逐帧原始形状（诊断开关数据齐全）', nRawL === 13, '有 ' + nRawL);
  ok('白点只画指尖、套子不透明度提高',
     html.indexOf('if(!q2.tip) continue;') >= 0 &&
     html.indexOf('0.92*HA3[st]') >= 0 && html.indexOf('0.72*HA2[st]') >= 0);
  ok('拖动/渲染不再强制自动取景（防放大后弹回）',
     html.indexOf("draw3D(q('c3d'), j, false") >= 0 &&
     html.indexOf("draw3D(cv3, itH.j[t] || itH.j[0], false") >= 0 &&
     html.indexOf('btnLeftFree') >= 0);

  let nHLegend = 0;
  for (let i = 0; i < nClip; i++) {
    els.sel.value = i; els.sel.onchange();
    const tags = [];
    const re = /data-i="(\d+)"[^>]*>([^<]*)</g;
    let m;
    while ((m = re.exec(els.methods.innerHTML))) tags.push([+m[1], m[2]]);
    const pos = tags.findIndex(t => t[1] === 'H');
    if (pos < 0) continue;
    const live = els.methods._all.filter(o => typeof o.onclick === 'function').slice(-tags.length);
    if (!live[pos]) continue;
    live[pos].onclick();
    if (els.noteDesc.innerHTML.indexOf('虚线</b>=推测') >= 0 &&
        els.noteDesc.innerHTML.indexOf('位置永远是真数据') >= 0) nHLegend++;
  }
  ok('H 说明带手部图例（实线/虚线/位置是真数据）', nHLegend === 13, '有 ' + nHLegend);

  /* ===== 任务-043 第 1 步：hand43 第二种手 ===== */
  const chi43 = P => {
    const a=[P[5][0]-P[0][0],P[5][1]-P[0][1],P[5][2]-P[0][2]];
    const b=[P[17][0]-P[0][0],P[17][1]-P[0][1],P[17][2]-P[0][2]];
    const c=[P[4][0]-P[0][0],P[4][1]-P[0][1],P[4][2]-P[0][2]];
    return Math.sign(a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0])
                   + a[2]*(b[0]*c[1]-b[1]*c[0]));
  };
  const H43 = D0.items.filter(it => it.h43);
  ok('13 段 H 都带 hand43 第二种手', H43.length === 13, '实际 ' + H43.length);
  ok('默认是 hand43、页面有切换按钮',
     html.indexOf("let handMode = 'h43'") >= 0 && html.indexOf('btnHandMode') >= 0 &&
     html.indexOf('手: hand43</button>') >= 0);

  // 守卫 1：腕点贴骨架腕 ≤1cm。h43.j 是「不减腕」的绝对显示系整数毫米，
  // 所以这条是真守卫，不是靠构造减腕得到的恒等式。
  let nW = 0, wMax = 0;
  for (const it of H43) {
    const step = Math.max(1, Math.floor(it.frames / 20));
    let good = true;
    for (let t = 0; t < it.frames && good; t += step) {
      for (let k = 0; k < 2 && good; k++) {
        const hj = it.h43.j[t] && it.h43.j[t][k] && it.h43.j[t][k][0];
        const bw = it.j[t][k === 0 ? 9 : 10];
        if (!hj || !bw) { good = false; break; }
        const d = Math.hypot(hj[0]/1000-bw[0], hj[1]/1000-bw[1], hj[2]/1000-bw[2]);
        wMax = Math.max(wMax, d);
        if (d > 0.01) good = false;
      }
    }
    if (good && it.h43.j.length === it.frames) nW++;
  }
  ok('hand43 腕点与页面骨架腕 ≤1cm（13 段抽样）', nW === 13,
     '合格 ' + nW + '/13，最大 ' + (wMax*100).toFixed(3) + ' cm');

  // 守卫 2：手性 χ。左手必须 -1、右手 +1，且与 040 现在的手一致
  // —— 若接入时把左手又镜像一次，这条立刻挂。网格模板 T 也必须同号。
  let nC = 0, nT = 0;
  for (const it of H43) {
    const step = Math.max(1, Math.floor(it.frames / 12));
    let good = true, gtpl = true;
    for (let t = 0; t < it.frames; t += step) {
      const L = it.h43.j[t] && it.h43.j[t][0], R = it.h43.j[t] && it.h43.j[t][1];
      const old = it.hand && it.hand.j[t];
      if (!L || !R) { good = false; break; }
      if (chi43(L) !== -1 || chi43(R) !== 1) good = false;
      if (old && (chi43(L) !== chi43(old[0]) || chi43(R) !== chi43(old[1]))) good = false;
    }
    for (let k = 0; k < 2; k++) {
      if (!it.h43.T || !it.h43.T[k] || chi43(it.h43.T[k]) !== (k === 0 ? -1 : 1)) gtpl = false;
    }
    if (good) nC++;
    if (gtpl) nT++;
  }
  ok('hand43 左手不再镜像一次（χ 左-1 右+1 且与 040 一致）', nC === 13,
     '合格 ' + nC + '/13');
  ok('hand43 网格模板手性同样正确（左手面片反序后不套反）', nT === 13,
     '合格 ' + nT + '/13');

  // 网格绝不逐帧塞：每手只有 1 份 778 顶点模板 + 1 份 21 点模板，面片全局一份
  let nCompact = 0;
  for (const it of H43) {
    const h = it.h43;
    if (h.V.length === 2 && h.V[0].length === 778 && h.V[1].length === 778 &&
        h.T.length === 2 && h.T[0].length === 21 &&
        h.j.length === it.frames && h.src.length === it.frames &&
        !('verts' in h) && !('verts_cam' in h)) nCompact++;
  }
  ok('网格每手只一份模板、不逐帧塞 778 顶点', nCompact === 13 && D0.h43_faces.length === 1538,
     '合格 ' + nCompact + '/13，面片 ' + (D0.h43_faces || []).length);

  // 页面增量 ≤2MB（只算新增的 h43 字段与全局面片）
  const inc = H43.reduce((s, it) => s + JSON.stringify(it.h43).length, 0) +
              JSON.stringify(D0.h43_faces || []).length;
  ok('页面增量 ≤2MB', inc < 2*1048576, (inc/1048576).toFixed(2) + ' MB');

  // 推测帧三态：src=2 存在且前端有虚线/半透明渲染
  const hasSrc2 = H43.some(it => it.h43.src.some(r => r.indexOf(2) >= 0));
  ok('推测帧 src=2 有虚线/半透明渲染、图例写明看到与推出来的',
     hasSrc2 && html.indexOf('st === 2') >= 0 &&
     html.indexOf('手指是低维模型 + 中位手形，不是逐指观测') >= 0 &&
     html.indexOf('<b>看到的</b>') >= 0 && html.indexOf('<b>推出来的</b>') >= 0);

  // 同一帧切换：点按钮只换数据源，帧号 / 视角 / 缩放不动；默认 hand43，可来回切
  // 2026-11-18 修：只在「真有 hand43 数据」的段上试，并先把模式复位到 hand43。
  // 以前从 0 号段顺次找 H 按钮，会撞上没有 hand43 的段（049 那 4 段有 H、没有手），
  // 在那种段上切到「现在的手」就回不去，全局状态错位，后面两条断言跟着假报。
  let switched = false, sameFrame = false, legendFlips = false;
  const ci43 = CLIP_KEYS.findIndex(k => Dpre.items.some(it => it.h43 && clipKey(it) === k));
  if (ci43 >= 0) {
    els.sel.value = ci43; els.sel.onchange();
    const tags = [];
    const re = /data-i="(\d+)"[^>]*>([^<]*)</g;
    let m;
    while ((m = re.exec(els.methods.innerHTML))) tags.push([+m[1], m[2]]);
    const pos = tags.findIndex(t => t[1] === 'H');
    const live = pos < 0 ? [] :
      els.methods._all.filter(o => typeof o.onclick === 'function').slice(-tags.length);
    if (live[pos]) {
      live[pos].onclick();
      if (els.btnHandMode.textContent !== '手: hand43') els.btnHandMode.onclick();  // 复位
      const before = els.pos.textContent, note43 = els.noteDesc.innerHTML;
      els.btnHandMode.onclick();                       // hand43 → 现在的手
      const toNow = (els.btnHandMode.textContent === '手: 现在的手');
      sameFrame = (els.pos.textContent === before);
      const noteNow = els.noteDesc.innerHTML;
      els.btnHandMode.onclick();                       // 再切回 hand43
      switched = toNow && (els.btnHandMode.textContent === '手: hand43');
      legendFlips = noteNow !== note43 && els.noteDesc.innerHTML === note43;
    }
  }
  ok('同一帧可切到「现在的手」再切回 hand43（帧号不变、图例随模式换）',
     switched && sameFrame && legendFlips,
     '来回切=' + switched + ' 同帧=' + sameFrame + ' 图例翻转=' + legendFlips);
  ok('停在默认 hand43（不污染后面的检查）', els.btnHandMode.textContent === '手: hand43',
     els.btnHandMode.textContent);

  /* ===== 任务-045 第 1 步：拍子按握法锁在握上 ===== */
  const RK = D0.items.filter(it => it.rack);
  ok('13 段都带拍子模板（拍面轮廓 + 拍柄 8 角 + 正手面法向）',
     RK.length === 13 && RK.every(it => it.rack.blade.length >= 24 && it.rack.handle8.length === 8 &&
                                       it.rack.normal && it.rack.T.length === 21));
  /* 防回归：握拍手模板是毫米，渲染要 ×0.001。若谁又把毫米当米用，手会放大 1000 倍。
     这里按"换算成米后的包围盒长边应是一只手的量级 0.10–0.28 m"来守。 */
  const badSize = RK.filter(it => {
    const V = it.rack.V || [];
    if (!V.length) return true;
    let mn = [1e9,1e9,1e9], mx = [-1e9,-1e9,-1e9];
    for (const p of V) for (let i=0;i<3;i++){ if(p[i]<mn[i])mn[i]=p[i]; if(p[i]>mx[i])mx[i]=p[i]; }
    const span = Math.max(mx[0]-mn[0], mx[1]-mn[1], mx[2]-mn[2]) * 0.001;
    return !(span >= 0.10 && span <= 0.28);
  });
  ok('握拍手模板尺寸合理（换算成米后 0.10–0.28m，防毫米/米混用）', badSize.length === 0,
     '异常 ' + badSize.length + '/13' + (badSize.length ? '：' + badSize.map(it=>it.seg||'').join(',') : ''));

  const norm = v => { const n = Math.hypot(v[0],v[1],v[2]) || 1; return [v[0]/n, v[1]/n, v[2]/n]; };
  const sub = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
  const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  let dAxisShake = 0, dAxisPen = 0, farOK = 0, chirOK = 0, handRight = 0;
  let penOK = 0, penN = 0, penBad = [], shakeN = 0, chirBad = [], idxOK = 0, idxBad = [];
  for (const it of RK) {
    const r = it.rack, T = r.T;
    const butt = [0,1,2,3].reduce((a,i)=>[a[0]+r.handle8[i][0]/4,a[1]+r.handle8[i][1]/4,a[2]+r.handle8[i][2]/4],[0,0,0]);
    const sh   = [4,5,6,7].reduce((a,i)=>[a[0]+r.handle8[i][0]/4,a[1]+r.handle8[i][1]/4,a[2]+r.handle8[i][2]/4],[0,0,0]);
    const axis = norm(sub(sh, butt));
    const palm = [0,5,9,13,17].reduce((a,i)=>[a[0]+T[i][0]/5,a[1]+T[i][1]/5,a[2]+T[i][2]/5],[0,0,0]);
    const v = sub(palm, sh);
    const dPalm = Math.hypot(...sub(v, axis.map(x=>x*dot(v,axis))));
    const hukou = [(T[1][0]+T[5][0])/2, (T[1][1]+T[5][1])/2, (T[1][2]+T[5][2])/2];
    const vw = sub(hukou, sh);
    const dWeb = Math.hypot(...sub(vw, axis.map(x=>x*dot(vw,axis))));
    // 横板：拍柄躺在掌心 → 量"掌心到柄轴"
    // 直板：拍柄穿虎口 → 量"虎口到柄轴"，但只统计"物理自洽"的段（不自洽的段另有一条校验点名）
    if (r.grip !== 'pen') dAxisShake = Math.max(dAxisShake, dPalm);
    const cen = r.blade.reduce((a,p)=>[a[0]+p[0]/r.blade.length,a[1]+p[1]/r.blade.length,a[2]+p[2]/r.blade.length],[0,0,0]);
    if (Math.hypot(...sub(cen, T[0])) > Math.hypot(...sub(hukou, T[0]))) farOK++;
    // 掌背向 = (腕→中指根) × (食指根→小指根) 正交化后的叉积
    const e1 = norm(sub(T[9], T[0]));
    let e2 = sub(T[5], T[17]); const d0 = dot(e2, e1);
    e2 = norm([e2[0]-d0*e1[0], e2[1]-d0*e1[1], e2[2]-d0*e1[2]]);
    const back = [e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0]];
    // 横板：正手面朝掌心一侧（dot<0）
    // 直板：三指贴拍背 → 指尖到拍面距离小（掌心在拍面轮廓外、贴着平面，不能按"哪一侧"判）
    if (r.grip === 'pen') {
      penN++;
      const dTips = [12,16,20].map(i => Math.abs(dot(sub(T[i], cen), r.normal)));
      if (dTips.every(x => x <= 30)) { penOK++; dAxisPen = Math.max(dAxisPen, dWeb); }
      else penBad.push(it.seg || ('#' + RK.indexOf(it)));
    } else {
      shakeN++;
      if (dot(r.normal, back) < 0) chirOK++;
      else chirBad.push(it.seg || ('#' + RK.indexOf(it)));
      // 11-13 用户按横拍标准握法纠正：食指要覆盖拍面。食指中节中点、末节关节投到拍面平面上，要落在拍面轮廓里
      const nn = norm(r.normal);
      const b1 = norm(sub(r.blade[0], cen));
      const b2 = [nn[1]*b1[2]-nn[2]*b1[1], nn[2]*b1[0]-nn[0]*b1[2], nn[0]*b1[1]-nn[1]*b1[0]];
      const to2 = p => { const v = sub(p, cen); return [dot(v, b1), dot(v, b2)]; };
      const poly = r.blade.map(to2);
      const inPoly = q => { let c = false;
        for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
          const [xi, yi] = poly[i], [xj, yj] = poly[j];
          if (((yi > q[1]) !== (yj > q[1])) && (q[0] < (xj - xi) * (q[1] - yi) / (yj - yi) + xi)) c = !c;
        }
        return c; };
      const mid = [(T[6][0]+T[7][0])/2, (T[6][1]+T[7][1])/2, (T[6][2]+T[7][2])/2];
      if (inPoly(to2(mid)) && inPoly(to2(T[7]))) idxOK++;
      else idxBad.push(it.seg || ('#' + RK.indexOf(it)));
    }
    if (r.hand === 1) handRight++;
  }
  // 阈值说明：页面模板用的是骨中心点（掌侧皮肤约 9mm、柄半径约 14mm，正常 ~23mm）；
  // 直板拍柄穿虎口，拟合侧量到 16–24mm，页面系留余量到 40mm
  ok('拍柄位置合握法（横板：掌心到柄轴 ≤50mm；直板：虎口到柄轴 ≤40mm）',
     dAxisShake <= 50 && dAxisPen <= 40,
     '横板 ' + dAxisShake.toFixed(1) + 'mm / 直板 ' + dAxisPen.toFixed(1) + 'mm');
  ok('拍面朝外（13 段拍心都比虎口离腕更远）', farOK === 13, farOK + '/13');
  // 11-13 负责人改：段数不再写死（用户更正 v71 为直板后横板 10→8 段、直板 3→5 段）；
  // racket45 加了"正手面朝掌心一侧"约束后，横板应当全部满足（之前 v74_1034_1103 是整只拍子翻过来的镜像解）
  ok('横板：正手面朝掌心一侧（全部横板段）', shakeN > 0 && chirOK === shakeN,
     chirOK + '/' + shakeN + (chirBad.length ? '（朝反：' + chirBad.join(',') + '）' : ''));
  ok('横板：食指覆盖拍面（食指中节、末节投到拍面平面落在拍面轮廓里，全部横板段）', shakeN > 0 && idxOK === shakeN,
     idxOK + '/' + shakeN + (idxBad.length ? '（没压在拍面上：' + idxBad.join(',') + '）' : ''));
  ok('直板：三指贴拍背（中/无名/小指尖到拍面 ≤30mm，全部直板段）', penN > 0 && penOK === penN,
     penOK + '/' + penN + (penBad.length ? '（不自洽：' + penBad.join(',') + '）' : ''));
  ok('持拍手判定：13 段都是右手（任务单口径）', handRight === 13, handRight + '/13');
  ok('拍子说明写清「推出来的」+ 握法两栏（用户确认 / 动作判据 / 旋后中位）',
     els.noteDesc.innerHTML.indexOf('拍子 = 推出来的') >= 0 &&
     els.noteDesc.innerHTML.indexOf('不是在画面里看到的拍子') >= 0 &&
     els.noteDesc.innerHTML.indexOf('动作判据') >= 0 &&
     els.noteDesc.innerHTML.indexOf('前臂旋后中位') >= 0 &&
     els.noteDesc.innerHTML.indexOf('桡尺偏中位') >= 0);
  ok('13 段的握法两栏数据齐全（grip_source / grip_auto / twist_med / dev_med）',
     RK.every(it => (it.rack.grip_source || '').length > 0 && (it.rack.grip_auto || '').length > 0
                    && it.rack.twist !== null && it.rack.twist !== undefined
                    && it.rack.dev !== null && it.rack.dev !== undefined),
     RK.filter(it => !(it.rack.grip_source || '').length || it.rack.twist === null || it.rack.dev == null).length + ' 段缺');
  const btnR = document.getElementById('btnRacket');
  let rackToggle = false;
  btnR.onclick();
  rackToggle = btnR.textContent.indexOf('隐藏') >= 0;
  btnR.onclick();
  ok('拍子显示/隐藏按钮能切', rackToggle && btnR.textContent.indexOf('显示') >= 0);
} catch (e) {
  ok('脚本跑起来没抛异常', false, e && e.message);
  console.log(String(e && e.stack || '').split('\n').slice(0, 4).join('\n'));
}

const bad = results.filter(x => !x).length;
console.log('PAGE-E2E:', bad ? ('FAIL ' + bad + '/' + results.length) : ('PASS ' + results.length + '/' + results.length));
process.exit(bad ? 1 : 0);
