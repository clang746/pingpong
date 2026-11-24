/* 050 核对页只使用原播放器，切模型时保留当前视频的时刻。 */
(() => {
  const base = document.getElementById('v');
  const catalog = [...(window.tableReviewModels || [])];
  const native = Array.isArray(window.MODELS) && typeof window.setModel === 'function';
  for (const m of native ? window.MODELS.filter(m => m.ready) : []) {
    if (!catalog.some(item => item.id === m.dir)) {
      catalog.push({id:m.dir, label:m.id + ' · ' + m.sub, dir:'模型版本/' + m.dir});
    }
  }
  if (!base || !catalog.length || document.getElementById('table-model-controls')) return;
  const holder = base.closest('.player');
  const controls = document.createElement('div');
  controls.id = 'table-model-controls';
  controls.style.cssText = 'display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0';
  holder.after(controls);
  const judgments = new Map();
  const dirty = new Map();
  const localKey = 'tbl61-pending-v1';
  try {
    for (const [k, value] of Object.entries(JSON.parse(localStorage.getItem(localKey) || '{}'))) {
      dirty.set(k, value);
      judgments.set(k, value);
    }
  } catch {}
  const statuses = [['', '本版尚未判断'], ['good','一直贴台'], ['start','开头偏移'], ['motion','镜头动时脱台'], ['occlusion','遮挡时缩角'], ['other','其他问题']];
  let vid = '', sending = false;
  const reference = catalog.find(m => m.base);
  let current = reference;
  const currentModel = () => native ? catalog.find(m => m.id === window.MODELS[window.MI]?.dir) : current;
  const media = new Map();
  const available = (model) => !model.available || model.available.includes(Number(vid));
  function clearVideo(player) {
    const entry = media.get(player);
    media.delete(player);
    entry?.request.abort();
    if (entry?.blob) URL.revokeObjectURL(entry.blob);
    player.removeAttribute('src');
    player.load();
  }
  async function mountVideo(player, relative) {
    const url = new URL(relative, document.baseURI).href;
    const old = media.get(player);
    if (old?.url === url) {
      if (old.blob && player.src !== old.blob) player.src = old.blob;
      return;
    }
    old?.request.abort();
    const entry = {url, request:new AbortController()};
    media.set(player, entry);
    if (old?.blob) URL.revokeObjectURL(old.blob);
    if (location.protocol === 'file:') {
      if (player.src !== url) player.src = url;
      return;
    }
    if (old && player.src !== url) { player.removeAttribute('src'); player.load(); }
    // 核对台按整文件返回视频。Blob 允许浏览器精确 seek 到比较帧。
    try {
      const response = await fetch(url, {signal:entry.request.signal});
      if (!response.ok) throw Error(String(response.status));
      const file = await response.blob();
      if (media.get(player) !== entry) return;
      entry.blob = URL.createObjectURL(file.slice(0, file.size, 'video/mp4'));
      player.src = entry.blob;
    } catch (error) {
      if (error.name !== 'AbortError') {
        status.textContent = '该版本视频读取失败';
        player.removeAttribute('src'); player.load();
      }
    }
  }
  const status = document.createElement('output');
  const key = (id) => 'tblcmp:' + id + ':v' + vid;
  const remember = () => {
    try { localStorage.setItem(localKey, JSON.stringify(Object.fromEntries(dirty))); } catch {}
  };
  function refreshJudgment() {
    input.disabled = !current || !available(current);
    input.value = current ? judgments.get(key(current.id))?.v || '' : '';
  }
  async function push() {
    if (sending || !dirty.size) return;
    sending = true;
    const batch = new Map(dirty);
    try {
      const res = await fetch(apiUrl('save'), {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({data:Object.fromEntries(batch),merge:true})});
      if (!res.ok || !(await res.json()).ok) throw Error();
      for (const [k, value] of batch) if (dirty.get(k) === value) dirty.delete(k);
      remember();
      status.textContent = dirty.size ? '保存中' : '本版判断已保存';
    } catch {
      status.textContent = '判断暂存本机，等待核对台服务';
      sending = false;
      return;
    }
    sending = false;
    if (dirty.size) push();
  }
  const input = document.createElement('select');
  input.setAttribute('aria-label', '当前模型的判断');
  for (const [value,label] of statuses) input.add(new Option(label,value));
  input.addEventListener('change', () => {
    if (!vid || input.disabled) return;
    const k = key(current.id);
    const value = {v:input.value,t:Number(base.currentTime.toFixed(3)),at:new Date().toISOString()};
    judgments.set(k,value); dirty.set(k,value); remember(); push();
  });
  function selectVideo() {
    const next = window.DATA?.[window.cur]?.vid;
    if (next === undefined) return;
    const chosen = currentModel();
    vid = String(next);
    current = chosen;
    refreshJudgment();
    if (!chosen || !available(chosen)) {
      if (base.hasAttribute('src')) clearVideo(base);
      status.textContent = '本版尚未生成 v' + vid;
      return;
    }
    const url = chosen.dir + '/v' + encodeURIComponent(vid) + '.mp4';
    if (media.get(base)?.url !== new URL(url, document.baseURI).href) status.textContent = '';
    mountVideo(base, url);
  }
  if (native) {
    for (const model of catalog.filter(m => !window.MODELS.some(item => item.dir === m.id))) {
      const index = window.MODELS.length;
      window.MODELS.push({id:model.id, dir:model.id, sub:model.label, desc:model.label, ready:true});
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'mbtn';
      button.textContent = model.label;
      button.onclick = () => window.setModel(index);
      document.getElementById('mbar').append(button);
    }
    const setModel = window.setModel;
    let restore, pendingTime;
    window.setModel = function(index) {
      const id = vid, model = window.MODELS[index];
      if (!model?.ready || window.MI === index) return;
      const t = restore && pendingTime?.id === id && !base.readyState ? pendingTime.t : base.currentTime;
      if (restore) base.removeEventListener('loadedmetadata', restore);
      pendingTime = {id, t};
      restore = () => {
        if (id !== vid || currentModel()?.id !== model.dir) return;
        const src = media.get(base);
        if (location.protocol !== 'file:' && (!src?.blob || base.src !== src.blob)) return;
        base.currentTime = Math.max(0, Math.min(base.duration, t));
        base.removeEventListener('loadedmetadata', restore);
        restore = null;
      };
      base.addEventListener('loadedmetadata', restore);
      setModel(index);
    };
  } else {
    const picker = document.createElement('select');
    picker.setAttribute('aria-label','球台模型');
    for (const model of catalog) picker.add(new Option(model.label,model.id));
    picker.value = current.id;
    picker.onchange = () => {
      current = catalog.find(model => model.id === picker.value);
      selectVideo();
    };
    holder.before(picker);
  }
  new MutationObserver(selectVideo).observe(base,{attributes:true,attributeFilter:['src']});
  const requested = new URLSearchParams(location.search).get('vid');
  const requestedIndex = window.DATA?.findIndex(row => String(row.vid) === requested);
  if (requestedIndex >= 0) window.show(requestedIndex);
  selectVideo();
  for (const [label,step] of [['上一帧',-1],['下一帧',1]]) {
    const button = document.createElement('button');
    button.type='button'; button.textContent=label;
    button.onclick=() => {
      base.pause();
      if (Number.isFinite(base.duration)) base.currentTime = Math.max(0,Math.min(base.duration-.05,(Math.round(base.currentTime*10)+step)/10));
    };
    controls.append(button);
  }
  controls.append(input,status);
  const legacy = document.querySelector('.judge');
  if (legacy) {
    const title=document.createElement('strong'); title.textContent='整段视频的共享判断';
    legacy.prepend(title);
  }
  fetch(apiUrl('load')).then(r=>r.json()).then(r=>{
    for (const [k,v] of Object.entries(r.data || {})) if (k.startsWith('tblcmp:') && !judgments.has(k)) judgments.set(k,v);
    refreshJudgment(); push();
  }).catch(()=>{});
  window.addEventListener('online',push);
})();
