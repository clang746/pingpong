# -*- coding: utf-8 -*-
"""一次性加固验证：无头浏览器打开纯文字假页面（没有图、不截图），
证明真实浏览器里「点一下 → 文件里就有」。不提交，只是证据。"""
import io, json, os, sys, threading, time, subprocess, shutil
from paths import DATA_ROOT
sys.path.insert(0, r'E:/乒乓球动作识别-WB-035/analysis')
os.environ['REVIEW35_DATA'] = r'<DATA_ROOT>/_wb_035/test_data'
os.environ['REVIEW35_PORT'] = '8767'
os.environ['REVIEW35_LOG'] = r'<DATA_ROOT>/_wb_035/test_data/_wb_035/server.log'
import review35_server as S

TD = S.DATA
page = os.path.join(TD, '_wb_025', 'review35_fake.html')
fake = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<script charset="utf-8" src="review35_autosave.js"></script>
<title>纯文字假页面（没有任何图片）</title></head><body>
<h1>任务-035 端到端假页面：纯文字，没有图</h1>
<button id="b">点我一下</button>
<pre id="log">还没点</pre>
<script>
var d = JSON.parse(localStorage.getItem('pp025_cmp') || '{}');
document.getElementById('log').textContent = '启动时读到 ' + Object.keys(d).length + ' 条';
document.getElementById('b').onclick = function () {
  var x = JSON.parse(localStorage.getItem('pp025_cmp') || '{}');
  x['11'] = {sel:'wholebody', note:'无头浏览器点的这一下'};
  localStorage.setItem('pp025_cmp', JSON.stringify(x));
  document.getElementById('log').textContent += ' | 已点';
};
document.getElementById('b').click();
</script></body></html>'''
io.open(page, 'w', encoding='utf-8').write(fake)

srv = S.Server((S.HOST, S.PORT), S.Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
time.sleep(0.4)
try:
    edge = r'C:/Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
    prof = r'D:/wb035_edge_profile'
    cmd = [edge, '--headless=new', '--disable-gpu', '--no-first-run',
           '--user-data-dir=' + prof, '--virtual-time-budget=9000',
           '--dump-dom', 'http://127.0.0.1:%d/p025/review35_fake.html' % S.PORT]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=90)
    dom = p.stdout.decode('utf-8', 'replace')
    print('DOM 长度 =', len(dom), ' 退出码 =', p.returncode)
    print('  含「已点」=', '已点' in dom)
    print('  含绿字「已存 ✓」=', '已存' in dom)
    print('  含「没存」红字=', '没存进文件' in dom)
    import re
    m = re.search(r'启动时读到[^<]*', dom)
    print('  页面里的启动读数 =', m.group(0) if m else '(没抓到)')
    tip = re.search(r'id="review35_tip"[^>]*>([^<]*)', dom)
    print('  状态条文字 =', tip.group(1) if tip else '(没抓到)')
    d = S.load_data('p025')
    print('  文件里第 11 行 =', d.get('11'))
    okk = d.get('11', {}).get('note') == '无头浏览器点的这一下'
    print('  结论：真实浏览器点一下 → 文件里就有 =', okk)
finally:
    srv.shutdown(); srv.server_close()
