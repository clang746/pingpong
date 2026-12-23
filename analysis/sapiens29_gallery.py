# -*- coding: utf-8 -*-
"""任务-029 第 9 步（本机）：把服务器出的 4 张图拼成本地核对页。

**这个脚本不打开图片，只检查文件在不在、行数对不对。** 图只给用户看（规范第十节）。

用法：
  python analysis/sapiens29_gallery.py --manifest 核对清单.json --img-dir 图 --out 核对页.html
清单每行：{"video_id":14, "frame":300, "t":10.0, "kind":"大分歧|025|抽样", "note":"…"}
"""
import argparse
import html
import json
import os

PANELS = [('skel', '骨架：绿实线 Sapiens / 黄虚线 平台'), ('seg', '部位分割'),
          ('normal', '表面朝向'), ('depth', '深度')]
QUICK = ['Sapiens 更准', '现用更准', '差不多', '都不准']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--title', default='Sapiens 体检核对页')
    a = ap.parse_args()

    rows = json.load(open(a.manifest, encoding='utf-8'))  # 清单里已经排好：大分歧按差距从大到小

    body, missing = [], 0
    for i, r in enumerate(rows):
        rid = f"v{r['video_id']}f{r['frame']}"
        prefix = os.path.join(a.img_dir, f"v{r['video_id']}_f{r['frame']:06d}")
        imgs = []
        for key, label in PANELS:
            p = prefix + f'_{key}.jpg'
            if os.path.isfile(p):
                imgs.append('<figure><img loading=lazy src="%s"><figcaption>%s</figcaption></figure>' % (
                    html.escape(os.path.relpath(p, os.path.dirname(os.path.abspath(a.out))).replace('\\', '/')),
                    html.escape(label)))
            else:
                missing += 1  # dense 只在每 10 帧上算过，没算的帧只有骨架图，不放占位框
        body.append(
            '<section id="%s"><h3>%s　视频 #%s · 第 %s 帧 · %.2f 秒　<span class=tag>%s</span></h3>'
            '<div class=pics>%s</div><div class=note>%s</div>'
            '<div class=judge data-id="%s"><span class=jl>判断：</span>%s'
            '<input placeholder="备注，比如：手腕差很多"></div></section>' % (
                rid, html.escape(rid), r['video_id'], r['frame'], float(r.get('t') or 0),
                html.escape(r.get('kind', '')), ''.join(imgs), html.escape(r.get('note', '')),
                rid, ''.join('<button type=button data-v="%s">%s</button>' % (q, q) for q in QUICK)))

    page = """<!doctype html><html lang=zh-CN><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>
body{margin:0;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;background:#f4f1ea;color:#2a2419}
.top{position:sticky;top:0;background:#2a2419;color:#fff;padding:10px 16px;z-index:9;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.top button{background:#f0c040;border:0;border-radius:4px;padding:6px 12px;font-weight:600;cursor:pointer}
.wrap{max-width:1300px;margin:0 auto;padding:16px}
section{background:#fffdf7;border:1px solid #ddd2b8;border-radius:6px;padding:12px 14px;margin:14px 0}
h3{margin:0 0 8px;font-size:16px}.tag{background:#e8dfc6;border-radius:3px;padding:1px 6px;font-size:13px}
.pics{display:flex;gap:8px;flex-wrap:wrap}
figure{margin:0;width:240px}figure img{width:100%;border-radius:4px;display:block}
figcaption{font-size:12px;color:#7a6b52}
.miss{background:#eee6d2;padding:10px;border-radius:4px;color:#6b5300;font-size:13px}
.note{font-size:13px;color:#6b5300;margin-top:6px}
.judge{margin-top:8px;display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.judge button{border:1px solid #b9a77c;background:#fff;border-radius:4px;padding:4px 10px;cursor:pointer}
.judge button.on{background:#2b5797;color:#fff;border-color:#2b5797}
.judge input{flex:1;min-width:220px;padding:5px 8px;border:1px solid #b9a77c;border-radius:4px}
</style>
<div class=top><b>__TITLE__</b><span id=cnt></span><button id=exp>导出我的判断</button>
<span style="font-size:13px">（判断存在这个浏览器里，关掉再开还在；这个网页只在你电脑上）</span></div>
<div class=wrap><p>一共 __TOTAL__ 行（分割/朝向/深度只在每 10 帧算过，没算的帧只有骨架图）：<b>大分歧</b>排最前（Sapiens 与平台骨架差超过 0.3 个躯干长的帧），
接着是任务-025 的难画面，最后是 5 段测试片段各抽 10 帧。每行 4 张图：骨架对比、部位分割、表面朝向、深度。
<blockquote style="font-size:14px">这些图只能帮你判断"看起来像不像"，不能说明谁对谁错：置信度高不等于点得准，两个模型一致也可能是一起错。</blockquote>
__BODY__</div>
<script>
var KEY='pp_sapiens29__TITLE__';
function load(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}
function save(d){try{localStorage.setItem(KEY,JSON.stringify(d))}catch(e){}}
var D=load();
function paint(){var n=0;document.querySelectorAll('.judge').forEach(function(j){var id=j.dataset.id,v=D[id]||{};
 j.querySelectorAll('button').forEach(function(b){b.classList.toggle('on',(v.tags||[]).indexOf(b.dataset.v)>=0)});
 var inp=j.querySelector('input');if(document.activeElement!==inp)inp.value=v.note||'';
 if((v.tags&&v.tags.length)||v.note)n++;});document.getElementById('cnt').textContent='已判断 '+n+' / __TOTAL__';}
document.querySelectorAll('.judge').forEach(function(j){var id=j.dataset.id;
 j.querySelectorAll('button').forEach(function(b){b.onclick=function(){var v=D[id]||{tags:[],note:''};v.tags=v.tags||[];
  var i=v.tags.indexOf(b.dataset.v);if(i>=0)v.tags.splice(i,1);else v.tags.push(b.dataset.v);D[id]=v;save(D);paint();}});
 j.querySelector('input').oninput=function(){var v=D[id]||{tags:[],note:''};v.note=this.value;D[id]=v;save(D);paint();};});
document.getElementById('exp').onclick=function(){var lines=['# Sapiens 核对（用户填写）',''];
 document.querySelectorAll('section').forEach(function(s){var id=s.id,v=D[id]||{};
  lines.push('- '+id+' ：'+((v.tags||[]).join('、')||'')+(v.note?(' ｜ '+v.note):''));});
 var b=new Blob([lines.join('\\n')],{type:'text/markdown'});var a=document.createElement('a');
 a.href=URL.createObjectURL(b);a.download='Sapiens核对.md';a.click();};
paint();
</script></html>"""
    page = page.replace('__TITLE__', a.title).replace('__TOTAL__', str(len(rows))).replace('__BODY__', '\n'.join(body))
    open(a.out, 'w', encoding='utf-8').write(page)
    print(f'写好 {a.out}：{len(rows)} 行，缺图 {missing} 张，图片目录 {a.img_dir}')


if __name__ == '__main__':
    main()
