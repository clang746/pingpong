// 平台界面冒烟检查:所有页面 × 手机/桌面两种视口,一次跑完。
//
// 为什么需要:今天连着发现三类问题,静态检查全都发现不了 ——
//   1. 标注台整个 script 块 SyntaxError,页面看着在但一点也不能用
//   2. 缺 viewport meta,手机按 980px 布局再缩小
//   3. 桌面表格塞进 375px,文字竖排成一列一个字
// 共同点是**只有在浏览器里真正打开才看得见**。
//
// 用法(在浏览器控制台里粘贴运行,或用自动化工具注入):
//   await uiSmoke()
//
// 检查项:
//   横向溢出        —— 手机上最常见的破相
//   控制台错误      —— 尤其 SyntaxError,会让整页失效
//   触摸目标 < 40px —— 手指点不准
//   竖排文字        —— 元素窄到一行放不下一个字,是挤压的确凿信号
async function uiSmoke(pages, widths){
  pages = pages || ['/', '/upload', '/label', '/account', '/admin'];
  widths = widths || [375, 1280];
  var out = [];
  for (var pi = 0; pi < pages.length; pi++){
    for (var wi = 0; wi < widths.length; wi++){
      var url = pages[pi], w = widths[wi];
      var res = await check(url, w);
      out.push(res);
      console.log(fmt(res));
    }
  }
  var bad = out.filter(function(r){ return r.问题.length; });
  console.log(bad.length ? ('\n发现 ' + bad.length + ' 处问题') : '\n全部通过');
  return out;

  function check(url, width){
    return new Promise(function(resolve){
      var f = document.createElement('iframe');
      f.style.cssText = 'position:fixed;left:-9999px;width:' + width +
                        'px;height:800px;border:0';
      var errs = [];
      f.onload = function(){
        var d = f.contentDocument, W = f.contentWindow;
        W.addEventListener('error', function(e){ errs.push(String(e.message)); });
        setTimeout(function(){
          var de = d.documentElement;
          var probs = [];
          if (de.scrollWidth > de.clientWidth + 1)
            probs.push('横向溢出 ' + de.scrollWidth + '>' + de.clientWidth);
          // 触摸目标:只在手机宽度下要求。
          // **量的是有效点击区,不是控件本身。** 复选框通常只有 13px,
          // 但包在 <label> 里时点文字也能切换 —— 按控件量会一直报假问题,
          // 假问题多了这个脚本就没人看了。
          if (width <= 480){
            var small = [].slice.call(d.querySelectorAll('button,select,input,a.btn'))
              .filter(function(e){
                var box = e.closest('label') || e;   // 有 label 就按 label 算
                var r = box.getBoundingClientRect();
                return r.height > 0 && r.height < 40;
              });
            if (small.length) probs.push('触摸目标过小 ' + small.length + ' 个');
          }
          // 竖排:宽度小到装不下一个字,而里面确实有字
          var vert = [].slice.call(d.querySelectorAll('span,td,th,div'))
            .filter(function(e){
              var r = e.getBoundingClientRect();
              var t = (e.textContent || '').trim();
              return t.length >= 2 && r.width > 0 && r.width < 24 && r.height > 40;
            });
          if (vert.length) probs.push('文字被挤成竖排 ' + vert.length + ' 处');
          if (!d.querySelector('meta[name=viewport]')) probs.push('缺 viewport meta');
          if (errs.length) probs.push('JS 报错: ' + errs[0].slice(0, 60));
          resolve({页面: url, 宽度: width, 问题: probs});
          f.remove();
        }, 1800);
      };
      f.src = url;
      document.body.appendChild(f);
    });
  }
  function fmt(r){
    return (r.问题.length ? '✗ ' : '✓ ') + r.页面 + ' @' + r.宽度 +
           (r.问题.length ? '  ' + r.问题.join(' | ') : '');
  }
}
