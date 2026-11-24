# -*- coding: utf-8 -*-
"""任务-041 测试：核对台 + 每页自动存盘（全程用独立测试数据根，不碰真实判断文件）。

用法：python analysis/hub41_test.py

测什么：
  1) 登记覆盖：hub41_scan.py --check-pages 扫到的核对页全部登记
  2) 首页 / 状态接口 / 静态服务 / 越权拦截
  3) 每一页判断条数不少（先预置 2 条，点一下之后仍 >= 2）
  4) 每一页「点一下 → 文件里就有」：无头浏览器一次跑完所有纯文字假页面
  5) 变少被拒（新并进来的页也守 035 的硬规矩）
  6) 老的 review35_test.py 全过、开工备份对账、页面清单可重算
"""
from __future__ import unicode_literals

import copy
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from urllib.parse import quote
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = DATA_ROOT
TD = os.path.join(DATA, "_wb_041", "test_data")
OUT = os.path.join(DATA, "_wb_041")
PORT = 8767
BASE = "http://127.0.0.1:%d" % PORT
PY = sys.executable
CFG = os.path.join(HERE, "hub41_pages.json")
JS = os.path.join(HERE, "review35_autosave.js")

RESULTS = []


def ok(name, cond, extra=""):
    RESULTS.append(dict(name=name, ok=bool(cond), extra=str(extra)))
    print("  [%s] %s %s" % ("过" if cond else "败", name, extra))
    return bool(cond)


def req(method, path, body=None):
    url = BASE + urllib.parse.quote(path, safe="/?=&#%")
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        r.add_header("Content-Type", "text/plain;charset=utf-8")
    try:
        with urllib.request.urlopen(r, timeout=15) as f:
            return f.status, f.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def jreq(method, path, body=None):
    s, t = req(method, path, body)
    try:
        return s, json.loads(t)
    except Exception:
        return s, dict(raw=t[:200])


def save_path(it):
    return os.path.join(TD, it["dir"], it.get("save_name", "判断_自动保存.json"))


def read_save(it):
    p = save_path(it)
    if not os.path.isfile(p):
        return {}
    try:
        with io.open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def setup():
    if os.path.isdir(TD):
        shutil.rmtree(TD)
    os.makedirs(TD)
    with io.open(CFG, encoding="utf-8") as f:
        pages = json.load(f)["pages"]
    js = io.open(JS, encoding="utf-8").read()
    auto = [p for p in pages if p.get("autosave") and p.get("key")]
    for p in pages:
        d = os.path.join(TD, p["dir"])
        if not os.path.isdir(d):
            os.makedirs(d)
        # 每个登记页都造一个纯文字假页面（没有任何图），文件名与真页一致
        key = quote(p.get("key", ""), safe="")
        src = "review35_autosave.js?hub41=%s&hub41_key=%s" % (p["id"], key)
        click = ""
        if p in auto:
            click = (
                "<script>\n"
                "var K=decodeURIComponent('%s');\n"
                "var d={};try{d=JSON.parse(localStorage.getItem(K)||'{}')}catch(e){}\n"
                "d['t_%s']={sel:'端到端',tags:['端到端'],text:'端到端',note:'hub41_%s'};\n"
                "localStorage.setItem(K,JSON.stringify(d));\n"
                "document.getElementById('log').textContent='已点 %s';\n"
                "</script>" % (key, p["id"], p["id"], p["id"]))
        html = ("<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>\n"
                "<script charset='utf-8' src='%s'></script>\n"
                "<title>hub41 纯文字假页面 %s</title></head><body>\n"
                "<pre id='log'>未点</pre>%s</body></html>\n" %
                (src, p["id"], click))
        with io.open(os.path.join(d, p["html"]), "w", encoding="utf-8") as f:
            f.write(html)
        with io.open(os.path.join(d, "review35_autosave.js"), "w",
                    encoding="utf-8", newline="") as f:
            f.write(js)
        # 每个自动存盘页预置 2 条，用来验「判断条数不少」
        if p in auto:
            seed = {
                "seed1": dict(sel="甲", tags=["预置"], text="预置一", note="预置一"),
                "seed2": dict(sel="乙", tags=["预置"], text="预置二", note="预置二"),
            }
            with io.open(save_path(p), "w", encoding="utf-8", newline="") as f:
                f.write(json.dumps(seed, ensure_ascii=False, indent=1) + "\n")
    # 核对台首页（测试根里也放一份）
    hub = os.path.join(TD, "_wb_041")
    os.makedirs(hub)
    shutil.copy2(os.path.join(OUT, "核对台.html"), os.path.join(hub, "核对台.html"))
    # 总控页放 p038 目录下，通过 /p038/hub41_all.html 访问
    ids = [p["id"] for p in auto]
    urls = {}
    for p in auto:
        urls[p["id"]] = "/%s/%s?hub41=%s&hub41_key=%s" % (
            p["id"], quote(p["html"], safe=""), p["id"], quote(p["key"], safe=""))
    alljs = json.dumps([[i, urls[i]] for i in ids], ensure_ascii=False)
    allhtml = """<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>
<title>hub41 端到端总控（纯文字，无任何图）</title></head><body>
<pre id='done'>等待</pre><div id='frames'></div><script>
var LIST=__LIST__, frames=[];
LIST.forEach(function(x){
  var f=document.createElement('iframe'); f.src=x[1]; f.style.cssText='width:320px;height:70px;border:1px solid #ddd';
  document.getElementById('frames').appendChild(f); frames.push({id:x[0],f:f});
});
var t0=Date.now();
var timer=setInterval(function(){
  var done=0, bad=[];
  frames.forEach(function(x){
    try{var d=x.f.contentDocument,l=d&&d.getElementById('log');
      if(l&&l.textContent.indexOf('已点')>=0)done++;else bad.push(x.id);}
    catch(e){bad.push(x.id+':'+e.message);}
  });
  document.getElementById('done').textContent= done===frames.length
    ? ('全部 '+frames.length+' 页通过') : ('完成 '+done+'/'+frames.length+'；待 '+bad.join(','));
  if(done===frames.length||Date.now()-t0>40000)clearInterval(timer);
},300);
</script></body></html>""".replace("__LIST__", alljs)
    with io.open(os.path.join(TD, "_wb_038", "hub41_all.html"), "w",
                encoding="utf-8") as f:
        f.write(allhtml)
    return pages, auto


def main():
    print("=== 任务-041 测试（端口 %d，独立数据根 %s）===" % (PORT, TD))
    pages, auto = setup()
    print("登记 %d 页，其中自动存盘 %d 页\n" % (len(pages), len(auto)))

    env = dict(os.environ)
    env["REVIEW35_DATA"] = TD
    env["REVIEW35_PORT"] = str(PORT)
    env["REVIEW35_LOG"] = os.path.join(TD, "server.log")
    env["PYTHONIOENCODING"] = "utf-8"
    logf = io.open(os.path.join(TD, "server_stdout.log"), "w", encoding="utf-8")
    proc = subprocess.Popen([PY, os.path.join(HERE, "review35_server.py")],
                            env=env, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        for _ in range(60):
            try:
                s, _t = req("GET", "/api/hub41_status")
                if s == 200:
                    break
            except Exception:
                pass
            time.sleep(0.3)
        else:
            raise RuntimeError("测试小程序没起来，看 " + os.path.join(TD, "server_stdout.log"))
        print("测试小程序已就绪\n")

        print("--- 1) 登记覆盖 / 首页 / 状态接口 ---")
        p0 = subprocess.run([PY, os.path.join(HERE, "hub41_scan.py"), "--check-pages"],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out0 = p0.stdout.decode("utf-8", "replace")
        print(out0.strip()[-400:])
        ok("所有核对页都登记进 hub41_pages.json", p0.returncode == 0, out0.strip().splitlines()[0])

        for path in ("/", "/index.html", "/核对台.html"):
            s, t = req("GET", path)
            ok("首页 %s 是核对台" % path, s == 200 and "核对台" in t and "全部历史" in t,
               "状态 %d 长度 %d" % (s, len(t)))
        s, t = req("GET", "/")
        ok("首页内嵌全部 22 页的登记数据",
           all(('"id": "%s"' % p["id"]) in t or ('"id":"%s"' % p["id"]) in t
               for p in pages), "抽查 %d 页" % len(pages))
        s, r = jreq("GET", "/api/hub41_status")
        ok("状态接口覆盖所有登记页",
           s == 200 and r.get("ok") and len(r.get("pages", {})) == len(pages),
           "状态 %d，返回 %d 页" % (s, len(r.get("pages", {}))))
        ok("状态接口给每页报已判条数",
           all("count" in v for v in r.get("pages", {}).values()),
           "示例 %s" % list(r.get("pages", {}).items())[:1])

        print("--- 2) 静态服务与路径安全 ---")
        for p in pages:
            u = "/%s/%s" % (p["id"], quote(p["html"], safe=""))
            s, t = req("GET", u)
            ok("%s 的页面能打开" % p["id"], s == 200 and "hub41 纯文字假页面" in t,
               "状态 %d" % s)
        s, t = req("GET", "/p025/review35_autosave.js?hub41=p025")
        ok("带参数的共用脚本能发出来", s == 200 and "任务-041" in t, "状态 %d" % s)
        for bad in ("/p025/../p028/index.html", "/p025/%2e%2e/p028/index.html",
                    "/nope/index.html"):
            s, t = req("GET", bad)
            ok("拒绝越权路径 " + bad, s in (403, 404), "状态 %d" % s)

        print("--- 3) 每页都能读、判断条数不少 ---")
        for p in auto:
            s, r = jreq("GET", "/api/load?page=" + p["id"])
            ok("%s 能读回预置 2 条" % p["id"], s == 200 and r.get("count", 0) >= 2,
               "状态 %d count=%s" % (s, r.get("count")))

        print("--- 4) 端到端：浏览器点一下 → 每一页的文件里都有 ---")
        edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
        if not os.path.isfile(edge):
            edge = r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"
        if not os.path.isfile(edge):
            ok("找到无头浏览器", False, "Edge 不存在")
        else:
            prof = os.path.join("D:\\", "wb041_edge_test_profile")
            # 每次用干净 profile：localStorage 是按源持久化的，不清的话上一次
            # 测试（尤其改过存储键之后）的旧判断会串进这一轮，出现假阳性。
            shutil.rmtree(prof, ignore_errors=True)
            p1 = subprocess.run(
                [edge, "--headless=new", "--disable-gpu", "--no-first-run",
                 "--user-data-dir=" + prof, "--virtual-time-budget=30000",
                 "--dump-dom", BASE + "/p038/hub41_all.html"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=150)
            dom = p1.stdout.decode("utf-8", "replace")
            hit = ("全部 %d 页通过" % len(auto)) in dom
            print("    总控页 DOM 结尾：%s" % dom.strip()[-260:].replace("\n", " "))
            ok("无头浏览器里 %d 页全部点过一下" % len(auto), hit,
               "看到「全部 %d 页通过」=%s" % (len(auto), hit))
        for p in auto:
            d = read_save(p)
            v = d.get("t_" + p["id"])
            cnt = sum(1 for x in d.values() if isinstance(x, dict) and x)
            ok("%s 点一下 → 文件里就有，且原来 2 条不少" % p["id"],
               bool(v) and str(v.get("note") or "") == ("hub41_" + p["id"]) and cnt >= 3,
               "文件键数 %d，点的那条=%s" % (cnt, v))

        print("--- 5) 新页同样守住「变少不许覆盖」 ---")
        p = auto[0]
        s, r = jreq("POST", "/api/save?page=" + p["id"],
                    dict(page=p["id"], data={"only": {"sel": "一条"}}))
        ok("%s 少条被拒 409" % p["id"], s == 409 and not r.get("ok"),
           "状态 %d %s" % (s, r.get("error")))
        ok("被拒后文件没被覆盖", "t_" + p["id"] in read_save(p),
           "键数 %d" % len(read_save(p)))

        print("--- 6) 老测试 / 备份对账 / 清单可重算 ---")
        p2 = subprocess.run([PY, os.path.join(HERE, "review35_test.py")],
                            cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=600)
        tail = p2.stdout.decode("utf-8", "replace").strip().splitlines()
        print("    review35_test 尾部：%s" % (" | ".join(tail[-3:]))[:300])
        ok("review35_test.py 全过（没有破坏 035/040）", p2.returncode == 0,
           "退出码 %d" % p2.returncode)
        p3 = subprocess.run([PY, os.path.join(HERE, "hub41_backup.py"), "--check"],
                            cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=120)
        out3 = p3.stdout.decode("utf-8", "replace")
        print("    对账：%s" % out3.strip().splitlines()[0] if out3.strip() else "")
        ok("开工备份里的判断文件一条没变", p3.returncode == 0, "退出码 %d" % p3.returncode)
        p4 = subprocess.run([PY, os.path.join(HERE, "hub41_build.py")],
                            cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=60)
        ok("核对台能重新生成", p4.returncode == 0,
           p4.stdout.decode("utf-8", "replace").strip()[:120])

        print("--- 7) 真实页面装配检查（只读，不打开任何图）---")
        import re
        js_text = io.open(JS, encoding="utf-8").read()
        for p in auto:
            rp = os.path.join(DATA, p["rel"])
            h = io.open(rp, encoding="utf-8", errors="replace").read()
            m = re.search(r'<script[^>]*review35_autosave\.js[^>]*>', h)
            want = "hub41=%s&hub41_key=%s" % (p["id"], quote(p["key"], safe=""))
            jp = os.path.join(os.path.dirname(rp), "review35_autosave.js")
            good = (bool(m) and want in m.group(0)
                    and len(re.findall(r'<script[^>]*review35_autosave\.js', h)) == 1
                    and (m.start() if m else 10 ** 9) < 800
                    and os.path.isfile(jp)
                    and io.open(jp, encoding="utf-8").read() == js_text
                    and os.path.isfile(rp + ".bak41"))
            ok("%s 真页已接共用脚本且备份在" % p["id"], good,
               "script=%s 备份=%s" % (bool(m), os.path.isfile(rp + ".bak41")))

        print("--- 8) 硬规矩：新出的核对页没登记就会被拦下 ---")
        env2 = dict(os.environ)
        env2["HUB41_DATA"] = TD
        fake = os.path.join(TD, "_wb_099")
        os.makedirs(fake, exist_ok=True)
        with io.open(os.path.join(fake, "新核对页.html"), "w", encoding="utf-8") as f:
            f.write("<!doctype html><html><head><title>假的新页</title></head>"
                    "<body>纯文字，没有图</body></html>")
        pn = subprocess.run([PY, os.path.join(HERE, "hub41_scan.py"), "--check-pages"],
                            cwd=ROOT, env=env2, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
        outn = pn.stdout.decode("utf-8", "replace")
        ok("凭空多出一个未登记页 → 检查失败并报出路径",
           pn.returncode == 1 and "_wb_099" in outn and "未登记" in outn,
           outn.strip().splitlines()[-1][:110] if outn.strip() else "")
        shutil.rmtree(fake)
        pz = subprocess.run([PY, os.path.join(HERE, "hub41_scan.py"), "--check-pages"],
                            cwd=ROOT, env=env2, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
        ok("删掉后检查恢复通过", pz.returncode == 0,
           pz.stdout.decode("utf-8", "replace").strip().splitlines()[0])
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        logf.close()

    n_ok = sum(1 for x in RESULTS if x["ok"])
    print("\n=== 合计 %d/%d 通过 ===" % (n_ok, len(RESULTS)))
    for x in RESULTS:
        if not x["ok"]:
            print("  [败] %s %s" % (x["name"], x["extra"]))
    out = os.path.join(OUT, "测试结果.json")
    with io.open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps(dict(port=PORT, test_data=TD, total=len(RESULTS),
                                passed=n_ok, results=RESULTS),
                           ensure_ascii=False, indent=1))
    print("写出 " + out)
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
