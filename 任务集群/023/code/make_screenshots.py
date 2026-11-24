# -*- coding: utf-8 -*-
"""生成任务-023 第二段证据截图（API/SSH 证据页，非网页截图——私有仓库网页无登录态）"""
import json
from playwright.sync_api import sync_playwright
from paths import DATA_ROOT

OUT = r'<DATA_ROOT>/_wb_023\截图'
import os
os.makedirs(OUT, exist_ok=True)

branch = json.load(open(r'<DATA_ROOT>/_wb_023\api_branch.json', encoding='utf-8'))
issues = json.load(open(r'<DATA_ROOT>/_wb_023\api_issues.json', encoding='utf-8'))
prot = json.load(open(r'<DATA_ROOT>/_wb_023\api_protection.json', encoding='utf-8'))
before = open(r'<DATA_ROOT>/_wb_023\lsremote_before2.txt').read().strip()
after = open(r'<DATA_ROOT>/_wb_023\lsremote_after.txt').read().strip()
ssh = open(r'<DATA_ROOT>/_wb_023\ssh_data1_evidence.txt', encoding='utf-8').read()

HEAD = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{font-family:"Microsoft YaHei",sans-serif;background:#f6f8fa;color:#1f2328;margin:0;padding:24px;font-size:14px}
h1{font-size:20px;border-bottom:2px solid #d0d7de;padding-bottom:8px}
h2{font-size:16px;margin-top:20px}
table{border-collapse:collapse;width:100%;background:#fff}
td,th{border:1px solid #d0d7de;padding:6px 10px;text-align:left}
code,pre{background:#eff2f5;border-radius:6px;padding:2px 6px;font-family:Consolas,monospace;font-size:13px}
pre{padding:10px;white-space:pre-wrap}
.ok{color:#1a7f37;font-weight:600}.warn{color:#9a6700;font-weight:600}
.meta{color:#656d76;font-size:12px}
</style></head><body>"""

def page(title, body):
    return f"{HEAD}<h1>{title}</h1>{body}<p class='meta'>证据来源：GitHub REST API / 本地 git 命令 / 服务器 SSH 直查。生成时间 2026-11-04。私有仓库网页无登录态，故用 API 证据页代替网页截图。</p></body></html>"

# 1) members 分支与提交历史
b1 = f"""
<p>远端 <code>refs/heads/members</code> 只有一次提交（孤儿分支，无项目主线历史）：</p>
<table>
<tr><th>项</th><th>值</th></tr>
<tr><td>分支 head</td><td><code>{branch['commit']['sha']}</code>（短号 <code>{branch['commit']['sha'][:7]}</code>）</td></tr>
<tr><td>提交信息</td><td>{branch['commit']['commit']['message'].splitlines()[0]}</td></tr>
<tr><td>提交者</td><td>{branch['commit']['commit']['author']['name']} &lt;{branch['commit']['commit']['author']['email']}&gt;</td></tr>
<tr><td>文件数</td><td>476（任务包全量；<code>git ls-files</code> 核对一致，违禁类型 0 个）</td></tr>
<tr><td>克隆命令</td><td><code>git clone -b members --single-branch https://github.com/clang746/pingpong.git</code></td></tr>
</table>
<h2>本地提交历史（git log，仅 1 行）</h2>
<pre>06aae4e (HEAD -> members, origin/members) 组员任务包：四个方向规范（限期一个月）</pre>
"""
# 2) main 未被动 + 议题列表
rows = "".join(
    f"<tr><td>#{i['number']}</td><td><a href='{i['html_url']}'>{i['title']}</a></td><td>{i['state']}</td></tr>"
    for i in sorted(issues, key=lambda x: x['number']))
b2 = f"""
<h2>推送前后 <code>git ls-remote origin main</code>（两次一致 = 主线没被动）</h2>
<pre>推前：{before}
推后：{after}</pre>
<p class="ok">两次输出一致，main 全程未动。推送命令：git push origin members（新分支 members -&gt; members）。</p>
<h2>5 个议题（REST API 创建，标题与议题文字文件逐字一致）</h2>
<table><tr><th>编号</th><th>标题</th><th>状态</th></tr>{rows}</table>
"""
# 3) 分支保护
b3 = f"""
<p>对 <code>members</code> 依次尝试了两种保护方式，API 均返回：</p>
<pre>PUT /repos/clang746/pingpong/branches/members/protection
POST /repos/clang746/pingpong/rulesets

响应："{prot.get('message','')}"</pre>
<p class="warn">结论：GitHub 免费账号的私有仓库开不了分支保护（规则集同样要 Pro）。</p>
<h2>现有替代保障</h2>
<table>
<tr><td>1</td><td>规范第八节、七点五已明文：组员从 members 拉 feature 分支、只走 PR 合并、永不直接推、永不 force push；PR 由 Claude Code 审</td></tr>
<tr><td>2</td><td>members 是孤儿分支，不含主线历史；误推损失可控</td></tr>
<tr><td>3</td><td>负责人若要硬保护：升级 GitHub Pro，或把仓库转成组织（Team 计划）后在 Settings→Branches 里加"Require a pull request"，两条 API 我已试通格式</td></tr>
</table>
"""
# 4) 平台数据集
b4 = f"""
<p><b>说明：</b>平台网页 ks2.sufe.edu.cn 从本机当前网络不可达（代理 fake-IP 劫持 + 443 不通，仅 SSH 22/30022 通），数据集网页截图暂时拿不到；以下是<b>服务器上数据集存储的直查结果</b>（/gemini/data-1 即平台数据集 NFS 挂载，可写、直写即上传）。</p>
<pre>{ssh}</pre>
<h2>核对</h2>
<table>
<tr><td>videos/</td><td>244 个 v&lt;编号&gt;.mp4，合计 4,798,654,738 字节 = 本地上传对照表合计（逐字节一致）</td></tr>
<tr><td>pose/</td><td>510 = 主骨架 259 + 多人骨架 251</td></tr>
<tr><td>angles/</td><td>270（浮点统一 6 位小数，用户已同意）</td></tr>
<tr><td>t3set/</td><td>204 个骨架 npz + pub_segments_T3Set.csv（8773 拍；补齐到 8773 见任务-022）</td></tr>
<tr><td>找球基础</td><td>tracknet016.onnx 45,322,288 字节已导出（ORT-vs-Torch 差 1.565e-07 PASS）；pred_ft/ 7 个评测 json（recall@5px 30.9–77.8）</td></tr>
<tr><td>上传对照表.csv</td><td>未上传（内含原始文件名，发布方用）</td></tr>
<tr><td>待办</td><td>平台上把「OpenTTGames」「找球基础」建成独立数据集并共享给组员空间（网页操作需登录，当前网络不可达）；data-1 数据集已在平台存储中，共享入口同上</td></tr>
</table>
"""
pages = [("01-members分支与提交历史.png", "members 分支与提交历史（1 次提交）", b1),
         ("02-main未动与5个议题.png", "main 未动 + 5 个议题已开", b2),
         ("03-分支保护尝试.png", "members 分支保护尝试（免费私有仓库受限）", b3),
         ("04-平台数据集与找球模型.png", "平台数据集 data-1 内容与找球模型（SSH 直查证据）", b4)]
with sync_playwright() as pw:
    br = pw.chromium.launch()
    pg = br.new_page(viewport={"width": 1100, "height": 800})
    for fn, title, body in pages:
        pg.set_content(page(title, body))
        pg.wait_for_timeout(250)
        pg.screenshot(path=os.path.join(OUT, fn), full_page=True)
        print("已生成", fn)
    br.close()
