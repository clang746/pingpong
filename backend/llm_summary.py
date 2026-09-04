# -*- coding: utf-8 -*-
"""用本地开源模型把成长数据总结成人话。

## 模型选型:Qwen2.5-3B-Instruct(Q4,约 2GB)

不用 7B。实测本机:

    GPU  RTX 4050  总 6.1G / 姿态管线已占 3.0G / 只剩 2.85G
    磁盘 数据盘只剩 6.8G

7B 的 Q4 要 4.7G 显存,会和姿态管线抢;磁盘也吃不消。
**而这个任务本来就简单** —— 把二十来个数字变成三句话,不需要推理能力,
需要的是表述能力。3B 足够。真正的判断在数据里,不在模型里。

## **没装模型时功能照常可用**

`summarize()` 拿不到模型就返回 None,调用方显示数据、不显示总结。
数据是本体,总结是薄薄一层 —— 不能因为模型没装就让整个页面用不了。

## 必须接 gpu_lock

模型推理要显存,姿态管线也要。不加锁就是两个任务互抢 ——
本项目已经因此出过事(一个死循环的持锁者把另外两个任务饿死 445 分钟)。

## 提示词的硬约束

**只让它复述和归纳给定的数字,不让它评价水平。**
技术分类器现在平衡准确率还是个位数,"你的正手弧圈进步了"这种话
没有数据基础。提示词里明确禁止它编造数据里没有的结论。
"""

import json
import os
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
MODEL = os.environ.get("PINGPONG_LLM", "qwen2.5:3b-instruct-q4_K_M")
TIMEOUT_S = 90


def available():
    """模型在不在?→ (能用吗, 说明)。**不抛异常** —— 调用方要能优雅降级。"""
    try:
        req = urllib.request.Request(OLLAMA + "/api/tags")
        with urllib.request.urlopen(req, timeout=5) as r:
            tags = json.loads(r.read().decode("utf-8"))
        names = [m.get("name", "") for m in tags.get("models", [])]
        if not names:
            return False, "Ollama 在跑,但一个模型都没拉。执行:ollama pull " + MODEL
        hit = [n for n in names if n.startswith(MODEL.split(":")[0])]
        if not hit:
            return False, ("Ollama 里没有 %s。现有:%s"
                           % (MODEL, "、".join(names[:4])))
        return True, hit[0]
    except urllib.error.URLError:
        return False, "Ollama 没在跑(装好后它会自动常驻,或手动 ollama serve)"
    except Exception as e:
        return False, "连不上 Ollama:" + str(e)[:60]


def _prompt(user_name, weeks):
    """把周聚合数据摆成给模型看的文本。

    **只给它数字和字段含义,不给它结论。** 让它归纳,不让它发挥。
    """
    import growth_metrics as G
    lines = []
    for wk in sorted(weeks):
        b = weeks[wk]
        n = b.get("_n", 0)
        parts = []
        for k, (cn, unit) in G.METRIC_CN.items():
            if b.get(k) is not None:
                parts.append("%s %s" % (cn, b[k]))
        techs = b.get("_techs") or {}
        tech_s = ("、".join("%s%d条" % (t, c) for t, c in
                           sorted(techs.items(), key=lambda x: -x[1])[:4])
                  if techs else "无标注")
        lines.append("%s:视频%d个、挥拍%d次;%s;技术构成 %s"
                     % (wk, n, b.get("_swings", 0), ",".join(parts), tech_s))
    return (
        "你是乒乓球训练数据的解读助手。下面是一位球友按周汇总的训练数据。\n\n"
        "字段含义:\n"
        "  每分钟挥拍 = 训练密度\n"
        "  挥拍速度 = 已按身高归一化,可跨视频比较\n"
        "  重心移动 = 有没有用上身体(不是只有手在动)\n"
        "  节奏稳定性 = 相邻两拍间隔的变异系数,越小越稳\n"
        "  手臂动作幅度 = 肘关节活动范围(度)\n\n"
        "数据:\n" + "\n".join(lines) + "\n\n"
        "请用中文写三段,每段一两句话:\n"
        "1. 现在的状态:最近一周这些数字说明什么\n"
        "2. 最近的变化:和前面几周比,哪个量变了、变了多少\n"
        "3. 值得注意的:数据里能看出的一两点\n\n"
        "**严格要求:**\n"
        "- 只依据上面给的数字,绝对不要编造没有的数据\n"
        "- 不要评价球技水平高低,也不要提具体技术动作的好坏 ——"
        "数据里没有技术层面的信息\n"
        "- 某一周视频少于3个时,要说明这周样本少、结论不可靠\n"
        "- 技术构成变化很大时,要指出数字变化可能只是练的内容变了,"
        "不代表水平变化\n"
        "- 不要用'显著''大幅'这类词除非变化超过三成\n")


def summarize(user_name, weeks, model=None):
    """→ (总结文本, 说明) 。模型不可用时返回 (None, 原因)。"""
    ok, info = available()
    if not ok:
        return None, info
    if not weeks:
        return None, "还没有数据"
    body = json.dumps({
        "model": model or info,
        "prompt": _prompt(user_name, weeks),
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 400},
    }).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA + "/api/generate", data=body,
        headers={"Content-Type": "application/json"})
    try:
        # 推理要显存,姿态管线也要 —— 不加锁就是互抢。
        try:
            import gpu_lock
            with gpu_lock.hold("llm_summary"):
                with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                    d = json.loads(r.read().decode("utf-8"))
        except ImportError:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                d = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        return None, "模型调用失败:" + str(e)[:80]
    txt = (d.get("response") or "").strip()
    return (txt, info) if txt else (None, "模型返回空")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok, info = available()
    print("模型可用:%s —— %s" % (ok, info))
    if not ok:
        print()
        print("装法(需要能访问 github,国内可能要开代理):")
        print("  1. 下载 https://ollama.com/download/OllamaSetup.exe 并安装")
        print("  2. ollama pull %s" % MODEL)
        print("  3. 再跑一次本文件确认")
