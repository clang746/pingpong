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


SRC_CN = {"human": "人工标注", "classifier": "模型自动识别",
          "mixed": "人工标注+模型补充"}


DELTA_MIN = 8          # 分数变化不到这么多,当周间抖动,不报


def _delta_block(weeks):
    """最近两周的分数变化,**由代码算好**。→ 文本(不足两周返回空串)

    ## 为什么不让模型自己减

    实测 qwen2.5-3B 在这件事上错得很稳定:

        "每分钟挥拍次数减少了 15.98 次"    实际 47.38 - 41.4 = 5.98
        "重心移动的分数有所下降"           实际 26.3 -> 42.5,是涨
        "节奏稳定性略有提升"               实际 71.2 -> 63.9,是降

    九个指标乘两周,它既要认对配对、又要减对、还要记住哪些是越小越好 ——
    错一处整句话就是假的,而每个数字都能在上面查到,看起来完全可信。
    这和当初"把同一周的两个统计量读成先后两次测量,算出提升 122%"
    是同一个坑:**数字全是真的,关系是编的。**

    分数已经统一成"越高越好",这里直接给差值,模型只要复述。
    和 caveats 一样:**能算的就别让模型算。**
    """
    import growth_metrics as G
    wks = sorted(weeks)
    if len(wks) < 2:
        return ""
    cur, prev = weeks[wks[-1]], weeks[wks[-2]]
    ups, downs, flat = [], [], []
    for k, (cn, _u) in G.METRIC_CN.items():
        a, b = G.to_score(k, prev.get(k)), G.to_score(k, cur.get(k))
        if a is None or b is None:
            continue
        d = round(b - a)
        if abs(d) < DELTA_MIN:
            flat.append(cn)
        elif d > 0:
            ups.append("%s +%d分" % (cn, d))
        else:
            downs.append("%s %d分" % (cn, d))
    if not (ups or downs or flat):
        return ""
    out = ["\n%s 比 %s 的变化(已经算好,直接用,**不要自己相减**):"
           % (wks[-1], wks[-2])]
    if ups:
        out.append("  涨了:" + "、".join(ups))
    if downs:
        out.append("  降了:" + "、".join(downs))
    if flat:
        out.append("  基本没变(不到 %d 分):%s" % (DELTA_MIN, "、".join(flat)))
    return "\n".join(out) + "\n"


def _tech_block(techs):
    """分技术数据摆给模型看。→ 文本(没有技术数据时返回空串)

    ## 给分数不给原始值

    原始值是"躯干长/秒"这种量纲,模型看不懂 —— 上次它就把同一周的两个
    统计量当成先后两次测量,算出"提升 122%"。分数是统一的 0~100 百分位,
    横竖一把尺子,不容易编出关系来。

    ## 排名**由代码算好再给它**,不让它自己比大小

    实测 3B 模型比不对:给它六个分数,它写出"反手推挡各项分数都显著高于
    反手快攻" —— 而实际六项里反手快攻有四项更高(还原 90 vs 44、
    击球点 97 vs 81、重复性 84 vs 68、节奏 94 vs 90),**整句是反的**。
    它同时还编了"反手推挡有显著进步",而这份数据里根本没有分技术的时间序列。

    所以这里把"最高的是哪项、最低的是哪项"先算出来写在行尾,
    模型只要复述。这和 caveats 由代码算是同一个道理:
    **能算的就别让模型算。**

    ## 来源必须跟着每一条走

    人工标注是真值,模型识别跨视频准确率才 69% —— 两种来源的结论
    可信度差着量级,混在一起说等于把七成的猜测说成事实。
    """
    if not techs:
        return ""
    lines = []
    for t in techs[:6]:
        got = [a for a in t["axes"] if a.get("score") is not None]
        if not got:
            continue
        hi = max(got, key=lambda a: a["score"])
        lo = min(got, key=lambda a: a["score"])
        # **只给最高和最低,不给全部六个分数。** 给全了它就会自己去挑,
        # 实测挑错:反手快攻最高是击球点固定 97.0,它说成节奏稳 94.3;
        # 反手推挡最低是发力 25.7,它反过来说"发力方面表现较好"。
        # 少给数字 = 少一个出错的机会,六个分数界面上都有,不必让它复述。
        lines.append("  %s(%s,共%d拍,来自%d个视频):最强的是%s(%s分),"
                     "最弱的是%s(%s分)"
                     % (t["cn"], SRC_CN.get(t["source"], t["source"]),
                        t["n_strokes"], t["n_videos"],
                        hi["name"], hi["score"], lo["name"], lo["score"]))
    if not lines:
        return ""
    return ("\n分技术(**全部时间合计,不是某一周**,分数 = 在平台已有素材里的"
            "百分位,50 分是中等,不是水平评分):\n" + "\n".join(lines) + "\n")

def _prompt(user_name, weeks, techs=None):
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
            if b.get(k) is None:
                continue
            # **原值旁边必须给分数。** 原值的"变大是好是坏"每个指标不一样:
            # 节奏稳定性是变异系数,0.468->0.546 是变差,模型却读成"提升,
            # 有助于提高准确性" —— 提示词里明明写了"越小越稳"也没拦住。
            # 分数已经把方向统一成"越高越好",让它只看分数就不会读反。
            sc = G.to_score(k, b[k])
            parts.append("%s %s%s" % (cn, b[k],
                                      "" if sc is None else "(%s分)" % sc))
        wk_techs = b.get("_techs") or {}
        tech_s = ("、".join("%s%d条" % (t, c) for t, c in
                           sorted(wk_techs.items(), key=lambda x: -x[1])[:4])
                  if wk_techs else "无标注")
        # 样本少的警告**写进数据行本身**,不单放在末尾的要求里 ——
        # 实测放在要求里模型会漏掉(n=1 那次它一个字没提)。
        # 贴在数字旁边,想忽略都难。
        weak = "(**样本少,这周的数字不可靠**)" if n < WEAK_N else ""
        lines.append("%s:视频%d个%s、挥拍%d次;%s;技术构成 %s"
                     % (wk, n, weak, b.get("_swings", 0),
                        ",".join(parts), tech_s))
    # **问题要按数据量裁剪。** 只有一周数据时还问"和前面几周比变了多少",
    # 等于逼模型造一个不存在的比较 —— 实测它就这么干了:
    # 把同一周的"腕速中位 1.345"和"腕速90分位 2.987"读成先后两个时间点,
    # 算出"提升 122%"当成趋势报给用户。**数字全是真的,关系是编的。**
    # 这种错最危险:每个数都能在表里查到,看起来完全可信。
    # 【别再改这一问的措辞】"1. 现在的状态:…说明什么"看着含糊,试过改成
    # "哪几项分数高、哪几项低"以免和第 2 问重复 —— 结果整个回答退化成裸列表,
    # 而且抄串了行:把"最弱的是发力(25.7分)"抄成"最弱的是动作幅度(25.7分)"。
    # 开放式提问反而让它写出通顺的句子,也抄得准。第 1、2 问略有重复可以接受,
    # 把名字抄错不能接受。
    n_weeks = len(weeks)
    if n_weeks >= 2:
        asks = ("1. 现在的状态:最近一周这些数字说明什么\n"
                "2. 最近的变化:照着上面【变化】那几行说,不要自己算\n"
                "3. 值得注意的:数据里能看出的一两点\n")
        extra = ""
    else:
        asks = ("1. 现在的状态:这一周的数字说明什么\n"
                "2. 值得注意的:数据里能看出的一两点\n")
        extra = ("- **数据里只有这一周,没有可比的历史。**"
                 "绝对不要出现'变化''提升''下降''增幅''没有明显变化'"
                 "这类词 —— 连'没有变化'也不能说,因为根本没有可比的对象。\n")
    tb = _tech_block(techs)
    if tb:
        # **有分技术时去掉"值得注意的"这一问。** 那是唯一没有约束的自由发挥,
        # 实测残留的错都出在这里:它写"反手推挡和反手快攻在节奏稳上优于
        # 其他技术",而节奏稳最高的其实是正手推挡。前三问都有现成材料照抄,
        # 少一个自由发挥的口子就少一处编造。用户要的也不是第三段感想。
        if n_weeks >= 2:
            asks = ("1. 现在的状态:最近一周这些数字说明什么\n"
                    "2. 最近的变化:照着上面【变化】那几行说,不要自己算\n"
                    "3. 分技术:照着每个技术后面写好的\"最强/最弱\"说,"
                    "**不要自己重新比较大小,也不要拿两个技术互相比**\n")
        else:
            asks = ("1. 现在的状态:这一周的数字说明什么\n"
                    "2. 分技术:照着每个技术后面写好的\"最强/最弱\"说,"
                    "**不要自己重新比较大小,也不要拿两个技术互相比**\n")
        extra += ("- 分技术那几行是**全部时间合计**的,不是某一周的 ——"
                  "绝对不要说某个技术'提升''进步''下降''变化',"
                  "数据里没有分技术的时间序列\n"
                  "- 不要自己去比两个技术谁高谁低。'最强/最弱'是算好的,"
                  "你重排一次很容易排反\n")

    return (
        "你是乒乓球训练数据的解读助手。下面是一位球友按周汇总的训练数据。\n\n"
        "字段含义:\n"
        "  每分钟挥拍 = 训练密度\n"
        "  挥拍速度(中位)和挥拍速度(最快那些) = **同一周内所有挥拍的两个统计量**"
        "(中位数和90分位数),不是先后两次测量,两者之间不存在'提升'\n"
        "  挥拍速度已按身高归一化,可跨视频比较\n"
        "  重心移动 = 有没有用上身体(不是只有手在动)\n"
        "  节奏稳定性 = 相邻两拍间隔的变异系数,越小越稳\n"
        "  手臂动作幅度 = 肘关节活动范围(度)\n"
        "  括号里的分数 = 把这个指标折成 0~100 的百分位,**已经统一成越高越好**\n"
        "  判断变好还是变差**只看分数**,不要看原值往哪边动 ——\n"
        "  节奏稳定性、还原速度、击球点一致这三项的原值是越小越好\n\n"
        "数据(共 %d 周):\n" % n_weeks + "\n".join(lines) + "\n"
        + _delta_block(weeks) + tb + "\n"
        "请用中文写,每段一两句话:\n" + asks + "\n"
        "**严格要求:**\n"
        "- 只依据上面给的数字,绝对不要编造没有的数据\n"
        + extra +
        "- 同一周内不同指标之间不要相减或算百分比 —— 它们量纲不同,没有可比性\n"
        "- **任何加减和百分比都不要自己算。** 变化已经在【变化】那几行里算好了,照抄就行 ——\n"
        "  实测自己算会把 47.38 减 41.4 算成 15.98,还会把涨的说成降的\n"
        "- 不要评价球技水平高低。分技术的那几行**只能照着分数说**"
        "(比如'反手推挡的还原速度分数偏低'),"
        "不要说动作标不标准 —— 判标准需要知道拍摄机位,数据里没有\n"
        "- 提到某个技术时,必须带上它的来源(人工标注 / 模型自动识别)。"
        "模型自动识别的跨视频准确率约七成,认错了这一项就不作数\n"
        "- 某一周视频少于3个时,要说明这周样本少、结论不可靠\n"
        "- 技术构成变化很大时,要指出数字变化可能只是练的内容变了,"
        "不代表水平变化\n"
        "- 不要用'显著''大幅'这类词除非变化超过三成\n")


WEAK_N = 3          # 少于这么多视频的一周,均值不足以看出什么


def caveats(weeks, techs=None, n_tech=None, n_all=None):
    """→ [提醒文字]。**由代码算出,不经过模型。**

    安全相关的提醒不能依赖模型记得说。实测:提示词里明确要求过
    "视频少于3个要说明样本少",而 n=1 那次模型一个字没提。
    模型漏掉的后果是用户把 1 个视频的均值当成自己的水平。

    所以这些话由这里确定性地给出,前端照原样显示,
    模型说不说都不影响。
    """
    out = []
    weak = sorted(w for w, b in weeks.items() if (b.get("_n") or 0) < WEAK_N)
    if weak:
        out.append("这些周只有一两个视频,均值波动大,不能当成水平变化:"
                   + "、".join(weak))
    if len(weeks) < 2:
        out.append("目前只有一周数据,还看不出趋势 —— "
                   "多传几周之后这里才会有对比。")
    # 技术构成变化大时,数字变化可能只是练的内容变了
    week_techs = [set((b.get("_techs") or {}).keys()) for b in weeks.values()]
    if len(week_techs) >= 2 and any(a != b for a, b in zip(week_techs, week_techs[1:])):
        out.append("各周练的技术不完全一样。不同技术的挥拍速度本来就不同,"
                   "数字变化可能只是练的内容变了,不代表水平变化。")
    # ---- 分技术那部分的提醒 ----
    # 这些同样**由代码给**,不能指望模型记得说。分技术的每一条都带着
    # "来源可能是 69% 准确率的模型"这个前提,漏掉这句,用户会把猜测当结论。
    techs = techs or []
    if techs:
        guessed = [t for t in techs if t.get("source") in ("classifier", "mixed")]
        if guessed:
            out.append("这些技术里有 %s 是模型自动认的(跨视频准确率约七成)。"
                       "认错了的话,那一项的数字就不作数 —— "
                       "在标注台里标过的视频会自动改用人工结果。"
                       % "、".join(t["cn"] for t in guessed[:4]))
        if any(t.get("form_note") for t in techs):
            out.append("现在还判不了动作标不标准。触球时的肘角受机位影响极大 —— "
                       "实测同一个反手推挡,后方机位量到 34.6 度、正侧面量到 119 度,"
                       "差 84 度;而同一个机位下正手和反手只差 0.8 度。"
                       "不知道机位就去比基准,判出来的是摄像机摆在哪,不是你的动作。")
        if n_all and n_tech is not None:
            frac = 100.0 * n_tech / n_all
            if frac < 60:
                out.append("分技术只覆盖了你 %d%% 的挥拍(%d/%d 拍)。"
                           "模型只在有把握时才认技术,其余的没有计入。"
                           % (round(frac), n_tech, n_all))
    return out


def summarize(user_name, weeks, techs=None, model=None):
    """→ (总结文本, 说明) 。模型不可用时返回 (None, 原因)。"""
    ok, info = available()
    if not ok:
        return None, info
    if not weeks:
        return None, "还没有数据"
    body = json.dumps({
        "model": model or info,
        "prompt": _prompt(user_name, weeks, techs),
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 700},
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
