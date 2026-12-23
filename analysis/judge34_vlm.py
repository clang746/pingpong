#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-034 第 4 步：路线 V —— 服务器本地看图模型判骨架（不用任何在线接口、不用 vLLM）。

三种模式：
    --mode exam    错题考试（原骨架 vs 故意挪开的骨架，两档 ×0.25 / ×0.10，正反各问一次）
    --mode real    真题（三对候选，正反各问一次）
    --mode agg     把 raw.jsonl 汇总成 judge_V_<模型>.csv（规则见配置）

一次提问 6 张图：原图裁剪、骨架甲、骨架乙、原图手臂放大、甲手臂放大、乙手臂放大。
贪心解码；原始回答原样存 jsonl。显存大，外面一律套共用锁：
    flock -w 7200 /gemini/code/zoo/gpu_big.lock python judge34_vlm.py ...

命令（服务器）：
    python judge34_vlm.py --mode exam --model-path <本地权重目录> --render /gemini/code/zoo/judge34/out/render \
        --out /gemini/code/zoo/judge34/out/vlm_qwen3vl_exam_raw.jsonl --tag qwen3vl
"""

import argparse
import csv
import json
import os
import re
import sys
import time

import torch

PROMPT_VERSION = "v2"
SYS = "你是一个严格的乒乓球动作分析助手，只根据图像回答。"

PROMPT = """我在检查两个自动骨架模型在同一个画面上的准确度。按顺序给你 6 张图：
1) 原始画面（裁剪）；2) 骨架甲（画在原图上）；3) 骨架乙（画在原图上）；
4) 原图的手臂放大；5) 甲的手臂放大；6) 乙的手臂放大。
两张骨架都只画了 17 个身体点，颜色和粗细完全一样，唯一的差别是点的位置。

请**逐条核对下面三件事**，不要凭整体印象一眼定输赢：

第一条，点是不是落在**真正的关节上**（落在人体轮廓内部不算对）：
- 肩点要在肩关节（肩峰），不是胸口；
- 肘点要在肘弯，不是上臂中间；
- 腕点要在手腕转动处，不是小臂中间、也不是手掌尖；
- 髋点在髋关节、膝点在膝盖骨、踝点在脚踝骨。

第二条，**被挡住的地方**哪一张猜得更合理：
- 被球台挡住的腿、被身体挡住的另一侧手臂、糊成一团的部位；
- 有没有把点丢到画面外、丢到球台上、或者丢到旁边另一个人身上；
- 宁可点画得保守（贴着可见部位），也不要乱跳到不合解剖的位置。

第三条，**手臂这一段**（最容易出错，重点看放大图）：
- 肘点和腕点有没有**并成一个点**（两点几乎重合）——前臂朝镜头时最容易这样；
- 肘腕顺序有没有颠倒（腕点跑到肘点上面/后面）；
- 肩肘腕三点是不是都缩在躯干上，没伸出去。

注意：甲乙的左右顺序是**随机**的，不要因为哪一张排在前面、或者哪一张紧挨着原图，就选它。
上一轮就是被这个坑住的（十个里九个选第一个），所以这次请先说清楚「甲错在哪、乙错在哪」，再下结论。

只回答一行 JSON，不要别的文字：
{"choice": "甲"|"乙"|"差不多"|"都不对"|"看不出", "reason": "一句话，说清是上面哪一条判出来的、具体是哪个关节"}

判定口径：
- 两张都贴得很准，或难分高下 → 差不多
- 两张都明显错位（关节没落在人身上） → 都不对
- 人太小、太糊、被挡住，看不出来 → 看不出
"""


def load_model(path, device="cuda", load_4bit=False):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    t0 = time.time()
    if load_4bit:
        # 4 位量化（任务单兜底）：显存约 7–9 GB，当成另一个模型单独报
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, quantization_config=q, device_map=device, attn_implementation="sdpa")
        tag = "4bit"
    else:
        dt = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=dt, device_map=device, attn_implementation="sdpa")
        tag = "bf16" if str(device).startswith("cuda") else "fp32"
    proc = AutoProcessor.from_pretrained(path)
    model.eval()
    print("加载方式 %s" % tag, flush=True)
    return model, proc, time.time() - t0


def ask(model, proc, images, prompt, max_new=220, device="cuda"):
    from PIL import Image
    content = []
    for im in images:
        content.append({"type": "image", "image": Image.open(im).convert("RGB")})
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "system", "content": SYS},
                {"role": "user", "content": content}]
    inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                      return_dict=True, return_tensors="pt")
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    # processor 给的是 fp32，模型是 bf16，conv 会报 dtype 不匹配
    for k in ("pixel_values", "pixel_values_videos"):
        if k in inputs and inputs[k].is_floating_point():
            inputs[k] = inputs[k].to(torch.bfloat16)
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1]:]
    text = proc.batch_decode(gen, skip_special_tokens=True)[0].strip()
    return text, time.time() - t0, int(gen.shape[1])


def parse(text):
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None, ""
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None, ""
    c = str(d.get("choice", "")).strip()
    return (c if c in ("甲", "乙", "差不多", "都不对", "看不出") else None,
            str(d.get("reason", ""))[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["exam", "real", "agg"])
    ap.add_argument("--model-path", default="")
    ap.add_argument("--render", default="/gemini/code/zoo/judge34/out/render")
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="qwen3vl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--level", default="0.25")
    ap.add_argument("--out-csv", default="")
    ap.add_argument("--agg-kind", default="real", choices=["real", "exam"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--load-4bit", action="store_true",
                    help="4 位量化加载（bf16 放不下时用，当成另一个模型单独报）")
    args = ap.parse_args()

    idx_path = os.path.join(args.render, "render_index.json")
    idx = json.load(open(idx_path, encoding="utf-8"))
    if args.limit:
        idx = idx[:args.limit]
    print("帧数 %d" % len(idx), flush=True)

    if args.mode == "agg":
        return aggregate(idx, args)

    model, proc, load_s = load_model(args.model_path, device=args.device,
                                     load_4bit=args.load_4bit)
    if str(args.device).startswith("cuda"):
        mem = torch.cuda.mem_get_info()
        print("模型加载 %.1fs，空闲显存 %.2f/%.2f GB" % (load_s, mem[0] / 1e9, mem[1] / 1e9), flush=True)
    else:
        mem = (0, 0)
        print("模型加载 %.1fs（%s）" % (load_s, args.device), flush=True)

    f = open(args.out, "w", encoding="utf-8")
    n = 0
    t_all = time.time()
    for meta in idx:
        stem = meta["stem"]
        base = os.path.join(args.render, stem)
        pairs = ([("wholebody_orig", "wholebody_%s" % args.level)] if args.mode == "exam"
                 else [("balanced", "performance"), ("balanced", "wholebody"),
                       ("performance", "wholebody")])
        for a, b in pairs:
            for order in (0, 1):
                A, B = (a, b) if order == 0 else (b, a)
                # exam 的「甲/乙」要真的换图序：orig 对应画好原骨架那张
                if args.mode == "exam":
                    ia = "wholebody_orig" if A == "wholebody_orig" else "wholebody_%s" % args.level
                    ib = "wholebody_orig" if B == "wholebody_orig" else "wholebody_%s" % args.level
                else:
                    ia, ib = A, B
                imgs = ["%s__raw.jpg" % base,
                        "%s__%s.jpg" % (base, ia),
                        "%s__%s.jpg" % (base, ib),
                        "%s__arm_raw.jpg" % base,
                        "%s__arm_%s.jpg" % (base, ia),
                        "%s__arm_%s.jpg" % (base, ib)]
                if not all(os.path.isfile(p) for p in imgs):
                    continue
                text, dt, ntok = ask(model, proc, imgs, PROMPT, device=args.device)
                choice, reason = parse(text)
                rec = {"stem": stem, "category": meta["category"], "video_id": meta["video_id"],
                       "frame": meta["frame"], "mode": args.mode, "a": A, "b": B,
                       "order": order, "prompt_version": PROMPT_VERSION,
                       "raw": text, "choice": choice, "reason": reason,
                       "elapsed_s": round(dt, 2), "new_tokens": ntok}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n += 1
                if n % 20 == 0:
                    print("已问 %d 次，%.1f 分钟" % (n, (time.time() - t_all) / 60), flush=True)
    f.close()
    peak = torch.cuda.max_memory_allocated() if str(args.device).startswith("cuda") else 0
    print(json.dumps({"asked": n, "minutes": round((time.time() - t_all) / 60, 1),
                      "peak_alloc_gb": round(peak / 1e9, 2),
                      "free_at_start_gb": round(mem[0] / 1e9, 2)}, ensure_ascii=False))
    return 0


def aggregate(idx, args):
    """把 raw.jsonl 汇总成判定 csv（真题）或错题考试表（exam）。"""
    raw = [json.loads(l) for l in open(args.out, encoding="utf-8")]
    by = {}
    for r in raw:
        by.setdefault(r["stem"], []).append(r)

    if args.agg_kind == "exam":
        rows = []
        for meta in idx:
            rs = by.get(meta["stem"], [])
            if not rs:
                continue
            # 两次提问（正反），都选「原骨架」才算对
            ok = 0
            for r in rs:
                if r["choice"] == "甲":
                    picked = r["a"]
                elif r["choice"] == "乙":
                    picked = r["b"]
                else:
                    picked = None
                if picked == "wholebody_orig":
                    ok += 1
            rows.append({"stem": meta["stem"], "category": meta["category"],
                         "video_id": meta["video_id"], "frame": meta["frame"],
                         "n_asked": len(rs), "n_correct": ok,
                         "both_correct": int(len(rs) >= 2 and ok == len(rs))})
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["stem", "category", "video_id", "frame",
                                              "n_asked", "n_correct", "both_correct"])
            w.writeheader(); w.writerows(rows)
        n = len(rows)
        both = sum(r["both_correct"] for r in rows)
        print(json.dumps({"frames": n, "both_correct_rate": round(both / max(1, n), 3)},
                         ensure_ascii=False))
        return 0

    rows = []
    for meta in idx:
        rs = by.get(meta["stem"], [])
        if not rs:
            continue
        pairs = {}
        for r in rs:
            pairs.setdefault((r["a"], r["b"]), []).append(r)
        pair_res = {}
        for (a, b), two in pairs.items():
            if len(two) < 2:
                pair_res[(a, b)] = "看不出"; continue
            c0, c1 = two[0], two[1]
            def norm(v, rec):
                if v in (None, "看不出"):
                    return "看不出"
                if v == "甲":
                    return rec["a"]
                if v == "乙":
                    return rec["b"]
                return v
            n0 = norm(c0["choice"], c0); n1 = norm(c1["choice"], c1)
            pair_res[(a, b)] = n0 if n0 == n1 else "看不出"
        vals = list(pair_res.values())
        n_bad = sum(1 for v in vals if v == "都不对")
        n_tie = sum(1 for v in vals if v == "差不多")
        choice = "abstain"
        if n_bad >= 2:
            choice = "bad"
        elif n_tie == 3:
            choice = "tie"
        else:
            wins = {}
            for (a, b), v in pair_res.items():
                if v in (a, b):
                    wins[v] = wins.get(v, 0) + 1
            top = [k for k, c in wins.items() if c >= 2]
            if len(top) == 1:
                choice = top[0]
        cons = sum(1 for r in rs if r["choice"] not in (None, "看不出"))
        rows.append({"category": meta["category"], "video_id": meta["video_id"],
                     "frame": meta["frame"], "t": round(meta["frame"] / 30.0, 3),
                     "choice": choice, "confidence": round(cons / max(1, len(rs)), 3),
                     "n_consistent": cons,
                     "reason": " | ".join((r["reason"] or "")[:40] for r in rs[:2])})
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["category", "video_id", "frame", "t", "choice",
                                          "confidence", "n_consistent", "reason"])
        w.writeheader(); w.writerows(rows)
    print("写出 %s（%d 行）" % (args.out_csv, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
