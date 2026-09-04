#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重算成长记录(整段指标 + 分技术),用于:

  - 加了新指标之后,老视频没有那几列
  - 有人在标注台补了人工标注,分技术应该改用真值重算
  - 分类器换代,原来"没把握"的拍现在有把握了

**只算有上传者的视频。** 网上爬来的素材不属于任何人的训练记录,
混进去会让曲线变成"全站平均",而用户以为那是自己的。

用法:
    python backend/backfill_growth.py              # 全部有上传者的已处理视频
    python backend/backfill_growth.py --user 6     # 只算某个用户
    python backend/backfill_growth.py --dry        # 只看会算出什么,不写库
"""

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

import db as D  # noqa: E402
import growth_metrics as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", type=int, default=None)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    con = D.connect()
    q = ("SELECT * FROM videos WHERE uploader_id IS NOT NULL"
         " AND status='processed' AND work_dir IS NOT NULL")
    p = ()
    if args.user:
        q += " AND uploader_id=?"
        p = (args.user,)
    vids = con.execute(q + " ORDER BY id", p).fetchall()
    print("待重算 %d 个视频%s\n" % (len(vids), "(--dry,不写库)" if args.dry else ""))

    ok = skip = 0
    for v in vids:
        human = [(r["t_sec"], r["technique"]) for r in con.execute(
            "SELECT t_sec, technique FROM labels"
            " WHERE video_id=? AND deleted_at IS NULL", (v["id"],))]
        try:
            rep = G.video_report(v["work_dir"], human=human,
                                 view=v["view_hint"] or None)
        except Exception as e:
            print("  video %-4s 出错:%s" % (v["id"], str(e)[:70]))
            skip += 1
            continue
        wk = G.week_key(v["uploaded_at"])
        if not rep or not wk:
            print("  video %-4s %-30s -> 算不出(数据不全/太短)"
                  % (v["id"], (v["orig_name"] or "")[:30]))
            skip += 1
            continue
        m, t, i = rep["metrics"], rep["techniques"], rep["tech_info"]
        print("  video %-4s %-30s %s  %d 拍,人工 %d / 模型 %d,进统计 %d"
              % (v["id"], (v["orig_name"] or "")[:30], wk,
                 i["n_strokes"], i["human"], i["model"], i["n_used"]))
        for slug, d in sorted(t.items(), key=lambda x: -x[1]["_n"]):
            print("        %-12s %3d 拍  来源 %-10s 置信 %.2f"
                  % (d["_cn"], d["_n"], d["_source"], d["_conf"]))
        if i["thin"]:
            print("        拍数不够: %s" % "、".join(
                "%s %d拍" % (x["cn"], x["n"]) for x in i["thin"].values()))
        if not args.dry:
            D.save_growth(con, v["id"], v["uploader_id"], wk, m)
            D.save_growth_tech(con, v["id"], v["uploader_id"], wk, t)
        ok += 1
    print("\n完成 %d 个,跳过 %d 个" % (ok, skip))


if __name__ == "__main__":
    main()
