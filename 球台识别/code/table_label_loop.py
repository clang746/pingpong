# -*- coding: utf-8 -*-
"""球台标注流水线（读缓存版）：逐机位显示预计算好的图，按键标"准/塌"。

先跑 `python analysis/table_precompute.py` 生成缓存，本脚本秒开、不卡。
按键：y/空格/回车=准，n=塌，q/Esc=退出（进度实时保存，下次接着来）。
结果存 <DATA_ROOT>/table_label_results.json
"""
import sys
import os
import json

import cv2
from paths import DATA_ROOT

CACHE_DIR = DATA_ROOT + "/table_cache"
OUT = DATA_ROOT + "/table_label_results.json"
DISP_W, DISP_H = 960, 540


def load_manifest():
    p = os.path.join(CACHE_DIR, "manifest.json")
    if not os.path.exists(p):
        print("缓存不存在：先跑  python analysis/table_precompute.py")
        sys.exit(1)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_results():
    if os.path.exists(OUT):
        try:
            with open(OUT, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_results(res):
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    os.replace(tmp, OUT)


def main():
    manifest = load_manifest()
    results = load_results()
    pending = [m for m in manifest if m["session_key"] not in results]
    print("缓存 %d 机位，已标 %d，剩 %d" % (len(manifest), len(results), len(pending)))

    cv2.namedWindow("table label", cv2.WINDOW_NORMAL)
    for i, m in enumerate(pending, 1):
        img_path = os.path.join(CACHE_DIR, m["img"])
        if not os.path.exists(img_path):
            results[m["session_key"]] = {"status": "skip_nocache"}
            save_results(results)
            continue
        img = cv2.imread(img_path)
        img = cv2.resize(img, (DISP_W, DISP_H))
        cv2.putText(img, "y=准  n=塌  q=退出", (10, DISP_H - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("table label", img)
        k = cv2.waitKey(0) & 0xFF

        if k in (ord('q'), 27):
            break
        elif k == ord('n'):
            results[m["session_key"]] = {"status": "bad"}
            print("  [塌] %s" % m["session_key"])
        elif k in (ord('y'), ord(' '), 13):
            results[m["session_key"]] = {
                "status": "good",
                "corners": m["corners"],
                "flip": m["flip"],
                "focal": m["focal"],
            }
            print("  [准] %s" % m["session_key"])
        else:
            continue
        save_results(results)

    cv2.destroyAllWindows()
    good = sum(1 for v in results.values() if v["status"] == "good")
    bad = sum(1 for v in results.values() if v["status"] == "bad")
    print("\n当前进度: 准 %d / 塌 %d / 共标 %d" % (good, bad, len(results)))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
