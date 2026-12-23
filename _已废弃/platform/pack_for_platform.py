#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""打包上传件: analysis 代码 zip + 指定视频集 zip,供 gemini 平台 GPU 批处理。

用法:
    python pack_for_platform.py                          # 只打代码包
    python pack_for_platform.py --videos lessons matches # 附带打视频包(dataset子集)
输出到 E:\\pingpong_data\\platform_upload\\
"""
import argparse
import glob
import os
import zipfile

ANALYSIS = r"E:\乒乓球动作识别\analysis"
DATASET = r"E:\pingpong_data\dataset"
OUT = r"E:\pingpong_data\platform_upload"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=[],
                    help="要打包的 dataset 子集/来源前缀(如 unlabeled)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    code_zip = os.path.join(OUT, "analysis_code.zip")
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for py in glob.glob(os.path.join(ANALYSIS, "*.py")):
            z.write(py, os.path.basename(py))
        for m in glob.glob(os.path.join(ANALYSIS, "models", "*.joblib")):
            z.write(m, "models/" + os.path.basename(m))
    print("代码包:", code_zip)

    for sub in args.videos:
        d = os.path.join(DATASET, sub)
        if not os.path.isdir(d):
            print(f"[跳过] 不存在: {d}")
            continue
        vz = os.path.join(OUT, f"videos_{sub}.zip")
        with zipfile.ZipFile(vz, "w") as z:  # 视频已压缩,不再压
            for v in glob.glob(os.path.join(d, "*")):
                if os.path.isfile(v):
                    z.write(v, os.path.basename(v))
        print(f"视频包: {vz} ({os.path.getsize(vz)//1048576}MB)")


if __name__ == "__main__":
    main()
