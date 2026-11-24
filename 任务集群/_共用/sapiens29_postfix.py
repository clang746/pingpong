# -*- coding: utf-8 -*-
"""任务-029 收尾补丁：给已生成的输出目录补 README.md 和 meta.json 里的权重 sha256。

跑批时用的是早期版本的 sapiens29_run.py（还没写 README、meta 里 sha256 是 None），
这个脚本按同一模板补齐，不改任何 npz/图。

用法：python analysis/sapiens29_postfix.py --out-root /gemini/code/zoo/sapiens29/outputs
"""
import argparse
import csv
import glob
import json
import os

README = '''# 输出格式说明（sapiens29_run.py 生成）

一条命令：
  python analysis/sapiens29_run.py --video <视频> --out <输出目录> [--frames ... | --t0 --t1 --every N] \\
      [--tasks pose,seg,normal,pointmap,depth] [--halpe-npz <平台骨架 npz>] [--no-viz]

## meta.json
视频路径/视频号、宽高（转正后）、fps、旋转角、模型名与文件/sha256/尺寸、代码库提交号、
各任务类别表、308 点名字表、Halpe26 映射、batch、开跑时空闲显存、开始和结束时间。

## pose308.npz
| 键 | 形状 | 说明 |
|---|---|---|
| frame_idx | (F,) int32 | 帧号 |
| t_sec | (F,) float32 | 秒 = 帧号 / fps |
| kpts | (F,4,308,2) float32 | 像素 x,y，缺人填 NaN |
| scores | (F,4,308) float32 | 置信度 |
| bbox | (F,4,4) | x1,y1,x2,y2 |
| det_score | (F,4) | 检测分 |
| player_idx | (F,) int8 | 平台追的那个人是第几个，没有 -1 |
| player_iou | (F,) | 与该人的重叠率 |
| player_src | (F,) | det / halpe_box |
| halpe26 | (F,26,2) | 平台那个人按名字映射成 Halpe26 |
| halpe26_scores | (F,26) | 映射后的置信度 |

Halpe26 的 17（头顶）在 Sapiens 308 点里没有对应点，一律 NaN；18 脖子取 neck，19 髋中点取两髋平均。

## dense/
- `<帧号6位>_seg.png`：类别号，单通道 uint8，原尺寸（0=背景，29 类见 meta.json）
- `<帧号6位>_normal.npz`：(H/2,W/2,3) float16 单位向量，键 `arr`
- `<帧号6位>_depth.npz`：(H/2,W/2) float16，只在人身上有值、别处 NaN，键 `arr`
- `<帧号6位>_pointmap.npz`：(H/2,W/2,3) float16，键 `arr`

## 坐标系
全部是"转正以后"那张画面上的像素坐标（手机竖拍按 rotation_deg 转过）。
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', default='/gemini/code/zoo/sapiens29/outputs')
    ap.add_argument('--manifest', default='/gemini/code/zoo/sapiens29/weights/清单.csv')
    a = ap.parse_args()

    sha = {}
    if os.path.isfile(a.manifest):
        with open(a.manifest, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                sha[r['文件名']] = r['sha256']

    n = 0
    for d in sorted(glob.glob(os.path.join(a.out_root, '*'))):
        mp = os.path.join(d, 'meta.json')
        if not os.path.isfile(mp):
            continue
        m = json.load(open(mp, encoding='utf-8'))
        for t, info in (m.get('models') or {}).items():
            if info.get('file') in sha:
                info['sha256'] = sha[info['file']]
        json.dump(m, open(mp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        open(os.path.join(d, 'README.md'), 'w', encoding='utf-8').write(README)
        n += 1
        print('补齐', os.path.basename(d), flush=True)
    print('共', n, '个目录', flush=True)


if __name__ == '__main__':
    main()
