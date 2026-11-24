# -*- coding: utf-8 -*-
"""任务-048 第 1 步的看图抽查：把抽查清单里那几帧截出来（公开数据，允许看）。

输出到 /gemini/data-1/openttgames_ext/_对齐/抽查图/
  <video>_<frame>_full.jpg   整帧缩到 960×540（看是不是在打球、人站位）
  <video>_<frame>_crop.jpg   以球为中心的 400×400 原尺寸（看击球瞬间、拍子和手）

只用 cv2 解码（服务器没有 ffmpeg）。
"""
import json
import os
import sys

import cv2

RAW = '/gemini/data-1/openttgames'
OUT = '/gemini/data-1/openttgames_ext/_对齐/抽查图'


def ball_at(ball, f, back=3, fwd=3):
    for d in range(0, back + fwd + 1):
        for t in (f - d, f + d):
            v = ball.get(str(t))
            if v and v.get('x', -1) >= 0:
                return int(v['x']), int(v['y'])
    return None


def grab(cap, frame, cache):
    """顺序解码到指定帧（cv2 直接 seek 会偏，宁可多解几帧）。

    cache['last'] 表示「下一次 read 会读到的帧号」。
    """
    if cache['last'] is None or frame < cache['last']:
        start = max(0, frame - 10)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        cache['last'] = start
    while cache['last'] < frame:
        ok, _ = cap.read()
        if not ok:
            return None
        cache['last'] += 1
    ok, img = cap.read()
    if not ok:
        return None
    cache['last'] += 1
    return img


def main():
    os.makedirs(OUT, exist_ok=True)
    picks = []
    with open('/gemini/data-1/openttgames_ext/_对齐/抽查清单.csv') as f:
        next(f)
        for line in f:
            v, fr, label = line.strip().split(',', 2)
            picks.append((v, int(fr), label))
    # 额外加两条：对不上的 game_4、没有点事件的 test_2
    picks.append(('game_4', 5256, 'left_backhand_loop（对不上的那条，看这一帧像不像击球）'))
    picks.append(('test_2', 2479, 'left_forehand_loop（这个视频扩充标注没有点事件）'))

    cache = {'last': None}
    cap = None
    cur = None
    for v, fr, label in picks:
        if v != cur:
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(os.path.join(RAW, v + '.mp4'))
            cur = v
            cache['last'] = None
        import zipfile
        with zipfile.ZipFile(os.path.join(RAW, v + '.zip')) as z:
            ball = json.loads(z.read('ball_markup.json').decode())
        img = grab(cap, fr, cache)
        if img is None:
            print('%-7s %6d 解码失败' % (v, fr))
            continue
        h, w = img.shape[:2]
        full = cv2.resize(img, (960, int(960 * h / w)))
        cv2.imwrite(os.path.join(OUT, '%s_%d_full.jpg' % (v, fr)), full, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b = ball_at(ball, fr)
        if b:
            x, y = b
            x0, y0 = max(0, x - 200), max(0, y - 200)
            crop = img[y0:y0 + 400, x0:x0 + 400]
        else:
            crop = img[h // 2 - 200:h // 2 + 200, w // 2 - 200:w // 2 + 200]
        if crop.size:
            crop = cv2.resize(crop, (600, 600), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(os.path.join(OUT, '%s_%d_crop.jpg' % (v, fr)), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        print('%-7s %6d ball=%s  %s' % (v, fr, b, label))
    if cap is not None:
        cap.release()


if __name__ == '__main__':
    main()
