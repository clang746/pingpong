# -*- coding: utf-8 -*-
"""任务-048 第 1 步：Extended OpenTT Games 正反手/技术标注 —— 拉到服务器并对齐已有视频。

只读：原始 /gemini/data-1/openttgames/ 一个都不动；标注在 /gemini/data-1/openttgames_ext/。

对齐怎么验（三种，互相独立）：
  A. 事件帧号：扩充标注里的 bounce/net 键，和原始 zip 里的 events_markup.json 逐帧比。
     官方两个文件都是「帧号 -> 标签」，若作者用的是同一批视频同一套索引，这部分应当完全一致。
  B. 球的折返：拍子击球那一帧，球在画面上的横向速度会翻号（左右反向）。
     用原始 ball_markup.json 的逐帧球坐标算 vx 前后符号，统计翻转比例。
  C. 看图：抽 10 条（公开数据，允许看），把那一帧裁出来目视确认是不是击球瞬间。

跑法：在服务器上直接 python3 跑，不需要 GPU。
"""
import collections
import json
import os
import sys
import zipfile

RAW = '/gemini/data-1/openttgames'
EXT = '/gemini/data-1/openttgames_ext'
OUT = os.path.join(EXT, '_对齐')
VIDEOS = ['game_1', 'game_2', 'game_3', 'game_4', 'game_5',
          'test_1', 'test_2', 'test_3', 'test_4', 'test_5', 'test_6', 'test_7']
TECHNIQUES = ['serve', 'Loop', 'Block', 'Push', 'Flick', 'Lob', 'smash', 'chop']


def load_ext():
    """扩充标注：data/raw/game_data/{train,test}/*.json"""
    out = {}
    for split, pre in (('train', 'game'), ('test', 'test')):
        d = os.path.join(EXT, 'data', 'raw', 'game_data', split)
        for name in sorted(os.listdir(d)):
            if not name.endswith('.json'):
                continue
            v = name[:-5]
            with open(os.path.join(d, name)) as f:
                out[v] = {int(k): v2 for k, v2 in json.load(f).items()}
    return out


def load_zip_json(video, member):
    with zipfile.ZipFile(os.path.join(RAW, video + '.zip')) as z:
        with z.open(member) as f:
            return json.loads(f.read().decode('utf-8'))


def parse_stroke(label):
    """'left_forehand_lob right_leaning both_feet_planted' -> dict"""
    parts = label.split()
    d = {'technique': None, 'side': None, 'kind': None,
         'lean': None, 'feet': None, 'raw': label}
    if parts:
        t = parts[0]
        for side in ('left', 'right'):
            if t.startswith(side + '_'):
                d['side'] = side
                t = t[len(side) + 1:]
                break
        for kind in ('forehand', 'backhand'):
            if t.startswith(kind + '_'):
                d['kind'] = kind
                t = t[len(kind) + 1:]
                break
        d['technique'] = t
    if len(parts) > 1:
        d['lean'] = parts[1]
    if len(parts) > 2:
        d['feet'] = parts[2]
    return d


def ball_xy(ball, f):
    v = ball.get(str(f))
    if not v:
        return None
    if v.get('x', -1) < 0 or v.get('y', -1) < 0:
        return None
    return v['x'], v['y']


def near_samples(ball, f, lo, hi, maxgap=6):
    """[f+lo, f+hi] 里可见的球坐标，用 np.polyfit 一次拟合出横向/纵向速度。"""
    if lo <= 0 <= hi:
        return None, None, []
    pts = []
    for t in range(f + lo, f + hi + 1):
        p = ball_xy(ball, t)
        if p:
            pts.append((t, p[0], p[1]))
    if len(pts) < 2:
        return None, None, pts
    if (pts[-1][0] - pts[0][0]) < 2 or (pts[-1][0] - pts[0][0]) > maxgap * (len(pts)):
        return None, None, pts
    n = len(pts)
    st = sum(p[0] for p in pts) / n
    sv = sum(p[0] * p[1] for p in pts) - n * st * (sum(p[1] for p in pts) / n)
    stt = sum(p[0] ** 2 for p in pts) - n * st ** 2
    if abs(stt) < 1e-9:
        return None, None, pts
    vx = sv / stt
    sy = sum(p[0] * p[2] for p in pts) - n * st * (sum(p[2] for p in pts) / n)
    vy = sy / stt
    return vx, vy, pts


def reversal(ball, f, before=12, after=12):
    """击球帧前 before 帧、后 after 帧各拟合一次球的横向速度，看符号是否翻转。

    只在前后都能拟合出速度时给结论；球在这些帧里看不见的（高速段常整段不可见）
    归到「不可测」。返回的 n_pre/n_post 是参与拟合的可见帧数，供挑样本时参考。
    """
    vx1, _, p1 = near_samples(ball, f, -before, -1)
    vx2, _, p2 = near_samples(ball, f, 1, after)
    if vx1 is None or vx2 is None:
        return {'ok': False, 'why': '球看不见', 'n_pre': len(p1), 'n_post': len(p2)}
    return {'ok': True, 'vpre': float(vx1), 'vpost': float(vx2),
            'flip': (vx1 * vx2) < 0,
            'ratio': float(abs(vx2) / (abs(vx1) + 1e-6)),
            'n_pre': len(p1), 'n_post': len(p2),
            'gap_pre': f - p1[-1][0], 'gap_post': p2[0][0] - f}


def main():
    os.makedirs(OUT, exist_ok=True)
    ext = load_ext()
    report = {}
    all_strokes = []
    for v in VIDEOS:
        if v not in ext:
            report[v] = {'error': '扩充标注里没有这个视频'}
            continue
        labels = ext[v]
        orig_ev = load_zip_json(v, 'events_markup.json')
        orig_ev = {int(k): s for k, s in orig_ev.items()}

        # A. bounce/net 帧号对齐
        ext_bn = {f: s for f, s in labels.items() if s in ('bounce', 'net')}
        same = sum(1 for f in ext_bn if orig_ev.get(f) == ext_bn[f])
        only_ext = [f for f in ext_bn if f not in orig_ev]
        diff = [(f, ext_bn[f], orig_ev[f]) for f in ext_bn
                if f in orig_ev and orig_ev[f] != ext_bn[f]]
        # 原始里有、扩充里没有的
        missing = [f for f in orig_ev if f not in labels]

        strokes = [(f, s) for f, s in sorted(labels.items()) if s not in
                   ('bounce', 'net', 'empty_event') and
                   not s.startswith(('left_net', 'right_net', 'left_not',
                                     'right_not', 'left_winner', 'right_winner',
                                     'left_double', 'right_double', 'left_out',
                                     'right_out', 'left_miss', 'right_miss'))]
        ball = load_zip_json(v, 'ball_markup.json')

        stats = []
        for f, s in strokes:
            d = parse_stroke(s)
            r = reversal(ball, f)
            d.update({'video': v, 'frame': f, 'rev': r})
            stats.append(d)
            all_strokes.append(d)

        report[v] = {
            'labels': len(labels),
            'strokes': len(strokes),
            'events_bn_ext': len(ext_bn),
            'events_bn_same': same,
            'events_bn_only_ext': len(only_ext),
            'events_bn_diff': len(diff),
            'orig_missing_in_ext': len(missing),
            'diff_sample': diff[:5],
            'only_ext_sample': only_ext[:5],
            'missing_sample': missing[:5],
            'rev_ok': sum(1 for x in stats if x['rev']['ok']),
            'rev_flip': sum(1 for x in stats if x['rev']['ok'] and x['rev']['flip']),
            'ext_other_labels': dict(collections.Counter(
                s for f, s in labels.items() if s in ('empty_event',) or
                s.startswith(('left_net', 'right_net', 'left_not', 'right_not',
                              'left_winner', 'right_winner', 'left_double',
                              'right_double', 'left_out', 'right_out',
                              'left_miss', 'right_miss')))),
        }

        # A2. 如果 bounce/net 对不上，搜一个整段帧号偏移，看是不是起点不一样
        if len(ext_bn) >= 20 and same < 0.5 * len(ext_bn):
            best = (0, 0)
            ext_frames = sorted(ext_bn)
            orig_frames = sorted(orig_ev)
            import bisect
            for o in range(-6000, 6001):
                c = 0
                for x in ext_frames:
                    j = bisect.bisect_left(orig_frames, x + o)
                    if j < len(orig_frames) and orig_frames[j] == x + o:
                        c += 1
                if c > best[1]:
                    best = (o, c)
            report[v]['offset'] = best[0]
            report[v]['offset_match'] = best[1]
            # 偏移后重算标签一致数
            if best[0]:
                s2 = sum(1 for f in ext_bn if orig_ev.get(f + best[0]) == ext_bn[f])
                report[v]['offset_same'] = s2
        else:
            report[v]['offset'] = 0
            report[v]['offset_match'] = same

    # B. 汇总
    tot = collections.Counter()
    for x in all_strokes:
        tot['strokes'] += 1
        if x['rev']['ok']:
            tot['rev_ok'] += 1
            if x['rev']['flip']:
                tot['rev_flip'] += 1
    print('=== A. 帧号对齐（bounce/net） ===')
    for v in VIDEOS:
        r = report.get(v, {})
        if 'error' in r:
            print('%-7s %s' % (v, r['error']))
            continue
        print('%-7s 标注%4d 拍%4d | bounce/net %3d 一致%3d 仅扩充%2d 标签不同%2d | 原始未收%2d'
              % (v, r['labels'], r['strokes'], r['events_bn_ext'], r['events_bn_same'],
                 r['events_bn_only_ext'], r['events_bn_diff'], r['orig_missing_in_ext']))
        if r['offset']:
            print('        ** 整段偏移 %+d 帧后：对上 %d/%d 条，标签一致 %d'
                  % (r['offset'], r['offset_match'], r['events_bn_ext'],
                     r.get('offset_same', -1)))
        if r['ext_other_labels']:
            print('        扩充里的点事件/局末标签 %s' % r['ext_other_labels'])
        if r['diff_sample']:
            print('        差异样例 %s' % (r['diff_sample'],))
        if r['only_ext_sample']:
            print('        仅扩充 %s' % (r['only_ext_sample'],))
        if r['missing_sample']:
            print('        原始未收 %s' % (r['missing_sample'],))
    print('\n=== B. 击球帧球折返（前后各 8 帧横向速度） ===')
    for v in VIDEOS:
        r = report.get(v, {})
        if 'error' in r:
            continue
        print('%-7s 可测%4d/%4d 折返%4d (%.1f%%)'
              % (v, r['rev_ok'], r['strokes'], r['rev_flip'],
                 100.0 * r['rev_flip'] / max(1, r['rev_ok'])))
    print('合计 %d 拍，可测 %d，折返 %d (%.1f%%)'
          % (tot['strokes'], tot['rev_ok'], tot['rev_flip'],
             100.0 * tot['rev_flip'] / max(1, tot['rev_ok'])))

    # 统计表
    print('\n=== C. 统计表 ===')
    kind = collections.Counter(x['kind'] for x in all_strokes)
    tech = collections.Counter(x['technique'] for x in all_strokes)
    side = collections.Counter(x['side'] for x in all_strokes)
    lean = collections.Counter(x['lean'] for x in all_strokes)
    feet = collections.Counter(x['feet'] for x in all_strokes)
    print('总数 %d' % len(all_strokes))
    print('正反手 %s' % dict(kind))
    print('左右半边 %s' % dict(side))
    print('技术类型 %s' % dict(tech))
    print('重心 %s' % dict(lean))
    print('脚 %s' % dict(feet))
    per_video_kind = collections.defaultdict(collections.Counter)
    for x in all_strokes:
        per_video_kind[x['video']][x['kind']] += 1
    for v in VIDEOS:
        print('  %-7s %s' % (v, dict(per_video_kind[v])))

    # 写文件
    with open(os.path.join(OUT, '对齐报告.json'), 'w') as f:
        json.dump({'per_video': report,
                   'total': {'strokes': len(all_strokes), **{k: v for k, v in tot.items()}},
                   'kind': dict(kind), 'technique': dict(tech),
                   'side': dict(side), 'lean': dict(lean), 'feet': dict(feet)},
                  f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, '每拍明细.csv'), 'w') as f:
        f.write('video,frame,side,kind,technique,lean,feet,rev_ok,rev_flip,vpre,vpost\n')
        for x in all_strokes:
            r = x['rev']
            f.write('%s,%d,%s,%s,%s,%s,%s,%d,%d,%.2f,%.2f\n' % (
                x['video'], x['frame'], x['side'], x['kind'], x['technique'],
                x['lean'], x['feet'], int(r['ok']),
                int(r['ok'] and r['flip']),
                r.get('vpre', float('nan')), r.get('vpost', float('nan'))))
    # 抽查清单：每个视频挑 1 条折返成功的，共 10 条（优先不同技术）
    picks, seen = [], set()
    for v in VIDEOS:
        cand = [x for x in all_strokes if x['video'] == v and
                x['rev']['ok'] and x['rev']['flip']]
        if not cand:
            continue
        cand.sort(key=lambda x: (x['technique'] in seen, abs(x['frame'] - 2000)))
        picks.append(cand[0])
        seen.add(cand[0]['technique'])
        if len(picks) >= 10:
            break
    with open(os.path.join(OUT, '抽查清单.csv'), 'w') as f:
        f.write('video,frame,label\n')
        for x in picks:
            f.write('%s,%d,%s\n' % (x['video'], x['frame'], x['raw']))
    print('\n抽查清单 %d 条已写 %s' % (len(picks), os.path.join(OUT, '抽查清单.csv')))
    for x in picks:
        print('  %-7s f=%-6d %s' % (x['video'], x['frame'], x['raw']))


if __name__ == '__main__':
    main()
