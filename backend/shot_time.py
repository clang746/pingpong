# -*- coding: utf-8 -*-
"""视频**是哪天拍的** —— 从文件里读,读不到就说读不到。

## 为什么不能用上传时间凑

"场次"这个字段决定模型的评估是真是假:同一次拍摄的十段算**一个**场次,
十次不同拍摄才是十个。2026-09-20 我们刚修过一遍"多机位裁剪虚高场次"
(208 → 136),自拍素材会从另一头把同一个洞捅开 —— 一次拍摄传 8 段、
场次全留空,系统就认为有 8 个场次,首页立刻显示"这个技术够了",
而模型一拍都认不出来。

所以要自动给场次名,就得知道**拍摄日期**。上传时间不行:补传十天前的素材,
按上传时间归会把十次不同的拍摄全并成一天,或者把同一天的拆成好几天 ——
两个方向都是错的,而且看不出来。

## 从哪里读

MP4/MOV 的 `moov/mvhd` 盒子里有 `creation_time`(1904-01-01 UTC 起的秒数),
手机和相机都会写。读不到(其它容器、被转码洗掉、字段为 0)就返回 None,
**不猜**:调用方该去问人,而不是拿别的时间顶上。
"""
import datetime
import os
import struct

# QuickTime 纪元:1904-01-01 00:00:00 UTC
_EPOCH_1904 = datetime.datetime(1904, 1, 1, tzinfo=datetime.timezone.utc)
# 早于这个年份的一律当成"没写"(实测有设备写 1904 或 1970)
_MIN_YEAR = 2000


def _boxes(f, end):
    """顺着盒子走一遍 → (类型, 内容起点, 内容终点)。"""
    while f.tell() + 8 <= end:
        start = f.tell()
        head = f.read(8)
        if len(head) < 8:
            return
        size, typ = struct.unpack(">I4s", head)
        if size == 1:                      # 64 位长度
            ext = f.read(8)
            if len(ext) < 8:
                return
            size = struct.unpack(">Q", ext)[0]
            body = start + 16
        elif size == 0:                    # 一直到文件尾
            size = end - start
            body = start + 8
        else:
            body = start + 8
        if size < 8 or start + size > end:
            return
        yield typ.decode("latin-1"), body, start + size
        f.seek(start + size)


def _find_mvhd(f, start, end, depth=0):
    f.seek(start)
    for typ, body, stop in _boxes(f, end):
        if typ == "mvhd":
            return body, stop
        if typ in ("moov",) and depth < 3:
            got = _find_mvhd(f, body, stop, depth + 1)
            if got:
                return got
            f.seek(stop)
    return None


def shot_datetime(path):
    """→ 拍摄时间(datetime, UTC)或 None。任何读不出来的情况都给 None。"""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            got = _find_mvhd(f, 0, size)
            if not got:
                return None
            body, _stop = got
            f.seek(body)
            ver = f.read(4)
            if len(ver) < 4:
                return None
            if ver[0] == 1:
                raw = f.read(8)
                if len(raw) < 8:
                    return None
                secs = struct.unpack(">Q", raw)[0]
            else:
                raw = f.read(4)
                if len(raw) < 4:
                    return None
                secs = struct.unpack(">I", raw)[0]
        if not secs:
            return None
        dt = _EPOCH_1904 + datetime.timedelta(seconds=secs)
        if dt.year < _MIN_YEAR or dt > (datetime.datetime.now(
                datetime.timezone.utc) + datetime.timedelta(days=2)):
            return None                    # 明显不对的一律当成没写
        return dt
    except (OSError, struct.error, ValueError):
        return None


def shot_date(path):
    """→ 'YYYYMMDD' 或 None。"""
    dt = shot_datetime(path)
    return dt.strftime("%Y%m%d") if dt else None


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    for p in sys.argv[1:]:
        print("%-60s %s" % (os.path.basename(p), shot_date(p) or "读不到拍摄日期"))
