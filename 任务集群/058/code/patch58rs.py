# -*- coding: utf-8 -*-
"""batch58_rs.py：支持 --video-dir / --pose-dir（重采样后的 30fps 视频 + 重映射框）。"""
import io
import shutil

src = "/gemini/code/zoo/rv58/code/batch58.py"
dst = "/gemini/code/zoo/rv58/code/batch58_rs.py"
shutil.copy2(src, dst)
s = io.open(dst, encoding="utf-8").read()

# 1) VIDEO_DIR / POSE_DIR 变成可被 CLI 覆盖的模块级变量
s = s.replace('VIDEO_DIR = "/gemini/data-1/videos"',
              'VIDEO_DIR = "/gemini/data-1/videos"   # 可被 --video-dir 覆盖', 1)
s = s.replace('POSE_DIR = "/gemini/data-1/pose"',
              'POSE_DIR = "/gemini/data-1/pose"      # 可被 --pose-dir 覆盖', 1)

# 2) 加 CLI
a = '    ap.add_argument("--no-lock", action="store_true", help="058 并行：多进程共享 GPU，不拿全局锁")'
b = a + ('\n    ap.add_argument("--video-dir", default="", help="重采样视频目录（默认 /gemini/data-1/videos）")'
         '\n    ap.add_argument("--pose-dir", default="", help="重映射框目录（默认 /gemini/data-1/pose）")')
assert a in s
s = s.replace(a, b, 1)

# 3) 在 main 里生效
c = "    pm = json.load(open(args.person_map, encoding=\"utf-8\"))"
d = ('    global VIDEO_DIR, POSE_DIR\n'
     '    if args.video_dir:\n'
     '        VIDEO_DIR = args.video_dir\n'
     '        log("视频目录改为 %s" % VIDEO_DIR)\n'
     '    if args.pose_dir:\n'
     '        POSE_DIR = args.pose_dir\n'
     '        log("框目录改为 %s" % POSE_DIR)\n'
     + c)
assert c in s
s = s.replace(c, d, 1)
io.open(dst, "w", encoding="utf-8").write(s)
print("patched batch58_rs")
