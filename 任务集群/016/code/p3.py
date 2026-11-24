import io
p = "/gemini/code/ballnet_016/TrackNetV3/dataset.py"
s = io.open(p, encoding="utf-8").read()
old = """        for i in range(self.seq_len):
            img = Image.fromarray(imgs[i])"""
new = """        for i in range(self.seq_len):
            img = imgs[i]          # 任务-016: 不转 PIL，Image.fromarray 在这台机器上 154 ms/次"""
assert old in s, "没找到 __process__ 的 Image.fromarray"
io.open(p, "w", encoding="utf-8").write(s.replace(old, new, 1))
print("patched3")
