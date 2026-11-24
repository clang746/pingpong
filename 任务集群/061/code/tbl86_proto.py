import torch, numpy as np
A="weights/yolo11s-seg.pt"; B="out_seg960/run/weights/best.pt"
def sd(p):
    m=torch.load(p,map_location="cpu",weights_only=False)
    return (m.get("model") or m).float().state_dict()
a=sd(A); b=sd(B)
keys=[k for k in a if "proto" in k or "cv4" in k]
print("原型相关层:", keys[:6], "...共", len(keys))
for k in keys:
    if a[k].dim()>=4 and a[k].shape[0]==32:
        print("找到原型卷积:", k, tuple(a[k].shape), "→ 32 张原型, 每张", tuple(a[k].shape[2:]))
        wa=a[k].numpy().reshape(32,-1); wb=b[k].numpy().reshape(32,-1)
        ch=[]
        for i in range(32):
            cos=float(wa[i]@wb[i]/(np.linalg.norm(wa[i])*np.linalg.norm(wb[i])+1e-9))
            ch.append(cos)
        rel=float(np.linalg.norm(wb-wa)/ (np.linalg.norm(wa)+1e-9))
        print("  整体相对变化 ||新-旧||/||旧|| = %.3f"%rel)
        print("  逐张余弦相似度: 最小 %.3f 中位 %.3f 最大 %.3f"%(min(ch),float(np.median(ch)),max(ch)))
        print("  相似度<0.95 的张数: %d/32"%sum(1 for x in ch if x<0.95))
        break
