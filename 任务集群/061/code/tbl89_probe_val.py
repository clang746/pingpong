import json, os
import cv2, numpy as np
D="/gemini/data-1/tbl50_human"; VID="/gemini/data-1/videos"
MODEL="/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"; W=960
GT=json.load(open(os.path.join(D,"gt_quad.json"),encoding="utf-8"))
M={str(x["video_id"]):x for x in json.load(open(os.path.join(D,"vid_meta.json"),encoding="utf-8"))}
from ultralytics import YOLO
model=YOLO(MODEL)
vid,k="1",371
meta=M[vid]; W0,H0=float(meta["W"]),float(meta["H"]); H=int(round(H0*W/W0/2.0))*2
cap=cv2.VideoCapture(os.path.join(VID,"v%s.mp4"%vid)); cap.set(cv2.CAP_PROP_POS_FRAMES,max(k-1,0))
ok,fr=cap.read(); cap.release()
fr=cv2.resize(fr,(W,H),interpolation=cv2.INTER_AREA)
gray=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
grad=cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3))
p=model.predict(fr,imgsz=960,conf=0.10,verbose=False,device=0,max_det=6)[0]
ms=p.masks.data.cpu().numpy()
a=[float((x>0.5).sum()) for x in ms]; j=int(np.argmax(a))
mk=(cv2.resize(ms[j].astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)>0.5).astype(np.uint8)
ys,xs=np.where(mk>0)
print("掩膜 bbox x %d–%d y %d–%d 面积 %d"%(xs.min(),xs.max(),ys.min(),ys.max(),mk.sum()))
g=np.asarray(GT["v0001_f0000371"],float)
print("真值 x %.0f–%.0f y %.0f–%.0f"%(g[:,0].min(),g[:,0].max(),g[:,1].min(),g[:,1].max()))
print("真值左沿与掩膜左沿之差 = %.0f 像素"%((xs.min())-g[:,0].min()))
# 沿掩膜左沿向左扫，看不同偏移处的「长直脊」强度（用列方向中位梯度）
x0=int(xs.min()); y0,y1=int(ys.min()),int(ys.max())
print("\n偏移  中位梯度  支撑比(>15)  该列x")
rows=[]
for dx in range(0,320,10):
    x=x0-dx
    if x<1: break
    col=grad[y0:y1+1, x]
    med=float(np.median(col)); sup=float((col>15).mean())
    rows.append((dx,med,sup,x))
for dx,med,sup,x in rows[::3]:
    print("%4d %8.1f %10.2f %6d"%(dx,med,sup,x))
best=max(rows,key=lambda r:r[1]*r[2])
print("\n按 中位梯度×支撑比 最佳：偏移 %d 像素（x=%d），中位梯度 %.1f，支撑 %.2f"%(best[0],best[3],best[1],best[2]))
