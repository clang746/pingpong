import json, os
import cv2, numpy as np
D="/gemini/data-1/tbl50_human"; VID="/gemini/data-1/videos"
MODEL="/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"; W=960
GT=json.load(open(os.path.join(D,"gt_quad.json"),encoding="utf-8"))
M={str(x["video_id"]):x for x in json.load(open(os.path.join(D,"vid_meta.json"),encoding="utf-8"))}
from ultralytics import YOLO
model=YOLO(MODEL)
def go(vid,k):
    meta=M[vid]; W0,H0=float(meta["W"]),float(meta["H"]); H=int(round(H0*W/W0/2.0))*2
    cap=cv2.VideoCapture(os.path.join(VID,"v%s.mp4"%vid)); cap.set(cv2.CAP_PROP_POS_FRAMES,max(k-1,0))
    ok,fr=cap.read(); cap.release()
    fr=cv2.resize(fr,(W,H),interpolation=cv2.INTER_AREA)
    p=model.predict(fr,imgsz=960,conf=0.10,verbose=False,device=0,max_det=5)[0]
    a=p.masks.data.cpu().numpy()
    ms=[(cv2.resize(x.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)>0.5).astype(np.uint8) for x in a]
    key="v%04d_f%07d"%(int(vid),k); gq=np.zeros((H,W),np.uint8)
    if key in GT: cv2.fillPoly(gq,[np.round(np.asarray(GT[key],float)).astype(np.int32)],1)
    ga=max(int(gq.sum()),1)
    uni=np.zeros((H,W),np.uint8); print("v%s f%d 真值面积 %d"%(vid,k,ga if key in GT else -1))
    for i,m in enumerate(ms):
        ys,xs=np.where(m>0)
        print("   实例%d 面积%6d bbox[%d,%d,%d,%d] recall %.3f"%(i,int(m.sum()),xs.min(),ys.min(),xs.max(),ys.max(),int((m&gq).sum())/ga))
        uni|=m
    ys,xs=np.where(uni>0)
    print("   并集 面积%6d bbox[%d,%d,%d,%d] recall %.3f"%(int(uni.sum()),xs.min(),ys.min(),xs.max(),ys.max(),int((uni&gq).sum())/ga))
    for i in range(len(ms)):
        for j in range(i+1,len(ms)):
            inter=int((ms[i]&ms[j]).sum()); un=int((ms[i]|ms[j]).sum())
            print("   实例%d∩%d IoU %.3f"%(i,j,inter/max(un,1)))
go("1",0); go("19",3000); go("1",371)
