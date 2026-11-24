import json, os
import cv2, numpy as np
D="/gemini/data-1/tbl50_human"; VID="/gemini/data-1/videos"
MODEL="/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"; W=960
GT=json.load(open(os.path.join(D,"gt_quad.json"),encoding="utf-8"))
M={str(x["video_id"]):x for x in json.load(open(os.path.join(D,"vid_meta.json"),encoding="utf-8"))}
from ultralytics import YOLO
model=YOLO(MODEL)
def recall_of(fr, quad):
    p=model.predict(fr,imgsz=960,conf=0.10,verbose=False,device=0,max_det=5)[0]
    if p.masks is None or len(p.masks.data)==0: return 0.0,0,None
    a=p.masks.data.cpu().numpy()
    gq=np.zeros(fr.shape[:2],np.uint8); cv2.fillPoly(gq,[np.round(quad).astype(np.int32)],1)
    best=0.0; nb=0
    for m in a:
        mk=(cv2.resize(m.astype(np.float32),(fr.shape[1],fr.shape[0]),interpolation=cv2.INTER_LINEAR)>0.5).astype(np.uint8)
        r=int((mk&gq).sum())/max(int(gq.sum()),1)
        if r>best: best=r
    return best, len(a), None
def go(vid,k):
    meta=M[vid]; W0,H0=float(meta["W"]),float(meta["H"]); H=int(round(H0*W/W0/2.0))*2
    cap=cv2.VideoCapture(os.path.join(VID,"v%s.mp4"%vid)); cap.set(cv2.CAP_PROP_POS_FRAMES,max(k-1,0))
    ok,fr=cap.read(); cap.release()
    fr=cv2.resize(fr,(W,H),interpolation=cv2.INTER_AREA)
    q=np.asarray(GT["v%04d_f%07d"%(int(vid),k)],float)
    r0,n0,_=recall_of(fr,q)
    # 反透视：真值四角 → 画布上一个矩形
    dst=np.array([[60,80],[900,80],[900,470],[60,470]],np.float32)
    Hm=cv2.getPerspectiveTransform(q.astype(np.float32),dst)
    warp=cv2.warpPerspective(fr,Hm,(960,560),flags=cv2.INTER_LINEAR)
    r1,n1,_=recall_of(warp,dst)
    print("v%s f%d  原始 recall %.3f (掩膜%d块)  →  扶正后 recall %.3f (掩膜%d块)"%(vid,k,r0,n0,r1,n1),flush=True)
go("1",371); go("1",50); go("6",352); go("19",1869)
