"""整段跑 HMR2，并把 pred_cam / box 一起存下来（换回原图相机坐标要用）。

用法：python tools/run_video_cam.py <video.mp4> <keypoints.npz> <out.npz> [stride]
"""
import os, sys, time
import cv2, numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_o = torch.load
def _l(*a, **k):
    k["weights_only"] = False
    return _o(*a, **k)
torch.load = _l

from hmr2.datasets.vitdet_dataset import ViTDetDataset
from hmr2.models import DEFAULT_CHECKPOINT, load_hmr2
from hmr2.utils import recursive_to
from hmr2.utils.renderer import cam_crop_to_full


def person_box(k, s, m=0.12):
    ok = s > 0.3
    p = k[ok] if ok.sum() >= 4 else k
    x1, y1, x2, y2 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
    w, h = x2 - x1, y2 - y1
    return [float(x1 - w * m), float(y1 - h * m * 1.5), float(x2 + w * m), float(y2 + h * m * 0.6)]


def main(video, kpz, out, stride=1):
    d = np.load(kpz)
    kpts, scores, frames = d["kpts"], d["scores"], d["frames"]
    model, cfg = load_hmr2(DEFAULT_CHECKPOINT)
    dev = torch.device("cuda")
    model = model.to(dev).eval()
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    J, CAM, T, BOX, IMG = [], [], [], [], []
    t0 = time.time()
    for i in range(0, min(n, len(frames)), stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        if not ok:
            continue
        img = img[:, :, ::-1].copy()
        bx = person_box(kpts[i], scores[i])
        if not np.isfinite(bx).all():          # 这条轨迹这一帧没有（第二个人不是每帧都在）
            J.append(np.full((44, 3), np.nan, np.float32))
            CAM.append(np.zeros(3, np.float32)); BOX.append(np.zeros(3, np.float32))
            IMG.append(np.zeros(2, np.float32)); T.append(float(frames[i] / fps))
            continue
        box = np.array([bx], dtype=np.float32)
        ds = ViTDetDataset(cfg, img, box, train=False)
        batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=1)))
        b = recursive_to(batch, dev)
        with torch.no_grad():
            out_ = model(b)
        J.append(out_["pred_keypoints_3d"][0].cpu().numpy().astype(np.float32))
        CAM.append(out_["pred_cam"][0].cpu().numpy().astype(np.float32))
        BOX.append(np.array([b["box_center"][0, 0].item(), b["box_center"][0, 1].item(),
                             b["box_size"][0].item()], np.float32))
        IMG.append(np.array([b["img_size"][0, 0].item(), b["img_size"][0, 1].item()], np.float32))
        T.append(float(frames[i] / fps))
        if len(J) % 100 == 0:
            print("  %d 帧 %.1f/s" % (len(J), len(J) / (time.time() - t0)), flush=True)
    cap.release()
    # 换回原图相机坐标
    cam = torch.from_numpy(np.stack(CAM)).to(dev)
    boxc = torch.from_numpy(np.stack(BOX)[:, :2]).to(dev)
    boxs = torch.from_numpy(np.stack(BOX)[:, 2]).to(dev)
    imgs = torch.from_numpy(np.stack(IMG)).to(dev)
    import os as _os
    focal = float(_os.environ.get("REAL_FOCAL", 0)) or cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * imgs.max()
    cam_t = cam_crop_to_full(cam, boxc, boxs, imgs, focal).cpu().numpy()
    jf = np.stack(J) + cam_t[:, None, :]          # 原图相机坐标
    np.savez(out, joints3d=jf, joints3d_crop=np.stack(J), cam_t=cam_t,
             cam=np.stack(CAM), box=np.stack(BOX), img_size=np.stack(IMG),
             t=np.array(T), fps=fps, focal=float(focal))
    print("写出", out, len(J), "帧, focal %.1f" % focal)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1)
