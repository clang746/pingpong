#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 导出 MANO 手部网格（低多边形渲染的升级档）。

原理：手部刚体化后每手每段只有一个模板形状 → 只需导出**一个**网格
（取「腕→中指根长度=段中位」的代表帧，HaMeR 的 pred_vertices 778 顶点 +
1538 面），再用 21 关节 Kabsch 对齐到段中位模板坐标系。页面上每帧用
「模板关节→当前关节」的 Kabsch 旋转网格（旋转是刚体的，骨长不变）。

阶段：
  --pick    本地：为每段每手选中位代表帧，写 manifest（服务器端裁剪文件名）
  --server  上传 manifest + 服务器跑导出（hamer 环境，模型只载一次）+ 拉回
  --align   本地：Kabsch 对齐到段中位模板 → hands/mesh_H_*.npz

输出：hands/mesh_H_hum40_<seg>.npz：
  vL/vR (778,3) 腕原点、模板局部系；f (1538,3) int；TL/TR (21,3) 模板关节。
  （顶点与关节必须减【同一个原始腕】，否则整只手会相对骨架腕漂 5-9 cm。）
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
from paths import DATA_ROOT

HANDS = DATA_ROOT + "/_wb_040/hands"
RAW = DATA_ROOT + "/_wb_040/hands_hamer_raw"
CROPS_REMOTE = "/gemini/code/zoo/hamer/crops"
REMOTE_DIR = "/gemini/code/zoo/hamer"
MESH_OUT_REMOTE = "/gemini/code/zoo/hamer/mesh_out"


def sh(cmd, timeout=None, stdin_path=None):
    kw = {}
    f = None
    if stdin_path:
        f = open(stdin_path, "rb")
        kw["stdin"] = f
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       timeout=timeout, **kw)
    if f:
        f.close()
    txt = r.stdout.decode("utf-8", "replace")
    clean = "\n".join(l for l in txt.splitlines()
                      if not l.startswith("**") and "post-quantum" not in l and "store now" not in l)
    return r.returncode, clean


def pick_frames(only=""):
    """每段每手：检出帧里 |腕→中指根| 最接近中位的那个（代表帧）。

    --only a,b：只算这几个段，写进 _mesh_manifest_pending.json（不覆盖全量 manifest，
    只导出这几段；全量 manifest 仍由无参调用维护）。
    """
    mp = os.path.join(HANDS, "_mesh_manifest.json")
    if only:
        mp = os.path.join(HANDS, "_mesh_manifest_pending.json")
        keys = [k.strip() for k in only.split(",") if k.strip()]
        pats = [hp for hp in sorted(glob.glob(os.path.join(HANDS, "hand_H_*.npz")))
                if any(k in os.path.basename(hp) for k in keys)]
    else:
        pats = sorted(glob.glob(os.path.join(HANDS, "hand_H_*.npz")))
    manifest = {}
    for hp in pats:
        base = os.path.basename(hp).replace(".npz", "")
        seg = base[5:] if base.startswith("hand_") else base
        d = np.load(hp, allow_pickle=True)
        hc = np.asarray(d["hand3d_cam"], np.float64)
        det = np.asarray(d["detected"], bool)
        entry = {}
        for k in range(2):
            idx = np.where(det[:, k])[0]
            if len(idx) == 0:
                continue
            L = np.array([np.linalg.norm(hc[t, k, 9] - hc[t, k, 0]) for t in idx])
            med = float(np.median(L))
            t_star = int(idx[int(np.argmin(np.abs(L - med)))])
            entry[str(k)] = {"frame": t_star,
                             "crop": "%s_f%04d_k%d.jpg" % (seg, t_star, k)}
        if entry:
            manifest[seg] = entry
            print("  %-28s 代表帧 L%s R%s" % (seg,
                  entry.get("0", {}).get("frame", "-"), entry.get("1", {}).get("frame", "-")))
    json.dump(manifest, open(mp, "w"))
    print("manifest → %s（%d 段%s）" % (os.path.basename(mp), len(manifest), "，仅 pending 子集" if only else ""))


SERVER_CODE = r'''
import json, sys, torch, numpy as np
sys.path.insert(0, "/gemini/code/zoo/hamer")
import os
os.chdir("/gemini/code/zoo/hamer")
import cv2
from hamer.models import load_hamer, DEFAULT_CHECKPOINT
from hamer.datasets.vitdet_dataset import ViTDetDataset
from hamer.utils import recursive_to

manifest = json.load(open("mesh_manifest.json"))
model, model_cfg = load_hamer(DEFAULT_CHECKPOINT)
device = torch.device("cuda")
model = model.to(device).eval()
faces = np.asarray(model.mano.faces, np.int32)
print("faces", faces.shape, flush=True)
os.makedirs("mesh_out", exist_ok=True)
for seg, entry in manifest.items():
    out = {}
    for k_s, info in entry.items():
        fn = os.path.join("crops", seg, info["crop"])
        img = cv2.imread(fn)
        h, w = img.shape[:2]
        k = int(k_s)
        ds = ViTDetDataset(model_cfg, img, np.array([[0,0,w-1,h-1]],float),
                           np.array([1 if k==1 else 0]), rescale_factor=1.2)
        batch = recursive_to(next(iter(torch.utils.data.DataLoader(ds, batch_size=1))), device)
        with torch.no_grad():
            out_m = model(batch)
        verts = out_m["pred_vertices"][0].float().cpu().numpy()      # (778,3)
        joints = out_m["pred_keypoints_3d"][0].float().cpu().numpy() # (21,3)
        mult = 2.0*float(batch["right"][0])-1.0
        verts[:,0] *= mult; joints[:,0] *= mult
        out[k_s] = {"verts": verts.tolist(), "joints": joints.tolist()}
        print(" ", seg, "k", k_s, "verts", verts.shape, flush=True)
    np.savez_compressed(os.path.join("mesh_out", "meshraw_%s.npz" % seg),
                        faces=faces,
                        **{("v"+k): np.asarray(v["verts"], np.float32) for k, v in out.items()},
                        **{("j"+k): np.asarray(v["joints"], np.float32) for k, v in out.items()})
print("VERTS_DONE", flush=True)
'''


def stage_server(only=""):
    if only:
        man = os.path.join(HANDS, "_mesh_manifest_pending.json")
        if not os.path.exists(man):
            raise SystemExit("先跑 --pick --only <段> 生成 _mesh_manifest_pending.json")
    else:
        man = os.path.join(HANDS, "_mesh_manifest.json")
    rc, out = sh(["ssh", "ks2", "cat > %s/mesh_manifest.json" % REMOTE_DIR], stdin_path=man)
    # 服务器代码先上传，再在 hamer 环境里跑（模型只载一次）
    code_path = os.path.join(HANDS, "_server_verts.py")
    open(code_path, "w", encoding="utf-8").write(SERVER_CODE)
    rc, out = sh(["ssh", "ks2", "cat > %s/out/hamer_verts.py" % REMOTE_DIR],
                 stdin_path=code_path)
    rc, out = sh(["ssh", "ks2",
                  "cd %s && source /gemini/code/envs/hamer/bin/activate && "
                  "LD_LIBRARY_PATH=/gemini/code/envs/hamer/gl python out/hamer_verts.py"
                  % REMOTE_DIR], timeout=900)
    print(out[-1500:])
    if "VERTS_DONE" not in out:
        raise SystemExit("服务器导出失败")
    rc, out = sh(["ssh", "ks2", "cd %s/mesh_out && tar czf ../mesh_out.tgz . && wc -c ../mesh_out.tgz" % REMOTE_DIR])
    rc, out = sh(["scp", "ks2:%s/mesh_out.tgz" % REMOTE_DIR, os.path.join(HANDS, "mesh_out.tgz")])
    got = os.path.join(HANDS, "mesh_out.tgz")
    if not os.path.exists(got):
        raise SystemExit("拉回失败")
    import tarfile
    with tarfile.open(got) as tf:
        tf.extractall(HANDS)
    print("解包完成")


def chirality(P):
    # 3D 手性不变量：sign(det(食指根-腕, 小指根-腕, 拇指尖-腕))；左右手镜像必反号
    a, b, c = P[5] - P[0], P[17] - P[0], P[4] - P[0]
    return int(np.sign(np.linalg.det(np.stack([a, b, c]))))


def kabsch(P, Q):
    """最小旋转 R（列向量约定 R@P≈Q）+ 返回 (R, 平移不嵌——两者都已减质心则 R 即可)。"""
    Pc, Qc = P.mean(0), Q.mean(0)
    Hm = (P - Pc).T @ (Q - Qc)
    U, S, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    return R, Pc, Qc


def stage_align(only=""):
    pats = sorted(glob.glob(os.path.join(HANDS, "meshraw_H_*.npz")))
    if only:
        keys = [k.strip() for k in only.split(",") if k.strip()]
        pats = [p for p in pats if any(k in os.path.basename(p) for k in keys)]
    for mf in pats:
        seg = os.path.basename(mf).replace("meshraw_H_hum40_", "").replace(".npz", "")
        hand_path = os.path.join(HANDS, "hand_H_hum40_%s.npz" % seg)
        hd = dict(np.load(hand_path, allow_pickle=True))
        raw = np.load(mf, allow_pickle=True)
        faces = np.asarray(raw["faces"], np.int32)
        out = {"f": faces.astype(np.int32)}
        for k, kk in ((0, "0"), (1, "1")):
            if ("v" + kk) not in raw.files:
                continue
            hc = np.asarray(hd["hand3d_cam"], np.float64)
            det = np.asarray(hd["detected"], bool)
            idx = np.where(det[:, k])[0]
            if len(idx) == 0:
                continue
            rels = hc[idx, k] - hc[idx, k, 0:1, :]
            # 段中位模板关节（腕原点）。**用中位附近的那一帧（medoid），不逐坐标取中位**：
            # 逐坐标中位会把接近扁平的手形（五指几乎共面）算出反手的掌面朝向——实测 4/13 段
            # 模板手性与逐帧手性相反（v72_0_367、v73_1002_1093、v73_1265_1393、v74_766_923），
            # 页面「网格与骨架手性一致」不过。medoid 是真实存在的一帧，手性必然合法。
            _med = np.median(rels, axis=0)
            T = rels[int(np.argmin(((rels - _med) ** 2).sum(axis=(1, 2))))]
            j_abs = np.asarray(raw["j" + kk], np.float64)  # 该帧 mesh 关节（绝对坐标）
            v_abs = np.asarray(raw["v" + kk], np.float64)  # 778 顶点，同样是绝对坐标
            wrist = j_abs[0:1, :]                           # 原始腕位置，必须先存下来
            jm = j_abs - wrist                              # 关节移到腕原点
            vm = v_abs - wrist                              # 顶点减【同一个原始腕】
            # 反射纠正：χ 规则会误判（v71_407_771 实测镜像后残差 0.316→0.450 更差），
            # 用户 11-11 07:51 也指出「生物力学矫正有点问题」→ 回滚 χ 规则。
            # 现在只按 Kabsch 反射标志 d 判断：d=-1 才说明几何上确实需要镜像。
            Hm = (jm - jm.mean(0)).T @ (T - T.mean(0))
            U0, S0, Vt0 = np.linalg.svd(Hm)
            if np.linalg.det(Vt0.T @ U0.T) < 0:
                jm = jm.copy(); jm[:, 0] *= -1
                vm = vm.copy(); vm[:, 0] *= -1
                print("    %-20s 手%d 反射纠正（Kabsch d=-1）" % (seg, k), flush=True)
            # 2026-11-10 修：旧版写 vm = vm - jm[0:1,:]，而 jm[0] 此时已归零，
            # 等于顶点从未减腕 → 整只网格相对骨架腕漂 5-9 cm（用户抓到「手没接在腕上」）。
            # Kabsch：mesh 关节 → 模板关节（21 点），含均匀尺度
            R, Pc, Qc = kabsch(jm, T)
            scale = float(np.linalg.norm(T - Qc) / np.linalg.norm(jm - Pc))
            v_al = (vm - Pc) @ R.T * scale + Qc            # 对齐后的网格（腕原点、模板系）
            out["v" + ("L" if k == 0 else "R")] = v_al.astype(np.float32)
            out["T" + ("L" if k == 0 else "R")] = T.astype(np.float32)
        # 必须带 hum40_：view.load_item 按 npz 名全拼找 mesh_H_hum40_<seg>.npz，
        # 旧版写成 mesh_H_<seg>.npz 会另存一份、页面仍旧读偏移的旧网格（总纲坑 #8）。
        np.savez_compressed(os.path.join(HANDS, "mesh_H_hum40_%s.npz" % seg), **out)
        print("  %-28s 网格已对齐（scale %.3f）" % (seg, scale))
    print("完成：hands/mesh_H_hum40_*.npz")


def main():
    a = sys.argv[1] if len(sys.argv) > 1 else ""
    only = ""
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    if a == "--pick":
        pick_frames(only)
    elif a == "--server":
        stage_server(only)
    elif a == "--align":
        stage_align(only)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
