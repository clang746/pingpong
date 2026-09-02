# -*- coding: utf-8 -*-
"""单目 2D→3D 姿态提升(VideoPose3D)。

## 这一步在整个计划里的位置

见 `项目现状.md` 的「★★★ 机位问题的三条技术路线」。第 1 步(场次内 z-score /
差分特征)已实测**无效**,现在走第 2 步。

**但 3D 不是拿来直接用的,是拿来先接受检验的。** 用户下载的
「Camera 2 Left View / Right View」是同一场地两个视角,可以做一致性检验:
两视角各自独立提升到 3D,同一动作算出的三维角度若两边吻合 = 提升有效。
没有这个检验就上 3D,等于用一个不可验证的表示换掉一个有偏但可测的表示。

## 模型

VideoPose3D(Pavllo et al. 2019)的时序空洞卷积模型。权重是官方
`pretrained_h36m_detectron_coco.bin`,输入 COCO 17 点 2D、输出 H36M 17 点 3D。
从权重反推出的结构:

    expand_conv (1024, 34, 3)   -> 输入 17*2=34,kernel 3
    4 个残差块,每块 (3, 1)       -> filter_widths=[3,3,3,3,3]
    shrink      (51, 1024, 1)   -> 输出 17*3=51
    感受野 3^5 = 243 帧

**用 CPU 跑。** 本机是 RTX 4050 笔记本显卡,但日志记着"实测本机 GPU 仅约
1.2 倍加速",用户也说明"跑着跑着会暂停"(笔记本独显长任务降频/挂起)。
提升本身计算量很小,CPU 足够。

## 关节映射

我们的骨架是 Halpe26,模型要 COCO17。两者前 17 点定义一致(COCO 顺序),
所以直接取前 17 个点即可 —— 这一点必须验证而不是假设,见 `check_layout()`。
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "models", "lift", "videopose3d_h36m_coco.bin")

# Halpe26 的前 17 点就是 COCO17,顺序相同
COCO17 = list(range(17))

# H36M 17 点的名字(模型输出顺序),用来算三维关节角
H36M = ["Hip", "RHip", "RKnee", "RFoot", "LHip", "LKnee", "LFoot", "Spine",
        "Thorax", "Neck", "Head", "LShoulder", "LElbow", "LWrist",
        "RShoulder", "RElbow", "RWrist"]
H = {n: i for i, n in enumerate(H36M)}


def check_layout():
    """确认 Halpe26 前 17 点确实是 COCO 顺序。假设要验,不能想当然。"""
    import analyze_reference_video as arv
    kp = arv.KP
    want = ["nose", "l_eye", "r_eye", "l_ear", "r_ear",
            "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
            "l_wrist", "r_wrist", "l_hip", "r_hip",
            "l_knee", "r_knee", "l_ankle", "r_ankle"]
    got = []
    for i, name in enumerate(want):
        if name in kp and kp[name] != i:
            got.append("%s 应为 %d 实为 %d" % (name, i, kp[name]))
    return (len(got) == 0), got


class TemporalModel:
    """VideoPose3D 的推理实现(只做前向,不训练)。"""

    def __init__(self, weights=WEIGHTS, device="cpu"):
        import torch
        import torch.nn as nn
        self.torch = torch
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        sd = ck["model_pos"]

        class Net(nn.Module):
            def __init__(self, n_j=17, in_f=2, out_f=3, fw=(3, 3, 3, 3, 3),
                         ch=1024):
                super().__init__()
                self.expand_conv = nn.Conv1d(n_j * in_f, ch, fw[0], bias=False)
                self.expand_bn = nn.BatchNorm1d(ch, momentum=0.1)
                convs, bns = [], []
                next_dilation = fw[0]
                self.dilations = []
                for i in range(1, len(fw)):
                    convs.append(nn.Conv1d(ch, ch, fw[i],
                                           dilation=next_dilation, bias=False))
                    bns.append(nn.BatchNorm1d(ch, momentum=0.1))
                    convs.append(nn.Conv1d(ch, ch, 1, bias=False))
                    bns.append(nn.BatchNorm1d(ch, momentum=0.1))
                    self.dilations.append(next_dilation)
                    next_dilation *= fw[i]
                self.layers_conv = nn.ModuleList(convs)
                self.layers_bn = nn.ModuleList(bns)
                self.shrink = nn.Conv1d(ch, n_j * out_f, 1)
                self.fw = fw
                self.n_j, self.out_f = n_j, out_f

            def forward(self, x):
                # x: (B, T, J, 2)
                B, T, J, C = x.shape
                x = x.view(B, T, J * C).permute(0, 2, 1)
                x = self.torchrelu(self.expand_bn(self.expand_conv(x)))
                for i in range(len(self.fw) - 1):
                    pad = self.dilations[i] * (self.fw[i + 1] - 1) // 2
                    res = x[:, :, pad: x.shape[2] - pad] if pad > 0 else x
                    y = self.torchrelu(self.layers_bn[2 * i](
                        self.layers_conv[2 * i](x)))
                    y = self.torchrelu(self.layers_bn[2 * i + 1](
                        self.layers_conv[2 * i + 1](y)))
                    x = res + y
                x = self.shrink(x)
                x = x.permute(0, 2, 1).view(B, -1, self.n_j, self.out_f)
                return x

            def torchrelu(self, t):
                import torch.nn.functional as F
                return F.relu(t, inplace=True)

        self.net = Net()
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        self.missing = list(missing)
        self.unexpected = list(unexpected)
        self.net.eval()
        # 感受野:各 filter width 连乘
        self.receptive = 1
        for f in (3, 3, 3, 3, 3):
            self.receptive *= f

    def lift(self, kp2d, w, h):
        """kp2d: (T,17,2) 画面像素 → (T,17,3) 根节点相对三维坐标。

        归一化按官方做法:x 除以 w/2 再减 1,y 用同一个尺度(保持长宽比)。
        两端做**边缘复制填充**以覆盖感受野,否则输出会比输入短 242 帧。
        """
        torch = self.torch
        T = kp2d.shape[0]
        p = kp2d.astype(np.float32).copy()
        p[..., 0] = p[..., 0] / (w / 2.0) - 1.0
        p[..., 1] = p[..., 1] / (w / 2.0) - h / float(w)
        pad = (self.receptive - 1) // 2
        p = np.pad(p, ((pad, pad), (0, 0), (0, 0)), mode="edge")
        with torch.no_grad():
            x = torch.from_numpy(p[None])
            out = self.net(x).numpy()[0]
        # 官方模型输出的根节点恒为 0,这里再显式减一次以防万一
        out = out - out[:, :1]
        return out[:T]


def halpe_to_coco17(kp, sc):
    """Halpe26 → COCO17。前 17 点顺序一致(已由 check_layout 验证)。"""
    return np.asarray(kp)[:, COCO17, :], np.asarray(sc)[:, COCO17]


def angle3d(a, b, c):
    """三维空间里 a-b-c 在 b 处的夹角(度)。"""
    v1, v2 = a - b, c - b
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    ok = (n1 > 1e-6) & (n2 > 1e-6)
    cos = np.zeros_like(n1)
    cos[ok] = np.clip((v1[ok] * v2[ok]).sum(-1) / (n1[ok] * n2[ok]), -1, 1)
    out = np.degrees(np.arccos(cos))
    out[~ok] = np.nan
    return out


def angles_from_3d(p3, side="right"):
    """从三维姿态算关节角。**这些角不随机位方位角变化** —— 这正是上 3D 的理由。"""
    sh = H["RShoulder"] if side == "right" else H["LShoulder"]
    el = H["RElbow"] if side == "right" else H["LElbow"]
    wr = H["RWrist"] if side == "right" else H["LWrist"]
    hp = H["RHip"] if side == "right" else H["LHip"]
    kn = H["RKnee"] if side == "right" else H["LKnee"]
    ft = H["RFoot"] if side == "right" else H["LFoot"]
    return {
        "elbow": angle3d(p3[:, sh], p3[:, el], p3[:, wr]),
        "shoulder": angle3d(p3[:, hp], p3[:, sh], p3[:, el]),
        "knee": angle3d(p3[:, hp], p3[:, kn], p3[:, ft]),
        # 躯干相对**垂直方向**(y 轴)的倾角。3D 里这个是真的前后倾,
        # 不像 2D 那样取决于从哪个方向拍。
        "trunk": np.degrees(np.arccos(np.clip(
            (p3[:, H["Thorax"]] - p3[:, H["Hip"]])[:, 1] /
            (np.linalg.norm(p3[:, H["Thorax"]] - p3[:, H["Hip"]], axis=-1) + 1e-9),
            -1, 1))),
    }
