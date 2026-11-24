# -*- coding: utf-8 -*-
"""任务-050 · 粗定位网络：ResNet34 编码器 + U-Net 解码器，输出台面可见区域掩膜。

为什么是掩膜而不是四角热图
--------------------------
044 路线 C（四角热图）12 个场次就过拟合到 260 px，是因为样本太少；掩膜是逐像素监督，
5 万张足够。更重要的是 044 已经验证了「掩膜 → 模型驱动配准 → 白线精配准」这条下游
链路（路线 I 从 SAM2 掩膜起步跑到白线级），我们只把**掩膜的来源**从 SAM2 换成
专门学过「台面长什么样」的小网络，下游几何全部复用。

编码器权重不从网上下（服务器 download.pytorch.org 证书对不上），用本地 scp 过去的
resnet34 ImageNet 权重。

第二轮（用户看拼图说"抠得很差劲"，要求改注意力）：加 `attn=True` 的 Attention U-Net
门控跳连——深层特征当「往哪看」的问句，给跳连特征逐像素打分，把地板/墙/人的响应压掉、
放行台面结构。旧权重（attn=False）不受影响。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnGate(nn.Module):
    """Attention U-Net 的注意力门（Oktay 2018 的标准写法）。"""

    def __init__(self, c_s, c_g, c_inter):
        super().__init__()
        self.ws = nn.Conv2d(c_s, c_inter, 1, bias=False)
        self.wg = nn.Conv2d(c_g, c_inter, 1)
        self.psi = nn.Conv2d(c_inter, 1, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, s, g):
        a = torch.sigmoid(self.psi(self.relu(self.ws(s) + self.wg(g))))
        return s * a


class UNet34(nn.Module):
    def __init__(self, w=(64, 128, 256, 512), attn=False, out_ch=1):
        super().__init__()
        from torchvision.models.resnet import ResNet, BasicBlock
        enc = ResNet(BasicBlock, [3, 4, 6, 3])  # 不加载权重，权重在外面 load
        self.attn = attn
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
        self.l1 = enc.layer1          # 64,  /2
        self.l2 = enc.layer2          # 128, /4
        self.l3 = enc.layer3          # 256, /8
        self.l4 = enc.layer4          # 512, /16
        self.up4 = self._dec(w[3] + w[2], w[2])
        self.up3 = self._dec(w[2] + w[1], w[1])
        self.up2 = self._dec(w[1] + w[0], w[0])
        self.up1 = self._dec(w[0] + w[0], w[0] // 2)
        if attn:
            self.g4 = AttnGate(w[2], w[3], w[2] // 2)   # g=512 的深层特征，s=256 跳连
            self.g3 = AttnGate(w[1], w[2], w[1] // 2)
            self.g2 = AttnGate(w[0], w[1], w[0] // 2)
            self.g1 = AttnGate(w[0], w[0], w[0] // 2)
        self.head = nn.Conv2d(w[0] // 2, out_ch, 3, padding=1)

    @staticmethod
    def _dec(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    @staticmethod
    def _cat(x, skip):
        return torch.cat([x, skip], 1)

    def forward(self, x):
        s0 = self.stem(x)     # 64,  H/2
        s1 = self.l1(s0)      # 64,  H/2
        s2 = self.l2(s1)      # 128, H/4
        s3 = self.l3(s2)      # 256, H/8
        x = self.l4(s3)       # 512, H/16
        x = F.interpolate(x, size=s3.shape[-2:], mode="bilinear", align_corners=False)
        s3g = self.g4(s3, x) if self.attn else s3
        x = self.up4(self._cat(x, s3g))
        x = F.interpolate(x, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        s2g = self.g3(s2, x) if self.attn else s2
        x = self.up3(self._cat(x, s2g))
        x = F.interpolate(x, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        s1g = self.g2(s1, x) if self.attn else s1
        x = self.up2(self._cat(x, s1g))
        x = F.interpolate(x, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        s0g = self.g1(s0, x) if self.attn else s0
        x = self.up1(self._cat(x, s0g))
        return self.head(x)   # H/2，训练/推理时统一上采样到输入尺寸


def load_pretrained(model, pth_path):
    """ImageNet resnet34 权重 → stem+l1..l4（忽略 fc）。torchvision 的 key 是 layer1..4，
    我们的模块叫 l1..l4，要先改名再对。"""
    sd = torch.load(pth_path, map_location="cpu", weights_only=True)
    own = model.state_dict()
    n = 0
    for k, v in sd.items():
        if k.startswith("fc."):
            continue
        nk = {"conv1.weight": "stem.0.weight", "bn1.weight": "stem.1.weight",
              "bn1.bias": "stem.1.bias", "bn1.running_mean": "stem.1.running_mean",
              "bn1.running_var": "stem.1.running_var"}.get(k, k)
        for i in (1, 2, 3, 4):
            if nk.startswith("layer%d." % i):
                nk = "l%d.%s" % (i, nk[len("layer%d." % i):])
                break
        if nk in own and own[nk].shape == v.shape:
            own[nk] = v
            n += 1
    model.load_state_dict(own)
    return n


if __name__ == "__main__":
    import sys
    m = UNet34(attn=True)
    if len(sys.argv) > 1:
        n = load_pretrained(m, sys.argv[1])
        print("loaded", n, "tensors")
    x = torch.randn(1, 3, 360, 640)
    with torch.no_grad():
        y = m(x)
    print(y.shape)
