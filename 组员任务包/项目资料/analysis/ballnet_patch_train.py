#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给 TrackNetV3 的 train.py 打 `--init_ckpt` 补丁（任务-016 第 5 步用）。

## 为什么要打

原版权重是 `seq_len=8`（bg_mode=concat → 输入 (8+1)×3 = 27 通道），
我们按任务单要改成 `seq_len=3`（12 通道）。`train.py` 只有
`--resume_training` 一条载入路径，而且是 `model.load_state_dict(ckpt['model'])`
硬载，通道数对不上会直接抛异常。

`init_ckpt` 的做法：conv1 的权重重排一下就能用 ——
concat 布局是 `[背景(3), 第0帧(3), 第1帧(3), ...]`，所以取
「背景 3 通道 + 最靠前的那几帧」就是新模型的 conv1，其余层与 seq_len 无关，原样搬。
这样既能吃到原版权重学到的低层特征，又不用改网络结构。

## 幂等

已经打过就跳过；`--revert` 用 .orig016 还原。
"""

import argparse
import os
import sys

TRAIN = "/gemini/code/ballnet_016/TrackNetV3/train.py"
BAK = TRAIN + ".orig016_b"

ARG_ANCHOR = ("    parser.add_argument('--seed', type=int, default=13, "
              "help='random seed')\n")
ARG_NEW = ARG_ANCHOR + (
    "    parser.add_argument('--init_ckpt', type=str, default='', help='[016] 从另一份 TrackNet 权重热启动（seq_len 可不同，conv1 自动切片）')\n")

CODE_ANCHOR = ("    train_fn = train_tracknet if args.model_name == 'TrackNet' "
               "else train_inpaintnet\n")
CODE_NEW = CODE_ANCHOR + '''
    # ---- 任务-016 补丁：从另一份 TrackNet 权重热启动（seq_len 可以不同） ----
    if getattr(args, 'init_ckpt', ''):
        KEY = 'down_block_1.conv_1.conv.weight'     # 整网第一层，唯一受 seq_len 影响的输入层
        _ck = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
        _sd = dict(_ck['model'])
        _src_seq = _ck.get('param_dict', {}).get('seq_len', None)
        _src_bg = _ck.get('param_dict', {}).get('bg_mode', None)
        assert _src_bg == args.bg_mode, f'init_ckpt 的 bg_mode={_src_bg} 和本次 {args.bg_mode} 不一致'
        _msd = model.state_dict()
        _got = tuple(_sd[KEY].shape)
        _want = tuple(_msd[KEY].shape)
        if _got != _want:
            # concat 布局：[背景(3), f0(3), f1(3), ...]；取背景 + 最靠前的几帧
            _nf = (_want[1] - 3) // 3
            _new = _msd[KEY].detach().clone()
            _new[:, :3] = _sd[KEY][:, :3]
            _new[:, 3:] = _sd[KEY][:, 3:3 + 3 * _nf]
            _sd[KEY] = _new
            print(f'[init_ckpt] {KEY}  {_got} -> {_want}   (seq_len {_src_seq} -> {args.seq_len})')
        # 输出头 predictor 的通道数 = seq_len（8 -> 3），本来就要重学，直接丢弃；
        # 其余任何形状对不上的键都不许悄悄丢，报错。
        _drop = []
        for _k in list(_sd):
            if _k in _msd and tuple(_sd[_k].shape) != tuple(_msd[_k].shape):
                assert _k.startswith('predictor'), \
                    f'init_ckpt 里 {_k} 形状 {_sd[_k].shape} 与当前 {_msd[_k].shape} 不符且不是 predictor，不敢乱丢'
                _drop.append(_k)
                del _sd[_k]
        if _drop:
            print(f'[init_ckpt] 输出头重学，丢弃: {_drop}')
        _missing, _unexpected = model.load_state_dict(_sd, strict=False)
        _missing = [k for k in _missing if not k.startswith('predictor')]
        assert not _missing and not _unexpected, \
            f'init_ckpt 有未匹配的键 missing={_missing} unexpected={_unexpected}'
        print(f'[init_ckpt] 已载入 {args.init_ckpt}')
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    src = open(TRAIN, encoding="utf-8").read()
    if args.revert:
        if not os.path.exists(BAK):
            print("没有备份，无法还原")
            return 1
        open(TRAIN, "w", encoding="utf-8").write(open(BAK, encoding="utf-8").read())
        print("已还原")
        return 0

    if "--init_ckpt" in src:
        print("已经打过补丁了，跳过")
        return 0

    if not os.path.exists(BAK):
        open(BAK, "w", encoding="utf-8").write(src)

    assert src.count(ARG_ANCHOR) == 1, "参数锚点不唯一"
    assert src.count(CODE_ANCHOR) == 1, "代码锚点不唯一"
    src = src.replace(ARG_ANCHOR, ARG_NEW).replace(CODE_ANCHOR, CODE_NEW)
    open(TRAIN, "w", encoding="utf-8").write(src)
    print("补丁已打：", TRAIN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
