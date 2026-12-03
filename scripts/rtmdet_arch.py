"""Pure-PyTorch Apache-2.0 RTMDet-tiny implementation matching OpenMMLab COCO weights 1:1.

Architecture & pretrained checkpoint (`rtmdet_tiny_8xb32-300e_coco`) are Apache-2.0 licensed.
Zero `mmcv` / `mmdet` / `mmengine` runtime or training dependency.
"""

from __future__ import annotations

import pickle
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        s: int = 1,
        p: int | None = None,
        groups: int = 1,
    ) -> None:
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 5, s: int = 1) -> None:
        super().__init__()
        self.depthwise_conv = ConvBNAct(in_ch, in_ch, k=k, s=s, p=k // 2, groups=in_ch)
        self.pointwise_conv = ConvBNAct(in_ch, out_ch, k=1, s=1, p=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise_conv(self.depthwise_conv(x))


class ChannelAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.Hardsigmoid(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.global_avgpool(x)
        out = self.act(self.fc(out))
        return x * out


class CSPNeXtBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, add_identity: bool = True, k: int = 5) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(in_ch, out_ch, k=3, s=1)
        self.conv2 = DepthwiseSeparableConv(out_ch, out_ch, k=k, s=1)
        self.add_identity = add_identity and in_ch == out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.conv1(x))
        return x + y if self.add_identity else y


class CSPLayer(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_blocks: int = 1,
        expand_ratio: float = 0.5,
        add_identity: bool = True,
        channel_attention: bool = True,
    ) -> None:
        super().__init__()
        mid_ch = int(out_ch * expand_ratio)
        self.main_conv = ConvBNAct(in_ch, mid_ch, k=1, s=1)
        self.short_conv = ConvBNAct(in_ch, mid_ch, k=1, s=1)
        self.final_conv = ConvBNAct(2 * mid_ch, out_ch, k=1, s=1)
        self.blocks = nn.Sequential(
            *[CSPNeXtBlock(mid_ch, mid_ch, add_identity=add_identity, k=5) for _ in range(num_blocks)]
        )
        self.attention = ChannelAttention(2 * mid_ch) if channel_attention else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_short = self.short_conv(x)
        x_main = self.blocks(self.main_conv(x))
        x_final = torch.cat((x_main, x_short), dim=1)
        if self.attention is not None:
            x_final = self.attention(x_final)
        return self.final_conv(x_final)


class SPPBottleneck(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_sizes: tuple[int, ...] = (5, 9, 13)) -> None:
        super().__init__()
        mid_ch = in_ch // 2
        self.conv1 = ConvBNAct(in_ch, mid_ch, k=1, s=1)
        self.poolings = nn.ModuleList([nn.MaxPool2d(k, stride=1, padding=k // 2) for k in kernel_sizes])
        self.conv2 = ConvBNAct(mid_ch * (len(kernel_sizes) + 1), out_ch, k=1, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        xs = [x] + [p(x) for p in self.poolings]
        return self.conv2(torch.cat(xs, dim=1))


class CSPNeXtTiny(nn.Module):
    """Exact RTMDet-tiny backbone (widen=0.375, deepen=0.167, channels=[48,96,192,384])."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(3, 12, k=3, s=2),
            ConvBNAct(12, 12, k=3, s=1),
            ConvBNAct(12, 24, k=3, s=1),
        )
        self.stage1 = nn.Sequential(
            ConvBNAct(24, 48, k=3, s=2),
            CSPLayer(48, 48, num_blocks=1, add_identity=True, channel_attention=True),
        )
        self.stage2 = nn.Sequential(
            ConvBNAct(48, 96, k=3, s=2),
            CSPLayer(96, 96, num_blocks=1, add_identity=True, channel_attention=True),
        )
        self.stage3 = nn.Sequential(
            ConvBNAct(96, 192, k=3, s=2),
            CSPLayer(192, 192, num_blocks=1, add_identity=True, channel_attention=True),
        )
        self.stage4 = nn.Sequential(
            ConvBNAct(192, 384, k=3, s=2),
            SPPBottleneck(384, 384, (5, 9, 13)),
            CSPLayer(384, 384, num_blocks=1, add_identity=False, channel_attention=True),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.stage1(x)
        c3 = self.stage2(x)  # stride 8, 96ch
        c4 = self.stage3(c3)  # stride 16, 192ch
        c5 = self.stage4(c4)  # stride 32, 384ch
        return c3, c4, c5


class CSPNeXtPAFPN(nn.Module):
    def __init__(self, in_channels: tuple[int, int, int] = (96, 192, 384), out_channels: int = 96) -> None:
        super().__init__()
        c3, c4, c5 = in_channels
        self.reduce_layers = nn.ModuleList(
            [
                ConvBNAct(c5, c4, k=1, s=1),
                ConvBNAct(c4, c3, k=1, s=1),
            ]
        )
        self.top_down_blocks = nn.ModuleList(
            [
                CSPLayer(c4 * 2, c4, num_blocks=1, add_identity=False, channel_attention=False),
                CSPLayer(c3 * 2, c3, num_blocks=1, add_identity=False, channel_attention=False),
            ]
        )
        self.downsamples = nn.ModuleList(
            [
                ConvBNAct(c3, c3, k=3, s=2),
                ConvBNAct(c4, c4, k=3, s=2),
            ]
        )
        self.bottom_up_blocks = nn.ModuleList(
            [
                CSPLayer(c3 * 2, c4, num_blocks=1, add_identity=False, channel_attention=False),
                CSPLayer(c4 * 2, c5, num_blocks=1, add_identity=False, channel_attention=False),
            ]
        )
        self.out_convs = nn.ModuleList(
            [
                ConvBNAct(c3, out_channels, k=3, s=1),
                ConvBNAct(c4, out_channels, k=3, s=1),
                ConvBNAct(c5, out_channels, k=3, s=1),
            ]
        )

    def forward(
        self,
        feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c3, c4, c5 = feats
        # Top-down
        p5_red = self.reduce_layers[0](c5)
        p4_up = F.interpolate(p5_red, size=c4.shape[-2:], mode="nearest")
        p4_td = self.top_down_blocks[0](torch.cat((p4_up, c4), dim=1))

        p4_red = self.reduce_layers[1](p4_td)
        p3_up = F.interpolate(p4_red, size=c3.shape[-2:], mode="nearest")
        p3_out = self.top_down_blocks[1](torch.cat((p3_up, c3), dim=1))

        # Bottom-up
        p3_down = self.downsamples[0](p3_out)
        p4_out = self.bottom_up_blocks[0](torch.cat((p3_down, p4_red), dim=1))

        p4_down = self.downsamples[1](p4_out)
        p5_out = self.bottom_up_blocks[1](torch.cat((p4_down, p5_red), dim=1))

        return (
            self.out_convs[0](p3_out),
            self.out_convs[1](p4_out),
            self.out_convs[2](p5_out),
        )


class RTMDetSepBNHead(nn.Module):
    """Exact RTMDetSepBNHead (shared conv weights across 3 FPN levels, separate BN per level)."""

    def __init__(self, num_classes: int = 4, feat_channels: int = 96, num_levels: int = 3) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.strides = (8, 16, 32)
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.rtm_cls = nn.ModuleList()
        self.rtm_reg = nn.ModuleList()
        for _ in range(num_levels):
            self.cls_convs.append(
                nn.Sequential(
                    ConvBNAct(feat_channels, feat_channels, k=3, s=1),
                    ConvBNAct(feat_channels, feat_channels, k=3, s=1),
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    ConvBNAct(feat_channels, feat_channels, k=3, s=1),
                    ConvBNAct(feat_channels, feat_channels, k=3, s=1),
                )
            )
            self.rtm_cls.append(nn.Conv2d(feat_channels, num_classes, 1))
            self.rtm_reg.append(nn.Conv2d(feat_channels, 4, 1))

        # Share conv weights across FPN levels exactly as RTMDetSepBNHead(share_conv=True)
        for lvl in range(1, num_levels):
            for i in range(2):
                self.cls_convs[lvl][i].conv.weight = self.cls_convs[0][i].conv.weight
                self.reg_convs[lvl][i].conv.weight = self.reg_convs[0][i].conv.weight

        self._init_head_bias()

    def _init_head_bias(self) -> None:
        import math

        bias_val = -math.log((1.0 - 0.01) / 0.01)
        for m in self.rtm_cls:
            nn.init.normal_(m.weight, std=0.01)
            nn.init.constant_(m.bias, bias_val)
        for m in self.rtm_reg:
            nn.init.normal_(m.weight, std=0.01)
            nn.init.constant_(m.bias, 0.0)

    def forward(
        self,
        feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        cls_logits: list[torch.Tensor] = []
        reg_preds: list[torch.Tensor] = []
        for idx, feat in enumerate(feats):
            cf = self.cls_convs[idx](feat)
            rf = self.reg_convs[idx](feat)
            cls_logits.append(self.rtm_cls[idx](cf))
            # ReLU distance predictions in stride units -> multiplied by stride on decode
            reg_preds.append(F.relu(self.rtm_reg[idx](rf)) * float(self.strides[idx]))
        return cls_logits, reg_preds


class RTMDetTiny(nn.Module):
    """Complete pure-PyTorch RTMDet-tiny detector (BGR [0, 1] input; matches OpenMMLab COCO weights 1:1)."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.register_buffer(
            "bgr_mean",
            torch.tensor([103.53 / 255.0, 116.28 / 255.0, 123.675 / 255.0], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "bgr_std",
            torch.tensor([57.375 / 255.0, 57.12 / 255.0, 58.395 / 255.0], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.backbone = CSPNeXtTiny()
        self.neck = CSPNeXtPAFPN((96, 192, 384), 96)
        self.bbox_head = RTMDetSepBNHead(num_classes=num_classes, feat_channels=96)
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        x = (x - self.bgr_mean) / self.bgr_std
        c3, c4, c5 = self.backbone(x)
        p3, p4, p5 = self.neck((c3, c4, c5))
        return self.bbox_head((p3, p4, p5))


class RTMDetTinyDeploy(nn.Module):
    """ONNX deployment wrapper outputting unified `(B, 4 + C, N)` tensor `[cx, cy, w, h, p_cls0..]`."""

    def __init__(self, model: RTMDetTiny, img_h: int = 640, img_w: int = 1024) -> None:
        super().__init__()
        self.model = model
        self.img_h = img_h
        self.img_w = img_w
        # Precompute static grid centers once for zero-overhead ONNX graph
        priors_x: list[torch.Tensor] = []
        priors_y: list[torch.Tensor] = []
        for s in (8, 16, 32):
            gh, gw = img_h // s, img_w // s
            ys, xs = torch.meshgrid(
                torch.arange(gh, dtype=torch.float32) * s + s * 0.5,
                torch.arange(gw, dtype=torch.float32) * s + s * 0.5,
                indexing="ij",
            )
            priors_x.append(xs.reshape(-1))
            priors_y.append(ys.reshape(-1))
        self.register_buffer("px", torch.cat(priors_x, dim=0).view(1, 1, -1))
        self.register_buffer("py", torch.cat(priors_y, dim=0).view(1, 1, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cls_list, reg_list = self.model(x)
        bsz = x.shape[0]
        cls_cat = torch.cat([c.flatten(2) for c in cls_list], dim=2)  # (B, C, N)
        reg_cat = torch.cat([r.flatten(2) for r in reg_list], dim=2)  # (B, 4, N): l, t, r, b
        x1 = self.px - reg_cat[:, 0:1, :]
        y1 = self.py - reg_cat[:, 1:2, :]
        x2 = self.px + reg_cat[:, 2:3, :]
        y2 = self.py + reg_cat[:, 3:4, :]
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        bw = (x2 - x1).clamp(min=1.0)
        bh = (y2 - y1).clamp(min=1.0)
        probs = torch.sigmoid(cls_cat)
        return torch.cat([cx, cy, bw, bh, probs], dim=1).reshape(bsz, 4 + self.model.num_classes, -1)


def load_openmmlab_coco_pretrained(model: RTMDetTiny, ckpt_path: Path) -> tuple[int, int]:
    """Load official Apache-2.0 OpenMMLab `rtmdet_tiny_coco.pth` weights cleanly without mmengine."""

    class _Dummy:
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, s):
            pass

    class _SafeUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith(("mmengine", "mmcv", "mmdet")):
                return _Dummy
            return super().find_class(module, name)

    pm = types.ModuleType("safe_pickle")
    pm.Unpickler = _SafeUnpickler  # type: ignore[attr-defined]
    pm.load = lambda f, **kw: _SafeUnpickler(f).load()  # type: ignore[attr-defined]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, pickle_module=pm)
    raw_sd = ckpt.get("state_dict", ckpt)
    own_sd = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    skipped = 0
    for k, v in raw_sd.items():
        if k in own_sd and own_sd[k].shape == v.shape:
            matched[k] = v
        else:
            skipped += 1
    model.load_state_dict(matched, strict=False)
    return len(matched), skipped
