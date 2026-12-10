"""The two pretrained models in plain PyTorch (PC only): Zero-DCE++ and YOLOX-nano.
Written from the published architectures so the original checkpoints load as they are:
  Zero-DCE++  https://github.com/Li-Chongyi/Zero-DCE_extension  (Epoch99.pth)
  YOLOX-nano  https://github.com/Megvii-BaseDetection/YOLOX     (yolox_nano.pth, Apache-2.0)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- Zero-DCE++
class CSDN(nn.Module):
    """depthwise 3x3 (with bias) followed by pointwise 1x1 (with bias), no activation in between."""
    def __init__(self, cin, cout):
        super().__init__()
        self.depth_conv = nn.Conv2d(cin, cin, 3, 1, 1, groups=cin)
        self.point_conv = nn.Conv2d(cin, cout, 1)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class ZeroDCEpp(nn.Module):
    def __init__(self):
        super().__init__()
        f = 32
        self.e_conv1 = CSDN(3, f); self.e_conv2 = CSDN(f, f); self.e_conv3 = CSDN(f, f); self.e_conv4 = CSDN(f, f)
        self.e_conv5 = CSDN(2 * f, f); self.e_conv6 = CSDN(2 * f, f); self.e_conv7 = CSDN(2 * f, 3)

    def curve(self, x):
        """x: N x 3 x h x w in [0, 1] (the small copy) -> curve map r in [-1, 1]."""
        r = F.relu
        x1 = r(self.e_conv1(x)); x2 = r(self.e_conv2(x1)); x3 = r(self.e_conv3(x2)); x4 = r(self.e_conv4(x3))
        x5 = r(self.e_conv5(torch.cat([x3, x4], 1))); x6 = r(self.e_conv6(torch.cat([x2, x5], 1)))
        return torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))

    @staticmethod
    def enhance(x, r, n=8):
        for _ in range(n):
            x = x + r * (x * x - x)
        return x


# ----------------------------------------------------------------------------- YOLOX-nano
class BaseConv(nn.Module):
    def __init__(self, cin, cout, k, s, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, (k - 1) // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=1e-3, momentum=0.03)

    def forward(self, x):
        return F.silu(self.bn(self.conv(x)))


class DWConv(nn.Module):
    def __init__(self, cin, cout, k, s):
        super().__init__()
        self.dconv = BaseConv(cin, cin, k, s, groups=cin)
        self.pconv = BaseConv(cin, cout, 1, 1)

    def forward(self, x):
        return self.pconv(self.dconv(x))


class Bottleneck(nn.Module):
    def __init__(self, c, shortcut):
        super().__init__()
        self.conv1 = BaseConv(c, c, 1, 1); self.conv2 = DWConv(c, c, 3, 1); self.add = shortcut

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return y + x if self.add else y


class CSP(nn.Module):
    def __init__(self, cin, cout, n, shortcut=True):
        super().__init__()
        h = cout // 2
        self.conv1 = BaseConv(cin, h, 1, 1); self.conv2 = BaseConv(cin, h, 1, 1); self.conv3 = BaseConv(2 * h, cout, 1, 1)
        self.m = nn.Sequential(*[Bottleneck(h, shortcut) for _ in range(n)])

    def forward(self, x):
        return self.conv3(torch.cat([self.m(self.conv1(x)), self.conv2(x)], 1))


class SPP(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        h = cin // 2
        self.conv1 = BaseConv(cin, h, 1, 1); self.conv2 = BaseConv(4 * h, cout, 1, 1)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat([x] + [F.max_pool2d(x, k, 1, k // 2) for k in (5, 9, 13)], 1))


class Focus(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = BaseConv(12, 16, 3, 1)

    def forward(self, x):
        return self.conv(torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1))


class Darknet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = Focus()
        self.dark2 = nn.Sequential(DWConv(16, 32, 3, 2), CSP(32, 32, 1))
        self.dark3 = nn.Sequential(DWConv(32, 64, 3, 2), CSP(64, 64, 3))
        self.dark4 = nn.Sequential(DWConv(64, 128, 3, 2), CSP(128, 128, 3))
        self.dark5 = nn.Sequential(DWConv(128, 256, 3, 2), SPP(256, 256), CSP(256, 256, 1, False))


class PAFPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Darknet()
        self.lateral_conv0 = BaseConv(256, 128, 1, 1); self.C3_p4 = CSP(256, 128, 1, False)
        self.reduce_conv1 = BaseConv(128, 64, 1, 1); self.C3_p3 = CSP(128, 64, 1, False)
        self.bu_conv2 = DWConv(64, 64, 3, 2); self.C3_n3 = CSP(128, 128, 1, False)
        self.bu_conv1 = DWConv(128, 128, 3, 2); self.C3_n4 = CSP(256, 256, 1, False)

    def forward(self, x):
        b = self.backbone
        x = b.stem(x); x = b.dark2(x); x2 = b.dark3(x); x1 = b.dark4(x2); x0 = b.dark5(x1)
        up = lambda t: F.interpolate(t, scale_factor=2, mode='nearest')
        fpn0 = self.lateral_conv0(x0)
        f0 = self.C3_p4(torch.cat([up(fpn0), x1], 1))
        fpn1 = self.reduce_conv1(f0)
        p2 = self.C3_p3(torch.cat([up(fpn1), x2], 1))
        p1 = self.C3_n3(torch.cat([self.bu_conv2(p2), fpn1], 1))
        p0 = self.C3_n4(torch.cat([self.bu_conv1(p1), fpn0], 1))
        return p2, p1, p0


class Head(nn.Module):
    def __init__(self, nc=80):
        super().__init__()
        ins = (64, 128, 256)
        self.stems = nn.ModuleList([BaseConv(c, 64, 1, 1) for c in ins])
        self.cls_convs = nn.ModuleList([nn.Sequential(DWConv(64, 64, 3, 1), DWConv(64, 64, 3, 1)) for _ in ins])
        self.reg_convs = nn.ModuleList([nn.Sequential(DWConv(64, 64, 3, 1), DWConv(64, 64, 3, 1)) for _ in ins])
        self.cls_preds = nn.ModuleList([nn.Conv2d(64, nc, 1) for _ in ins])
        self.reg_preds = nn.ModuleList([nn.Conv2d(64, 4, 1) for _ in ins])
        self.obj_preds = nn.ModuleList([nn.Conv2d(64, 1, 1) for _ in ins])

    def forward(self, feats):
        outs = []
        for k, x in enumerate(feats):
            x = self.stems[k](x)
            c = self.cls_convs[k](x); r = self.reg_convs[k](x)
            outs.append(torch.cat([self.reg_preds[k](r), self.obj_preds[k](r), self.cls_preds[k](c)], 1))
        return outs                       # raw: 4 box, 1 objectness logit, 80 class logits


class YOLOXnano(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = PAFPN(); self.head = Head()

    def forward(self, x):
        """x: N x 3 x H x W, BGR 0..255 (YOLOX >= 0.2 preprocessing) -> raw head maps for strides 8, 16, 32."""
        return self.head(self.backbone(x))


def load_yolox(path):
    m = YOLOXnano()
    sd = torch.load(path, map_location='cpu', weights_only=False)['model']
    m.load_state_dict(sd, strict=True)
    return m.eval()


def load_dce(path):
    m = ZeroDCEpp()
    m.load_state_dict(torch.load(path, map_location='cpu', weights_only=False), strict=True)
    return m.eval()
