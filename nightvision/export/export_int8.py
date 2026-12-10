"""Convert the two pretrained models to Fulcrum INT8 graphs (PC only, no training: post-training quantization).

    python export_int8.py            -> nightvision/models/dce_int8.npz, yolox_nano_int8.npz, export_report.json

1. build each model as a graph of ops (the same ops nv_core.py runs), weights in float, BatchNorm folded in
2. run the float graph on calibration photos (ExDark *training* split: dark + brightened), check it equals PyTorch
3. pick one scale per tensor (99.99th percentile), per-channel weight scales, INT8 weights in [-119, 119]
4. save; then compare float vs INT8 detections on held-out photos
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
NV = os.path.dirname(HERE); ROOT = os.path.dirname(NV)
sys.path.insert(0, HERE); sys.path.insert(0, NV)
import float_models as fm          # noqa: E402
import nv_core as nc               # noqa: E402

DATA = os.environ.get('FULCRUM_NV_DATA', os.path.join(ROOT, 'data', 'nightvision'))
OUT = os.path.join(NV, 'models')
WMAX = 119                       # TME weight range is [-128, 119]


# ----------------------------------------------------------------------------- graph builder (float)
class Builder:
    def __init__(self, inp, in_scale, in_zp):
        self.nodes = []; self.n = 0; self.input = inp
        self.fixed = {inp: (in_scale, in_zp)}          # tensors whose scale is fixed (the input)
        self.sym = set()                               # tensors that must have zero point 0

    def t(self):
        self.n += 1
        return 't%d' % self.n

    def add_node(self, **kw):
        kw['out'] = self.t(); self.nodes.append(kw)
        return kw['out']

    def conv(self, x, w, b, k, s, act, dw=False, pv=0):
        """w: torch weight (cout, cin/groups, k, k) float, b: (cout,) float."""
        return self.add_node(op='conv', **{'in': [x]}, k=k, s=s, act=act, dw=dw, pv=pv,
                             wf=w.detach().double().numpy(), bf=b.detach().double().numpy(), cout=int(w.shape[0]))

    def basic(self, m, x, s=None, dw=False, act='silu'):
        """YOLOX BaseConv (conv + BN + SiLU) with BN folded."""
        c, bn = m.conv, m.bn
        g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w = c.weight * g.view(-1, 1, 1, 1); b = bn.bias - bn.running_mean * g
        return self.conv(x, w, b, c.kernel_size[0], c.stride[0] if s is None else s, act, dw=dw)

    def op(self, op, ins, **kw):
        return self.add_node(op=op, **{'in': list(ins)}, **kw)


def build_yolox(m):
    B = Builder('img', 1.0, -128)                      # input: BGR pixel - 128, real value = pixel
    b = m.backbone.backbone
    x = B.op('focus', ['img'])
    B.fixed[x] = (1.0, -128)
    st = b.stem.conv
    c, bn = st.conv, st.bn
    gm = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    x = B.conv(x, c.weight * gm.view(-1, 1, 1, 1), bn.bias - bn.running_mean * gm, 3, 1, 'silu', pv=-128)

    def dwconv(mod, x):
        x = B.basic(mod.dconv, x, dw=True)
        return B.basic(mod.pconv, x)

    def csp(mod, x):
        a = B.basic(mod.conv1, x)
        for bt in mod.m:
            y = dwconv(bt.conv2, B.basic(bt.conv1, a))
            a = B.op('add', [y, a]) if bt.add else y
        return B.basic(mod.conv3, B.op('cat', [a, B.basic(mod.conv2, x)]))

    x = csp(b.dark2[1], dwconv(b.dark2[0], x))
    x2 = csp(b.dark3[1], dwconv(b.dark3[0], x))
    x1 = csp(b.dark4[1], dwconv(b.dark4[0], x2))
    y = dwconv(b.dark5[0], x1)
    spp = b.dark5[1]
    y = B.basic(spp.conv1, y)
    y = B.basic(spp.conv2, B.op('cat', [y] + [B.op('maxpool', [y], k=k) for k in (5, 9, 13)]))
    x0 = csp(b.dark5[2], y)
    p = m.backbone
    fpn0 = B.basic(p.lateral_conv0, x0)
    f0 = csp(p.C3_p4, B.op('cat', [B.op('up2', [fpn0]), x1]))
    fpn1 = B.basic(p.reduce_conv1, f0)
    p2 = csp(p.C3_p3, B.op('cat', [B.op('up2', [fpn1]), x2]))
    p1 = csp(p.C3_n3, B.op('cat', [dwconv(p.bu_conv2, p2), fpn1]))
    p0 = csp(p.C3_n4, B.op('cat', [dwconv(p.bu_conv1, p1), fpn0]))
    h = m.head; outs = []
    for k, f in enumerate((p2, p1, p0)):
        s = B.basic(h.stems[k], f)
        cf = dwconv(h.cls_convs[k][1], dwconv(h.cls_convs[k][0], s))
        rf = dwconv(h.reg_convs[k][1], dwconv(h.reg_convs[k][0], s))
        wr = torch.cat([h.reg_preds[k].weight, h.obj_preds[k].weight]); br = torch.cat([h.reg_preds[k].bias, h.obj_preds[k].bias])
        r = B.conv(rf, wr, br, 1, 1, 'raw')
        c = B.conv(cf, h.cls_preds[k].weight, h.cls_preds[k].bias, 1, 1, 'raw')
        outs.append((r, c))
    return B, outs


def build_dce(m):
    B = Builder('img', 1 / 255.0, -128)                # input: RGB pixel - 128, real value = pixel / 255

    def csdn(mod, x, act, pv=0):
        y = B.conv(x, mod.depth_conv.weight, mod.depth_conv.bias, 3, 1, 'id', dw=True, pv=pv)
        return B.conv(y, mod.point_conv.weight, mod.point_conv.bias, 1, 1, act)
    x1 = csdn(m.e_conv1, 'img', 'relu', pv=-128)
    x2 = csdn(m.e_conv2, x1, 'relu'); x3 = csdn(m.e_conv3, x2, 'relu'); x4 = csdn(m.e_conv4, x3, 'relu')
    x5 = csdn(m.e_conv5, B.op('cat', [x3, x4]), 'relu')
    x6 = csdn(m.e_conv6, B.op('cat', [x2, x5]), 'relu')
    r = csdn(m.e_conv7, B.op('cat', [x1, x6]), 'tanh')
    B.sym.add(r)                                       # curve map: r = scale * q (zero point 0)
    return B, [r]


ACT = {'silu': lambda z: z / (1 + np.exp(-z)), 'relu': lambda z: np.maximum(z, 0), 'tanh': np.tanh, 'id': lambda z: z}


# ----------------------------------------------------------------------------- float execution of the graph
def fcols(X, k, s, pv):
    H, W, C = X.shape
    if k == 1:
        X = X[::s, ::s]
        return X.reshape(-1, C), X.shape[0], X.shape[1]
    p = k // 2
    Xp = np.pad(X, ((p, p), (p, p), (0, 0)), mode='constant', constant_values=pv)
    Ho = (H + 2 * p - k) // s + 1; Wo = (W + 2 * p - k) // s + 1
    parts = [Xp[dy:dy + s * (Ho - 1) + 1:s, dx:dx + s * (Wo - 1) + 1:s, :] for dy in range(k) for dx in range(k)]
    return np.stack(parts, axis=2).reshape(Ho * Wo, k * k, C), Ho, Wo     # P x k*k x C


def run_float(B, x, stats=None, pct=(0.01, 99.99)):
    """x: float H x W x C real values. If stats is a dict: per-channel 0.01 / 99.99 percentiles of every conv/add output."""
    T = {B.input: x}
    for n in B.nodes:
        op = n['op']; X = T[n['in'][0]] if n['in'] else None
        if op == 'conv':
            pv = 0.0
            P, Ho, Wo = fcols(X, n['k'], n['s'], pv)
            if n['k'] == 1:
                P = P[:, None, :]
            w = n['wf']                                        # cout x cin/g x k x k
            if n['dw']:
                z = np.einsum('ptc,ct->pc', P.reshape(P.shape[0], -1, P.shape[-1]), w.reshape(w.shape[0], -1))
            else:
                z = P.reshape(P.shape[0], -1).dot(w.transpose(2, 3, 1, 0).reshape(-1, w.shape[0]))
            z = z + n['bf']
            y = z if n['act'] == 'raw' else ACT[n['act']](z)
            y = y.reshape(Ho, Wo, -1)
        elif op == 'focus':
            y = np.concatenate([X[::2, ::2], X[1::2, ::2], X[::2, 1::2], X[1::2, 1::2]], axis=2)
        elif op == 'add':
            y = X + T[n['in'][1]]
        elif op == 'cat':
            y = np.concatenate([T[t] for t in n['in']], axis=2)
        elif op == 'up2':
            y = X.repeat(2, 0).repeat(2, 1)
        elif op == 'maxpool':
            y = torch.from_numpy(X.transpose(2, 0, 1))[None]
            y = F.max_pool2d(y, n['k'], 1, n['k'] // 2)[0].numpy().transpose(1, 2, 0)
        T[n['out']] = y
        if stats is not None and op in ('conv', 'add') and n.get('act') != 'raw':
            v = y.reshape(-1, y.shape[-1])
            stats.setdefault(n['out'], []).append(np.percentile(v, list(pct), axis=0))   # 2 x C
    return T


DCE_PCT = tuple(float(v) for v in os.environ.get('DCE_PCT', '0,100').split(','))
QF = nc.QF                       # pre-activations are integers in units of 2^-QF


def channel_params(st, symmetric=False):
    """per-channel (scale, zero point) from the calibration percentiles: real = scale * (q - zp), q in [-128, 127]."""
    p = np.array(st)                                   # images x 2 x C
    lo = np.minimum(p[:, 0].min(axis=0), 0.0); hi = np.maximum(p[:, 1].max(axis=0), 0.0)
    if symmetric:
        m = np.maximum(-lo, hi); lo, hi = -m, m
    rng = np.maximum(hi - lo, 1e-3)
    s_ = rng / 255.0
    zp = np.clip(np.round(-128 - lo / s_), -128, 127).astype(np.int64)
    if symmetric:
        zp[:] = 0
    return s_, zp


def assign_qparams(B, stats):
    """(scale, zero point) vectors, one value per channel, for every tensor.
    conv / add outputs are calibrated; focus / cat / up2 / maxpool pass the channel parameters through."""
    qp = {}
    for t, (s_, z) in B.fixed.items():
        qp[t] = (np.atleast_1d(np.array(s_, dtype=np.float64)), np.atleast_1d(np.array(z, dtype=np.int64)))
    for n in B.nodes:
        o = n['out']
        if n['op'] in ('conv', 'add'):
            if n.get('act') == 'raw':
                continue
            qp[o] = channel_params(stats[o], symmetric=o in B.sym)
        elif n['op'] == 'focus':
            s_, z = qp[n['in'][0]]
            qp[o] = (np.tile(s_ * np.ones(3), 4), np.tile(z * np.ones(3, dtype=np.int64), 4))
        elif n['op'] == 'cat':
            qp[o] = (np.concatenate([qp[t][0] for t in n['in']]), np.concatenate([qp[t][1] for t in n['in']]))
        else:                                          # up2, maxpool
            qp[o] = qp[n['in'][0]]
    return qp


def expand(v, c):
    v = np.asarray(v)
    return np.full(c, v.item()) if v.size == 1 else v


def quantize(B, stats, outs_raw):
    qp = assign_qparams(B, stats)
    nodes, arrays, out_scale = [], {}, {}
    S = 1 << nc.SHIFT
    for i, n in enumerate(B.nodes):
        q = {k: v for k, v in n.items() if k not in ('wf', 'bf')}
        if n['op'] == 'conv':
            x = n['in'][0]; w = n['wf']; cout = w.shape[0]
            cin = w.shape[0] if n['dw'] else w.shape[1]
            sx = expand(qp[x][0], cin); zx = expand(qp[x][1], cin).astype(np.int64)
            # fold the input channel scales into the weights: real input = sx * (q - zx)
            wf = w * (sx.reshape(-1, 1, 1, 1) if n['dw'] else sx.reshape(1, -1, 1, 1))
            wmax = np.abs(wf).reshape(cout, -1).max(axis=1)
            sw = np.maximum(wmax, 1e-2 * max(wmax.max(), 1e-12)) / WMAX       # per output channel
            wq = np.clip(np.round(wf / sw[:, None, None, None]), -WMAX, WMAX).astype(np.int64)
            bq = np.round(n['bf'] / sw).astype(np.int64)
            if n['dw']:
                taps = wq.reshape(cout, -1)                          # C x 9
                k2 = taps.shape[1]; G = -(-cout // 8)
                Wm = np.zeros((G, k2 * 8, 8), dtype=np.int64)      # block-diagonal, 8 channels per product
                for c in range(cout):
                    g, j = divmod(c, 8)
                    Wm[g, np.arange(k2) * 8 + j, j] = taps[c]
                bq = bq - zx * taps.sum(axis=1)                    # input zero points folded into the bias
            else:
                Wm = wq.transpose(2, 3, 1, 0).reshape(-1, cout)     # (dy, dx, c) x cout
                bq = bq - np.tile(zx, n['k'] * n['k']).dot(Wm)
                Np = -(-cout // 8) * 8
                if Np != cout:
                    Wm = np.concatenate([Wm, np.zeros((Wm.shape[0], Np - cout), dtype=np.int64)], axis=1)
            arrays['n%d_W' % i] = Wm.astype(np.int8); arrays['n%d_B' % i] = bq
            arrays['n%d_PV' % i] = np.clip(zx, -128, 127).astype(np.int8)       # padding = real zero
            if n['act'] == 'raw':
                out_scale[n['out']] = sw.tolist()
            else:
                so, zo = qp[n['out']]
                so = np.maximum(so, 1e-5)
                M = np.round(sw * (1 << QF) * S).astype(np.int64)                # acc -> pre-activation in 2^-QF
                R = np.round(S / ((1 << QF) * so)).astype(np.int64)              # activation -> output int8
                assert M.max() < (1 << 31) and R.max() < (1 << 31), (i, M.max(), R.max())
                arrays['n%d_M' % i] = M; arrays['n%d_R' % i] = R; arrays['n%d_ZP' % i] = zo.astype(np.int64)
        elif n['op'] == 'add':
            a, b, o = n['in'][0], n['in'][1], n['out']
            (sa, za), (sb, zb), (so, zo) = qp[a], qp[b], qp[o]
            arrays['n%d_Ma' % i] = np.round(sa / so * S).astype(np.int64)
            arrays['n%d_Mb' % i] = np.round(sb / so * S).astype(np.int64)
            arrays['n%d_C' % i] = np.round(S * (zo - (za * sa + zb * sb) / so)).astype(np.int64)
        nodes.append(q)
    scales = {t: [np.asarray(v[0]).tolist(), np.asarray(v[1]).tolist()] for t, v in qp.items()}
    return nodes, arrays, out_scale, scales, 0


# ----------------------------------------------------------------------------- data
def exdark_split(split):
    """ExDark imageclasslist: split 1 = train, 2 = val, 3 = test -> list of (path, class folder)."""
    names = ['Bicycle', 'Boat', 'Bottle', 'Bus', 'Car', 'Cat', 'Chair', 'Cup', 'Dog', 'Motorbike', 'People', 'Table']
    out = []
    for line in open(os.path.join(DATA, 'imageclasslist.txt')).read().splitlines()[1:]:
        p = line.split()
        if len(p) == 5 and int(p[4]) == split:
            cls = names[int(p[1]) - 1]
            f = os.path.join(DATA, 'ExDark', cls, p[0])
            if not os.path.exists(f):                          # a few files differ in extension case
                alt = [g for g in os.listdir(os.path.join(DATA, 'ExDark', cls)) if g.lower() == p[0].lower()]
                if not alt:
                    continue
                f = os.path.join(DATA, 'ExDark', cls, alt[0])
            out.append((f, cls))
    return out


def load_fit(path, size=416):
    """photo -> RGB uint8 resized to fit size x size, both sides a multiple of 16 (what the board gets)."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    w, h = im.size; r = size / float(max(w, h))
    nw = max(16, int(round(w * r / 16.0)) * 16); nh = max(16, int(round(h * r / 16.0)) * 16)
    nw = min(nw, size); nh = min(nh, size)
    return np.asarray(im.resize((nw, nh), Image.BICUBIC)), (w, h)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    dce_t = fm.load_dce(os.path.join(DATA, 'zero_dce_pp_Epoch99.pth'))
    yolo_t = fm.load_yolox(os.path.join(DATA, 'yolox_nano.pth'))
    Bd, dce_outs = build_dce(dce_t); By, y_outs = build_yolox(yolo_t)
    rs = np.random.RandomState(0)
    train = exdark_split(1); pick = [train[i] for i in rs.choice(len(train), 96, replace=False)]
    rep = {}

    # --- Zero-DCE++: float graph == PyTorch, then calibrate
    st = {}; err = 0.0; enh = []
    for f, _ in pick:
        img, _ = load_fit(f)
        small = nc.box_down(img, nc.DCE_DOWN).astype(np.float64) / 255.0
        T = run_float(Bd, small, st, pct=DCE_PCT)
        with torch.no_grad():
            ref = dce_t.curve(torch.from_numpy(small.transpose(2, 0, 1))[None].float())[0].numpy().transpose(1, 2, 0)
        err = max(err, float(np.abs(T[dce_outs[0]] - ref).max()))
        r = T[dce_outs[0]]
        rup = F.interpolate(torch.from_numpy(r.transpose(2, 0, 1))[None], scale_factor=nc.DCE_DOWN, mode='bilinear')[0].numpy().transpose(1, 2, 0)
        enh.append(np.clip(fm.ZeroDCEpp.enhance(img / 255.0, rup) * 255, 0, 255).round().astype(np.uint8))
    print('Zero-DCE++ float graph vs PyTorch: max |diff| %.2e' % err)
    rep['dce_float_graph_vs_torch'] = err
    nodes, arrays, _, sc, worst = quantize(Bd, st, [])
    save(os.path.join(OUT, 'dce_int8.npz'), {'nodes': nodes, 'input': 'img', 'outputs': dce_outs, 'scale': sc, 'model': 'Zero-DCE++ (Li et al., TPAMI 2021)'}, arrays)

    # --- YOLOX-nano: calibrate on dark + brightened photos
    st = {}; err = 0.0
    for j, (f, _) in enumerate(pick):
        for img in (load_fit(f)[0], enh[j]):
            canvas = np.full((416, 416, 3), 114, np.uint8); canvas[:img.shape[0], :img.shape[1]] = img[:, :, ::-1]
            T = run_float(By, canvas.astype(np.float64), st)
            if j < 4:
                with torch.no_grad():
                    ref = yolo_t(torch.from_numpy(canvas.transpose(2, 0, 1).copy())[None].float())
                for (r, c), o in zip(y_outs, ref):
                    o = o[0].numpy().transpose(1, 2, 0)
                    err = max(err, float(np.abs(np.concatenate([T[r], T[c]], 2) - o).max()))
    print('YOLOX-nano float graph vs PyTorch: max |diff| %.2e' % err)
    rep['yolox_float_graph_vs_torch'] = err
    nodes, arrays, osc, sc, worst = quantize(By, st, y_outs)
    # merge each level's reg/obj and cls raw outputs into one 85-channel map (nv_core decodes that)
    g = {'nodes': nodes, 'input': 'img', 'outputs': [], 'out_scale': {}, 'scale': sc, 'model': 'YOLOX-nano (Megvii, Apache-2.0), COCO 80 classes'}
    for k, (r, c) in enumerate(y_outs):
        name = 'head%d' % k
        g['nodes'].append({'op': 'cat', 'in': [r, c], 'out': name})
        g['outputs'].append(name); g['out_scale'][name] = osc[r][:5] + osc[c]
    save(os.path.join(OUT, 'yolox_nano_int8.npz'), g, arrays)
    rep['export_seconds'] = time.time() - t0
    json.dump(rep, open(os.path.join(OUT, 'export_report.json'), 'w'), indent=1)
    print('saved to', OUT, '(%.0f s)' % (time.time() - t0))


def save(path, g, arrays):
    arrays = dict(arrays); arrays['T_silu'], arrays['T_tanh'] = nc.make_tables()
    np.savez_compressed(path, graph=np.array(json.dumps(g)), **arrays)
    print('  %s: %d ops, %d conv, %.1f kB' % (os.path.basename(path), len(g['nodes']),
          sum(n['op'] == 'conv' for n in g['nodes']), os.path.getsize(path) / 1e3))


if __name__ == '__main__':
    main()
