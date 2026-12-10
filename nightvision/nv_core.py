"""nv_core.py - Night Vision INT8 maths, the same code on the PC and on the PYNQ-Z2 board.
(Python 3.6 / numpy 1.13 compatible: the board)

A model is a small graph of integer ops stored in one .npz (made by export/export_int8.py):
  focus    2x2 pixel blocks -> 12 channels (YOLOX stem)
  conv     k x k (1 or 3), stride 1 or 2, dense or depthwise; every multiply-add is one matrix product
           A (pixels x K, int8) x W (K x N, int8 in [-128, 119]) -> the TME.  Depthwise convs are packed
           8 channels at a time as a block-diagonal product, so they run on the TME too.
           then  z = (acc * M + 2^23) >> 24          pre-activation in units of 2^-10 (M per output channel)
                 y = act(z)                         SiLU / tanh by table, ReLU, identity (integers)
                 q = ((y * R + 2^23) >> 24) + zp    int8 output, one scale and zero point per channel
           or 'raw' (the detector's final outputs, kept as integers).
           Every tensor has a scale and zero point per channel (real = scale * (q - zp)); the input
           channel scales are folded into the next layer's INT8 weights, so the TME only sees int8 x int8.
  add      residual add with requant;   cat  channel concat (inputs share one scale);
  up2      nearest 2x upsample;         maxpool  k x k, stride 1 (YOLOX SPP).
mm(A, W) is the only place a product is computed: numpy here, the TME on the board.
"""
import json
import numpy as np

SHIFT = 24
HALF = 1 << (SHIFT - 1)
QF = 10               # pre-activations / activations as integers in units of 2^-10
SILU_L = 16 << QF     # SiLU table covers [-16, 16]; above: SiLU(x) = x, below: 0
TANH_L = 4 << QF      # tanh table covers [-4, 4]
COCO = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
        'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
        'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
        'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
        'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
        'scissors', 'teddy bear', 'hair drier', 'toothbrush']


def mm_numpy(A, W):
    """exact integer product (float64 holds every value here exactly: |acc| < 2^53) -> int64."""
    return np.dot(A.astype(np.float64), W.astype(np.float64)).astype(np.int64)


# ----------------------------------------------------------------------------- graph file
def load_graph(path):
    d = np.load(path)
    g = json.loads(str(d['graph']))
    arr = {k: d[k] for k in d.files if k != 'graph'}
    for i, n in enumerate(g['nodes']):
        for k in ('W', 'B', 'M', 'R', 'ZP', 'PV', 'Ma', 'Mb', 'C'):
            key = 'n%d_%s' % (i, k)
            if key in arr:
                n[k] = arr[key].astype(np.int64) if k != 'W' else arr[key]
        if n.get('dw'):                     # one weight matrix per group of 8 channels, made once and kept
            n['Wg'] = [np.ascontiguousarray(w) for w in n['W']]
    g['T_silu'] = arr['T_silu'].astype(np.int64); g['T_tanh'] = arr['T_tanh'].astype(np.int64)
    return g


def make_tables():
    """SiLU and tanh tables in units of 2^-QF (made once on the PC, stored in the model file)."""
    z = np.arange(-SILU_L, SILU_L + 1) / float(1 << QF)
    silu = np.round(z / (1.0 + np.exp(-z)) * (1 << QF)).astype(np.int32)
    z = np.arange(-TANH_L, TANH_L + 1) / float(1 << QF)
    tanh = np.round(np.tanh(z) * (1 << QF)).astype(np.int32)
    return silu, tanh


# ----------------------------------------------------------------------------- ops
def im2col(X, k, s, pv):
    """X: H x W x C int8 -> (Ho*Wo) x (k*k*C) int8, columns ordered (dy, dx, c); pv = pad value per channel."""
    H, W, C = X.shape
    if k == 1:
        if s != 1:
            X = X[::s, ::s]
        return X.reshape(-1, C), X.shape[0], X.shape[1]
    p = k // 2
    Xp = np.empty((H + 2 * p, W + 2 * p, C), dtype=X.dtype)
    Xp[...] = pv
    Xp[p:p + H, p:p + W] = X
    Ho = (H + 2 * p - k) // s + 1; Wo = (W + 2 * p - k) // s + 1
    parts = [Xp[dy:dy + s * (Ho - 1) + 1:s, dx:dx + s * (Wo - 1) + 1:s, :] for dy in range(k) for dx in range(k)]
    return np.stack(parts, axis=2).reshape(Ho * Wo, k * k * C), Ho, Wo


def conv(n, X, mm, g):
    k, s = n['k'], n['s']; pv = n['PV']
    if n['dw']:
        H, W, C = X.shape
        Wg = n['Wg']                                     # C/8 block-diagonal (9*8) x 8 weight matrices
        if C % 8:                                        # pad channels to a multiple of 8 (zero weights)
            X = np.concatenate([X, np.zeros((H, W, 8 - C % 8), dtype=X.dtype)], axis=2)
            pv = np.concatenate([pv, np.zeros(8 - C % 8, dtype=pv.dtype)])
            C = X.shape[2]
        outs = []
        for gi in range(C // 8):
            A, Ho, Wo = im2col(X[:, :, 8 * gi:8 * gi + 8], k, s, pv[8 * gi:8 * gi + 8])
            outs.append(mm(A, Wg[gi]))
        acc = np.concatenate(outs, axis=1)
    else:
        A, Ho, Wo = im2col(X, k, s, pv)
        acc = mm(A, n['W'])
    acc = acc[:, :n['cout']] + n['B']
    if n['act'] == 'raw':
        return acc.reshape(Ho, Wo, -1)
    z = (acc * n['M'] + HALF) >> SHIFT                   # pre-activation, units of 2^-QF
    act = n['act']
    if act == 'silu':
        y = np.where(z > SILU_L, z, g['T_silu'][np.clip(z, -SILU_L, SILU_L) + SILU_L])
    elif act == 'relu':
        y = np.maximum(z, 0)
    elif act == 'tanh':
        y = g['T_tanh'][np.clip(z, -TANH_L, TANH_L) + TANH_L]
    else:
        y = z
    q = ((y * n['R'] + HALF) >> SHIFT) + n['ZP']
    return np.clip(q, -128, 127).astype(np.int8).reshape(Ho, Wo, -1)


def requant(x, M):
    return (x.astype(np.int64) * M + HALF) >> SHIFT


def maxpool(X, k):
    p = k // 2
    Xp = np.pad(X, ((p, p), (p, p), (0, 0)), mode='constant', constant_values=-128)
    H, W = X.shape[:2]
    r = Xp[:, p:p + W].copy()                                   # separable: rows then columns
    for dx in range(k):
        np.maximum(r, Xp[:, dx:dx + W], out=r)
    out = r[p:p + H].copy()
    for dy in range(k):
        np.maximum(out, r[dy:dy + H], out=out)
    return out


def focus(X):
    return np.concatenate([X[::2, ::2], X[1::2, ::2], X[::2, 1::2], X[1::2, 1::2]], axis=2)


def run_graph(g, x, mm=mm_numpy, timer=None):
    """x: H x W x C int8 (the input tensor, already offset) -> dict of output tensors."""
    T = {g['input']: x}
    for i, n in enumerate(g['nodes']):
        op = n['op']
        if op == 'conv':
            y = conv(n, T[n['in'][0]], mm, g)
        elif op == 'focus':
            y = focus(T[n['in'][0]])
        elif op == 'add':
            a, b = T[n['in'][0]], T[n['in'][1]]
            y = np.clip((a.astype(np.int64) * n['Ma'] + b.astype(np.int64) * n['Mb'] + n['C'] + HALF) >> SHIFT,
                        -128, 127).astype(np.int8)
        elif op == 'cat':
            y = np.concatenate([T[t] for t in n['in']], axis=2)
        elif op == 'up2':
            y = T[n['in'][0]].repeat(2, axis=0).repeat(2, axis=1)
        elif op == 'maxpool':
            y = maxpool(T[n['in'][0]], n['k'])
        else:
            raise ValueError(op)
        T[n['out']] = y
        if timer is not None:
            timer(i, n)
    return {k: T[k] for k in g['outputs']}


# ----------------------------------------------------------------------------- Zero-DCE++ (brighten)
DCE_DOWN = 4          # the curve map is computed on a 1/4 size copy, then upsampled (as in Zero-DCE++)
Q = 15                # pixel values in Q15 during the curve


def box_down(img, f):
    """H x W x 3 uint8 -> (H/f) x (W/f) x 3, integer mean of f x f blocks (rounded)."""
    H, W = img.shape[:2]
    s = img.reshape(H // f, f, W // f, f, 3).astype(np.int64).sum(axis=(1, 3))
    return ((s + f * f // 2) // (f * f)).astype(np.int64)


def up_linear(r, f, axis):
    """integer linear upsampling by f along one axis (align_corners=False), weights in 1/(2f)."""
    n = r.shape[axis]
    pos = (2 * np.arange(n * f) + 1 - f)               # position * 2f relative to source centres
    fl = np.floor_divide(pos, 2 * f)
    i0 = np.clip(fl, 0, n - 1); i1 = np.clip(fl + 1, 0, n - 1)      # at the edges both are the same pixel
    w1 = pos - 2 * f * fl
    a = np.take(r, i0, axis=axis); b = np.take(r, i1, axis=axis)
    shp = [1] * r.ndim; shp[axis] = -1
    w1 = w1.reshape(shp); w0 = 2 * f - w1
    return a * w0 + b * w1                             # scaled by 2f


def dce_curve_input(img):
    """uint8 RGB (H, W multiples of 16) -> small int8 input of the curve network (pixel - 128)."""
    return (box_down(img, DCE_DOWN) - 128).astype(np.int8)


def dce_apply(img, r8, r_scale, n_iter=8):
    """img uint8 RGB H x W x 3; r8: (H/4) x (W/4) x 3 int8 curve map (r = r_scale[c] * r8) -> brightened uint8.
    x <- x + r (x^2 - x), 8 times, all in integers (Q15)."""
    f = DCE_DOWN
    r = up_linear(up_linear(r8.astype(np.int64), f, 0), f, 1)        # scaled by (2f)^2
    M = np.round((1 << SHIFT) * np.asarray(r_scale, dtype=np.float64) / (4.0 * f * f)).astype(np.int64)
    x = (img.astype(np.int64) * ((1 << Q) - 1) + 127) // 255              # Q15
    for _ in range(n_iter):
        t = ((x * x) >> Q) - x                                             # x^2 - x  (<= 0)
        x = np.clip(x + ((r * t * M + HALF) >> SHIFT), 0, (1 << Q) - 1)
    return ((x * 255 + (1 << (Q - 1))) >> Q).astype(np.uint8)


def dce_enhance(img, g, mm=mm_numpy):
    out = g['outputs'][0]
    r8 = run_graph(g, dce_curve_input(img), mm)[out]
    return dce_apply(img, r8, g['scale'][out][0]), r8


# ----------------------------------------------------------------------------- YOLOX-nano (detect)
YOLO_SIZE = 416


def letterbox(img_rgb, size=YOLO_SIZE):
    """uint8 RGB (h, w <= size) -> size x size BGR int8 input (pixel - 128), padded with 114 (YOLOX)."""
    h, w = img_rgb.shape[:2]
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:h, :w] = img_rgb[:, :, ::-1]
    return (canvas.astype(np.int16) - 128).astype(np.int8)


def yolo_decode(g, outs, conf=0.25, iou=0.45, max_det=100):
    """raw integer head maps -> boxes (x0, y0, x1, y1 in the 416 canvas), class id, score."""
    rows = []
    for name, s in zip(g['outputs'], (8, 16, 32)):
        o = outs[name].astype(np.float64) * g['out_scale'][name]          # per-channel scale
        h, w = o.shape[:2]
        gy, gx = np.mgrid[0:h, 0:w]
        xy = (o[..., :2] + np.stack([gx, gy], axis=-1)) * s
        wh = np.exp(np.clip(o[..., 2:4], -10, 10)) * s
        obj = 1.0 / (1.0 + np.exp(-o[..., 4:5])); cls = 1.0 / (1.0 + np.exp(-o[..., 5:]))
        rows.append(np.concatenate([xy - wh / 2, xy + wh / 2, obj * cls], axis=-1).reshape(-1, 84))
    r = np.concatenate(rows)
    c = r[:, 4:].argmax(axis=1); p = r[np.arange(len(r)), 4 + c]
    k = p >= conf
    b, c, p = r[k, :4], c[k], p[k]
    keep = nms(b, p, c, iou)[:max_det]
    return b[keep], c[keep], p[keep]


def nms(b, p, c, thr):
    """class-aware non-maximum suppression -> indices, best first."""
    order = np.argsort(-p); keep = []
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    while len(order):
        i = order[0]; keep.append(i)
        rest = order[1:]
        xx0 = np.maximum(b[i, 0], b[rest, 0]); yy0 = np.maximum(b[i, 1], b[rest, 1])
        xx1 = np.minimum(b[i, 2], b[rest, 2]); yy1 = np.minimum(b[i, 3], b[rest, 3])
        inter = np.maximum(0, xx1 - xx0) * np.maximum(0, yy1 - yy0)
        ov = inter / np.maximum(1e-9, area[i] + area[rest] - inter)
        order = rest[(ov <= thr) | (c[rest] != c[i])]
    return np.array(keep, dtype=np.int64)


def detect(img_rgb, g, mm=mm_numpy, conf=0.25):
    outs = run_graph(g, letterbox(img_rgb), mm)
    return yolo_decode(g, outs, conf), outs


# ----------------------------------------------------------------------------- words for the LLM
NUM = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']


def describe_objects(boxes, cls, score, w, h, min_score=0.35):
    """detections -> plain English for the LLM, e.g. 'two people on the left and a car in the middle'."""
    groups = {}
    for b, c, p in zip(boxes, cls, score):
        if p < min_score:
            continue
        cx = 0.5 * (b[0] + b[2]) / float(w)
        where = 'on the left' if cx < 0.36 else ('on the right' if cx > 0.64 else 'in the middle')
        groups.setdefault(COCO[int(c)], []).append(where)
    parts = []
    for name, wh in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        n = len(wh)
        count = ('a' if name[0] not in 'aeiou' else 'an') if n == 1 else (NUM[n] if n < len(NUM) else 'many')
        places = sorted(set(wh), key=['on the left', 'in the middle', 'on the right'].index)
        where = places[0] if len(places) == 1 else 'across the picture'
        parts.append('%s %s %s' % (count, name if n == 1 else plural(name), where))
    if len(parts) > 1:
        return ', '.join(parts[:-1]) + ' and ' + parts[-1]
    return parts[0] if parts else ''


def plural(name):
    special = {'person': 'people', 'bus': 'buses', 'couch': 'couches', 'knife': 'knives', 'mouse': 'mice',
               'skis': 'skis', 'scissors': 'scissors', 'sheep': 'sheep', 'wine glass': 'wine glasses',
               'bench': 'benches', 'sandwich': 'sandwiches', 'toothbrush': 'toothbrushes', 'hot dog': 'hot dogs'}
    return special.get(name, name + 's')


def llm_prompt(facts, style='describe'):
    """two prompt styles for SmolLM2-135M (it only gets the detector's object list, not the pixels):
    describe  - a short scene description: fluent, but a model this small often adds details that are not in the photo
    faithful  - rewrite one true sentence built from the detections: never adds anything, but plain"""
    if style == 'faithful':
        sent = 'In this night photo I can see %s.' % (facts or 'nothing clear')
        return 'Rewrite this sentence in better English. Do not add anything new.\n"%s"' % sent
    if not facts:
        return 'Describe a dark night scene where nothing clear can be seen, in two short sentences.'
    return 'Describe a night scene with %s, in two short sentences.' % facts


LLM_STYLES = ('describe', 'faithful')


def tidy(text, max_sentences=2):
    """the model's answer -> at most two sentences, without quotes or the end token."""
    t = text.replace('<|im_end|>', '').strip().strip('"').strip()
    out, cur = [], ''
    for ch in t:
        cur += ch
        if ch in '.!?':
            out.append(cur.strip()); cur = ''
            if len(out) == max_sentences:
                break
    if not out and cur.strip():
        out.append(cur.strip())
    return ' '.join(out)
