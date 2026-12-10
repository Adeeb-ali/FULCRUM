"""Does cleaning help the AI see in the dark?  ExDark test split, INT8 models (the exact FPGA maths, numpy on the PC).

    python exdark_map.py [--limit N] [--workers 10]

Three ways to look at each dark test photo:
    dark            dark photo                         -> YOLOX-nano
    bright          Zero-DCE++ brightened              -> YOLOX-nano
    bright+clean    brightened, then Fulcrum denoiser  -> YOLOX-nano
Score: mAP@0.5 over ExDark's 12 object classes (VOC-style AP per class, all-point interpolation),
using the ExDark ground-truth boxes. Writes results/exdark_map.json and a text table.
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); NV = os.path.dirname(HERE); ROOT = os.path.dirname(NV)
sys.path.insert(0, NV); sys.path.insert(0, os.path.join(NV, 'export')); sys.path.insert(0, os.path.join(ROOT, 'cleaner'))
import nv_core as nc                         # noqa: E402
import core as cc                            # noqa: E402   (the Fulcrum picture cleaner)
from export_int8 import exdark_split, load_fit, DATA   # noqa: E402

CLASSES = ['Bicycle', 'Boat', 'Bottle', 'Bus', 'Car', 'Cat', 'Chair', 'Cup', 'Dog', 'Motorbike', 'People', 'Table']
TO_COCO = {'Bicycle': 1, 'Boat': 8, 'Bottle': 39, 'Bus': 5, 'Car': 2, 'Cat': 15, 'Chair': 56, 'Cup': 41,
           'Dog': 16, 'Motorbike': 3, 'People': 0, 'Table': 60}
COCO_TO = {v: k for k, v in TO_COCO.items()}
VARIANTS = ['dark', 'bright', 'bright+clean']
CACHE = os.path.join(DATA, 'cache_map')
G = {}


def ground_truth(path, cls):
    f = os.path.join(DATA, 'ExDark_Annno', cls, os.path.basename(path) + '.txt')
    if not os.path.exists(f):
        alt = [g for g in os.listdir(os.path.dirname(f)) if g.lower() == os.path.basename(f).lower()]
        f = os.path.join(os.path.dirname(f), alt[0])
    boxes = []
    for line in open(f).read().splitlines()[1:]:
        p = line.split()
        if len(p) >= 5 and p[0] in TO_COCO:
            l, t, w, h = map(float, p[1:5])
            boxes.append((p[0], l, t, l + w, t + h))
    return boxes


def clean_rgb(img, m):
    ycc = cc.rgb_to_ycc(img)
    out = np.stack([cc.image_clean_plane(ycc[i], m) for i in range(3)])
    return cc.ycc_to_rgb(out)


FLOAT = '--float' in sys.argv


def init():
    if FLOAT:
        import torch, float_models as fm
        torch.set_num_threads(1)
        G['fdce'] = fm.load_dce(os.path.join(DATA, 'zero_dce_pp_Epoch99.pth')); G['fyolo'] = fm.load_yolox(os.path.join(DATA, 'yolox_nano.pth'))
        return
    G['dce'] = nc.load_graph(os.path.join(NV, 'models', 'dce_int8.npz'))
    G['yolo'] = nc.load_graph(os.path.join(NV, 'models', 'yolox_nano_int8.npz'))
    G['clean'] = cc.load_model(os.path.join(ROOT, 'models', 'video_int8.npz'))


def float_views(img):
    import torch, torch.nn.functional as F
    from check_int8 import float_detect
    x = torch.from_numpy(img.transpose(2, 0, 1).copy())[None].float() / 255
    with torch.no_grad():
        r = G['fdce'].curve(torch.from_numpy(nc.box_down(img, 4).transpose(2, 0, 1).astype(np.float32))[None] / 255)
        e = G['fdce'].enhance(x, F.interpolate(r, scale_factor=4, mode='bilinear'))
    bright = (e[0].numpy().transpose(1, 2, 0) * 255).clip(0, 255).round().astype(np.uint8)
    return {'dark': float_detect(G['fyolo'], img, 0.01), 'bright': float_detect(G['fyolo'], bright, 0.01)}  # same threshold as INT8


def work(item):
    path, cls = item
    key = os.path.join(CACHE + ('_float' if FLOAT else ''), '%s_%s.npz' % (cls, os.path.basename(path)))
    if os.path.exists(key):
        return key
    img, (w0, h0) = load_fit(path)
    sx, sy = w0 / float(img.shape[1]), h0 / float(img.shape[0])
    if FLOAT:
        out = {}
        for v, (b, c, p) in float_views(img).items():
            keep = np.array([int(ci) in COCO_TO for ci in c], dtype=bool)
            out[v + '_b'] = b[keep] * np.array([sx, sy, sx, sy]); out[v + '_c'] = c[keep]; out[v + '_p'] = p[keep]
        np.savez(key, **out)
        return key
    bright, _ = nc.dce_enhance(img, G['dce'])
    views = {'dark': img, 'bright': bright, 'bright+clean': clean_rgb(bright, G['clean'])}
    out = {}
    for v, im in views.items():
        (b, c, p), _ = nc.detect(im, G['yolo'], conf=0.01)
        keep = np.array([int(ci) in COCO_TO for ci in c], dtype=bool)
        b = b[keep] * np.array([sx, sy, sx, sy]); out[v + '_b'] = b; out[v + '_c'] = c[keep]; out[v + '_p'] = p[keep]
    np.savez(key, **out)
    return key


def voc_ap(rec, prec):
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def iou_many(b, gts):
    x0 = np.maximum(b[0], gts[:, 0]); y0 = np.maximum(b[1], gts[:, 1])
    x1 = np.minimum(b[2], gts[:, 2]); y1 = np.minimum(b[3], gts[:, 3])
    inter = np.maximum(0, x1 - x0) * np.maximum(0, y1 - y0)
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (gts[:, 2] - gts[:, 0]) * (gts[:, 3] - gts[:, 1]) - inter)


def score(items, keys, variant):
    aps = {}
    for cname in CLASSES:
        gt = {}; npos = 0; dets = []
        for i, ((path, cls), key) in enumerate(zip(items, keys)):
            g = np.array([b[1:] for b in ground_truth(path, cls) if b[0] == cname]).reshape(-1, 4)
            gt[i] = [g, np.zeros(len(g), dtype=bool)]; npos += len(g)
            d = np.load(key)
            k = d[variant + '_c'] == TO_COCO[cname]
            for b, p in zip(d[variant + '_b'][k], d[variant + '_p'][k]):
                dets.append((p, i, b))
        if npos == 0:
            continue
        dets.sort(key=lambda t: -t[0])
        tp = np.zeros(len(dets)); fp = np.zeros(len(dets))
        for j, (p, i, b) in enumerate(dets):
            g, used = gt[i]
            if len(g):
                ov = iou_many(b, g); m = int(np.argmax(ov))
                if ov[m] >= 0.5 and not used[m]:
                    tp[j] = 1; used[m] = True
                    continue
            fp[j] = 1
        tp = np.cumsum(tp); fp = np.cumsum(fp)
        aps[cname] = voc_ap(tp / npos, tp / np.maximum(tp + fp, 1e-9))
    return aps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--float', action='store_true', help='original float models (PyTorch) instead of INT8')
    a = ap.parse_args()
    global VARIANTS
    if a.float:
        VARIANTS = ['dark', 'bright']
    os.makedirs(CACHE + ('_float' if a.float else ''), exist_ok=True)
    items = exdark_split(3)
    if a.limit:
        items = [items[i] for i in np.random.RandomState(3).choice(len(items), a.limit, replace=False)]
    t0 = time.time()
    with Pool(a.workers, initializer=init) as pool:
        keys = []
        for j, k in enumerate(pool.imap(work, items, chunksize=4)):
            keys.append(k)
            if (j + 1) % 200 == 0:
                print('  %d/%d photos (%.0f s)' % (j + 1, len(items), time.time() - t0)); sys.stdout.flush()
    kind = 'float (PyTorch originals)' if a.float else 'INT8 (bit-exact with the FPGA)'
    res = {'photos': len(items), 'split': 'ExDark test (imageclasslist split 3)', 'iou': 0.5, 'models': kind}
    lines = ['ExDark test photos: %d   mAP@0.5, 12 classes, %s models' % (len(items), kind), '',
             '%-10s' % 'class' + ''.join('%14s' % v for v in VARIANTS)]
    per = {v: score(items, keys, v) for v in VARIANTS}
    for cname in CLASSES:
        lines.append('%-10s' % cname + ''.join('%14.1f' % (100 * per[v].get(cname, 0)) for v in VARIANTS))
    mean = {v: float(np.mean(list(per[v].values()))) for v in VARIANTS}
    lines += ['%-10s' % 'mAP' + ''.join('%14.1f' % (100 * mean[v]) for v in VARIANTS)]
    res['per_class'] = per; res['mAP'] = mean; res['seconds'] = time.time() - t0
    os.makedirs(os.path.join(NV, 'results'), exist_ok=True)
    tag = '_float' if a.float else ''
    json.dump(res, open(os.path.join(NV, 'results', 'exdark_map%s.json' % tag), 'w'), indent=1)
    open(os.path.join(NV, 'results', 'exdark_map%s.txt' % tag), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
