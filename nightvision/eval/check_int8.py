"""INT8 vs float on ExDark validation photos (PC): brightening error and detection agreement.
    python check_int8.py [n_photos]
"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); NV = os.path.dirname(HERE)
sys.path.insert(0, NV); sys.path.insert(0, os.path.join(NV, 'export'))
import nv_core as nc                     # noqa: E402
import float_models as fm                # noqa: E402
from export_int8 import exdark_split, load_fit, DATA   # noqa: E402


def iou(a, b):
    x0 = max(a[0], b[0]); y0 = max(a[1], b[1]); x1 = min(a[2], b[2]); y1 = min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def float_detect(m, img, conf=0.25):
    canvas = np.full((416, 416, 3), 114, np.uint8); canvas[:img.shape[0], :img.shape[1]] = img[:, :, ::-1]
    with torch.no_grad():
        outs = m(torch.from_numpy(canvas.transpose(2, 0, 1).copy())[None].float())
    g = {'outputs': ['a', 'b', 'c'], 'out_scale': {'a': 1.0, 'b': 1.0, 'c': 1.0}}
    return nc.yolo_decode(g, {k: o[0].numpy().transpose(1, 2, 0) for k, o in zip('abc', outs)}, conf=conf)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    gd = nc.load_graph(os.path.join(NV, 'models', 'dce_int8.npz'))
    gy = nc.load_graph(os.path.join(NV, 'models', 'yolox_nano_int8.npz'))
    dce = fm.load_dce(os.path.join(DATA, 'zero_dce_pp_Epoch99.pth')); yolo = fm.load_yolox(os.path.join(DATA, 'yolox_nano.pth'))
    val = exdark_split(2); rs = np.random.RandomState(1); pick = [val[i] for i in rs.choice(len(val), n, replace=False)]
    derr, match, tot_f, tot_q, td, ty = [], 0, 0, 0, 0.0, 0.0
    for f, _ in pick:
        img, _ = load_fit(f)
        t0 = time.time(); eq, _ = nc.dce_enhance(img, gd); td += time.time() - t0
        x = torch.from_numpy(img.transpose(2, 0, 1).copy())[None].float() / 255
        with torch.no_grad():
            r = dce.curve(torch.from_numpy(nc.box_down(img, 4).transpose(2, 0, 1).astype(np.float32))[None] / 255)
            ef = dce.enhance(x, F.interpolate(r, scale_factor=4, mode='bilinear'))
        ef = (ef[0].numpy().transpose(1, 2, 0) * 255).clip(0, 255)
        derr.append(np.abs(eq.astype(np.float64) - ef).mean())
        bf, cf, pf = float_detect(yolo, eq)
        t0 = time.time(); (bq, cq, pq), _ = nc.detect(eq, gy); ty += time.time() - t0
        keep_f = pf >= 0.35; keep_q = pq >= 0.35
        tot_f += keep_f.sum(); tot_q += keep_q.sum()
        for b, c in zip(bf[keep_f], cf[keep_f]):
            if any(cc == c and iou(b, bb) > 0.5 for bb, cc in zip(bq, cq)):
                match += 1
    print('photos: %d' % n)
    print('brightening INT8 vs float: mean |error| %.2f grey levels (of 255)' % np.mean(derr))
    print('detections (score >= 0.35): float %d, INT8 %d, float boxes found again by INT8: %d (%.1f %%)'
          % (tot_f, tot_q, match, 100.0 * match / max(1, tot_f)))
    print('PC numpy time per photo: brighten %.2f s, detect %.2f s' % (td / n, ty / n))


if __name__ == '__main__':
    main()
