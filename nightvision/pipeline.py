"""pipeline.py - one dark photo through the three vision steps, timed (the same code on the PC and on the board).
(Python 3.6 / numpy 1.13 compatible)

    1 brighten   Zero-DCE++ curve network (INT8)        -> curve applied to every pixel (integers, ARM)
    2 clean      Fulcrum picture cleaner (INT8 CNN) on the brightness and both colour planes -> the photo people see
    3 detect     YOLOX-nano (INT8), 416 x 416, on the BRIGHTENED photo -> boxes, classes, scores (decode + NMS on the ARM)
                 (measured on the 2,563 ExDark test photos: the detector does best on the brightened photo,
                  mAP 43.1, vs 40.6 on brightened + cleaned and 39.3 on the dark photo; see results/exdark_map.txt)

mm(A, W)        every product of steps 1 and 3 (numpy on the PC, the TME on the board)
mmb(am, layer)  every product of step 2 (the cleaner's blocked layout; None = numpy)
"""
import hashlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nv_core as nc        # noqa: E402
import core as cc           # noqa: E402   (Fulcrum picture cleaner; on the PC: cleaner/core.py)


def load_models(models_dir):
    clean = os.path.join(models_dir, 'video_int8.npz')              # board: all models in one folder
    if not os.path.exists(clean):                                    # PC: the cleaner's model in the repo's models/
        clean = os.path.join(os.path.dirname(HERE), 'models', 'video_int8.npz')
    return {'dce': nc.load_graph(os.path.join(models_dir, 'dce_int8.npz')),
            'yolo': nc.load_graph(os.path.join(models_dir, 'yolox_nano_int8.npz')),
            'clean': cc.load_model(clean)}


def digest(*arrays):
    """short fingerprint of integer results, to compare the board with the PC bit for bit."""
    h = hashlib.sha1()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def clean_rgb(img, m, mmb=None):
    ycc = cc.rgb_to_ycc(img)
    out = np.stack([cc.image_clean_plane(ycc[i], m, mmb) for i in range(3)])
    return cc.ycc_to_rgb(out), out


def see(img, M, mm=nc.mm_numpy, mmb=None, conf=0.25):
    """img: uint8 RGB (sides multiples of 16, <= 416) -> results + seconds per step."""
    t = {}
    t0 = time.time()
    bright, r8 = nc.dce_enhance(img, M['dce'], mm)
    t['brighten'] = time.time() - t0
    t0 = time.time()
    clean, ycc = clean_rgb(bright, M['clean'], mmb)
    t['clean'] = time.time() - t0
    t0 = time.time()
    (b, c, p), heads = nc.detect(bright, M['yolo'], mm, conf)
    t['detect'] = time.time() - t0
    fp = digest(r8, ycc, *[heads[k] for k in M['yolo']['outputs']])
    return {'bright': bright, 'clean': clean, 'boxes': b, 'cls': c, 'score': p, 'fingerprint': fp, 'seconds': t}


def detections_json(res, w, h, sx=1.0, sy=1.0):
    """detections as plain lists (box in original-photo pixels)."""
    out = []
    for b, c, p in zip(res['boxes'], res['cls'], res['score']):
        out.append({'label': nc.COCO[int(c)], 'score': round(float(p), 3),
                    'box': [round(float(b[0]) * sx, 1), round(float(b[1]) * sy, 1),
                            round(float(b[2]) * sx, 1), round(float(b[3]) * sy, 1)]})
    return out
