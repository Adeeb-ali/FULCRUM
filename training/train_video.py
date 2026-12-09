"""PC: train the video cleaner (blind denoiser for the brightness channel) and make the INT8 model.
    python training/train_video.py              (fast model)
    python training/train_video.py --quality    (quality model)
    python training/train_video.py [--quality] eval   (score only)
data: BSDS500 photos (train+val = 400 for training, test = 100 for the score), noise added on the fly
      (Gaussian, sigma 0..40 of 255, then rounded to 8-bit like a real video frame)
writes models/<video|video_quality>_int8.npz + _float.pt, showcase/benchmarks/<...>_train_report.json
"""
import glob, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn
from PIL import Image
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'cleaner'))
import paths  # noqa: E402
import core as cc  # noqa: E402

BS = os.path.join(paths.DATA, 'images_bsds500', 'BSR', 'BSDS500', 'data', 'images')
os.makedirs(paths.MODELS, exist_ok=True); os.makedirs(paths.REPORTS, exist_ok=True)
torch.set_num_threads(os.cpu_count()); torch.manual_seed(0); rs = np.random.RandomState(0)
import sys, io
QUALITY = '--quality' in sys.argv
CH, NL = (32, 6) if QUALITY else (16, 4)                 # channels, conv layers
TAG = 'video_quality' if QUALITY else 'video'


def grey(path):
    rgb = np.asarray(Image.open(path).convert('RGB')).astype(np.int64)
    return ((77 * rgb[:, :, 0] + 150 * rgb[:, :, 1] + 29 * rgb[:, :, 2]) >> 8).astype(np.uint8)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.ModuleList([nn.Conv2d(i, o, 3, padding=1, padding_mode='replicate')
                                for i, o in [(4, CH)] + [(CH, CH)] * (NL - 2) + [(CH, 4)]])

    def forward(self, y, acts=None):                      # y: B x 1 x H x W in 0..1
        h = Fn.pixel_unshuffle(y, 2)
        for i, c in enumerate(self.c):
            h = c(h)
            if i < NL - 1:
                h = torch.relu(h)
                if acts is not None: acts.append(h.detach())
        return y - Fn.pixel_shuffle(h, 2)


def noisy(clean_u8, sigma):
    return np.clip(np.round(clean_u8 + rs.randn(*clean_u8.shape) * sigma), 0, 255)


def jpeg(img, q):
    b = io.BytesIO(); Image.fromarray(np.asarray(img, np.uint8)).save(b, 'JPEG', quality=int(q))
    return np.asarray(Image.open(io.BytesIO(b.getvalue()))).astype(np.float64)


def dirty(c):
    """quality model: grain, phone-video compression, or grain then compression (blind)."""
    r = rs.rand()
    if not QUALITY or r < 0.5: return noisy(c, rs.uniform(0, 40))
    if r < 0.75: return jpeg(c, rs.uniform(10, 60))
    return jpeg(noisy(c, rs.uniform(3, 25)), rs.uniform(20, 70))


def quantise(net, calib):
    """float -> INT8 (per output channel, weights <= 119 for the TME), activations calibrated."""
    acts = []
    with torch.no_grad(): net(torch.tensor(calib, dtype=torch.float32)[:, None] / 255.0, acts)
    m, s_in = {}, 1.0 / 255.0
    for i, c in enumerate(net.c):
        w = c.weight.detach().numpy().astype(np.float64); b = c.bias.detach().numpy().astype(np.float64)
        W = w.transpose(2, 3, 1, 0).reshape(-1, w.shape[0])           # K = (dy, dx, c) x N
        sw = np.maximum(np.abs(W).max(axis=0), 1e-8) / 119.0
        Wq = np.clip(np.round(W / sw), -119, 119).astype(np.int64)
        bq = np.round(b / (s_in * sw)).astype(np.int64)
        if i == 0: bq = bq + 128 * Wq.sum(axis=0)                     # pixels go in as p - 128
        if i < NL - 1:
            s_out = float(np.percentile(acts[i].numpy(), 99.99)) / 127.0
            M = np.round(s_in * sw / s_out * 2 ** cc.SHIFT).astype(np.int64)
            s_in = s_out
        else:
            M = np.round(s_in * sw * 255.0 * 2 ** cc.SHIFT).astype(np.int64)     # noise in pixel units
            pad = 8 - Wq.shape[1]                                              # TME: N multiple of 8
            Wq = np.concatenate([Wq, np.zeros((Wq.shape[0], pad), np.int64)], 1)
            bq = np.concatenate([bq, np.zeros(pad, np.int64)]); M = np.concatenate([M, np.zeros(pad, np.int64)])
        m['W%d' % i], m['b%d' % i], m['M%d' % i] = Wq, bq, M
    return m


def main(eval_only=False):
    tr = [grey(p) for d in ('train', 'val') for p in sorted(glob.glob(os.path.join(BS, d, '*.jpg')))]
    te = [grey(p) for p in sorted(glob.glob(os.path.join(BS, 'test', '*.jpg')))]
    te = [g[:320, :480] if g.shape[0] < g.shape[1] else g[:480, :320] for g in te]
    print('BSDS500: %d train, %d test images' % (len(tr), len(te)))
    net = Net(); opt = torch.optim.Adam(net.parameters(), 1e-3)
    ITERS, B, P = (0 if eval_only else (8000 if QUALITY else 6000)), 32, 96
    if eval_only: net.load_state_dict(torch.load(os.path.join(paths.MODELS, TAG + '_float.pt')))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS)
    t0 = time.time()
    for it in range(ITERS):
        cl, nz = [], []
        for _ in range(B):
            g = tr[rs.randint(len(tr))]
            y, x = rs.randint(0, g.shape[0] - P + 1) // 2 * 2, rs.randint(0, g.shape[1] - P + 1) // 2 * 2
            c = g[y:y + P, x:x + P].astype(np.float64)
            if rs.rand() < 0.5: c = c[:, ::-1]
            if rs.rand() < 0.5: c = c[::-1]
            cl.append(c); nz.append(dirty(c))
        c = torch.tensor(np.array(cl), dtype=torch.float32)[:, None] / 255.0
        n = torch.tensor(np.array(nz), dtype=torch.float32)[:, None] / 255.0
        loss = Fn.mse_loss(net(n), c)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 500 == 0 or it == ITERS - 1:
            print('  iter %5d  loss %.6f  (%.0f s)' % (it, loss.item(), time.time() - t0), flush=True)
    if not eval_only: torch.save(net.state_dict(), os.path.join(paths.MODELS, TAG + '_float.pt'))
    calib = np.array([noisy(g[:96, :96].astype(np.float64), s) for g, s in zip(tr[:64], np.linspace(0, 40, 64))])
    m = quantise(net, calib)
    np.savez(os.path.join(paths.MODELS, TAG + '_int8.npz'), **m)
    rep = {'train_seconds': time.time() - t0, 'sigma': {}}
    for sigma in (10, 20, 30):
        a = {'noisy': [], 'float': [], 'int8': []}
        for g in te:
            n = noisy(g.astype(np.float64), sigma)
            with torch.no_grad():
                f = net(torch.tensor(n, dtype=torch.float32)[None, None] / 255.0)[0, 0].numpy() * 255
            a['noisy'].append(cc.psnr(g, n)); a['float'].append(cc.psnr(g, np.clip(np.round(f), 0, 255)))
            a['int8'].append(cc.psnr(g, cc.video_clean_y(n.astype(np.uint8), m)))
        rep['sigma'][sigma] = {k: float(np.mean(v)) for k, v in a.items()}
        print('  sigma %2d: PSNR noisy %.2f dB -> cleaned float %.2f dB, INT8 %.2f dB' % (
            sigma, rep['sigma'][sigma]['noisy'], rep['sigma'][sigma]['float'], rep['sigma'][sigma]['int8']), flush=True)
    a = {'dirty': [], 'int8': []}
    for g in te[:100]:
        n = jpeg(g, 20)
        a['dirty'].append(cc.psnr(g, n)); a['int8'].append(cc.psnr(g, cc.video_clean_y(n.astype(np.uint8), m)))
    rep['jpeg_q20'] = {k: float(np.mean(v)) for k, v in a.items()}
    print('  phone-style compression (JPEG q20): %.2f dB -> INT8 %.2f dB' % (rep['jpeg_q20']['dirty'], rep['jpeg_q20']['int8']), flush=True)
    clean = te[0]
    rep['clean_input_psnr_int8'] = float(cc.psnr(clean, cc.video_clean_y(clean, m)))
    print('  no noise at all: output stays at %.2f dB of the input' % rep['clean_input_psnr_int8'])
    json.dump(rep, open(os.path.join(paths.REPORTS, TAG + '_train_report.json'), 'w'), indent=1)


if __name__ == '__main__':
    import sys
    main('eval' in sys.argv)
