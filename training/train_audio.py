"""PC: train the voice cleaner and make the INT8 model.
    python training/train_audio.py            (voice)
    python training/train_audio.py --music    (music, 32 kHz)
clean voice : Speech Commands v2 (train words for training, test words for the score), 4 words per 4 s
noise       : ESC-50 folds 1-4 + Speech Commands background noise for training, ESC-50 fold 5 (never heard) for the score
              rain, traffic, wind, engines, dogs, crowd, keyboard, vacuum cleaner, ...  at -5..20 dB SNR
target      : per mel band, the share of the sound that is voice (ideal ratio mask)
writes models/<voice|music>_int8.npz, models/<voice|music>_float.pt, showcase/benchmarks/<voice|music>_train_report.json
"""
import csv, json, os, time
import numpy as np
import torch, torch.nn as nn
from scipy.io import wavfile
from scipy.signal import resample_poly
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'cleaner'))
import paths  # noqa: E402
import core as cc  # noqa: E402

DS = paths.DATA
SC = os.path.join(DS, 'speech_commands_v2'); ESC = os.path.join(DS, 'sounds_esc50', 'ESC-50-master')
torch.set_num_threads(os.cpu_count()); torch.manual_seed(1); rs = np.random.RandomState(1)
import sys
from math import gcd
MUSIC = '--music' in sys.argv                      # music cleaner: GTZAN songs, 32 kHz (keeps the high notes)
FSA = 32000 if MUSIC else cc.FS
TAG = 'music' if MUSIC else 'voice'
SEG = 4 * FSA
S_IN = 4.0 / 127


def rd(p):
    sr, x = wavfile.read(p)
    x = x.astype(np.float64) / (32768.0 if x.dtype == np.int16 else 1.0)
    if x.ndim > 1: x = x.mean(1)
    if sr != FSA:
        g = gcd(int(sr), FSA); x = resample_poly(x, FSA // g, int(sr) // g)
    return x


def speech_lists():
    test = set(open(os.path.join(SC, 'testing_list.txt')).read().split())
    val = set(open(os.path.join(SC, 'validation_list.txt')).read().split())
    tr, te = [], []
    for w in sorted(os.listdir(SC)):
        d = os.path.join(SC, w)
        if not os.path.isdir(d) or w.startswith('_'): continue
        for f in os.listdir(d):
            k = w + '/' + f
            (te if k in test else tr if k not in val else []).append(os.path.join(d, f))
    return tr, te


def noises():
    tr, te = [], []
    for r in csv.DictReader(open(os.path.join(ESC, 'meta', 'esc50.csv'))):
        (te if r['fold'] == '5' else tr).append((rd(os.path.join(ESC, 'audio', r['filename'])), r['category']))
    bg = os.path.join(SC, '_background_noise_')
    for f in sorted(os.listdir(bg)):
        if f.endswith('.wav'):
            x = rd(os.path.join(bg, f))
            tr += [(x[i:i + 5 * FSA], f) for i in range(0, len(x) - 5 * FSA, 5 * FSA)]
    return tr, te


def songs():
    """GTZAN: every 10th song of each genre is kept for the test."""
    root = None
    for dp, dn, fn in os.walk(os.path.join(DS, 'music_gtzan')):
        if 'blues' in dn and 'jazz' in dn: root = dp; break
    tr, te = [], []
    for g in sorted(os.listdir(root)):
        d = os.path.join(root, g)
        if not os.path.isdir(d): continue
        fs_ = sorted(f for f in os.listdir(d) if f.endswith(('.wav', '.au')) and not f.startswith('._'))
        for k, f in enumerate(fs_):
            if k % 10 != 0 and k % 2 == 1: continue          # every 2nd training song is enough (PC memory)
            try:
                x = rd(os.path.join(d, f))
            except Exception:
                continue                                   # GTZAN has one broken file
            x = np.round(x / max(1e-6, np.abs(x).max()) * 32000).astype(np.int16)    # 16-bit to save memory
            (te if k % 10 == 0 else tr).append(x)
    return tr, te


def voice(paths):
    if MUSIC:                                              # 4 s of a song
        x = paths[rs.randint(len(paths))]
        s = rs.randint(max(1, len(x) - SEG))
        y = np.zeros(SEG); seg = x[s:s + SEG].astype(np.float64); y[:len(seg)] = seg
        return y / max(1e-4, np.abs(y).max()) * 10 ** (rs.uniform(-6, 0) / 20)
    y = np.zeros(SEG)
    for k in range(4):
        x = rd(paths[rs.randint(len(paths))])[:cc.FS]
        x = x / max(1e-4, np.abs(x).max()) * 10 ** (rs.uniform(-8, 0) / 20)
        y[k * cc.FS:k * cc.FS + len(x)] += x
    return y


def noise(nl):
    x, cat = nl[rs.randint(len(nl))]
    if len(x) < SEG: x = np.tile(x, SEG // len(x) + 1)
    s = rs.randint(len(x) - SEG + 1)
    return x[s:s + SEG], cat


def mix(s, n, snr):
    ps, pn = np.mean(s ** 2), max(1e-10, np.mean(n ** 2))
    n = n * np.sqrt(ps / pn / 10 ** (snr / 10.0))
    g = rs.uniform(0.1, 0.9) / max(1e-6, np.abs(s + n).max())
    return s * g, n * g


def example(s, n):
    Fs, _ = cc.frame_signal(s); Fn, _ = cc.frame_signal(n)
    Xs, Xn = np.fft.rfft(Fs, axis=1), np.fft.rfft(Fn, axis=1)
    FB = cc.banks(FSA)[0]; Es, En = (np.abs(Xs) ** 2).dot(FB.T), (np.abs(Xn) ** 2).dot(FB.T)
    tgt = np.sqrt(Es / (Es + En + 1e-12))
    L = cc.log_bands(np.abs(Xs + Xn) ** 2, fs=FSA)
    return cc.context(L).astype(np.float32), tgt.astype(np.float32)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.ModuleList([nn.Linear(280, 256), nn.Linear(256, 256), nn.Linear(256, cc.NB)])

    def forward(self, x, acts=None):
        for i, l in enumerate(self.l):
            x = l(x)
            if i < 2:
                x = torch.relu(x)
                if acts is not None: acts.append(x.detach())
        return x


def zq(ctx, mu, sd):
    return np.clip(np.round((ctx - mu) / sd / S_IN), -127, 127).astype(np.float32) * S_IN   # what the int8 input carries


def quantise(net, Zcal):
    acts = []
    with torch.no_grad(): net(torch.tensor(Zcal), acts)
    m, s_in = {}, S_IN
    for i, l in enumerate(net.l):
        W = l.weight.detach().numpy().T.astype(np.float64); b = l.bias.detach().numpy().astype(np.float64)
        sw = np.maximum(np.abs(W).max(axis=0), 1e-8) / 119.0
        m['W%d' % i] = np.clip(np.round(W / sw), -119, 119).astype(np.int64)
        m['b%d' % i] = np.round(b / (s_in * sw)).astype(np.int64)
        if i < 2:
            s_out = float(np.percentile(acts[i].numpy(), 99.99)) / 127.0
            m['M%d' % i] = np.round(s_in * sw / s_out * 2 ** cc.SHIFT).astype(np.int64)
            s_in = s_out
        else:
            m['s_out'] = s_in * sw
    return m


def main():
    t0 = time.time()
    sp_tr, sp_te = songs() if MUSIC else speech_lists(); nz_tr, nz_te = noises()
    print('voice clips: %d train / %d test;  noise clips: %d train / %d test (ESC-50 fold 5)' % (
        len(sp_tr), len(sp_te), len(nz_tr), len(nz_te)), flush=True)
    X, Y = [], []
    for i in range(2000 if MUSIC else 6000):
        s, n = mix(voice(sp_tr), noise(nz_tr)[0], rs.uniform(-5, 20))
        a, b = example(s, n); X.append(a); Y.append(b)
    X, Y = np.concatenate(X), np.concatenate(Y)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = zq(X, mu, sd); del X
    print('training frames: %d  (%.0f s to build)' % (len(Z), time.time() - t0), flush=True)
    net = Net(); opt = torch.optim.Adam(net.parameters(), 1e-3)
    Zt, Yt = torch.tensor(Z), torch.tensor(Y)
    EP, B = (15 if MUSIC else 40), 1024
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * (len(Z) // B))
    for ep in range(EP):
        perm = torch.randperm(len(Z)); tot = 0.0
        for k in range(0, len(Z) - B + 1, B):
            idx = perm[k:k + B]
            loss = nn.functional.mse_loss(torch.sigmoid(net(Zt[idx])), Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        print('  epoch %2d  loss %.5f  (%.0f s)' % (ep, tot / (len(Z) // B), time.time() - t0), flush=True)
    torch.save(net.state_dict(), os.path.join(paths.MODELS, TAG + '_float.pt'))
    m = quantise(net, Z[rs.choice(len(Z), 20000, replace=False)])
    m.update({'mu': mu.astype(np.float64), 'sd': sd.astype(np.float64), 's_in': np.float64(S_IN), 'fs': np.int64(FSA)})
    np.savez(os.path.join(paths.MODELS, TAG + '_int8.npz'), **m)

    # score on never-heard words + never-heard noise
    rep = {'train_frames': int(len(Z)), 'snr': {}}
    for snr in (-5, 0, 5, 10):
        r = {'noisy': [], 'float': [], 'int8': []}
        for k in range(40):
            s, n = mix(voice(sp_te), noise(nz_te)[0], snr)
            x = s + n
            r['noisy'].append(cc.snr_db(s, x))
            r['int8'].append(cc.snr_db(s, cc.voice_clean(x, m)))
            F, ln = cc.frame_signal(x); X_ = np.fft.rfft(F, axis=1)
            z = zq(cc.context(cc.log_bands(np.abs(X_) ** 2, fs=FSA)), mu, sd)
            with torch.no_grad(): g = torch.sigmoid(net(torch.tensor(z))).numpy()
            y = cc.overlap_add(np.fft.irfft(X_ * np.maximum(g, 0.08).dot(cc.banks(FSA)[1]), cc.NFFT, axis=1), ln)
            r['float'].append(cc.snr_db(s, y))
        rep['snr'][snr] = {k: float(np.mean(v)) for k, v in r.items()}
        print('  input SNR %3d dB: noisy %6.2f dB -> cleaned float %6.2f dB, INT8 %6.2f dB' % (
            snr, rep['snr'][snr]['noisy'], rep['snr'][snr]['float'], rep['snr'][snr]['int8']), flush=True)
    rep['seconds'] = time.time() - t0
    json.dump(rep, open(os.path.join(paths.REPORTS, TAG + '_train_report.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
