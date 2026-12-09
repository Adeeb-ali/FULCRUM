"""fair score of the voice cleaner: the same 100 never-heard clips at every SNR, several settings."""
"""usage: python training/eval_voice.py [model.npz ...]   (default: models/voice_int8.npz)"""
import os, sys, numpy as np
import train_audio as ta
import core as cc
import paths
sp_tr, sp_te = ta.speech_lists(); nz_tr, nz_te = ta.noises()
ta.rs.seed(123)
pairs = [(ta.voice(sp_te), ta.noise(nz_te)[0]) for _ in range(100)]
files = [a for a in sys.argv[1:] if a.endswith('.npz')] or [os.path.join(paths.MODELS, 'voice_int8.npz')]
models = {os.path.basename(f).replace('_int8.npz', ''): cc.load_model(f) for f in files}
for snr in (-5, 0, 5, 10, 20):
    res = {}
    for s0, n0 in pairs:
        ps, pn = np.mean(s0 ** 2), max(1e-10, np.mean(n0 ** 2))
        n = n0 * np.sqrt(ps / pn / 10 ** (snr / 10.0)); x = s0 + n
        res.setdefault('noisy', []).append(cc.snr_db(s0, x))
        for mn, m in models.items():
            for fl in (0.08, 0.15, 0.25):
                res.setdefault('%s f%.2f' % (mn, fl), []).append(cc.snr_db(s0, cc.voice_clean(x, m, floor=fl)))
    base = np.mean(res['noisy'])
    print('SNR %3d dB  noisy %6.2f | ' % (snr, base) + '  '.join('%s %+5.2f' % (k, np.mean(v) - base) for k, v in res.items() if k != 'noisy'), flush=True)
