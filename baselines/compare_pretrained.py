"""PC: test the downloaded pretrained cleaners against ours, on data where the clean truth is known.
    ./baselines/get_baselines.sh                 (once: RNNoise + FFDNet weights)
    python baselines/compare_pretrained.py       (needs the TEST job: tests/make_test_video.py + one run on the board)
PICTURE  FFDNet (Zhang et al. 2018, KAIR weights ffdnet_gray.pth)  vs  our INT8 Fulcrum model
         - the TEST video (Bunny + camera-like noise): every 10th frame
         - BSDS500 test photos at noise 10 / 20 / 30
VOICE    RNNoise v0.2 (Xiph, 48 kHz)  vs  our INT8 Fulcrum model
         - the TEST voice (10 words + vacuum cleaner + rain, 0 dB)
         - the same 100 never-heard clips as eval_voice.py, at 0 / 5 / 10 dB
writes showcase/benchmarks/pretrained_comparison.json and the cleaned TEST voice of both
"""
import json, os, subprocess, sys
import numpy as np
import torch, torch.nn as nn
from scipy.signal import resample_poly
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'cleaner'))
import core as cc  # noqa: E402
import paths  # noqa: E402
W = os.path.join(HERE, 'downloads')            # get_baselines.sh puts RNNoise and the FFDNet weights here
torch.set_num_threads(os.cpu_count())


class FFDNet(nn.Module):                     # same layers as KAIR models/network_ffdnet.py (state-dict keys model.N)
    def __init__(self, nc=64, nb=15):
        super().__init__()
        L = [nn.Conv2d(5, nc, 3, padding=1), nn.ReLU()]
        for _ in range(nb - 2): L += [nn.Conv2d(nc, nc, 3, padding=1), nn.ReLU()]
        L += [nn.Conv2d(nc, 4, 3, padding=1)]
        self.model = nn.Sequential(*L)

    def forward(self, x, sigma):
        h = nn.functional.pixel_unshuffle(x, 2)
        m = sigma.view(-1, 1, 1, 1).expand(h.shape[0], 1, h.shape[2], h.shape[3])
        return nn.functional.pixel_shuffle(self.model(torch.cat([h, m], 1)), 2)


def noise_sigma(img):
    """Immerkaer's fast noise estimate (pixel units)."""
    I = img.astype(np.float64)
    k = I[:-2, :-2] - 2 * I[:-2, 1:-1] + I[:-2, 2:] - 2 * I[1:-1, :-2] + 4 * I[1:-1, 1:-1] - 2 * I[1:-1, 2:] + I[2:, :-2] - 2 * I[2:, 1:-1] + I[2:, 2:]
    return np.sqrt(np.pi / 2) * np.abs(k).sum() / (6.0 * (I.shape[0] - 2) * (I.shape[1] - 2))


def ffdnet_clean(net, y, sigma=None):
    s = noise_sigma(y) if sigma is None else sigma
    with torch.no_grad():
        o = net(torch.tensor(y, dtype=torch.float32)[None, None] / 255.0, torch.tensor([s / 255.0], dtype=torch.float32))
    return np.clip(np.round(o[0, 0].numpy() * 255), 0, 255).astype(np.uint8), s


RNN = os.path.join(W, 'rnnoise_demo')


def rnnoise(x16):
    """16 kHz int16 -> RNNoise at 48 kHz -> 16 kHz int16, delay removed."""
    x48 = np.clip(np.round(resample_poly(x16.astype(np.float64), 3, 1)), -32768, 32767).astype('<i2')
    pad = np.concatenate([x48, np.zeros(960, '<i2')])
    i, o = os.path.join(HERE, '_in.raw'), os.path.join(HERE, '_out.raw')
    pad.tofile(i); subprocess.run([RNN, i, o], check=True, capture_output=True)
    y48 = np.fromfile(o, '<i2').astype(np.float64)
    y = resample_poly(y48, 1, 3)
    # align (RNNoise has a small fixed delay, and the demo drops its first frame): best lag in -40..+40 ms
    x = x16.astype(np.float64); n = len(x) + len(y)
    c = np.fft.irfft(np.fft.rfft(y, 2 * n) * np.conj(np.fft.rfft(x, 2 * n)), 2 * n)
    lags = list(range(-640, 641)); best = max(lags, key=lambda L: c[L % (2 * n)])
    y = np.concatenate([np.zeros(-best), y]) if best < 0 else y[best:]
    y = y[:len(x16)]
    return np.concatenate([y, np.zeros(len(x16) - len(y))]), best


def main():
    rep = {'picture': {}, 'voice': {}}
    net = FFDNet(); net.load_state_dict(torch.load(os.path.join(W, 'ffdnet_gray.pth'), map_location='cpu')); net.eval()
    mi = cc.load_model(os.path.join(paths.MODELS, 'video_int8.npz'))
    # --- picture: TEST video
    Y = np.load(os.path.join(paths.JOBS, 'TEST', 'y.npy'), mmap_mode='r'); T = np.load(os.path.join(paths.JOBS, 'TEST', 'truth_y.npy'), mmap_mode='r')
    Yc = np.load(os.path.join(paths.JOBS, 'TEST', 'y_clean.npy'), mmap_mode='r')          # what the FPGA made
    r = {'noisy': [], 'ours_FPGA': [], 'FFDNet': [], 'sigma_est': []}
    for k in range(0, len(Y), 10):
        y = np.array(Y[k]); f, s = ffdnet_clean(net, y)
        r['noisy'].append(cc.psnr(T[k], y)); r['ours_FPGA'].append(cc.psnr(T[k], Yc[k])); r['FFDNet'].append(cc.psnr(T[k], f)); r['sigma_est'].append(s)
    rep['picture']['TEST_video'] = {k: float(np.mean(v)) for k, v in r.items()}
    print('PICTURE  TEST video (30 frames): noisy %.2f | ours on FPGA %.2f | FFDNet %.2f dB   (noise estimate %.1f)' % (
        rep['picture']['TEST_video']['noisy'], rep['picture']['TEST_video']['ours_FPGA'], rep['picture']['TEST_video']['FFDNet'],
        rep['picture']['TEST_video']['sigma_est']), flush=True)
    # --- picture: BSDS test photos
    import glob
    from PIL import Image
    files = sorted(glob.glob(os.path.join(paths.DATA, 'images_bsds500', 'BSR', 'BSDS500', 'data', 'images', 'test', '*.jpg')))[:50]
    rs = np.random.RandomState(0)
    for sigma in (10, 20, 30):
        r = {'noisy': [], 'ours_INT8': [], 'FFDNet_est': [], 'FFDNet_true': []}
        for fpath in files:
            rgb = np.asarray(Image.open(fpath).convert('RGB')).astype(np.int64)
            g = ((77 * rgb[:, :, 0] + 150 * rgb[:, :, 1] + 29 * rgb[:, :, 2]) >> 8).astype(np.uint8)
            g = g[:320, :480] if g.shape[0] < g.shape[1] else g[:480, :320]
            n = np.clip(np.round(g + rs.randn(*g.shape) * sigma), 0, 255).astype(np.uint8)
            r['noisy'].append(cc.psnr(g, n)); r['ours_INT8'].append(cc.psnr(g, cc.video_clean_y(n, mi)))
            r['FFDNet_est'].append(cc.psnr(g, ffdnet_clean(net, n)[0])); r['FFDNet_true'].append(cc.psnr(g, ffdnet_clean(net, n, sigma)[0]))
        rep['picture']['BSDS_sigma%d' % sigma] = {k: float(np.mean(v)) for k, v in r.items()}
        print('PICTURE  BSDS sigma %2d (50 photos): noisy %.2f | ours %.2f | FFDNet %.2f (told the true noise: %.2f) dB' % (
            sigma, *[rep['picture']['BSDS_sigma%d' % sigma][k] for k in ('noisy', 'ours_INT8', 'FFDNet_est', 'FFDNet_true')]), flush=True)
    # --- voice: TEST
    tv = np.load(os.path.join(paths.JOBS, 'TEST', 'truth_voice.npy')).astype(np.float64)
    nv = np.load(os.path.join(paths.JOBS, 'TEST', 'voice.npy'))[:len(tv)]
    ov = np.load(os.path.join(paths.JOBS, 'TEST', 'voice_clean.npy'))[:len(tv)]
    rv, lag = rnnoise(nv)
    rep['voice']['TEST'] = {'noisy': float(cc.snr_db(tv, nv)), 'ours_FPGA': float(cc.snr_db(tv, ov)), 'RNNoise': float(cc.snr_db(tv, rv)), 'rnnoise_delay_samples': lag}
    wavfile.write(os.path.join(paths.GENERATED, 'TEST_voice_RNNoise.wav'), 16000, np.clip(np.round(rv), -32768, 32767).astype(np.int16))
    print('VOICE    TEST (0 dB, vacuum + rain): noisy %.2f | ours on FPGA %.2f | RNNoise %.2f dB' % (
        rep['voice']['TEST']['noisy'], rep['voice']['TEST']['ours_FPGA'], rep['voice']['TEST']['RNNoise']), flush=True)
    # --- voice: 100 never-heard clips
    import train_audio as ta
    sp_tr, sp_te = ta.speech_lists(); nz_tr, nz_te = ta.noises()
    ta.rs.seed(123)
    pairs = [(ta.voice(sp_te), ta.noise(nz_te)[0]) for _ in range(100)]
    mv = cc.load_model(os.path.join(paths.MODELS, 'voice_int8.npz'))
    for snr in (0, 5, 10):
        r = {'noisy': [], 'ours_INT8': [], 'RNNoise': []}
        for s0, n0 in pairs:
            n = n0 * np.sqrt(np.mean(s0 ** 2) / max(1e-10, np.mean(n0 ** 2)) / 10 ** (snr / 10.0))
            x = s0 + n; g = 0.9 / np.abs(x).max(); s0g, x = s0 * g, x * g
            x16 = np.round(x * 32767).astype(np.int16)
            r['noisy'].append(cc.snr_db(s0g, x16)); r['ours_INT8'].append(cc.snr_db(s0g, cc.voice_clean(x16, mv)))
            r['RNNoise'].append(cc.snr_db(s0g, rnnoise(x16)[0]))
        rep['voice']['clips_snr%d' % snr] = {k: float(np.mean(v)) for k, v in r.items()}
        print('VOICE    100 clips at %2d dB: noisy %.2f | ours %.2f | RNNoise %.2f dB' % (
            snr, *[rep['voice']['clips_snr%d' % snr][k] for k in ('noisy', 'ours_INT8', 'RNNoise')]), flush=True)
    for f in ('_in.raw', '_out.raw'):
        if os.path.exists(os.path.join(HERE, f)): os.remove(os.path.join(HERE, f))
    json.dump(rep, open(os.path.join(paths.REPORTS, 'pretrained_comparison.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
