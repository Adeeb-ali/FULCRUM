"""core.py - the INT8 AI maths (voice/music cleaner + picture cleaner), the same code on the PC and on the board.
(Python 3.6 / numpy 1.13 compatible: the PYNQ board)

VOICE  16 kHz.  512-point frames, hop 256, sqrt-Hann (perfect reconstruction).
       spectrum (BFU FFT) -> 40 mel band energies -> log2 (SFU) -> 7 frames of context (280 numbers)
       -> INT8 MLP on the TME: 280 -> 256 -> 256 -> 40   -> sigmoid = how much of each band is voice
       -> gain per frequency bin -> inverse FFT (BFU) -> overlap-add.
VIDEO  brightness (Y) of every frame, 640 x 360.  2x2 pixel blocks -> 4 channels at 320 x 180 (FFDNet trick)
       -> INT8 CNN on the TME: conv3x3 4->16, 16->16, 16->16, 16->4 (the noise) -> clean = noisy - noise.
"""
import numpy as np

SHIFT = 24
# ----------------------------------------------------------------------------- voice
FS, NFFT, HOP, NB, CTX = 16000, 512, 256, 40, 3          # context: 3 frames before + now + 3 after
WIN = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT))     # sqrt periodic Hann


def mel_fb(fs=FS):
    hz2mel = lambda f: 2595.0 * np.log10(1 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1)
    pts = mel2hz(np.linspace(hz2mel(0), hz2mel(fs / 2.0), NB + 2))
    f = np.arange(NFFT // 2 + 1) * fs / float(NFFT)
    fb = np.zeros((NB, len(f)))
    for b in range(NB):
        lo, c, hi = pts[b], pts[b + 1], pts[b + 2]
        fb[b] = np.maximum(0, np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)))
    fb[0, 0] = 1.0; fb[-1, -1] = 1.0
    return fb


_BANKS = {}


def banks(fs=FS):
    """(FB 40 x 257 band energies, FBT band gains -> bin gains) for a sample rate."""
    if fs not in _BANKS:
        fb = mel_fb(fs)
        _BANKS[fs] = (fb, fb / fb.sum(axis=0, keepdims=True))
    return _BANKS[fs]


FB, FBT = banks(FS)


def frame_signal(x):
    """x float (-1..1) -> frames (T x 512) * window; the signal is padded so every sample is covered twice."""
    n = len(x)
    T = int(np.ceil((n + HOP) / float(HOP)))
    xp = np.zeros((T + 1) * HOP)
    xp[HOP:HOP + n] = x
    idx = np.arange(T)[:, None] * HOP + np.arange(NFFT)[None, :]
    return xp[idx] * WIN, n


def overlap_add(frames, n):
    T = len(frames)
    y = np.zeros((T + 1) * HOP)
    for t in range(T):
        y[t * HOP:t * HOP + NFFT] += frames[t] * WIN
    return y[HOP:HOP + n]


def log_bands(P, log2=None, fs=FS):
    """P: T x 257 power -> T x 40 log2 band energies (Q16 floor, exactly what the SFU gets)."""
    E = P.dot(banks(fs)[0].T) / 256.0
    q = np.clip(np.round(E * 65536), 1, 2 ** 31 - 1).astype(np.int64)
    if log2 is None:
        return np.log2(q / 65536.0)
    return log2(q.reshape(-1)).reshape(q.shape) / 65536.0


def context(L):
    Lp = np.concatenate([np.repeat(L[:1], CTX, 0), L, np.repeat(L[-1:], CTX, 0)])
    return np.concatenate([Lp[i:i + len(L)] for i in range(2 * CTX + 1)], axis=1)      # T x 280


def mm_software(A, W):
    return A.dot(W)


def mm_pad(mm, A, W):
    M, K = A.shape; N = W.shape[1]
    Mp, Np = -(-M // 8) * 8, -(-N // 8) * 8
    Ap = np.zeros((Mp, K), dtype=np.int64); Ap[:M] = A
    Wp = np.zeros((K, Np), dtype=np.int64); Wp[:, :N] = W
    return mm(Ap, Wp)[:M, :N]


def mlp_int8(q, m, mm=mm_software, batch=256):
    """q: T x 280 int8 -> T x 40 float logits. Every product on mm (the TME), requant in integers."""
    out = []
    for s in range(0, len(q), batch):
        a = q[s:s + batch]
        for i in range(3):
            acc = mm_pad(mm, a, m['W%d' % i]) + m['b%d' % i]
            if i < 2:
                a = np.clip((acc * m['M%d' % i] + (1 << (SHIFT - 1))) >> SHIFT, 0, 127)
        out.append(acc * m['s_out'])
    return np.concatenate(out)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def voice_quant_input(L, m):
    z = (context(L) - m['mu']) / m['sd']
    return np.clip(np.round(z / float(m['s_in'])), -127, 127).astype(np.int64)


def voice_clean(x, m, fft=None, ifft=None, log2=None, mm=mm_software, floor=0.08, trace=None):
    """x: int16 or float samples at 16 kHz -> cleaned float (-1..1). fft/ifft/log2/mm = engines (None = numpy)."""
    x = np.asarray(x, dtype=np.float64)
    if np.abs(x).max() > 1.5: x = x / 32768.0
    fs = int(m['fs']) if 'fs' in m else FS
    F, n = frame_signal(x)
    X = np.fft.rfft(F, axis=1) if fft is None else fft(F)
    L = log_bands(np.abs(X) ** 2, log2, fs)
    q = voice_quant_input(L, m)
    g = sigmoid(mlp_int8(q, m, mm))
    G = np.maximum(g, floor).dot(banks(fs)[1])              # T x 257
    Y = X * G
    y = np.fft.irfft(Y, NFFT, axis=1) if ifft is None else ifft(Y)
    if trace is not None:
        trace.update({'q': q, 'gain': g})
    return overlap_add(y, n)


# ----------------------------------------------------------------------------- video
VW, VH = 640, 360


def s2d(Y):
    """H x W -> H/2 x W/2 x 4 (2x2 blocks)."""
    return np.stack([Y[0::2, 0::2], Y[0::2, 1::2], Y[1::2, 0::2], Y[1::2, 1::2]], axis=2)


def d2s(Z):
    H, W = Z.shape[:2]
    Y = np.empty((2 * H, 2 * W), dtype=Z.dtype)
    Y[0::2, 0::2], Y[0::2, 1::2], Y[1::2, 0::2], Y[1::2, 1::2] = Z[:, :, 0], Z[:, :, 1], Z[:, :, 2], Z[:, :, 3]
    return Y


def pad_edge(X):
    """H x W x C -> (H+2) x (W+2) x C int8, edges repeated (done once per layer)."""
    return np.pad(np.asarray(X).astype(np.int8), ((1, 1), (1, 1), (0, 0)), mode='edge')


def blocked_cols(Xp, r0, r1):
    """3x3 patches of rows r0..r1 (Xp = pad_edge(X)), already in the TME's A layout:
    (pixels/8) x K x 8 int8 with K = 9*C ordered (dy, dx, c)."""
    H2, W2, C = Xp.shape; W = W2 - 2; R = r1 - r0
    parts = [Xp[r0 + dy:r1 + dy, dx:dx + W, :].reshape(R, W // 8, 8, C).transpose(0, 1, 3, 2)
             for dy in range(3) for dx in range(3)]
    return np.ascontiguousarray(np.stack(parts, axis=2).reshape(R * W // 8, 9 * C, 8))


def blocked_dot(am, W):
    """numpy reference of the TME product on the blocked layout -> (pixels) x N."""
    G, K, _ = am.shape
    return am.astype(np.int64).transpose(0, 2, 1).reshape(G * 8, K).dot(W)


def rows_per_job(K, N, W):
    m = min(65536 * 8 // K, 65536 // N)
    return max(1, m // W)


def video_clean_y(Y, m, mmb=None):
    """Y: 360 x 640 uint8 brightness -> cleaned uint8. mmb(am, layer_index) = blocked product (None = numpy)."""
    if mmb is None:
        mmb = lambda am, i: blocked_dot(am, m['W%d' % i])
    P = s2d(Y.astype(np.int64))                     # 180 x 320 x 4, 0..255
    X = P - 128                                     # int8 for the first layer
    H, W = X.shape[:2]
    nl = len([k for k in m if k[0] == 'W' and k[1:].isdigit()])
    for i in range(nl):
        Wq = m['W%d' % i]; K, N = Wq.shape
        rpj = rows_per_job(K, N, W)
        acc = np.empty((H * W, N), dtype=np.int64)
        Xp = pad_edge(X)
        for r0 in range(0, H, rpj):
            r1 = min(H, r0 + rpj)
            acc[r0 * W:r1 * W] = mmb(blocked_cols(Xp, r0, r1), i)
        acc = acc + m['b%d' % i]
        if i < nl - 1:
            X = np.clip((acc * m['M%d' % i] + (1 << (SHIFT - 1))) >> SHIFT, 0, 127).reshape(H, W, N)
        else:
            noise = ((acc[:, :4] * m['M%d' % i][:4] + (1 << (SHIFT - 1))) >> SHIFT).reshape(H, W, 4)
    return d2s(np.clip(P - noise, 0, 255)).astype(np.uint8)


def image_clean_plane(Y, m, mmb=None, strip=256, ov=16):
    """any-size plane (H even, W multiple of 16) in horizontal strips so the board's 512 MB is enough.
    ov rows of overlap on each side (the 6-layer network sees 12 rows) -> same result as one piece."""
    H = Y.shape[0]; out = np.empty_like(Y)
    for r0 in range(0, H, strip):
        r1 = min(H, r0 + strip); a = max(0, r0 - ov); b = min(H, r1 + ov)
        out[r0:r1] = video_clean_y(Y[a:b], m, mmb)[r0 - a:r0 - a + (r1 - r0)]
    return out


def rgb_to_ycc(rgb):
    """BT.601 full range, integers: Y, Cb, Cr planes (uint8)."""
    r, g, b = [rgb[..., i].astype(np.int64) for i in range(3)]
    y = (77 * r + 150 * g + 29 * b + 128) >> 8
    cb = ((-43 * r - 85 * g + 128 * b + 128) >> 8) + 128
    cr = ((128 * r - 107 * g - 21 * b + 128) >> 8) + 128
    return np.clip(np.stack([y, cb, cr]), 0, 255).astype(np.uint8)


def ycc_to_rgb(ycc):
    y, cb, cr = [c.astype(np.float64) for c in ycc]
    cb -= 128; cr -= 128
    rgb = np.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def voice_correct(x, fs, target_db=-20.0, max_boost_db=30.0):
    """voice correction after the AI cleaning: cut rumble/hum below ~80 Hz, bring the speech to a steady
    level (-20 dBFS while talking, at most +30 dB boost) and limit the peaks softly (no clipping).
    x: int16 -> int16."""
    x = np.asarray(x, dtype=np.float64) / 32768.0
    if len(x) < fs // 10 or np.abs(x).max() < 1e-6: return np.round(x * 32767).astype(np.int16)
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1.0 / fs)
    X *= np.sin(0.5 * np.pi * np.clip((f - 50.0) / 40.0, 0, 1)) ** 2          # 50 Hz off ... 90 Hz fully on
    x = np.fft.irfft(X, len(x))
    n = int(0.03 * fs); fr = x[:len(x) // n * n].reshape(-1, n)
    db = 10 * np.log10(np.mean(fr * fr, axis=1) + 1e-12)
    act = db[db > max(db.max() - 40, -65)]                                  # frames with speech
    level = np.percentile(act, 70) if len(act) else db.max()
    g = 10 ** (np.clip(target_db - level, -20, max_boost_db) / 20.0)
    y = x * g
    a = np.abs(y); k = 0.7                                                  # soft limiter above -3 dBFS
    y = np.where(a > k, np.sign(y) * (k + (0.98 - k) * np.tanh((a - k) / (0.98 - k))), y)
    return np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16)


def load_model(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


# ----------------------------------------------------------------------------- quality
def snr_db(ref, x):
    ref = np.asarray(ref, dtype=np.float64); x = np.asarray(x, dtype=np.float64)
    a = np.dot(ref, x) / max(1e-12, np.dot(ref, ref))             # scale-invariant (SI-SDR)
    e = x - a * ref
    return 10 * np.log10(max(1e-12, np.dot(a * ref, a * ref)) / max(1e-12, np.dot(e, e)))


def psnr(ref, x):
    d = np.asarray(ref, dtype=np.float64) - np.asarray(x, dtype=np.float64)
    return 10 * np.log10(255.0 ** 2 / max(1e-12, np.mean(d * d)))
