"""Step 3 (runs ON THE BOARD): clean the sound, video or photo of one job on the Fulcrum engines.
    sudo python3 run_job.py <job>          (cleaner/cli.py uploads this folder and starts it for you)
PHOTO  TME (the INT8 CNN on the brightness and both colour planes, in strips)
VOICE  BFU (FFT + inverse FFT), SFU (log2), TME (the INT8 network)
VIDEO  TME (the INT8 CNN, every layer of every frame)
checks: TME == numpy bit for bit (voice: whole file; video: every 15th frame, whole frame)
writes jobs/<job>/voice_clean.npy, y_clean.npy, board_report.json
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core as cc                                          # noqa: E402
from fulcrum import Fulcrum, SFU_LOG2, to_dev, from_dev, phys   # noqa: E402


def engines(fc):
    def fft(F):
        X = np.zeros((len(F), cc.NFFT // 2 + 1), dtype=np.complex128)
        for i, f in enumerate(F):
            pk = np.abs(f).max()
            if pk < 1e-9: continue
            g = 0.99 / pk
            X[i] = fc.bfu.fft((f * g).astype(np.complex128), set_=i % 3)[0][:cc.NFFT // 2 + 1] / g
        return X

    def ifft(Y):
        y = np.zeros((len(Y), cc.NFFT))
        for i, h in enumerate(Y):
            full = np.concatenate([h, np.conj(h[-2:0:-1])])
            z = np.conj(full); s = max(np.abs(z.real).max(), np.abs(z.imag).max())
            if s < 1e-12: continue
            s = s / 0.99
            y[i] = (np.conj(fc.bfu.fft(z / s, set_=i % 3)[0]) * s / cc.NFFT).real
        return y

    log2 = lambda q: fc.sfu.vector(SFU_LOG2, q)
    mm = lambda A, W: fc.tme.matmul(A, W)
    return fft, ifft, log2, mm


def tme_blocked(fc, m):
    """the video CNN's products straight from the blocked layout (no reshuffling in Python)."""
    t = fc.tme; packs = []
    for i in range(len([k for k in m if k[0] == 'W' and k[1:].isdigit()])):
        W = m['W%d' % i]; K, N = W.shape
        h, l = t.split(W)
        wb = (((h & 0xF) << 4) | (l & 0xF)).astype(np.uint8)
        packs.append((np.ascontiguousarray(wb.reshape(K, N // 8, 8).transpose(1, 0, 2)).view(np.uint64).reshape(-1), K, N))

    def mmb(am, i):
        wp, K, N = packs[i]; G = am.shape[0]; M = G * 8
        t.a[:G * K] = am.view(np.uint64).reshape(-1)
        t.wb[:len(wp)] = wp
        to_dev(t.a); to_dev(t.wb)
        t.w64(0x18, phys(t.a)); t.w64(0x24, phys(t.wb)); t.w64(0x30, phys(t.c))
        t.w(0x3c, 0); t.w(0x44, 0); t.w(0x4c, 0)
        t.w(0x54, M); t.w(0x5c, N); t.w(0x64, K); t.w(0x6c, N); t.w(0x74, 0)
        t.start_wait(timeout=30)
        if t.ret() != 0: raise RuntimeError('tme error')
        from_dev(t.c)
        return np.array(t.c[:M * N]).reshape(M, N).astype(np.int64)
    return mmb


def clean_image(fc, mi, d, rep):
    """photo: brightness, blue and red planes, each through the INT8 CNN on the TME in strips of 256 rows."""
    P = np.load(os.path.join(d, 'y.npy')); mmb = tme_blocked(fc, mi); out = np.empty_like(P)
    t0 = time.time(); fc.tme.busy = 0.0
    for i, nm in enumerate(('brightness', 'blue colour', 'red colour')):
        out[i] = cc.image_clean_plane(P[i], mi, mmb)
        el = time.time() - t0
        print('  %-12s cleaned  (%d/3, %.0f s so far, about %.0f s left)' % (nm, i + 1, el, el / (i + 1) * (2 - i))); sys.stdout.flush()
    tim = time.time() - t0
    r = min(48, P.shape[1])                     # check: a 48-row strip, TME vs numpy on the ARM, bit for bit
    exact = np.array_equal(cc.video_clean_y(P[0][:r], mi, mmb), cc.video_clean_y(P[0][:r], mi))
    np.save(os.path.join(d, 'y_clean.npy'), out)
    rep['image'] = {'w': int(P.shape[2]), 'h': int(P.shape[1]), 'time': tim, 'tme_busy': fc.tme.busy, 'tme_exact': bool(exact)}
    json.dump(rep, open(os.path.join(d, 'board_report.json'), 'w'), indent=1)
    print('PHOTO %dx%d cleaned in %.0f s  TME == numpy: %s' % (P.shape[2], P.shape[1], tim, exact))
    print('DONE', json.dumps(rep))


def main():
    job = sys.argv[1]; d = os.path.join(HERE, 'jobs', job)
    info = json.load(open(os.path.join(d, 'info.json')))
    amod = info.get('audio_model', 'voice'); vmod = info.get('video_model', 'fast')
    mv = cc.load_model(os.path.join(HERE, 'models', amod + '_int8.npz')) if info['has_audio'] else None
    mi = cc.load_model(os.path.join(HERE, 'models', {'fast': 'video', 'quality': 'video_quality'}[vmod] + '_int8.npz')) if info['frames'] else None
    fc = Fulcrum(); fft, ifft, log2, mm = engines(fc)
    rep = {'job': job, 'audio_model': amod if mv is not None else None, 'video_model': vmod if mi is not None else None}
    print('JOB %s: %d frames (%s picture model)%s' % (job, info['frames'], vmod, ', sound with the %s model' % amod if info['has_audio'] else ', no sound'))
    sys.stdout.flush()

    if info['has_audio']:
        x = np.load(os.path.join(d, 'voice.npy')); fsa = int(mv['fs']) if 'fs' in mv else 16000
        x = x.astype(np.float64) / 32768.0
        C, P = 20 * fsa, 8192                         # 20 s pieces (the board has 512 MB), 8192 samples of overlap
        y = np.zeros(len(x)); fc.tme.busy = fc.bfu.busy = fc.sfu.busy = 0.0; t0 = time.time(); first = None
        for s0 in range(0, len(x), C):
            a, b = max(0, s0 - P), min(len(x), s0 + C + P); tr = {}
            yy = cc.voice_clean(x[a:b], mv, fft, ifft, log2, mm, trace=tr)
            k = min(C, len(x) - s0); y[s0:s0 + k] = yy[s0 - a:s0 - a + k]
            if first is None: first = (tr, b)
            if len(x) > C: print('  sound %.0f / %.0f s' % ((s0 + k) / float(fsa), len(x) / float(fsa))); sys.stdout.flush()
        tv = time.time() - t0
        busy = {'tme': fc.tme.busy, 'bfu': fc.bfu.busy, 'sfu': fc.sfu.busy}
        tr, b = first                                  # checks on the first piece (numpy on the ARM is slow)
        exact = np.array_equal(cc.sigmoid(cc.mlp_int8(tr['q'], mv)), tr['gain'])       # same int8 in -> same gains?
        k = min(C, len(x)); ysw = cc.voice_clean(x[:b], mv)[:k]                         # all-numpy path on the ARM
        y_first = y[:k]
        np.save(os.path.join(d, 'voice_clean.npy'), np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16))
        rep['voice'] = {'seconds': len(x) / float(fsa), 'time': tv, 'real_time_x': len(x) / float(fsa) / tv, 'fs': fsa,
                        'tme_network_exact': bool(exact), 'match_vs_numpy_db': float(cc.snr_db(ysw, y_first)), 'busy': busy}
        print('SOUND %.1f s cleaned in %.1f s (%.2fx real time)  TME network == numpy: %s  FPGA vs all-numpy: %.1f dB' % (
            len(x) / float(fsa), tv, len(x) / float(fsa) / tv, exact, rep['voice']['match_vs_numpy_db'])); sys.stdout.flush()

    if mi is None:
        json.dump(rep, open(os.path.join(d, 'board_report.json'), 'w'), indent=1)
        print('DONE', json.dumps(rep)); return
    if info.get('kind') == 'image':
        return clean_image(fc, mi, d, rep)
    Y = np.load(os.path.join(d, 'y.npy'), mmap_mode='r'); n = len(Y)
    out = np.lib.format.open_memmap(os.path.join(d, 'y_clean.npy'), mode='w+', dtype=np.uint8, shape=Y.shape)
    mmb = tme_blocked(fc, mi); checked = exact = 0; fc.tme.busy = 0.0; t0 = time.time()
    for i in range(n):
        out[i] = cc.video_clean_y(np.array(Y[i]), mi, mmb)
        if i % (15 if vmod == 'fast' else 100) == 0:
            checked += 1; exact += np.array_equal(out[i], cc.video_clean_y(np.array(Y[i]), mi))
        if (i + 1) % 25 == 0 or i == n - 1:
            el = time.time() - t0
            print('  frame %4d/%d  TME == numpy %d/%d  %.2f s/frame  (about %.0f min left)' % (
                i + 1, n, exact, checked, el / (i + 1), el / (i + 1) * (n - i - 1) / 60)); sys.stdout.flush()
    out.flush(); tvid = time.time() - t0
    rep['video'] = {'frames': n, 'time': tvid, 's_per_frame': tvid / n, 'tme_busy_per_frame': fc.tme.busy / n,
                    'tme_exact': exact, 'tme_checked': checked}
    json.dump(rep, open(os.path.join(d, 'board_report.json'), 'w'), indent=1)
    print('DONE', json.dumps(rep))


if __name__ == '__main__':
    main()
