"""PC: a test video whose clean version is known, so the cleaning can be scored.
    python tests/make_test_video.py        then   ./fulcrum-clean tests/generated/TEST_noisy_video.mkv
picture: Big Buck Bunny 10 s (640x360) + camera-like noise (sigma 20 on every colour)
sound  : 10 never-heard spoken words + never-heard noise (ESC-50 fold 5: vacuum cleaner, then rain) at 0 dB SNR
writes tests/generated/TEST_noisy_video.mkv (lossless, so the noise is exactly what we added) and the job 'TEST' with the truth
"""
import csv, os, subprocess
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'cleaner'))
import prepare as prep_av  # noqa: E402
import paths  # noqa: E402

DS = paths.DATA; OUT = paths.GENERATED
rs = np.random.RandomState(7)


def main():
    os.makedirs(OUT, exist_ok=True)
    rgb = np.stack(list(prep_av.frames(os.path.join(DS, 'video', 'Big_Buck_Bunny_360_10s_1MB.mp4'))))   # 300 x 360 x 640 x 3
    noisy = np.clip(np.round(rgb + rs.randn(*rgb.shape) * 20), 0, 255).astype(np.uint8)
    # voice: 10 test words, one per second
    sc = os.path.join(DS, 'speech_commands_v2'); test = open(os.path.join(sc, 'testing_list.txt')).read().split()
    words = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']
    v = np.zeros(10 * 16000)
    for k, w in enumerate(words):
        f = [t for t in test if t.startswith(w + '/')][3]
        x = wavfile.read(os.path.join(sc, f))[1].astype(np.float64) / 32768
        v[k * 16000:k * 16000 + len(x)] = x / np.abs(x).max() * 0.5
    esc = os.path.join(DS, 'sounds_esc50', 'ESC-50-master')
    meta = list(csv.DictReader(open(os.path.join(esc, 'meta', 'esc50.csv'))))
    nz = []
    for cat in ('vacuum_cleaner', 'rain'):
        r = [m for m in meta if m['fold'] == '5' and m['category'] == cat][0]
        nz.append(resample_poly(wavfile.read(os.path.join(esc, 'audio', r['filename']))[1].astype(np.float64), 160, 441)[:5 * 16000])
    n = np.concatenate(nz); n = n * np.sqrt(np.mean(v ** 2) / np.mean(n ** 2))          # 0 dB SNR
    g = 0.9 / np.abs(v + n).max()
    clean_v = np.round(v * g * 32767).astype(np.int16); noisy_v = np.round((v + n) * g * 32767).astype(np.int16)
    a = os.path.join(OUT, 'noisy_voice.wav'); wavfile.write(a, 16000, noisy_v)
    out = os.path.join(OUT, 'TEST_noisy_video.mkv')
    p = subprocess.Popen([prep_av.FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '640x360', '-r', '30',
                          '-i', '-', '-i', a, '-c:v', 'ffv1', '-c:a', 'pcm_s16le', '-shortest', out], stdin=subprocess.PIPE)
    p.stdin.write(noisy.tobytes()); p.stdin.close(); p.wait()
    import sys; sys.argv = ['prep_av.py', out, 'TEST']; prep_av.main()
    d = os.path.join(paths.JOBS, 'TEST')
    np.save(os.path.join(d, 'truth_y.npy'), np.stack([prep_av.luma(f) for f in rgb]))
    np.save(os.path.join(d, 'truth_voice.npy'), clean_v)
    y = np.load(os.path.join(d, 'y.npy'))
    print('check: input brightness equals what was made: %s' % np.array_equal(y, np.stack([prep_av.luma(f) for f in noisy])))
    print('check: input voice equals what was made: %s' % np.array_equal(np.load(os.path.join(d, 'voice.npy'))[:len(noisy_v)], noisy_v))


if __name__ == '__main__':
    main()
