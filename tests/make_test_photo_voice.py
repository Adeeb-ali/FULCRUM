"""builds the scored tests for photos and voice correction (the clean truth is kept for the score).
    python tests/make_test_photo_voice.py   then   ./fulcrum-clean tests/generated/TEST_dirty_*
written to tests/generated/:
TEST_dirty_photo.png           BSDS500 test photo (never seen in training) + colour grain sigma 20
TEST_dirty_photo_big.jpg       1280x720 Bunny picture + colour grain sigma 15, saved as JPEG quality 70 (phone-like)
TEST_dirty_voice.wav           10 spoken words, recorded far too quietly (-26 dB), 50 Hz mains hum + rain/vacuum noise
"""
import csv, os, numpy as np
from PIL import Image
from scipy.io import wavfile
from scipy.signal import resample_poly
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'cleaner'))
import paths  # noqa: E402
from prepare import frames  # noqa: E402
DS = paths.DATA; T = paths.GENERATED
rs = np.random.RandomState(7)


def truth(job, name, x):
    d = os.path.join(paths.JOBS, job); os.makedirs(d, exist_ok=True); np.save(os.path.join(d, name), x)


def main():
    os.makedirs(T, exist_ok=True)
    c = np.asarray(Image.open(os.path.join(DS, 'images_bsds500', 'BSR', 'BSDS500', 'data', 'images', 'test', '100007.jpg')).convert('RGB'))
    Image.fromarray(np.clip(np.round(c + rs.randn(*c.shape) * 20), 0, 255).astype(np.uint8)).save(os.path.join(T, 'TEST_dirty_photo.png'))
    truth('TEST_dirty_photo', 'truth_rgb.npy', c)
    f = [x for i, x in zip(range(121), frames(os.path.join(DS, 'video', 'Big_Buck_Bunny_360_10s_1MB.mp4')))][120]
    c = np.asarray(Image.fromarray(np.array(f)).resize((1280, 720), Image.LANCZOS))
    Image.fromarray(np.clip(np.round(c + rs.randn(*c.shape) * 15), 0, 255).astype(np.uint8)).save(
        os.path.join(T, 'TEST_dirty_photo_big.jpg'), quality=70)
    truth('TEST_dirty_photo_big', 'truth_rgb.npy', c)
    sc = os.path.join(DS, 'speech_commands_v2'); test = open(os.path.join(sc, 'testing_list.txt')).read().split()
    v = np.zeros(10 * 16000)
    for k, w in enumerate(['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']):
        x = wavfile.read(os.path.join(sc, [t for t in test if t.startswith(w + '/')][5]))[1].astype(np.float64)
        v[k * 16000:k * 16000 + len(x)] = x / np.abs(x).max() * 0.5
    esc = os.path.join(DS, 'sounds_esc50', 'ESC-50-master'); meta = list(csv.DictReader(open(os.path.join(esc, 'meta', 'esc50.csv'))))
    nz = [resample_poly(wavfile.read(os.path.join(esc, 'audio', [m for m in meta if m['fold'] == '5' and m['category'] == cat][1]['filename']))[1]
                        .astype(np.float64), 160, 441)[:5 * 16000] for cat in ('rain', 'vacuum_cleaner')]
    n = np.concatenate(nz); n *= np.sqrt(np.mean(v ** 2) / np.mean(n ** 2)) * 10 ** (-5 / 20.0)          # 5 dB SNR
    t = np.arange(len(v)) / 16000.0
    hum = sum(a * np.sin(2 * np.pi * 50 * h * t) for h, a in ((1, 1.0), (3, 0.3))) * np.sqrt(np.mean(v ** 2)) * 0.5
    dirty = (v + n + hum) * 0.05                                                                     # recorded far too quietly
    wavfile.write(os.path.join(T, 'TEST_dirty_voice.wav'), 16000, np.round(dirty * 32767).astype(np.int16))
    truth('TEST_dirty_voice', 'truth_voice.npy', np.round(v * 32767).astype(np.int16))
    print('written to tests/generated/: TEST_dirty_photo.png, TEST_dirty_photo_big.jpg, TEST_dirty_voice.wav (+ truths in jobs/)')


if __name__ == '__main__':
    main()
