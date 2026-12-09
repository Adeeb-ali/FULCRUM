import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import core as cc
from run_job import tme_blocked
from fulcrum import Fulcrum
fc = Fulcrum(); m = cc.load_model(os.path.join(os.path.dirname(HERE), 'models', 'video_int8.npz')); mmb = tme_blocked(fc, m)
X = np.random.randint(0, 128, (180, 320, 16))
T = {}
def tm(k, f):
    t0 = time.time(); r = f(); T[k] = T.get(k, 0) + time.time() - t0; return r
for r0 in range(0, 180, 11):
    r1 = min(180, r0 + 11)
    am = tm('cols (pad each job, int64)', lambda: cc.blocked_cols(X, r0, r1))
    tm('tme call', lambda: mmb(am, 1))
X8 = X.astype(np.int8)
Xp = np.pad(X8, ((1, 1), (1, 1), (0, 0)), mode='edge')
for r0 in range(0, 180, 11):
    r1 = min(180, r0 + 11); R = r1 - r0
    def f():
        parts = [Xp[r0 + dy:r1 + dy, dx:dx + 320, :].reshape(R, 40, 8, 16).transpose(0, 1, 3, 2) for dy in range(3) for dx in range(3)]
        return np.ascontiguousarray(np.stack(parts, axis=2).reshape(R * 40, 144, 8))
    tm('cols (pad once, int8)', f)
acc = np.random.randint(-2 ** 20, 2 ** 20, (57600, 16))
tm('requant int64', lambda: np.clip((acc * m['M1'] + (1 << 23)) >> 24, 0, 127))
a32 = acc.astype(np.int32)
tm('requant float64', lambda: np.clip(np.floor(a32 * (m['M1'] / 2.0 ** 24) + 0.5), 0, 127))
for k, v in sorted(T.items()): print('%-30s %.2f s per layer' % (k, v))
