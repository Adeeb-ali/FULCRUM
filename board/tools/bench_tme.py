"""board: TME speed for the layer shapes the cleaners would use."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from fulcrum import Fulcrum
fc = Fulcrum(); t = fc.tme
for M, K, N in [(7168, 72, 8), (3584, 144, 16), (4096, 9, 16), (256, 280, 256), (256, 256, 256), (2048, 144, 32), (1024, 288, 64)]:
    A = np.random.randint(-128, 128, (M, K)); W = np.random.randint(-119, 120, (K, N))
    t.matmul(A, W); t.busy = 0.0; t0 = time.time(); r = 3
    for _ in range(r): C = t.matmul(A, W)
    dt = (time.time() - t0) / r; macs = M * K * N
    print('M%5d K%4d N%4d  %.1f ms total (busy %.1f ms)  %.0f M MAC/s total  %.0f busy  exact %s' % (
        M, K, N, dt * 1e3, t.busy / r * 1e3, macs / dt / 1e6, macs / (t.busy / r) / 1e6, np.array_equal(C, A.dot(W))))
    sys.stdout.flush()
