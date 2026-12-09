"""Runs ON THE BOARD (fulcrum-clean --check starts it): load the Fulcrum bitstream and check the three engines
the cleaner uses against numpy.   sudo python3 selftest.py   -> prints SELFTEST PASS or SELFTEST FAIL"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fulcrum import Fulcrum, SFU_LOG2  # noqa: E402

fc = Fulcrum(); rs = np.random.RandomState(0); ok = True
A = rs.randint(-128, 128, (64, 256)); W = rs.randint(-119, 120, (256, 32))
t = np.array_equal(fc.tme.matmul(A, W), A.dot(W)); ok &= t
print('TME  INT8 matrix product 64x256x32 == numpy (bit-exact): %s' % t)
x = (rs.randn(512) + 1j * rs.randn(512)); x *= 0.9 / np.abs(x).max()
R = np.fft.fft(x); snr = 10 * np.log10(np.sum(np.abs(R) ** 2) / np.sum(np.abs(fc.bfu.fft(x, set_=0)[0] - R) ** 2))
ok &= snr > 50; print('BFU  512-point FFT (fixed point) vs numpy: SNR %.1f dB (pass > 50)  %s' % (snr, snr > 50))
q = rs.randint(1 << 10, 1 << 30, 512)
e = np.abs(fc.sfu.vector(SFU_LOG2, q) / 65536.0 - np.log2(q / 65536.0)).max()
ok &= e < 1e-3; print('SFU  log2 of 512 numbers vs numpy: max error %.1e  %s' % (e, e < 1e-3))
print('SELFTEST PASS' if ok else 'SELFTEST FAIL')
