"""board: one frame of the video cleaner on the TME vs numpy, with timing."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import core as cc
from run_job import tme_blocked
from fulcrum import Fulcrum
fc = Fulcrum(); m = cc.load_model(os.path.join(os.path.dirname(HERE), 'models', (sys.argv[1] if len(sys.argv) > 1 else 'video') + '_int8.npz'))
Y = np.load(os.path.join(os.path.dirname(HERE), 'jobs', 'TEST', 'y.npy'), mmap_mode='r'); T = np.load(os.path.join(os.path.dirname(HERE), 'jobs', 'TEST', 'truth_y.npy'), mmap_mode='r')
mmb = tme_blocked(fc, m)
for k in (0,):
    y = np.array(Y[k]); fc.tme.busy = 0.0
    t0 = time.time(); a = cc.video_clean_y(y, m, mmb); t1 = time.time(); b = cc.video_clean_y(y, m); t2 = time.time()
    print('frame %d: FPGA %.2f s (TME busy %.2f s), numpy on ARM %.2f s, bit-exact %s, PSNR noisy %.2f -> cleaned %.2f dB' % (
        k, t1 - t0, fc.tme.busy, t2 - t1, np.array_equal(a, b), cc.psnr(T[k], y), cc.psnr(T[k], a)))
