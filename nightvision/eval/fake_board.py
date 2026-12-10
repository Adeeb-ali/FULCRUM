"""A software copy of the Fulcrum TME (same buffers, registers and memory layout as the FPGA), so the board
program's TME code can be tested on the PC.   python fake_board.py

Checks: TMEmm (board/run_nightvision.py) on the fake TME == numpy, for every layer shape of both models,
and the whole vision pipeline on one ExDark photo gives the same fingerprint as pure numpy.
"""
import os, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); NV = os.path.dirname(HERE); ROOT = os.path.dirname(NV)
for p in (NV, os.path.join(NV, 'board'), os.path.join(ROOT, 'cleaner'), os.path.join(ROOT, 'board'), os.path.join(NV, 'export')):
    sys.path.insert(0, p)

# fulcrum.py imports pynq (board only): give it a stand-in module
pynq = types.ModuleType('pynq')
pynq.Overlay = object
pynq.allocate = lambda shape, dtype: np.zeros(shape, dtype=dtype)
sys.modules['pynq'] = pynq
import fulcrum                                  # noqa: E402


class FakeTME(fulcrum.TME):
    """the TME's behaviour in numpy: C = A x W from the tile-major buffers, exactly as the hardware reads them."""

    def __init__(self):
        self.regs = {}; self.busy = 0.0; self.last_hw_time = 0.0
        self.a = np.zeros(self.WORDS, np.uint64); self.wb = np.zeros(self.WORDS, np.uint64); self.c = np.zeros(self.WORDS, np.int32)

    def w(self, off, v): self.regs[off] = int(v) & 0xFFFFFFFF
    def w64(self, off, addr): self.regs[off] = addr
    def r(self, off): return self.regs.get(off, 0)
    def ret(self): return 0

    def start_wait(self, timeout=10.0):
        M, N, K = self.regs[0x54], self.regs[0x5c], self.regs[0x64]
        assert M % 8 == 0 and N % 8 == 0 and K <= 2048 and M * N <= self.WORDS
        A = self.a.view(np.int8)[:M * K].reshape(M // 8, K, 8).transpose(0, 2, 1).reshape(M, K).astype(np.int64)
        wb = self.wb.view(np.uint8)[:N * K].reshape(N // 8, K, 8).transpose(1, 0, 2).reshape(K, N).astype(np.int64)
        h = ((wb >> 4) & 0xF); l = wb & 0xF
        h = np.where(h > 7, h - 16, h); l = np.where(l > 7, l - 16, l)
        self.c[:M * N] = A.dot(16 * h + l).reshape(-1).astype(np.int32)


fulcrum.phys = lambda buf: 0
fulcrum.to_dev = lambda buf: None
fulcrum.from_dev = lambda buf: None


def main():
    import run_nightvision as rn
    rn.phys = fulcrum.phys; rn.to_dev = fulcrum.to_dev; rn.from_dev = fulcrum.from_dev
    import nv_core as nc, pipeline as pl
    from export_int8 import exdark_split, load_fit
    M = pl.load_models(os.path.join(NV, 'models'))
    t = FakeTME(); mm = rn.TMEmm(t)
    rs = np.random.RandomState(0); bad = 0; n = 0
    for gname in ('dce', 'yolo'):
        for node in M[gname]['nodes']:
            if node['op'] != 'conv':
                continue
            Ws = list(node['W']) if node['dw'] else [node['W']]
            for W in Ws[:1]:
                K = W.shape[0]
                A = rs.randint(-128, 128, (rs.randint(1, 3000), K)).astype(np.int8)
                n += 1; bad += not np.array_equal(mm(A, W), nc.mm_numpy(A, W))
    print('TMEmm on the fake TME == numpy: %d/%d layer shapes' % (n - bad, n))

    class FakeFC(object):
        pass
    fc = FakeFC(); fc.tme = t
    import run_job
    run_job.to_dev = fulcrum.to_dev; run_job.from_dev = fulcrum.from_dev; run_job.phys = fulcrum.phys
    mmb = run_job.tme_blocked(fc, M['clean'])
    img, _ = load_fit(exdark_split(2)[3][0])
    a = pl.see(img, M, mm, mmb); b = pl.see(img, M)
    print('whole vision pipeline, fake TME vs numpy: fingerprints %s / %s -> %s; TME calls for one photo: %d'
          % (a['fingerprint'], b['fingerprint'], 'IDENTICAL' if a['fingerprint'] == b['fingerprint'] else 'DIFFERENT', mm.calls))
    print('objects:', nc.describe_objects(a['boxes'], a['cls'], a['score'], img.shape[1], img.shape[0]))
    return bad == 0 and a['fingerprint'] == b['fingerprint']


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
