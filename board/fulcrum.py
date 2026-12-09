"""fulcrum.py - PYNQ-Z2 drivers, golden models and tests for the five Fulcrum engines.

Works on PYNQ 2.5 (Python 3.6, numpy 1.13) and newer.

    from fulcrum import *
    fc = Fulcrum()                # loads overlay/fulcrum.bit (+ .hwh)
    fc.keccak.sha3_256(b"abc")    # each engine has a small driver
    test_keccak(fc)               # each engine has a test suite -> Report

Register offsets come from the HLS drivers (HLS/<unit>/work/hls/impl/ip/drivers/*/src/x*_hw.h).
"""
import os
import time
import math
import random
import hashlib
import numpy as np
from pynq import Overlay, allocate

HERE = os.path.dirname(os.path.abspath(__file__))
BITFILE = os.path.join(HERE, 'overlay', 'fulcrum.bit')


# ----------------------------------------------------------------------------
# Common helpers
# ----------------------------------------------------------------------------
def phys(buf):
    """Physical (bus) address of a pynq buffer."""
    for name in ('physical_address', 'device_address'):
        if hasattr(buf, name):
            return int(getattr(buf, name))
    raise AttributeError('buffer has no physical address')


def to_dev(buf):
    if hasattr(buf, 'sync_to_device'):
        buf.sync_to_device()
    elif hasattr(buf, 'flush'):
        buf.flush()


def from_dev(buf):
    if hasattr(buf, 'sync_from_device'):
        buf.sync_from_device()
    elif hasattr(buf, 'invalidate'):
        buf.invalidate()


def s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def sx(v, w):
    """Sign-extend the low w bits of v."""
    v &= (1 << w) - 1
    return v - (1 << w) if v & (1 << (w - 1)) else v


class Report:
    """Collects PASS/FAIL lines for one test suite."""

    def __init__(self, title):
        self.title, self.rows = title, []
        print('== %s ==' % title)

    def check(self, name, ok, detail=''):
        self.rows.append((name, bool(ok), detail))
        print('  %-52s %s  %s' % (name, 'PASS' if ok else 'FAIL', detail))
        return ok

    @property
    def passed(self):
        return sum(ok for _, ok, _ in self.rows)

    @property
    def ok(self):
        return self.passed == len(self.rows)

    def summary(self):
        s = '%s: %d/%d passed' % (self.title, self.passed, len(self.rows))
        print(s)
        return s


class Engine:
    """AXI-Lite control of one HLS block (ap_ctrl_hs)."""

    def __init__(self, ip):
        self.ip = ip
        self.last_hw_time = 0.0
        self.busy = 0.0          # total start->done time seen by the ARM (reset it yourself)

    def w(self, off, v):
        self.ip.write(off, int(v) & 0xFFFFFFFF)

    def w64(self, off, addr):
        self.ip.write(off, addr & 0xFFFFFFFF)
        self.ip.write(off + 4, (addr >> 32) & 0xFFFFFFFF)

    def r(self, off):
        return self.ip.read(off)

    def start_wait(self, timeout=10.0):
        t0 = time.time()
        self.ip.write(0x00, 1)
        while not (self.ip.read(0x00) & 0x2):
            if time.time() - t0 > timeout:
                raise RuntimeError('%s: timeout, ctrl=0x%x' % (type(self).__name__, self.ip.read(0)))
        self.last_hw_time = time.time() - t0
        self.busy += self.last_hw_time

    def ret(self):
        return s32(self.ip.read(0x10))


# ----------------------------------------------------------------------------
# Keccak
# ----------------------------------------------------------------------------
class Keccak(Engine):
    RESET, ABSORB, SQUEEZE, SQUEEZE_P, PERMUTE = range(5)
    IN_WORDS = 7168          # input area (words 0 .. 7167), multiple of every rate
    OUT_OFF = 7168           # squeeze area

    def __init__(self, ip):
        super().__init__(ip)
        self.buf = allocate(shape=(8192,), dtype=np.uint32)

    def cmd(self, op, slot=0, rate=136, nblocks=0, off=0):
        self.w(0x18, op); self.w(0x20, slot); self.w(0x28, rate); self.w(0x30, nblocks)
        self.w64(0x38, phys(self.buf)); self.w(0x44, off)
        self.start_wait()
        r = self.ret()
        if r != 0:
            raise RuntimeError('keccak returned %d' % r)

    @staticmethod
    def pad(msg, rate, ds):
        p = bytearray(msg) + bytearray([ds])
        p += bytearray((-len(p)) % rate)
        p[-1] |= 0x80
        return bytes(p)

    def absorb(self, slot, data, rate):
        """data: padded bytes, length a multiple of rate."""
        step = (self.IN_WORDS * 4 // rate) * rate
        for i in range(0, len(data), step):
            chunk = data[i:i + step]
            self.buf[:len(chunk) // 4] = np.frombuffer(chunk, dtype='<u4')
            to_dev(self.buf)
            self.cmd(self.ABSORB, slot, rate, len(chunk) // rate, 0)

    def squeeze(self, slot, rate, outlen):
        out, first = bytearray(), True
        while len(out) < outlen:
            self.cmd(self.SQUEEZE if first else self.SQUEEZE_P, slot, rate, 0, self.OUT_OFF)
            first = False
            from_dev(self.buf)
            out += self.buf[self.OUT_OFF:self.OUT_OFF + rate // 4].astype('<u4').tobytes()
        return bytes(out[:outlen])

    def hash(self, msg, rate, ds, outlen, slot=0):
        self.cmd(self.RESET, slot, rate)
        self.absorb(slot, self.pad(msg, rate, ds), rate)
        return self.squeeze(slot, rate, outlen)

    def sha3_256(self, m, slot=0): return self.hash(m, 136, 0x06, 32, slot)
    def sha3_512(self, m, slot=0): return self.hash(m, 72, 0x06, 64, slot)
    def shake128(self, m, n, slot=0): return self.hash(m, 168, 0x1F, n, slot)
    def shake256(self, m, n, slot=0): return self.hash(m, 136, 0x1F, n, slot)


def test_keccak(fc, n_random=40):
    k, rep = fc.keccak, Report('Keccak (SHA-3 / SHAKE)')
    kats = [
        ('SHA3-256("")', k.sha3_256(b''), 'a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a'),
        ('SHA3-256("abc")', k.sha3_256(b'abc'), '3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532'),
        ('SHA3-512("abc")', k.sha3_512(b'abc'),
         'b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d2712e10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec53f0'),
        ('SHAKE128("",32)', k.shake128(b'', 32), '7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26'),
        ('SHAKE256("",32)', k.shake256(b'', 32), '46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f'),
    ]
    for name, got, exp in kats:
        rep.check('NIST KAT ' + name, got.hex() == exp)

    rnd = random.Random(1)
    variants = [('SHA3-256', lambda m, s: k.sha3_256(m, s), lambda m: hashlib.sha3_256(m).digest()),
                ('SHA3-512', lambda m, s: k.sha3_512(m, s), lambda m: hashlib.sha3_512(m).digest()),
                ('SHAKE128', lambda m, s: k.shake128(m, 500, s), lambda m: hashlib.shake_128(m).digest(500)),
                ('SHAKE256', lambda m, s: k.shake256(m, 300, s), lambda m: hashlib.shake_256(m).digest(300))]
    for name, hw, sw in variants:
        ok = 0
        for t in range(n_random):
            m = bytes(rnd.getrandbits(8) for _ in range(rnd.randrange(0, 700)))
            ok += hw(m, t % 4) == sw(m)
        rep.check('%s random messages vs hashlib' % name, ok == n_random, '%d/%d' % (ok, n_random))

    big = bytes(rnd.getrandbits(8) for _ in range(100000))
    rep.check('SHA3-256 of 100 kB (multi-chunk absorb)', k.sha3_256(big) == hashlib.sha3_256(big).digest())

    # four workloads interleaved block by block on the four state slots
    msgs = [bytes(rnd.getrandbits(8) for _ in range(168 * 5 - 3)) for _ in range(4)]
    pads = [Keccak.pad(m, 168, 0x1F) for m in msgs]
    for s in range(4):
        k.cmd(Keccak.RESET, s, 168)
    for b in range(5):
        for s in range(4):
            k.absorb(s, pads[s][168 * b:168 * (b + 1)], 168)
    ok = sum(k.squeeze(s, 168, 32) == hashlib.shake_128(msgs[s]).digest(32) for s in range(4))
    rep.check('4 slots interleaved, no state leaks', ok == 4, '%d/4' % ok)

    k.cmd(Keccak.RESET, 2, 168)
    rep.check('RESET clears a slot', k.squeeze(2, 168, 168) == bytes(168))
    rep.summary()
    return rep


# ----------------------------------------------------------------------------
# TMU (tensor MAC unit test harness)
# ----------------------------------------------------------------------------
TMU_DOT, TMU_MAC, TMU_QCLIP, TMU_RELU, TMU_MAX, TMU_ADD, TMU_MODMUL, TMU_CMUL = range(8)
INT8, INT4, INT16 = 0, 1, 2
MLKEM_MOD = (3329, 5039, 12)
MLDSA_MOD = (8380417, 8396807, 23)


class TMU(Engine):
    MAXREC = 10000

    def __init__(self, ip):
        super().__init__(ip)
        self.prog = allocate(shape=(4 * self.MAXREC,), dtype=np.uint32)
        self.res = allocate(shape=(self.MAXREC,), dtype=np.uint32)

    def run(self, records, mod=MLKEM_MOD):
        """records: list of (op, fcmode, rs1, rs2, rs3) -> list of rd (uint32)."""
        n = len(records)
        assert 0 < n <= self.MAXREC
        arr = np.array([[op | (fm << 8), a & 0xFFFFFFFF, b & 0xFFFFFFFF, c & 0xFFFFFFFF]
                        for op, fm, a, b, c in records], dtype=np.uint32)
        self.prog[:4 * n] = arr.reshape(-1)
        to_dev(self.prog)
        self.w64(0x10, phys(self.prog)); self.w64(0x1c, phys(self.res))
        self.w(0x28, n); self.w(0x30, mod[0]); self.w(0x38, mod[1]); self.w(0x40, mod[2])
        self.start_wait()
        from_dev(self.res)
        return [int(v) for v in self.res[:n]]


def tmu_golden(op, fm, a, b, c, mod=MLKEM_MOD):
    """Bit-exact Python model of tmu_core()."""
    prec, rnd = fm & 3, (fm >> 2) & 1
    W = 4 if prec == INT4 else (16 if prec == INT16 else 8)
    a &= 0xFFFFFFFF; b &= 0xFFFFFFFF; c &= 0xFFFFFFFF

    def sat32(x): return max(-2 ** 31, min(2 ** 31 - 1, x))

    def dot():
        return sum(sx(a >> (W * i), W) * sx(b >> (W * i), W) for i in range(32 // W))

    if op == TMU_DOT:
        return sat32(dot()) & 0xFFFFFFFF
    if op == TMU_MAC:
        return sat32(s32(c) + dot()) & 0xFFFFFFFF
    if op == TMU_QCLIP:
        x, sh = s32(a), b & 31
        if rnd and sh:
            x += 1 << (sh - 1)
        x >>= sh
        hi = 7 if prec == INT4 else (32767 if prec == INT16 else 127)
        return max(-hi - 1, min(hi, x)) & 0xFFFFFFFF
    if op in (TMU_RELU, TMU_MAX, TMU_ADD):
        r, hi, lo = 0, (1 << (W - 1)) - 1, -(1 << (W - 1))
        for i in range(32 // W):
            x, y = sx(a >> (W * i), W), sx(b >> (W * i), W)
            o = max(x, 0) if op == TMU_RELU else (max(x, y) if op == TMU_MAX else max(lo, min(hi, x + y)))
            r |= (o & ((1 << W) - 1)) << (W * i)
        return r
    if op == TMU_MODMUL:
        return ((a & 0xFFFFFF) * (b & 0xFFFFFF)) % mod[0]
    if op == TMU_CMUL:
        ar, ai, br, bi = sx(a, 16), sx(a >> 16, 16), sx(b, 16), sx(b >> 16, 16)
        re, im = ar * br - ai * bi, ar * bi + ai * br
        if rnd:
            re += 1 << 14; im += 1 << 14
        re = max(-32768, min(32767, re >> 15)); im = max(-32768, min(32767, im >> 15))
        return ((im & 0xFFFF) << 16) | (re & 0xFFFF)
    return 0


TMU_EDGE = [0, 0xFFFFFFFF, 0x7FFFFFFF, 0x80000000, 0x7F7F7F7F, 0x80808080, 0x77777777,
            0x88888888, 0x7FFF7FFF, 0x80008000, 0x00010001, 0x01010101]


def test_tmu(fc, n=300):
    t, rep = fc.tmu, Report('TMU (packed INT8/INT4/INT16, modmul, cmul)')
    rnd = random.Random(7)
    names = ['dot', 'mac', 'qclip', 'relu', 'max', 'add', 'modmul', 'cmul']
    total_ok = total = 0
    for op in range(8):
        for mod in ([MLKEM_MOD, MLDSA_MOD] if op == TMU_MODMUL else [MLKEM_MOD]):
            recs = []
            for i in range(n):
                fm = rnd.randrange(3) | (rnd.randrange(2) << 2)
                if op == TMU_MODMUL:
                    a, b = rnd.randrange(mod[0]), rnd.randrange(mod[0])
                else:
                    a = TMU_EDGE[i] if i < len(TMU_EDGE) else rnd.getrandbits(32)
                    b = TMU_EDGE[-1 - i] if i < len(TMU_EDGE) else rnd.getrandbits(32)
                    if op == TMU_QCLIP and i >= len(TMU_EDGE):
                        b = rnd.randrange(32)
                c = rnd.getrandbits(32)
                recs.append((op, fm, a, b, c))
            hw = t.run(recs, mod)
            ok = sum(h == tmu_golden(*r, mod=mod) for h, r in zip(hw, recs))
            label = names[op] + ('' if op != TMU_MODMUL else (' q=%d' % mod[0]))
            rep.check('%-14s %d vectors (edge + random) vs model' % (label, n), ok == n, '%d/%d' % (ok, n))
            total_ok += ok; total += n
    # a known answer you can check by hand
    rd = t.run([(TMU_DOT, INT8, 0x04030201, 0x01010101, 0)])[0]
    rep.check('dot INT8 [1,2,3,4].[1,1,1,1] = 10', rd == 10, 'got %d' % s32(rd))
    rd = t.run([(TMU_MODMUL, 0, 1729, 1729, 0)])[0]
    rep.check('modmul 1729*1729 mod 3329', rd == 1729 * 1729 % 3329, 'got %d' % rd)
    rep.summary()
    return rep


# ----------------------------------------------------------------------------
# SFU (special functions, Q16.16)
# ----------------------------------------------------------------------------
SFU_EXP2, SFU_LOG2, SFU_RECIP, SFU_RSQRT, SFU_SIN, SFU_COS, SFU_SIGM, SFU_TANH, SFU_GELU = range(9)
SFU_NAMES = ['exp2', 'log2', 'recip', 'rsqrt', 'sin', 'cos', 'sigmoid', 'tanh', 'gelu']
Q16 = 65536.0


class SFU(Engine):
    MAX = 512

    def __init__(self, ip):
        super().__init__(ip)
        self.inb = allocate(shape=(4096,), dtype=np.int32)
        self.outb = allocate(shape=(4096,), dtype=np.int32)

    def _regs(self, func, count, ramp, x0, dx, sx_):
        self.w(0x18, func); self.w(0x20, count); self.w(0x28, ramp)
        self.w(0x30, x0); self.w(0x38, dx)
        self.w64(0x40, phys(self.inb)); self.w64(0x4c, phys(self.outb))
        self.w(0x58, 0); self.w(0x60, 0); self.w(0x68, sx_)

    def scalar(self, func, x):
        """x, result: int Q16.16 (sin/cos: phase in turns, 2^32 = 1 turn)."""
        self._regs(func, 0, 0, 0, 0, x)
        self.start_wait()
        return s32(self.r(0x70))

    def vector(self, func, xs):
        xs = np.asarray(xs, dtype=np.int64)
        out = np.empty(len(xs), dtype=np.int32)
        for i in range(0, len(xs), self.MAX):
            chunk = xs[i:i + self.MAX]
            self.inb[:len(chunk)] = (chunk & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
            to_dev(self.inb)
            self._regs(func, len(chunk), 0, 0, 0, 0)
            self.start_wait()
            from_dev(self.outb)
            out[i:i + len(chunk)] = self.outb[:len(chunk)]
        return out

    def ramp(self, func, x0, dx, count):
        assert 0 < count <= self.MAX
        self._regs(func, count, 1, x0, dx, 0)
        self.start_wait()
        from_dev(self.outb)
        return np.array(self.outb[:count])


def sfu_ref(f, x):
    v = x / Q16
    if f == SFU_EXP2: return 2.0 ** v
    if f == SFU_LOG2: return math.log2(v)
    if f == SFU_RECIP: return 1.0 / v
    if f == SFU_RSQRT: return 1.0 / math.sqrt(v)
    if f == SFU_SIN: return math.sin(2 * math.pi * ((x & 0xFFFFFFFF) / 4294967296.0))
    if f == SFU_COS: return math.cos(2 * math.pi * ((x & 0xFFFFFFFF) / 4294967296.0))
    if f == SFU_SIGM: return 1.0 / (1.0 + math.exp(-v))
    if f == SFU_TANH: return math.tanh(v)
    if f == SFU_GELU: return 0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0)))


def sfu_pick(f, rnd):
    u = rnd.random()
    if f == SFU_EXP2: return int((-16 + 30.9 * u) * Q16)
    if f in (SFU_LOG2, SFU_RSQRT): return max(1, int(2.0 ** (-16 + 31 * u) * Q16))
    if f == SFU_RECIP:
        v = int(2.0 ** (-1 + 16 * u) * Q16)
        return v if rnd.random() < 0.5 else -v
    if f in (SFU_SIN, SFU_COS): return s32(rnd.getrandbits(32))
    return int((-10 + 20 * u) * Q16)


# pass limits, same as the HLS testbench
SFU_MAX_REL = [2e-4, 0, 3e-4, 3e-4, 0, 0, 0, 0, 0]
SFU_MAX_ABS = [0, 4e-5, 0, 0, 1e-4, 1e-4, 1e-4, 2e-4, 2e-4]


def test_sfu(fc, n=2048):
    s, rep = fc.sfu, Report('SFU (Q16.16 special functions)')
    rnd = random.Random(3)
    for f in range(9):
        xs = [sfu_pick(f, rnd) for _ in range(n)]
        ys = s.vector(f, xs)
        worst_abs = worst_norm = 0.0
        for x, y in zip(xs, ys):
            r = sfu_ref(f, x)
            ae = abs(y / Q16 - r)
            worst_abs = max(worst_abs, ae)
            if SFU_MAX_REL[f]:
                worst_norm = max(worst_norm, ae / max(SFU_MAX_REL[f] * abs(r), 1 / Q16))
        ok = worst_norm <= 1.0 if SFU_MAX_REL[f] else worst_abs <= SFU_MAX_ABS[f]
        rep.check('%-8s %d inputs, accuracy' % (SFU_NAMES[f], n), ok,
                  'max abs err %.2e' % worst_abs + ('' if not SFU_MAX_REL[f] else ', norm %.2f' % worst_norm))
        sc = [s.scalar(f, x) for x in xs[:16]]
        rep.check('%-8s scalar job == vector job' % SFU_NAMES[f], sc == [int(v) for v in ys[:16]])
    edges = [(SFU_EXP2, 0, 65536, '2^0 = 1'), (SFU_EXP2, 15 << 16, 2147483647, '2^15 saturates'),
             (SFU_LOG2, 65536, 0, 'log2(1) = 0'), (SFU_LOG2, 0, -2 ** 31, 'log2(0) = min'),
             (SFU_LOG2, 1 << 20, 4 << 16, 'log2(16) = 4'), (SFU_RECIP, 0, 2147483647, '1/0 saturates'),
             (SFU_RECIP, 2 << 16, 32768, '1/2 = 0.5'), (SFU_RSQRT, 4 << 16, 32768, '1/sqrt(4) = 0.5'),
             (SFU_SIN, 0x40000000, 65536, 'sin(90 deg) = 1'), (SFU_COS, 0, 65536, 'cos(0) = 1'),
             (SFU_SIGM, 0, 32768, 'sigmoid(0) = 0.5'), (SFU_TANH, -(20 << 16), -65536, 'tanh(-20) = -1'),
             (SFU_GELU, 20 << 16, 20 << 16, 'gelu(20) = 20')]
    bad = [(w, s.scalar(f, x)) for f, x, e, w in edges if abs(s.scalar(f, x) - e) > 1]
    rep.check('%d edge cases (saturation, exact points)' % len(edges), not bad, str(bad) if bad else '')
    sine = s.ramp(SFU_SIN, 0, 1 << 24, 256)
    ref = np.sin(2 * np.pi * np.arange(256) / 256)
    rep.check('ramp job: 256-sample sine oscillator', np.max(np.abs(sine / Q16 - ref)) < 1e-4,
              'max err %.1e' % np.max(np.abs(sine / Q16 - ref)))
    rep.summary()
    return rep


# ----------------------------------------------------------------------------
# BFU (FFT + ML-KEM / ML-DSA NTT)
# ----------------------------------------------------------------------------
BFU_CLEAR, BFU_LOAD, BFU_STORE, BFU_FFT, BFU_NTT, BFU_PWMUL = range(6)
Q_KEM, Q_DSA = 3329, 8380417


class BFU(Engine):
    OUT = 4096   # store area in the shared buffer
    PW = 6144    # pointwise operand area

    def __init__(self, ip):
        super().__init__(ip)
        self.buf = allocate(shape=(8192,), dtype=np.uint32)

    def cmd(self, op, set_=0, base_a=0, base_d=0, n=0, qsel=0, flag=0, off=0):
        self.w(0x18, op); self.w(0x20, set_); self.w(0x28, base_a); self.w(0x30, base_d)
        self.w(0x38, n); self.w(0x40, qsel); self.w(0x48, flag)
        self.w64(0x50, phys(self.buf)); self.w(0x5c, off)
        self.start_wait()
        return self.ret()

    def load(self, set_, base, words):
        words = np.asarray(words, dtype=np.int64) & 0xFFFFFFFF
        self.buf[:len(words)] = words.astype(np.uint32)
        to_dev(self.buf)
        return self.cmd(BFU_LOAD, set_, base, 0, len(words), 0, 0, 0)

    def store(self, set_, base, n, bitrev=False):
        self.cmd(BFU_STORE, set_, base, 0, n, 0, int(bitrev), self.OUT)
        from_dev(self.buf)
        return np.array(self.buf[self.OUT:self.OUT + n])

    # ---- NTT ----
    def ntt(self, poly, dsa=False, inverse=False, set_=0, base=0):
        self.load(set_, base, poly)
        self.cmd(BFU_NTT, set_, base, 0, 256, int(dsa), int(inverse))
        return self.store(set_, base, 256).astype(np.int64)

    def poly_mul(self, a, b, dsa=False, set_=2):
        """a * b mod (X^256 + 1, q) on the engine: NTT(a), NTT(b), pointwise, INTT."""
        bh = self.ntt(b, dsa, set_=set_, base=256)
        self.load(set_, 0, a)
        self.cmd(BFU_NTT, set_, 0, 0, 256, int(dsa), 0)
        self.buf[self.PW:self.PW + 256] = bh.astype(np.uint32)
        to_dev(self.buf)
        self.cmd(BFU_PWMUL, set_, 0, 512, 256, int(dsa), 0, self.PW)
        self.cmd(BFU_NTT, set_, 512, 0, 256, int(dsa), 1)
        return self.store(set_, 512, 256).astype(np.int64)

    # ---- FFT ----
    def fft(self, x, inverse=False, set_=0, base=0):
        """x: complex array, |re|,|im| < 1, n = 4..512. Returns X (natural order, true scale)."""
        n = len(x)
        self.load(set_, base, cpack(x))
        e = self.cmd(BFU_FFT, set_, base, 0, n, 0, 0)
        y = cunpack(self.store(set_, base, n, bitrev=True)) * (2.0 ** e)
        return y, e


def cpack(x):
    x = np.asarray(x, dtype=np.complex128)
    re = np.clip(np.round(x.real * 32768), -32768, 32767).astype(np.int64)
    im = np.clip(np.round(x.imag * 32768), -32768, 32767).astype(np.int64)
    return ((im & 0xFFFF) << 16) | (re & 0xFFFF)


def cunpack(w):
    w = np.asarray(w, dtype=np.int64)
    re = ((w & 0xFFFF) ^ 0x8000) - 0x8000
    im = (((w >> 16) & 0xFFFF) ^ 0x8000) - 0x8000
    return (re + 1j * im) / 32768.0


def _brv(x, bits):
    return int('{:0{}b}'.format(x, bits)[::-1], 2)


def kem_ntt_ref(f):
    f, q, k = [int(v) for v in f], Q_KEM, 1
    ln = 128
    while ln >= 2:
        for st in range(0, 256, 2 * ln):
            z = pow(17, _brv(k, 7), q); k += 1
            for j in range(st, st + ln):
                t = z * f[j + ln] % q
                f[j + ln] = (f[j] - t) % q
                f[j] = (f[j] + t) % q
        ln //= 2
    return np.array(f, dtype=np.int64)


def dsa_ntt_ref(w):
    w, q, m = [int(v) for v in w], Q_DSA, 0
    ln = 128
    while ln >= 1:
        for st in range(0, 256, 2 * ln):
            m += 1
            z = pow(1753, _brv(m, 8), q)
            for j in range(st, st + ln):
                t = z * w[j + ln] % q
                w[j + ln] = (w[j] - t) % q
                w[j] = (w[j] + t) % q
        ln //= 2
    return np.array(w, dtype=np.int64)


def negacyclic(a, b, q):
    """a * b mod (X^256 + 1, q), exact in int64 via split convolution."""
    a = np.asarray(a, dtype=np.int64) % q
    b = np.asarray(b, dtype=np.int64) % q
    # split b into 12-bit halves so no partial sum overflows int64
    lo, hi = b & 0xFFF, b >> 12
    c = (np.convolve(a, lo) % q + (np.convolve(a, hi) % q) * 4096) % q
    c = np.concatenate([c, [0]])
    return (c[:256] - c[256:512]) % q


def snr_db(ref, got):
    pe = np.sum(np.abs(ref - got) ** 2)
    return 200.0 if pe == 0 else 10 * np.log10(np.sum(np.abs(ref) ** 2) / pe)


def test_bfu(fc, nt=6):
    b, rep = fc.bfu, Report('BFU (FFT, ML-KEM / ML-DSA NTT)')
    rs = np.random.RandomState(11)
    for dsa in (0, 1):
        q, ref = (Q_DSA, dsa_ntt_ref) if dsa else (Q_KEM, kem_ntt_ref)
        name = 'ML-DSA' if dsa else 'ML-KEM'
        okf = okrt = 0
        for t in range(nt):
            a = rs.randint(0, q, 256).astype(np.int64)
            hw = b.ntt(a, dsa, set_=t % 3, base=256 * (t % 4))
            okf += np.array_equal(hw, ref(a))
            back = b.ntt(hw, dsa, inverse=True, set_=t % 3, base=256 * (t % 4))
            okrt += np.array_equal(back, a)
        rep.check('%s NTT vs FIPS reference' % name, okf == nt, '%d/%d' % (okf, nt))
        rep.check('%s INTT(NTT(a)) == a' % name, okrt == nt, '%d/%d' % (okrt, nt))
        okp = 0
        for t in range(nt):
            x, y = rs.randint(0, q, 256), rs.randint(0, q, 256)
            okp += np.array_equal(b.poly_mul(x, y, dsa), negacyclic(x, y, q))
        rep.check('%s polynomial product == schoolbook' % name, okp == nt, '%d/%d' % (okp, nt))
    for n in (16, 64, 256, 512):
        worst = 1e9
        for t in range(3):
            x = cunpack(cpack((rs.rand(n) - 0.5) * 1.9 + 1j * (rs.rand(n) - 0.5) * 1.9))
            X, _ = b.fft(x, set_=t % 3)
            worst = min(worst, snr_db(np.fft.fft(x), X))
        rep.check('FFT %3d-point vs numpy.fft' % n, worst > 55, 'SNR %.1f dB' % worst)
    n = 512
    X, _ = b.fft(0.9 * np.cos(2 * np.pi * 37 * np.arange(n) / n))
    pk = int(np.argmax(np.abs(X[:n // 2])))
    rep.check('pure tone bin 37 -> peak bin', pk == 37 and abs(abs(X[pk]) - 230.4) < 1.0,
              'peak %d |X| %.1f' % (pk, abs(X[pk])))
    sig = np.sin(2 * np.pi * 5 * np.arange(n) / n) + 0.3 * np.sin(2 * np.pi * 81 * np.arange(n) / n)
    Xq, eq = b.fft(cunpack(cpack(0.01 * sig)))
    Xl, el = b.fft(cunpack(cpack(0.7 * sig)))
    rep.check('block floating point: quiet signal keeps detail', eq < el,
              'exp quiet %d, loud %d' % (eq, el))
    p0, p2 = rs.randint(0, 2 ** 31, 1024), rs.randint(0, 2 ** 31, 1024)
    b.load(0, 0, p0); b.load(2, 0, p2)
    b.load(1, 0, rs.randint(0, 2 ** 31, 1024))
    b.cmd(BFU_FFT, 1, 0, 0, 512, 0, 0)
    rep.check('work in set 1 leaves sets 0 and 2 untouched',
              np.array_equal(b.store(0, 0, 1024), p0) and np.array_equal(b.store(2, 0, 1024), p2))
    b.cmd(BFU_CLEAR, 1)
    rep.check('CLEAR zeroes a set', not b.store(1, 0, 1024).any())
    rep.check('bad arguments rejected (-1)',
              b.cmd(BFU_FFT, 0, 0, 0, 100) == -1 and b.cmd(BFU_NTT, 0, 100, 0, 256) == -1)
    rep.summary()
    return rep


# ----------------------------------------------------------------------------
# TME (8 x 8 matrix engine)
# ----------------------------------------------------------------------------
class TME(Engine):
    WORDS = 65536

    def __init__(self, ip):
        super().__init__(ip)
        self.a = allocate(shape=(self.WORDS,), dtype=np.uint64)
        self.wb = allocate(shape=(self.WORDS,), dtype=np.uint64)
        self.c = allocate(shape=(self.WORDS,), dtype=np.int32)

    @staticmethod
    def split(W):
        """INT8 weights in [-128, 119] -> nibble planes (h, l) with W = 16 h + l."""
        W = np.asarray(W, dtype=np.int64)
        h = np.floor_divide(W + 8, 16)
        return h, W - 16 * h

    def matmul(self, A, W, int4=False):
        """C = A (M x K, int8) x W (K x N, int8 in [-128, 119]); M, N multiples of 8."""
        A = np.asarray(A, dtype=np.int64); W = np.asarray(W, dtype=np.int64)
        M, K = A.shape; N = W.shape[1]
        assert M % 8 == 0 and N % 8 == 0 and K <= 2048
        assert (M // 8) * K <= self.WORDS and (N // 8) * K <= self.WORDS and M * N <= self.WORDS
        am = A.astype(np.int8).reshape(M // 8, 8, K).transpose(0, 2, 1).copy()
        h, l = self.split(W)
        wb = (((h & 0xF) << 4) | (l & 0xF)).astype(np.uint8)
        wm = wb.reshape(K, N // 8, 8).transpose(1, 0, 2).copy()
        self.a[:am.size // 8] = am.view(np.uint64).reshape(-1)
        self.wb[:wm.size // 8] = wm.view(np.uint64).reshape(-1)
        to_dev(self.a); to_dev(self.wb)
        self.w64(0x18, phys(self.a)); self.w64(0x24, phys(self.wb)); self.w64(0x30, phys(self.c))
        self.w(0x3c, 0); self.w(0x44, 0); self.w(0x4c, 0)
        self.w(0x54, M); self.w(0x5c, N); self.w(0x64, K); self.w(0x6c, N); self.w(0x74, int(int4))
        self.start_wait(timeout=30)
        r = self.ret()
        if r != 0:
            raise RuntimeError('tme returned %d' % r)
        from_dev(self.c)
        return np.array(self.c[:M * N]).reshape(M, N).astype(np.int64)


def test_tme(fc):
    t, rep = fc.tme, Report('TME (8x8 matrix engine, INT8 / INT4)')
    rs = np.random.RandomState(5)
    h, l = TME.split(np.arange(-128, 120))
    rep.check('nibble split exact for all 248 weights',
              np.array_equal(16 * h + l, np.arange(-128, 120)) and h.min() >= -8 and h.max() <= 7
              and l.min() >= -8 and l.max() <= 7)
    for M, N, K in [(8, 8, 1), (8, 8, 64), (16, 24, 37), (64, 64, 64), (32, 16, 300), (8, 16, 2048)]:
        for int4 in (False, True):
            A = rs.randint(-128, 128, (M, K)); W = rs.randint(-128, 120, (K, N))
            ref = A.dot(16 * TME.split(W)[0] if int4 else W)
            got = t.matmul(A, W, int4)
            rep.check('%3dx%3dx%4d %s bit-exact' % (M, N, K, 'INT4' if int4 else 'INT8'), np.array_equal(got, ref))
    A = np.full((8, 2048), -128); W = np.where(np.arange(2048 * 8).reshape(2048, 8) % 2, 119, -128)
    rep.check('extreme values K=2048: no overflow', np.array_equal(t.matmul(A, W), A.dot(W)))
    rep.summary()
    return rep


# ----------------------------------------------------------------------------
# Whole system
# ----------------------------------------------------------------------------
class Fulcrum:
    """Loads the overlay and wraps the five engines."""

    def __init__(self, bitfile=BITFILE, download=True):
        self.ov = Overlay(bitfile, download=download)
        names = self.ov.ip_dict.keys()

        def find(prefix):
            for n in names:
                if n.startswith(prefix):
                    return getattr(self.ov, n)
            raise KeyError('no IP named %s* in overlay: %s' % (prefix, sorted(names)))
        self.keccak = Keccak(find('keccak_unit'))
        self.tmu = TMU(find('tmu_test'))
        self.sfu = SFU(find('sfu_unit'))
        self.bfu = BFU(find('bfu_unit'))
        self.tme = TME(find('tme_unit'))

    def ips(self):
        return {n: hex(d['phys_addr']) for n, d in self.ov.ip_dict.items()}


def test_all(fc):
    reps = [test_keccak(fc), test_tmu(fc), test_sfu(fc), test_bfu(fc), test_tme(fc)]
    print('\n==== SUMMARY ====')
    for r in reps:
        r.summary()
    tot = sum(len(r.rows) for r in reps); ok = sum(r.passed for r in reps)
    print('TOTAL %d/%d checks passed' % (ok, tot))
    return reps
