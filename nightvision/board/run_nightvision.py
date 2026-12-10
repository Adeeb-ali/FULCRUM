"""run_nightvision.py - runs ON THE BOARD (PYNQ-Z2, as root): dark photos -> brighten, clean, detect on the
Fulcrum FPGA -> switch the FPGA to TinyChat-Z2 -> SmolLM2-135M writes what is in each photo.

    sudo python3 run_nightvision.py <job>          (nightvision/pc/nightvision.py uploads and starts it)

jobs/<job>/photos.npz    photo0, photo1, ... uint8 RGB, sides multiples of 16 (made on the PC)
jobs/<job>/info.json     names and sizes
writes jobs/<job>/result.npz (brightened + cleaned photos), result.json (objects, text, every time), progress in board.log

Phase 1  Fulcrum overlay      every product of the three vision models on the TME
         check                photo 0 again with numpy on the ARM: must be identical bit for bit (+ ARM-only time)
Phase 2  TinyChat-Z2 overlay  the whole LLM token step on the FPGA (tinychat_core), greedy decoding
Phase 3  switch timing        Fulcrum -> TinyChat -> Fulcrum, what one live photo would pay
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nv_core as nc                                   # noqa: E402
import pipeline as pl                                  # noqa: E402
from fulcrum import Fulcrum, TME, to_dev, from_dev, phys   # noqa: E402
from run_job import tme_blocked                        # noqa: E402   (the cleaner's TME path)

TINYCHAT_DIR = os.environ.get('TINYCHAT_DIR', '/home/xilinx/jupyter_notebooks/optimised_tinyllm')
MAX_NEW_TOKENS = int(os.environ.get('NV_TOKENS', '80'))


def log(msg):
    print(time.strftime('%H:%M:%S ') + msg)
    sys.stdout.flush()


class TMEmm(object):
    """mm(A, W) on the TME for any number of rows: A (P x K int8) x W (K x N int8, N multiple of 8).
    Weights are packed once per layer and only re-sent when the layer changes."""

    def __init__(self, tme):
        self.t = tme; self.packed = {}; self.loaded = None; self.calls = 0

    def pack(self, W):
        key = id(W)
        if key not in self.packed:
            K, N = W.shape
            h, l = TME.split(W)
            wb = (((h & 0xF) << 4) | (l & 0xF)).astype(np.uint8)
            self.packed[key] = (np.ascontiguousarray(wb.reshape(K, N // 8, 8).transpose(1, 0, 2)).view(np.uint64).reshape(-1), K, N, W)
        return key

    def __call__(self, A, W):
        t = self.t; key = self.pack(W); wp, K, N, _ = self.packed[key]
        P = A.shape[0]
        rows = max(8, min(TME.WORDS * 8 // K, TME.WORDS // N) // 8 * 8)
        out = np.empty((P, N), dtype=np.int64)
        if self.loaded != key:
            t.wb[:len(wp)] = wp; to_dev(t.wb); self.loaded = key
        for p0 in range(0, P, rows):
            a = A[p0:p0 + rows]; m = a.shape[0]; mp = -(-m // 8) * 8
            if mp != m:
                a = np.concatenate([a, np.zeros((mp - m, K), dtype=np.int8)])
            am = np.ascontiguousarray(a.astype(np.int8).reshape(mp // 8, 8, K).transpose(0, 2, 1))
            t.a[:mp * K // 8] = am.view(np.uint64).reshape(-1)
            to_dev(t.a)
            t.w64(0x18, phys(t.a)); t.w64(0x24, phys(t.wb)); t.w64(0x30, phys(t.c))
            t.w(0x3c, 0); t.w(0x44, 0); t.w(0x4c, 0)
            t.w(0x54, mp); t.w(0x5c, N); t.w(0x64, K); t.w(0x6c, N); t.w(0x74, 0)
            t.start_wait(timeout=30)
            if t.ret() != 0:
                raise RuntimeError('TME returned %d' % t.ret())
            from_dev(t.c)
            out[p0:p0 + m] = t.c[:m * N].reshape(m, N)          # straight from the buffer, no extra copy
            self.calls += 1
        return out


def vision(d, info, rep):
    log('PHASE 1  Fulcrum FPGA: brighten (Zero-DCE++) -> clean (Fulcrum cleaner) -> detect (YOLOX-nano)')
    t0 = time.time(); fc = Fulcrum(); t_load = time.time() - t0
    M = pl.load_models(os.path.join(HERE, 'models'))
    mm = TMEmm(fc.tme); mmb = tme_blocked(fc, M['clean'])
    photos = np.load(os.path.join(d, 'photos.npz'))
    rep['fulcrum_overlay_load_s'] = t_load
    out = {}; res_all = []
    for i, ph in enumerate(info['photos']):
        img = photos['photo%d' % i]
        fc.tme.busy = 0.0; mm.calls = 0
        r = pl.see(img, M, mm, mmb)
        h, w = img.shape[:2]
        sx, sy = ph['w0'] / float(w), ph['h0'] / float(h)
        facts = nc.describe_objects(r['boxes'], r['cls'], r['score'], w, h)
        res_all.append({'name': ph['name'], 'objects': pl.detections_json(r, w, h, sx, sy), 'facts': facts,
                        'fingerprint': r['fingerprint'], 'seconds': r['seconds'], 'tme_busy_s': fc.tme.busy,
                        'tme_calls': mm.calls})
        out['bright%d' % i] = r['bright']; out['clean%d' % i] = r['clean']
        s = r['seconds']
        log('  photo %d/%d %-28s brighten %.2f s  clean %.2f s  detect %.2f s   -> %s' % (
            i + 1, len(info['photos']), ph['name'][:28], s['brighten'], s['clean'], s['detect'], facts or 'nothing found'))
    np.savez_compressed(os.path.join(d, 'result.npz'), **out)
    rep['photos'] = res_all

    log('CHECK    photo 1 again, every product with numpy on the ARM (no FPGA)')
    ref = pl.see(photos['photo0'], M)
    same = ref['fingerprint'] == res_all[0]['fingerprint'] and np.array_equal(ref['clean'], out['clean0'])
    rep['check'] = {'fpga_equals_arm_numpy': bool(same), 'arm_only_seconds': ref['seconds']}
    log('  FPGA == ARM numpy, bit for bit: %s   (ARM-only times: brighten %.1f s, clean %.1f s, detect %.1f s)' % (
        same, ref['seconds']['brighten'], ref['seconds']['clean'], ref['seconds']['detect']))
    return fc


def words(rep):
    log('PHASE 2  TinyChat-Z2 FPGA: SmolLM2-135M writes the description (whole token step on the FPGA)')
    sys.path.insert(0, os.path.join(TINYCHAT_DIR, 'src'))
    from tinychat2 import TinyChat2
    t0 = time.time(); tc = TinyChat2(verbose=False); rep['tinychat_load_s'] = time.time() - t0
    log('  TinyChat ready (%.1f s: overlay + 172 MB weights)' % rep['tinychat_load_s'])
    for ph in rep['photos']:
        ph['llm_all'] = {}
        for style in nc.LLM_STYLES:
            prompt = nc.llm_prompt(ph['facts'], style)
            ids = tc.tok.encode(tc.tok.chat_prompt(prompt))
            out, t = tc.generate(ids, MAX_NEW_TOKENS)
            raw = tc.tok.decode(out)
            ph['llm_all'][style] = {'prompt': prompt, 'raw': raw, 'text': nc.tidy(raw), 'timing': t,
                                    'token_ids': [int(v) for v in out]}
            log('  %-24s %-9s %d tokens, %.1f tok/s: %s' % (ph['name'][:24], style, t['new_tokens'], t['tok_per_s'], nc.tidy(raw)[:80]))
        d = ph['llm_all']['describe']
        ph['prompt'], ph['text'], ph['llm'] = d['prompt'], d['text'], d['timing']
        ph['text_faithful'] = ph['llm_all']['faithful']['text']
    return tc


def switching(fc, tc, rep):
    """time the overlay switches a live one-photo demo needs (weights stay in memory)."""
    log('PHASE 3  overlay switch timing')
    from pynq import Clocks
    to_f, to_t = [], []
    for _ in range(3):
        t0 = time.time(); fc.ov.download(); to_f.append(time.time() - t0)
        t0 = time.time(); tc.ol.download(); Clocks.fclk0_mhz = tc.fclk; rebind(tc); to_t.append(time.time() - t0)
    rep['switch_to_fulcrum_s'] = float(np.median(to_f)); rep['switch_to_tinychat_s'] = float(np.median(to_t))
    log('  Fulcrum -> TinyChat %.2f s,  TinyChat -> Fulcrum %.2f s' % (rep['switch_to_tinychat_s'], rep['switch_to_fulcrum_s']))


def rebind(tc):
    """after re-loading the TinyChat bitstream its registers are empty: point them at the weights, KV cache, output."""
    import struct
    from tinychat2 import REG
    hdr = bytes(tc.w[:128]); off_emb, off_norm = struct.unpack_from('<QQ', hdr, 52)
    r = tc.ip.write
    for k in ('w0', 'w1', 'w2', 'w3'):
        r(REG[k], tc.w.physical_address)
    r(REG['kv'], tc.kv.physical_address); r(REG['out'], tc.out.physical_address)
    r(REG['emb_word'], off_emb // 8); r(REG['norm_word'], off_norm // 8)


def main():
    job = sys.argv[1]; d = os.path.join(HERE, 'jobs', job)
    info = json.load(open(os.path.join(d, 'info.json')))
    rep = {'job': job, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    fc = vision(d, info, rep)
    json.dump(rep, open(os.path.join(d, 'result.json'), 'w'), indent=1)
    if not info.get('no_llm'):
        tc = words(rep)
        json.dump(rep, open(os.path.join(d, 'result.json'), 'w'), indent=1)
        try:
            switching(fc, tc, rep)
        except Exception as e:                           # timing only; the results are already saved
            rep['switch_error'] = str(e)
            log('  switch timing skipped: %s' % e)
    json.dump(rep, open(os.path.join(d, 'result.json'), 'w'), indent=1)
    print('DONE')


if __name__ == '__main__':
    main()
