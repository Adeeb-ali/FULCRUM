#!/usr/bin/env python3
"""nightvision - give it dark photos; the Fulcrum FPGA brightens, cleans and finds the objects, the TinyChat FPGA
writes what is in each photo, the PC speaks it and makes a result card + a demo video with every latency.

    python nightvision/pc/nightvision.py photo.jpg [more photos or folders]          on the board (default)
    python nightvision/pc/nightvision.py photos/ --pc                                 PC only: the same integer maths
                                                                                      in numpy + the TinyChat golden model
    options: --name NAME (results folder name), --no-llm, --no-video

Results: nightvision/results/<name>/   card_*.png, speech_*.wav, demo.webm, report.json, REPORT.md

Board settings: FULCRUM_BOARD, FULCRUM_BOARD_PASSWORD (as fulcrum-clean), NV_BOARD_DIR (default /home/xilinx/fulcrum-nightvision),
TINYCHAT_DIR on the board (default /home/xilinx/jupyter_notebooks/optimised_tinyllm: TinyChat-Z2 v2 with its model/).
PC tools: NV_PIPER (piper text-to-speech), NV_VOICE (.onnx voice), NV_GOLDEN_PY (Python with torch for --pc),
TINYLLM_DIR (the TinyChat-Z2 project, for --pc).
"""
import argparse, glob, json, os, shutil, subprocess, sys, time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

PC = os.path.dirname(os.path.abspath(__file__)); NV = os.path.dirname(PC); ROOT = os.path.dirname(NV)
sys.path.insert(0, NV); sys.path.insert(0, os.path.join(ROOT, 'cleaner'))
import nv_core as nc         # noqa: E402

RDIR = os.environ.get('NV_BOARD_DIR', '/home/xilinx/fulcrum-nightvision')
PIPER = os.environ.get('NV_PIPER', os.path.join(ROOT, '.venv-train', 'bin', 'piper'))
VOICE = os.environ.get('NV_VOICE', os.path.join(ROOT, 'data', 'nightvision', 'voice', 'en_US-libritts_r-medium.onnx'))
GOLDEN_PY = os.environ.get('NV_GOLDEN_PY', os.path.expanduser('~/FPGA_project/llm/tinyLLM/quantization/env/venv/bin/python'))
EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONT_B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


def say(msg):
    print(time.strftime('[%H:%M:%S] ') + msg); sys.stdout.flush()


def inputs(srcs):
    out = []
    for s in srcs:
        if os.path.isdir(s):
            out += sorted(f for f in glob.glob(os.path.join(s, '*')) if f.lower().endswith(EXT))
        elif os.path.isfile(s):
            out.append(s)
        else:
            sys.exit('not found: %s' % s)
    return out


def load_fit(path, size=nc.YOLO_SIZE):
    """photo -> RGB uint8 resized to fit 416 x 416, both sides multiples of 16 (what the board works on)."""
    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    w, h = im.size; r = size / float(max(w, h))
    nw = min(size, max(16, int(round(w * r / 16.0)) * 16)); nh = min(size, max(16, int(round(h * r / 16.0)) * 16))
    return np.asarray(im.resize((nw, nh), Image.BICUBIC)), (w, h)


# ----------------------------------------------------------------------------- step 1: prepare
def prepare(files, job_dir):
    os.makedirs(job_dir, exist_ok=True)
    arrays, info = {}, {'photos': []}
    for i, f in enumerate(files):
        img, (w0, h0) = load_fit(f)
        arrays['photo%d' % i] = img
        info['photos'].append({'name': os.path.basename(f), 'path': os.path.abspath(f), 'w0': w0, 'h0': h0,
                               'w': int(img.shape[1]), 'h': int(img.shape[0])})
    np.savez_compressed(os.path.join(job_dir, 'photos.npz'), **arrays)
    return info


# ----------------------------------------------------------------------------- step 2a: on the board
def run_board(job, job_dir, info):
    import cli                                                  # the cleaner's ssh / scp helpers
    board = os.path.join(ROOT, 'board')
    if not cli.board_ok():
        sys.exit('board not answering at %s (connect it, or use --pc)' % cli.BOARD)
    say('2/5  sending code, models and %d photo(s) to the board' % len(info['photos']))
    cli.ssh('mkdir -p %s/models %s/jobs/%s %s/overlay' % (RDIR, RDIR, job, RDIR))
    cli.put([os.path.join(NV, 'nv_core.py'), os.path.join(NV, 'pipeline.py'), os.path.join(NV, 'board', 'run_nightvision.py'),
             os.path.join(ROOT, 'cleaner', 'core.py'), os.path.join(board, 'fulcrum.py'), os.path.join(board, 'run_job.py')], RDIR + '/')
    if 'missing' in cli.ssh('test -f %s/overlay/fulcrum.bit && test -f %s/overlay/fulcrum.hwh || echo missing' % (RDIR, RDIR)):
        cli.put(glob.glob(os.path.join(board, 'overlay', 'fulcrum.*')), RDIR + '/overlay/')
    cli.put([os.path.join(NV, 'models', 'dce_int8.npz'), os.path.join(NV, 'models', 'yolox_nano_int8.npz'),
             os.path.join(ROOT, 'models', 'video_int8.npz')], RDIR + '/models/')
    cli.put([os.path.join(job_dir, 'photos.npz'), os.path.join(job_dir, 'info.json')], '%s/jobs/%s/' % (RDIR, job))
    say('3/5  on the FPGA: Fulcrum (brighten, clean, detect) -> TinyChat (describe)')
    cli.ssh('cd %s && %s' % (RDIR, cli.sudo('nohup python3 run_nightvision.py %s > jobs/%s/board.log 2>&1 &' % (job, job))))
    shown = 0
    while True:
        time.sleep(5)
        try:
            lines = cli.ssh('cat %s/jobs/%s/board.log' % (RDIR, job), 30).splitlines()
        except Exception:
            say('     (board not answering, still waiting)'); continue
        for ln in lines[shown:]:
            print('     ' + ln)
        shown = len(lines)
        if any(l.startswith('DONE') for l in lines):
            break
        if any('Traceback' in l or 'Error' in l for l in lines):
            sys.exit('board error, see above')
    for f in ('result.json', 'result.npz', 'board.log'):
        cli.get('%s/jobs/%s/%s' % (RDIR, job, f), os.path.join(job_dir, f))
    cli.ssh('rm -rf %s/jobs/%s' % (RDIR, job))
    return json.load(open(os.path.join(job_dir, 'result.json')))


# ----------------------------------------------------------------------------- step 2b: on the PC (software copy)
def run_pc(job_dir, info, no_llm):
    import pipeline as pl
    say('2/5  PC mode: the same integer maths in numpy (no FPGA)')
    M = pl.load_models(os.path.join(NV, 'models'))
    photos = np.load(os.path.join(job_dir, 'photos.npz')); rep = {'mode': 'pc', 'photos': []}; out = {}
    for i, ph in enumerate(info['photos']):
        img = photos['photo%d' % i]; r = pl.see(img, M)
        h, w = img.shape[:2]
        facts = nc.describe_objects(r['boxes'], r['cls'], r['score'], w, h)
        rep['photos'].append({'name': ph['name'], 'objects': pl.detections_json(r, w, h, ph['w0'] / float(w), ph['h0'] / float(h)),
                              'facts': facts, 'fingerprint': r['fingerprint'], 'seconds': r['seconds']})
        out['bright%d' % i] = r['bright']; out['clean%d' % i] = r['clean']
        say('     %s -> %s' % (ph['name'], facts or 'nothing found'))
    np.savez_compressed(os.path.join(job_dir, 'result.npz'), **out)
    if not no_llm:
        say('3/5  TinyChat golden model on the PC (same integers as the TinyChat FPGA core; slow on the PC)')
        q = os.path.join(job_dir, 'llm_in.json')
        json.dump([nc.llm_prompt(p['facts'], st) for p in rep['photos'] for st in nc.LLM_STYLES], open(q, 'w'))
        subprocess.run([GOLDEN_PY, os.path.join(PC, 'llm_golden.py'), '--json', q], check=True)
        ans = json.load(open(q + '.out')); k = 0
        for p in rep['photos']:
            p['llm_all'] = {}
            for st in nc.LLM_STYLES:
                a = ans[k]; k += 1
                p['llm_all'][st] = {'prompt': a['prompt'], 'raw': a['text'], 'text': nc.tidy(a['text']), 'timing': a['llm'], 'token_ids': a['ids']}
            d = p['llm_all']['describe']
            p['prompt'], p['text'], p['llm'] = d['prompt'], d['text'], d['timing']
            p['text_faithful'] = p['llm_all']['faithful']['text']
    json.dump(rep, open(os.path.join(job_dir, 'result.json'), 'w'), indent=1)
    return rep


# ----------------------------------------------------------------------------- step 4: speech, cards, video
def speak(text, wav):
    if not text or not os.path.exists(PIPER) or not os.path.exists(VOICE):
        return None
    t0 = time.time()
    subprocess.run([PIPER, '--model', VOICE, '--output_file', wav], input=text.encode('utf-8'),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return time.time() - t0


def wrap(draw, text, font, width):
    lines, cur = [], ''
    for word in text.split():
        t = (cur + ' ' + word).strip()
        if draw.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur); cur = word
    if cur:
        lines.append(cur)
    return lines


def card(dark, clean, ph, timing, path, mode):
    """dark | cleaned + boxes, the LLM text, the object list and the latency of every step."""
    h, w = dark.shape[:2]; S = 2 if max(w, h) <= 416 else 1
    W = 2 * w * S + 3 * 24; f = ImageFont.truetype(FONT, 22); fb = ImageFont.truetype(FONT_B, 26); fs = ImageFont.truetype(FONT, 18)
    tmp = ImageDraw.Draw(Image.new('RGB', (10, 10)))
    text_lines = wrap(tmp, '"' + ph.get('text', '').strip() + '"', f, W - 48) if ph.get('text') else []
    H = 70 + h * S + 50 + 34 * max(1, len(text_lines)) + 40 + 26 * (len(timing) + 1) + 30
    im = Image.new('RGB', (W, H), (18, 20, 24)); d = ImageDraw.Draw(im)
    d.text((24, 20), 'Night Vision on FPGA  -  %s' % ph['name'], font=fb, fill=(240, 240, 240))
    left = Image.fromarray(dark).resize((w * S, h * S), Image.NEAREST)
    right = Image.fromarray(clean).resize((w * S, h * S), Image.NEAREST)
    dr = ImageDraw.Draw(right)
    for o in ph['objects']:
        if o['score'] < 0.35:
            continue
        x0, y0, x1, y1 = [v * S for v in nc_box_to_fit(o['box'], ph)]
        dr.rectangle([x0, y0, x1, y1], outline=(80, 220, 120), width=3)
        lab = '%s %.0f%%' % (o['label'], 100 * o['score'])
        tx = min(max(0, x0), right.size[0] - dr.textlength(lab, font=fs) - 4)      # keep the label inside the photo
        ty = y0 - 22 if y0 >= 22 else y1 + 2
        dr.rectangle([tx, ty, tx + dr.textlength(lab, font=fs) + 4, ty + 21], fill=(18, 20, 24))
        dr.text((tx + 2, ty), lab, font=fs, fill=(80, 220, 120))
    im.paste(left, (24, 70)); im.paste(right, (48 + w * S, 70))
    y = 70 + h * S + 8
    d.text((24, y), 'dark photo (input)', font=fs, fill=(170, 170, 170))
    d.text((48 + w * S, y), 'brightened + cleaned on the FPGA, objects found by YOLOX-nano', font=fs, fill=(170, 170, 170))

    y += 40
    for ln in text_lines or ['(no description)']:
        d.text((24, y), ln, font=f, fill=(255, 214, 120)); y += 34
    y += 10
    d.text((24, y), 'objects: %s' % (ph['facts'] or 'none'), font=fs, fill=(200, 200, 200)); y += 30
    d.text((24, y), 'latency (%s)' % mode, font=fs, fill=(150, 200, 255)); y += 26
    for k, v in timing:
        d.text((40, y), k, font=fs, fill=(210, 210, 210)); d.text((W // 2, y), v, font=fs, fill=(210, 210, 210)); y += 26
    im.save(path)


def nc_box_to_fit(box, ph):
    """original-photo box -> the 416-fit photo shown on the card."""
    sx, sy = ph['w'] / float(ph['w0']), ph['h'] / float(ph['h0'])
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]


def timing_rows(p, rep, tts):
    s = p['seconds']; rows = [('1 brighten (Zero-DCE++)', '%.2f s' % s['brighten']), ('2 clean (Fulcrum cleaner)', '%.2f s' % s['clean']),
                              ('3 detect (YOLOX-nano)', '%.2f s' % s['detect'])]
    tot = s['brighten'] + s['clean'] + s['detect']
    if 'llm' in p:
        l = p['llm']
        rows.append(('4 describe (SmolLM2-135M)', '%.1f s  (%d tokens, %.1f tok/s)' % (l['prompt_s'] + l['gen_s'], l['new_tokens'], l['tok_per_s'])))
        tot += l['prompt_s'] + l['gen_s']
    if 'switch_to_tinychat_s' in rep:
        sw = rep['switch_to_tinychat_s'] + rep['switch_to_fulcrum_s']
        rows.append(('   FPGA overlay switches', '%.2f s' % sw)); tot += sw
    if tts:
        rows.append(('5 speak (PC, Piper)', '%.1f s' % tts)); tot += tts
    rows.append(('total', '%.1f s' % tot))
    return rows, tot


def make_video(cards, wavs, out):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe(); parts = []
    for i, (c, w) in enumerate(zip(cards, wavs)):
        seg = out + '.part%d.webm' % i
        dur = 4.0
        if w:
            import wave
            with wave.open(w) as f:
                dur = max(4.0, f.getnframes() / float(f.getframerate()) + 1.0)
        cmd = [ff, '-y', '-loglevel', 'error', '-loop', '1', '-t', '%.2f' % dur, '-i', c]
        cmd += ['-i', w] if w else ['-f', 'lavfi', '-t', '%.2f' % dur, '-i', 'anullsrc=r=22050:cl=mono']
        cmd += ['-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p', '-r', '10', '-c:v', 'libvpx-vp9', '-b:v', '1M',
                '-c:a', 'libopus', '-af', 'apad', '-t', '%.2f' % dur, seg]
        subprocess.run(cmd, check=True); parts.append(seg)
    lst = out + '.txt'
    open(lst, 'w').write(''.join("file '%s'\n" % os.path.abspath(p) for p in parts))
    subprocess.run([ff, '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', out], check=True)
    for p in parts + [lst]:
        os.remove(p)


def finalize(rep, info, job_dir, out_dir, mode, no_video):
    say('4/5  speech, result cards%s' % ('' if no_video else ', demo video'))
    os.makedirs(out_dir, exist_ok=True)
    res = np.load(os.path.join(job_dir, 'result.npz')); photos = np.load(os.path.join(job_dir, 'photos.npz'))
    cards, wavs, lines = [], [], []
    for i, (p, ph) in enumerate(zip(rep['photos'], info['photos'])):
        p.update({'w0': ph['w0'], 'h0': ph['h0'], 'w': ph['w'], 'h': ph['h']})
        base = os.path.splitext(ph['name'])[0]
        wav = os.path.join(out_dir, 'speech_%02d_%s.wav' % (i + 1, base))
        tts = speak(p.get('text', ''), wav)
        p['speech_s'] = tts
        rows, tot = timing_rows(p, rep, tts); p['total_s'] = tot
        c = os.path.join(out_dir, 'card_%02d_%s.png' % (i + 1, base))
        card(photos['photo%d' % i], res['clean%d' % i], p, rows, c, mode)
        Image.fromarray(res['clean%d' % i]).save(os.path.join(out_dir, 'cleaned_%02d_%s.png' % (i + 1, base)))
        cards.append(c); wavs.append(wav if tts else None)
    if not no_video:
        make_video(cards, wavs, os.path.join(out_dir, 'demo.webm'))
    rep_out = dict(rep); rep_out['mode'] = mode
    json.dump(rep_out, open(os.path.join(out_dir, 'report.json'), 'w'), indent=1)
    write_report(rep_out, out_dir, mode)


def write_report(rep, out_dir, mode):
    L = ['# Night Vision run', '', 'Mode: **%s**. %d photo(s).' % (mode, len(rep['photos'])), '',
         '| photo | objects | brighten | clean | detect | describe | total |', '|---|---|---:|---:|---:|---:|---:|']
    for p in rep['photos']:
        s = p['seconds']; l = p.get('llm', {})
        L.append('| %s | %s | %.2f s | %.2f s | %.2f s | %s | %.1f s |' % (
            p['name'], p['facts'] or 'none', s['brighten'], s['clean'], s['detect'],
            ('%.1f s, %.1f tok/s' % (l['prompt_s'] + l['gen_s'], l['tok_per_s'])) if l else '-', p['total_s']))
    if 'check' in rep:
        c = rep['check']; a = c['arm_only_seconds']
        L += ['', 'FPGA result == ARM-only numpy result, bit for bit (photo 1): **%s**' % c['fpga_equals_arm_numpy'],
              '', 'Same photo on the ARM CPU only: brighten %.1f s, clean %.1f s, detect %.1f s.' % (a['brighten'], a['clean'], a['detect'])]
    if 'switch_to_tinychat_s' in rep:
        L += ['', 'FPGA overlay switch: Fulcrum -> TinyChat %.2f s, TinyChat -> Fulcrum %.2f s.' % (
            rep['switch_to_tinychat_s'], rep['switch_to_fulcrum_s'])]
    L += ['', '## What the AI wrote', '']
    for p in rep['photos']:
        L += ['**%s** (objects: %s)' % (p['name'], p['facts'] or 'none'), '',
              '- describe: %s' % p.get('text', '(no LLM step)'), '- faithful: %s' % p.get('text_faithful', '-'), '']
    open(os.path.join(out_dir, 'REPORT.md'), 'w').write('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description='dark photos -> brighten, clean, detect (Fulcrum FPGA) -> describe (TinyChat FPGA) -> speak')
    ap.add_argument('src', nargs='+'); ap.add_argument('--pc', action='store_true', help='no board: numpy + TinyChat golden model')
    ap.add_argument('--name', default=None); ap.add_argument('--no-llm', action='store_true'); ap.add_argument('--no-video', action='store_true')
    a = ap.parse_args()
    files = inputs(a.src)
    name = a.name or time.strftime('run_%Y%m%d_%H%M%S')
    job = 'nv_' + name; job_dir = os.path.join(ROOT, 'jobs', job); out_dir = os.path.join(NV, 'results', name)
    say('1/5  preparing %d photo(s)' % len(files))
    info = prepare(files, job_dir); info['no_llm'] = a.no_llm
    json.dump(info, open(os.path.join(job_dir, 'info.json'), 'w'), indent=1)
    if a.pc:
        rep = run_pc(job_dir, info, a.no_llm); mode = 'PC software copy, numpy'
    else:
        rep = run_board(job, job_dir, info); mode = 'PYNQ-Z2: Fulcrum FPGA + TinyChat FPGA'
    finalize(rep, info, job_dir, out_dir, mode, a.no_video)
    if os.path.exists(os.path.join(job_dir, 'board.log')):
        shutil.copy(os.path.join(job_dir, 'board.log'), out_dir)
    say('5/5  done: %s' % out_dir)
    for p in rep['photos']:
        print('     %-30s %s' % (p['name'][:30], p.get('text', p['facts'])[:100]))


if __name__ == '__main__':
    main()
