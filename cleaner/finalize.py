"""Step 5 (PC): put the cleaned picture and sound back together, next to the source file.
    python cleaner/finalize.py <job>
video -> <name>_ORIGINAL.webm, <name>_CLEANED_on_FULCRUM.webm, <name>_BEFORE_AFTER.webm (side by side;
         sound: first half original, then cleaned), <name>_sound_BEFORE.wav, <name>_sound_AFTER_FULCRUM.wav
photo -> <name>_CLEANED_on_FULCRUM.png, <name>_BEFORE_AFTER.png
sound -> <name>_sound_BEFORE.wav, <name>_sound_AFTER_FULCRUM.wav, <name>_BEFORE_then_AFTER_10s.wav
Video brightness is cleaned by the AI on the FPGA; video colour noise is smoothed here with a 3x3 average.
Voice: after the FPGA has removed the noise, voice correction (hum cut, steady level, soft limit) is done here.
If the job holds truth_*.npy (the scored tests), the scores are printed and saved.
"""
import json, os, subprocess, sys, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import core as cc
import paths
from prepare import frames, luma, FF

try: FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 20)
except OSError: FONT = ImageFont.load_default()


def wav(path, x, fs=16000):
    w = wave.open(path, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(int(fs))
    w.writeframes(np.asarray(x, dtype='<i2').tobytes()); w.close()


def box3(c):
    p = np.pad(c, ((1, 1), (1, 1), (0, 0)), mode='edge').astype(np.int64)
    s = sum(p[dy:dy + c.shape[0], dx:dx + c.shape[1]] for dy in range(3) for dx in range(3))
    return (s + 4) // 9


def colour(rgb, yc):
    y = luma(rgb).astype(np.int64)
    return np.clip(yc.astype(np.int64)[:, :, None] + box3(rgb.astype(np.int64) - y[:, :, None]), 0, 255).astype(np.uint8)


def encoder(path, w, h, fps, audio=None):
    cmd = [FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (w, h), '-r', str(fps), '-i', '-']
    if audio: cmd += ['-i', audio, '-c:a', 'libopus', '-b:a', '96k', '-ar', '48000']
    cmd += ['-c:v', 'libvpx-vp9', '-b:v', '2500k', '-deadline', 'good', '-cpu-used', '4', '-pix_fmt', 'yuv420p', '-shortest', path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def label(img, items):
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    for x, txt in items:
        d.rectangle([x, 0, x + 12 * len(txt) + 16, 30], fill=(0, 0, 0)); d.text((x + 8, 4), txt, fill=(255, 220, 0), font=FONT)
    return np.asarray(im)


def finish_image(d, info, rep, out_dir, name):
    h0, w0 = info['h0'], info['w0']
    before = np.load(os.path.join(d, 'input_rgb.npy'))
    after = cc.ycc_to_rgb(np.load(os.path.join(d, 'y_clean.npy')))[:h0, :w0]
    o1 = os.path.join(out_dir, name + '_CLEANED_on_FULCRUM.png'); Image.fromarray(after).save(o1)
    gap = np.full((h0, 8, 3), 255, np.uint8)
    ab = label(np.hstack([before, gap, after]), [(0, 'BEFORE'), (w0 + 8, 'AFTER: cleaned on Fulcrum FPGA' if w0 >= 400 else 'AFTER: Fulcrum')])
    o2 = os.path.join(out_dir, name + '_BEFORE_AFTER.png'); Image.fromarray(ab).save(o2)
    outs = [o1, o2]
    sc = {}
    if os.path.exists(os.path.join(d, 'truth_rgb.npy')):
        T = np.load(os.path.join(d, 'truth_rgb.npy'))
        sc = {'photo_psnr_dirty': float(cc.psnr(T, before)), 'photo_psnr_cleaned': float(cc.psnr(T, after))}
        print('PHOTO PSNR vs the clean truth: dirty %.2f dB -> cleaned on FPGA %.2f dB' % (sc['photo_psnr_dirty'], sc['photo_psnr_cleaned']))
    print('written to %s:' % out_dir)
    for o in outs: print('  ' + os.path.basename(o))
    rep['scores'] = sc; rep['outputs'] = outs
    json.dump(rep, open(os.path.join(d, 'final_report.json'), 'w'), indent=1)
    return outs


def main(job=None):
    job = job or sys.argv[1]; d = os.path.join(paths.JOBS, job)
    info = json.load(open(os.path.join(d, 'info.json'))); rep = json.load(open(os.path.join(d, 'board_report.json')))
    src = info['source']; out_dir = os.path.dirname(src); name = os.path.splitext(os.path.basename(src))[0]
    fps, fs = info['fps'], info.get('fs', 16000)
    w, h = info.get('w', 640), info.get('h', 360)
    outs = []
    a_orig = a_clean = a_ab = None
    if info.get('kind') == 'image':
        return finish_image(d, info, rep, out_dir, name)
    if info['has_audio']:
        v0 = np.load(os.path.join(d, 'voice.npy')); v1 = np.load(os.path.join(d, 'voice_clean.npy'))
        a_orig = os.path.join(out_dir, name + '_sound_BEFORE.wav'); wav(a_orig, v0, fs)
        if info.get('audio_model') == 'voice':      # voice correction: rumble/hum cut, steady level, soft peak limit
            v1 = cc.voice_correct(v1, fs)
        a_clean = os.path.join(out_dir, name + '_sound_AFTER_FULCRUM.wav'); wav(a_clean, v1, fs)
        outs += [a_orig, a_clean]
        ha = len(v0) // 2; a_ab = os.path.join(d, 'ab.wav'); wav(a_ab, np.concatenate([v0[:ha], v1[ha:]]), fs)
        if not info['frames']:                      # sound only: also 10 s before, a short pause, the same 10 s after
            L = min(len(v0), 10 * fs); s0 = max(0, min(len(v0) - L, len(v0) // 5))
            ab = os.path.join(out_dir, name + '_BEFORE_then_AFTER_10s.wav')
            wav(ab, np.concatenate([v0[s0:s0 + L], np.zeros(fs // 2, np.int16), v1[s0:s0 + L]]), fs); outs.append(ab)
    if info['frames']:
        Yc = np.load(os.path.join(d, 'y_clean.npy'), mmap_mode='r')
        names = [os.path.join(out_dir, name + x) for x in ('_ORIGINAL.webm', '_CLEANED_on_FULCRUM.webm', '_BEFORE_AFTER.webm')]
        p_o = encoder(names[0], w, h, fps, a_orig)
        p_c = encoder(names[1], w, h, fps, a_clean)
        p_s = encoder(names[2], 2 * w, h, fps, a_ab)
        half = len(Yc) // 2
        for i, f in enumerate(frames(src, w, h)):
            if i >= len(Yc): break
            c = colour(f, Yc[i])
            p_o.stdin.write(f.tobytes()); p_c.stdin.write(c.tobytes())
            snd = '' if not info['has_audio'] else ('  sound: ORIGINAL' if i < half else '  sound: CLEANED')
            p_s.stdin.write(label(np.hstack([f, c]), [(0, 'BEFORE' + (snd if i < half else '')),
                                                        (w, ('AFTER: Fulcrum FPGA' if w < 600 else 'AFTER: cleaned on Fulcrum FPGA') + (snd if i >= half else ''))]).tobytes())
        for p in (p_o, p_c, p_s):
            p.stdin.close(); p.wait()
        outs = names + outs
    print('written to %s:' % out_dir)
    for o in outs: print('  ' + os.path.basename(o))
    # scores, if the truth is known (the test)
    sc = {}
    if os.path.exists(os.path.join(d, 'truth_y.npy')):
        T = np.load(os.path.join(d, 'truth_y.npy'), mmap_mode='r'); Yn = np.load(os.path.join(d, 'y.npy'), mmap_mode='r')
        sc['video_psnr_noisy'] = float(np.mean([cc.psnr(T[i], Yn[i]) for i in range(len(T))]))
        Yc = np.load(os.path.join(d, 'y_clean.npy'), mmap_mode='r')
        sc['video_psnr_cleaned'] = float(np.mean([cc.psnr(T[i], Yc[i]) for i in range(len(T))]))
        print('VIDEO brightness PSNR vs the clean truth: noisy %.2f dB -> cleaned on FPGA %.2f dB' % (
            sc['video_psnr_noisy'], sc['video_psnr_cleaned']))
    if os.path.exists(os.path.join(d, 'truth_voice.npy')):
        tv = np.load(os.path.join(d, 'truth_voice.npy')).astype(np.float64)
        sc['voice_snr_noisy'] = float(cc.snr_db(tv, v0)); sc['voice_snr_cleaned'] = float(cc.snr_db(tv, v1))
        print('VOICE SNR vs the clean truth: noisy %.2f dB -> cleaned on FPGA %.2f dB' % (sc['voice_snr_noisy'], sc['voice_snr_cleaned']))
    rep['scores'] = sc; rep['outputs'] = outs
    json.dump(rep, open(os.path.join(d, 'final_report.json'), 'w'), indent=1)
    return outs


if __name__ == '__main__':
    main()
