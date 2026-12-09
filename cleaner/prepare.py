"""Step 1 (PC): a video, photo or sound file -> what the board needs.
    python cleaner/prepare.py "/path/to/my video.mp4" [jobname] [--sound voice|music] [--picture fast|quality]
writes jobs/<job>/y.npy (frames x H x W brightness, or the 3 colour planes of a photo), voice.npy (int16), info.json
"""
import json, os, subprocess, sys
import numpy as np
import imageio_ffmpeg
import paths

FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 640, 360


def luma(rgb):
    rgb = rgb.astype(np.int64)
    return ((77 * rgb[..., 0] + 150 * rgb[..., 1] + 29 * rgb[..., 2]) >> 8).astype(np.uint8)


def frames(path, W=W, H=H):
    """every frame, scaled into W x H (black bars if the shape differs)."""
    p = subprocess.Popen([FF, '-loglevel', 'error', '-i', path, '-vf',
                          'scale=%d:%d:force_original_aspect_ratio=decrease,pad=%d:%d:(ow-iw)/2:(oh-ih)/2' % (W, H, W, H),
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    n = W * H * 3
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n: break
            yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    finally:                                   # also when the caller stops early
        p.stdout.close(); p.terminate(); p.wait()


def probe(path):
    err = subprocess.run([FF, '-hide_banner', '-i', path], capture_output=True, text=True).stderr
    fps, portrait, has_video = 30.0, False, False
    for line in err.splitlines():
        if 'Video:' in line and 'attached pic' not in line:          # an mp3 cover picture is not a video
            has_video = True
            for tok in line.split(','):
                if tok.strip().endswith(' fps'): fps = float(tok.split()[0])
                t = tok.strip().split(' ')[0]
                if 'x' in t and t.replace('x', '').isdigit():
                    w, h = map(int, t.split('x')); portrait = 'square' if h == w else h > w
    return fps, 'Audio:' in err, portrait, has_video


IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')


def prep_image(src, job, d, size):
    """photo -> 3 planes (Y, Cb, Cr) for the board; longest side <= size, edges padded to the TME layout."""
    from PIL import Image, ImageOps
    import core as cc
    im = ImageOps.exif_transpose(Image.open(src)).convert('RGB')
    if max(im.size) > size:
        k = size / float(max(im.size)); im = im.resize((max(16, round(im.width * k)), max(2, round(im.height * k))), Image.LANCZOS)
    rgb = np.asarray(im); h0, w0 = rgb.shape[:2]
    hp, wp = h0 + h0 % 2, -(-w0 // 16) * 16                    # height even, width a multiple of 16
    rgb = np.pad(rgb, ((0, hp - h0), (0, wp - w0), (0, 0)), mode='edge')
    np.save(os.path.join(d, 'y.npy'), cc.rgb_to_ycc(rgb))
    np.save(os.path.join(d, 'input_rgb.npy'), rgb[:h0, :w0])
    json.dump({'source': src, 'job': job, 'kind': 'image', 'frames': 3, 'fps': 1, 'has_audio': False, 'w': wp, 'h': hp,
               'w0': w0, 'h0': h0, 'video_model': 'quality'}, open(os.path.join(d, 'info.json'), 'w'), indent=1)
    print('%s: photo %dx%d (colour + brightness cleaned by the AI) -> jobs/%s/' % (os.path.basename(src), w0, h0, job))
    return job


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='prepare a video or a music/sound file for cleaning on Fulcrum')
    ap.add_argument('src'); ap.add_argument('job', nargs='?')
    ap.add_argument('--sound', choices=['auto', 'voice', 'music'], default='auto',
                    help='voice model (speech) or music model; auto = voice for videos, music for sound files')
    ap.add_argument('--picture', choices=['fast', 'quality'], default='quality')
    ap.add_argument('--size', type=int, default=1280, help='photos: longest side in pixels (bigger = slower)')
    a = ap.parse_args(argv)
    src = os.path.abspath(a.src)
    job = a.job or os.path.splitext(os.path.basename(src))[0].replace(' ', '_')
    d = os.path.join(paths.JOBS, job); os.makedirs(d, exist_ok=True)
    for f in ('y.npy', 'voice.npy', 'y_clean.npy', 'voice_clean.npy', 'board_report.json', 'input_rgb.npy'):
        if os.path.exists(os.path.join(d, f)): os.remove(os.path.join(d, f))
    if src.lower().endswith(IMAGE_EXT):
        return prep_image(src, job, d, a.size)
    fps, has_audio, portrait, has_video = probe(src)
    sound = a.sound if a.sound != 'auto' else ('voice' if has_video else 'music')
    fsa = 32000 if sound == 'music' else 16000
    w, h = (480, 480) if portrait == 'square' else (368, 640) if portrait else (W, H)   # width/2: multiple of 8 (TME layout)
    n = 0
    if has_video:
        Y = np.stack([luma(f) for f in frames(src, w, h)]); n = len(Y)
        np.save(os.path.join(d, 'y.npy'), Y)
    if has_audio:
        x = subprocess.run([FF, '-loglevel', 'error', '-i', src, '-vn', '-ac', '1', '-ar', str(fsa), '-f', 's16le', '-'],
                           capture_output=True).stdout
        np.save(os.path.join(d, 'voice.npy'), np.frombuffer(x, '<i2'))
    json.dump({'source': src, 'job': job, 'frames': n, 'fps': fps, 'has_audio': has_audio, 'w': w, 'h': h,
               'audio_model': sound, 'video_model': a.picture, 'fs': fsa},
              open(os.path.join(d, 'info.json'), 'w'), indent=1)
    if has_video:
        print('%s: %d frames %dx%d (%.1f s at %g fps), picture model: %s, sound: %s -> jobs/%s/' % (
            os.path.basename(src), n, w, h, n / fps, fps, a.picture, sound if has_audio else 'NONE', job))
    else:
        print('%s: sound only, %.1f s, model: %s -> jobs/%s/' % (os.path.basename(src), len(x) / 2.0 / fsa, sound, job))
    return job


if __name__ == '__main__':
    main()
