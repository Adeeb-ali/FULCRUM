#!/usr/bin/env python3
"""fulcrum-clean - give it a dirty video, photo, voice recording or music file; the AI on the Fulcrum FPGA cleans it.

    ./fulcrum-clean --check                       test the PC + board setup (do this first)
    ./fulcrum-clean "my video.mp4"                video: picture (quality model) + voice cleaning and correction
    ./fulcrum-clean "photo.jpg"                   photo: brightness and colour noise removed
    ./fulcrum-clean photo1.jpg photo2.png folder/ several files or a whole folder, one after another
    ./fulcrum-clean "my song.mp3"                 sound file: music model
    ./fulcrum-clean "talk.wav"  --sound voice     voice recording: noise removed + voice correction
    ./fulcrum-clean "clip.mp4"  --picture fast    3x faster picture model, a bit less clean
    ./fulcrum-clean "big.jpg"   --size 1920       photos: longest side kept up to 1920 px (default 1280)
    ./fulcrum-clean --resume JOBNAME              pick up a job that is already running on the board

Steps: 1 prepare on the PC -> 2 send to the board -> 3 clean on the FPGA engines (TME, BFU, SFU)
       -> 4 bring back -> 5 build the files -> 6 save next to the input (+ a copy folder), open the before/after.

Board settings (environment variables):
    FULCRUM_BOARD           user@address of the board          (default xilinx@192.168.2.99)
    FULCRUM_BOARD_PASSWORD  its password, if you use no SSH key  (default: the PYNQ image default)
    FULCRUM_BOARD_DIR       folder on the board for the code    (default /home/xilinx/fulcrum-ai-cleaner)
    FULCRUM_COPY_TO         also copy the results here           (default ~/Desktop/Fulcrum_cleaned if ~/Desktop exists)
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time

import paths

try:
    import pexpect
except ImportError:
    sys.exit('pexpect is missing: pip install -r requirements.txt')

BOARD = os.environ.get('FULCRUM_BOARD', 'xilinx@192.168.2.99')
PASSWORD = os.environ.get('FULCRUM_BOARD_PASSWORD', 'xilinx')
RDIR = os.environ.get('FULCRUM_BOARD_DIR', '/home/xilinx/fulcrum-ai-cleaner')
PY = sys.executable                                                   # the PC steps run with this same Python
SPEED = {'fast': 4.6, 'quality': 14.5}                                  # seconds per 640x360 frame on the board (measured)
SOUND_X = {'voice': 1.5, 'music': 0.7}                                  # x real time on the board (measured)
SSH_OPT = ['-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR']
MEDIA = ('.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v', '.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac', '.opus',
         '.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
DONE_TAGS = ('_ORIGINAL', '_CLEANED_on_FULCRUM', '_BEFORE_AFTER', '_sound_BEFORE', '_sound_AFTER_FULCRUM', '_BEFORE_then_AFTER')


# ----------------------------------------------------------------------------- talking to the board
def _run(cmd, args, timeout):
    c = pexpect.spawn(cmd, args, encoding='utf-8', timeout=timeout)
    out = ''
    while True:
        i = c.expect(['assword:', pexpect.EOF])
        out += c.before or ''
        if i == 0: c.sendline(PASSWORD)
        else: break
    c.close()
    if c.exitstatus not in (0, None):
        raise RuntimeError('%s failed: %s' % (cmd, out.strip()[-300:]))
    return out


def ssh(command, timeout=60):
    return _run('ssh', SSH_OPT + [BOARD, command], timeout)


def put(files, dest, timeout=900):
    _run('scp', SSH_OPT + ['-r'] + list(files) + ['%s:%s' % (BOARD, dest)], timeout)


def get(remote, local, timeout=900):
    _run('scp', SSH_OPT + ['%s:%s' % (BOARD, remote), local], timeout)


def sudo(command):
    """run as root on the board (PYNQ needs root to load the FPGA)."""
    return "echo '%s' | sudo -S -p '' sh -c '%s'" % (PASSWORD, command)


def say(msg):
    print(time.strftime('[%H:%M:%S] ') + msg); sys.stdout.flush()


def board_ok():
    return subprocess.run(['ping', '-c', '1', '-W', '2', BOARD.split('@')[-1]], capture_output=True).returncode == 0


def install_on_board():
    """copy the board program, the Fulcrum driver and the models; the bitstream only the first time."""
    ssh('mkdir -p %s/models %s/jobs %s/overlay' % (RDIR, RDIR, RDIR))
    put([os.path.join(paths.CLEANER, 'core.py')] +
        [os.path.join(paths.BOARD, f) for f in ('run_job.py', 'selftest.py', 'fulcrum.py')], RDIR + '/')
    if 'missing' in ssh('test -f %s/overlay/fulcrum.bit && test -f %s/overlay/fulcrum.hwh || echo missing' % (RDIR, RDIR)):
        say('     first run: copying the Fulcrum bitstream to the board')
        put(glob.glob(os.path.join(paths.BOARD, 'overlay', 'fulcrum.*')), RDIR + '/overlay/')
    put(glob.glob(os.path.join(paths.MODELS, '*_int8.npz')), RDIR + '/models/')


def check():
    """--check: is everything ready? one line per test."""
    host = BOARD.split('@')[-1]

    def line(good, what, hint=''):
        print('  [%s] %s%s' % ('ok' if good else 'FAIL', what, '' if good else '\n         -> ' + hint))
        return good
    print('Fulcrum AI cleaner - checking the setup (board %s)' % BOARD)
    try:
        import numpy, scipy, PIL, imageio_ffmpeg  # noqa: F401
        ok = line(True, 'PC: Python packages (numpy, scipy, pillow, imageio-ffmpeg, pexpect)')
    except ImportError as e:
        ok = line(False, 'PC: Python packages', 'pip install -r requirements.txt  (%s)' % e)
    if not line(board_ok(), 'board answers at %s' % host,
                'switch the board on, plug the network cable, give the PC an address in the same network '
                '(e.g. 192.168.2.10/24) - see docs/BOARD_SETUP.md'):
        return False
    try:
        v = ssh('python3 -c "import sys, numpy; print(sys.version.split()[0], numpy.__version__)"; '
                "free -m | awk '/Mem/{print $7}'; df -m / | awk 'NR==2{print $4}'", 60).split()
        line(True, 'SSH login works (board Python %s, numpy %s)' % (v[-4], v[-3]))
        ok &= line(int(v[-2]) > 150, 'board free memory: %s MB' % v[-2], 'reboot the board (needs > 150 MB free)')
        ok &= line(int(v[-1]) > 1500, 'board free disk: %s MB' % v[-1], 'free space on the SD card (a video job needs ~1 GB)')
    except Exception as e:
        return line(False, 'SSH login to %s' % BOARD, 'check FULCRUM_BOARD / FULCRUM_BOARD_PASSWORD (%s)' % str(e)[-150:])
    try:
        install_on_board()
        r = ssh('cd %s && %s' % (RDIR, sudo('python3 selftest.py')), 300)
        ok &= line('SELFTEST PASS' in r, 'Fulcrum bitstream loads; TME, BFU and SFU give the right answers',
                   'board said: ' + r.strip()[-300:])
    except Exception as e:
        ok = line(False, 'Fulcrum bitstream on the board', str(e)[-300:])
    print('\nREADY - try:  ./fulcrum-clean samples/dirty_photo.png' if ok else '\nNOT READY - fix the FAIL lines above')
    return ok


# ----------------------------------------------------------------------------- one cleaning job
def inputs(srcs):
    """files as given; a folder -> every photo/video/sound file in it that is not already a result."""
    out = []
    for s in srcs:
        s = os.path.abspath(s)
        if os.path.isdir(s):
            out += [os.path.join(s, f) for f in sorted(os.listdir(s))
                    if f.lower().endswith(MEDIA) and not any(t in f for t in DONE_TAGS)]
        elif os.path.exists(s): out.append(s)
        else: sys.exit('no such file: ' + s)
    return out


def copy_folder(a):
    if a.copy_to is not None: return a.copy_to or None
    if 'FULCRUM_COPY_TO' in os.environ: return os.environ['FULCRUM_COPY_TO'] or None
    try: desk = subprocess.run(['xdg-user-dir', 'DESKTOP'], capture_output=True, text=True).stdout.strip()
    except OSError: desk = ''
    desk = desk or os.path.expanduser('~/Desktop')
    return os.path.join(desk, 'Fulcrum_cleaned') if os.path.isdir(desk) else None


def clean_one(src, a, opn=True):
    if a.resume:
        job = a.resume
    else:
        say('1/6  preparing %s on the PC' % os.path.basename(src))
        out = subprocess.run([PY, os.path.join(paths.CLEANER, 'prepare.py'), src, '--sound', a.sound, '--picture', a.picture,
                              '--size', str(a.size)], capture_output=True, text=True, cwd=paths.ROOT)
        if out.returncode: print(out.stdout, out.stderr); sys.exit(1)
        print('     ' + out.stdout.strip().splitlines()[-1])
        job = re.search(r'jobs/([^/]+)/', out.stdout).group(1)
    d = os.path.join(paths.JOBS, job); info = json.load(open(os.path.join(d, 'info.json')))
    est = info['frames'] * SPEED[info.get('video_model', 'fast')] * info.get('w', 640) * info.get('h', 360) / (640 * 360.0)
    if info['has_audio']:
        secs = os.path.getsize(os.path.join(d, 'voice.npy')) / 2.0 / info.get('fs', 16000)
        est += secs / SOUND_X[info.get('audio_model', 'voice')]
    if not a.resume:
        say('2/6  sending code, models and the job to the board  (expected cleaning time about %d min)' % max(1, round(est / 60)))
        install_on_board()
        ssh('rm -rf %s/jobs/%s && mkdir -p %s/jobs/%s' % (RDIR, job, RDIR, job))
        put([os.path.join(d, f) for f in ('info.json', 'y.npy', 'voice.npy') if os.path.exists(os.path.join(d, f))],
            '%s/jobs/%s/' % (RDIR, job))
        say('3/6  cleaning on the FPGA (picture: TME;  sound: BFU + SFU + TME)')
        ssh('cd %s && %s' % (RDIR, sudo('nohup python3 run_job.py %s > jobs/%s/board.log 2>&1 &' % (job, job))))
    last = ''
    while True:
        time.sleep(20)
        try:
            line = ssh('tail -n 1 %s/jobs/%s/board.log' % (RDIR, job), 30).strip().splitlines()
        except Exception:
            say('     (board not answering, still waiting - keep it switched on)'); continue
        line = line[-1] if line else ''
        if line and line != last and not line.startswith('DONE'):
            print('     ' + line); sys.stdout.flush(); last = line
        if line.startswith('DONE'): break
        if 'Error' in line or 'Traceback' in line:
            print(ssh('tail -n 25 %s/jobs/%s/board.log' % (RDIR, job))); sys.exit(1)
    say('4/6  bringing the results back')
    for f in ('board_report.json', 'board.log', 'voice_clean.npy', 'y_clean.npy'):
        if (f == 'voice_clean.npy' and not info['has_audio']) or (f == 'y_clean.npy' and not info['frames']): continue
        get('%s/jobs/%s/%s' % (RDIR, job, f), os.path.join(d, f))
    rep = json.load(open(os.path.join(d, 'board_report.json')))
    say('5/6  building the cleaned files')
    out = subprocess.run([PY, os.path.join(paths.CLEANER, 'finalize.py'), job], capture_output=True, text=True, cwd=paths.ROOT)
    if out.returncode: print(out.stdout, out.stderr[-2000:]); sys.exit(1)
    fin = json.load(open(os.path.join(d, 'final_report.json'))); outs = fin['outputs']
    ssh('rm -rf %s/jobs/%s' % (RDIR, job))                            # free the board's SD card
    dd = copy_folder(a)
    if dd:
        os.makedirs(dd, exist_ok=True)
        for o in outs: shutil.copy(o, dd)
    say('6/6  done. Saved next to your file%s:' % (' and in ' + dd if dd else ''))
    for o in outs: print('     ' + os.path.basename(o))
    if 'voice' in rep:
        v = rep['voice']; print('     sound: %.1f s cleaned in %.0f s (%.1fx real time), TME network bit-exact: %s'
                                % (v['seconds'], v['time'], v['real_time_x'], v['tme_network_exact']))
    if 'video' in rep:
        v = rep['video']; print('     picture: %d frames, %.1f s/frame, TME == numpy on %d/%d checked frames'
                                % (v['frames'], v['s_per_frame'], v['tme_exact'], v['tme_checked']))
    if 'image' in rep:
        v = rep['image']; print('     photo: %dx%d, %.0f s on the TME, TME == numpy: %s' % (v['w'], v['h'], v['time'], v['tme_exact']))
    if info.get('audio_model') == 'voice' and info['has_audio']:
        print('     voice correction applied: rumble/hum cut below 80 Hz, steady speaking level, soft peak limit')
    sc = fin.get('scores', {})
    if sc: print('     score vs the known clean original (test): ' + ',  '.join('%s %.2f' % (k, v) for k, v in sorted(sc.items())))
    if opn and not a.no_open and shutil.which('xdg-open') and os.environ.get('DISPLAY'):
        show = [o for o in outs if '_BEFORE_AFTER.' in o or o.endswith('_BEFORE_then_AFTER_10s.wav')]
        if show: subprocess.Popen(['xdg-open', show[0]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(prog='fulcrum-clean', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', nargs='*', help='files or folders to clean')
    ap.add_argument('--sound', choices=['auto', 'voice', 'music'], default='auto',
                    help='sound model; auto = voice for videos, music for sound-only files')
    ap.add_argument('--picture', choices=['fast', 'quality'], default='quality', help='picture model for videos')
    ap.add_argument('--size', type=int, default=1280, help='photos: longest side in pixels')
    ap.add_argument('--copy-to', help='also copy the results to this folder ("" = no copy)')
    ap.add_argument('--resume', metavar='JOB', help='re-attach to a job already running on the board')
    ap.add_argument('--no-open', action='store_true', help='do not open the before/after at the end')
    ap.add_argument('--check', action='store_true', help='test the PC + board setup and exit')
    a = ap.parse_args()
    if a.check: sys.exit(0 if check() else 1)
    if not a.src and not a.resume: ap.error('give a file (or a folder) to clean, or --check')
    if not board_ok():
        say('the board does not answer at %s: is it switched on and is the network cable plugged in? '
            '(./fulcrum-clean --check)' % BOARD)
        sys.exit(1)
    if a.resume: return clean_one(None, a)
    files = inputs(a.src)
    if not files: sys.exit('nothing to clean there')
    for k, f in enumerate(files):
        if len(files) > 1: say('===== file %d of %d: %s' % (k + 1, len(files), os.path.basename(f)))
        clean_one(f, a, opn=k == len(files) - 1)


if __name__ == '__main__':
    main()
