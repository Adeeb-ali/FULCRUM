# Fulcrum AI Cleaner

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) ![Board: PYNQ-Z2](https://img.shields.io/badge/board-PYNQ--Z2-orange) ![AI: INT8 on FPGA](https://img.shields.io/badge/AI-INT8%20on%20FPGA-green)

**Clean dirty videos, photos, voice recordings and music with small INT8 neural networks running on a custom FPGA accelerator (Fulcrum, on a PYNQ-Z2 board).**

![Before and after: photo cleaned on the Fulcrum FPGA](showcase/photos/zoom_photo_grain.png)

You give it a file; it comes back cleaned:

```bash
./fulcrum-clean "my video.mp4"      # picture grain + background noise in the voice
./fulcrum-clean "photo.jpg"         # grain and colour speckles
./fulcrum-clean --sound voice "interview.wav"   # noise, mains hum, too-quiet voice
./fulcrum-clean "song.mp3"          # hiss / noise in music
```

The neural networks run on the FPGA's own engines (matrix engine **TME**, FFT engine **BFU**, math engine **SFU**).
Every job checks that the FPGA's answers are **bit-for-bit equal** to a software reference.

---

## Results (measured on the board)

All tests use inputs whose clean original is known, so the cleaning can be scored. Full evidence: **[showcase/](showcase/)**.

| Test | Dirty | Cleaned on the FPGA | Time on the board |
|---|---|---|---|
| Photo, heavy colour grain (481x321) | 22.21 dB | **31.46 dB** | 30 s |
| Phone-style photo, grain + JPEG (1280x720) | 28.81 dB | **33.13 dB** | 173 s |
| Video picture, 300 frames (fast model) | 25.69 dB | **29.50 dB** | 4.5 s / frame |
| Video picture, 90 frames (quality model) | 25.69 dB | **30.08 dB** | 14.4 s / frame |
| Voice in vacuum cleaner + rain noise (0 dB) | 0.02 dB | **5.01 dB** | 1.5x faster than real time |
| Quiet voice + 50 Hz hum + noise | 3.48 dB | **8.29 dB**, hum removed, level -49 → -24 dBFS | 1.5x faster than real time |
| Music + rain / engine / fire noise (5 dB) | 4.98 dB | 5.75 dB (small gain) | 0.8x real time |

Pictures: PSNR of the brightness/colour vs the clean original. Sound: SI-SDR vs the clean original. Higher is better; +3 dB ≈ half the noise.

| | |
|---|---|
| ![video](showcase/video/zoom_video_frame.png) | ![voice](showcase/voice/voice_spectrogram_BEFORE_AFTER.png) |
| Video frame, zoomed (left: dirty, right: cleaned) | Voice spectrogram, before (top) / after (bottom) |

---

## How it works

```mermaid
flowchart LR
    A[your file<br/>video / photo / sound] --> B[PC: prepare<br/>frames, colour planes, sound]
    B -- ssh / scp --> C
    subgraph C [PYNQ-Z2 board: Fulcrum FPGA]
      direction TB
      T[TME<br/>INT8 neural networks]
      F[BFU<br/>FFT / inverse FFT]
      S[SFU<br/>log2]
    end
    C -- cleaned data --> D[PC: finalize<br/>colour, voice correction, .webm / .png / .wav]
    D --> E[cleaned files +<br/>before/after]
```

- **Picture:** a small convolutional network (INT8, 4 or 6 layers) predicts the noise in each frame; clean = dirty − noise. Every layer runs on the TME.
- **Sound:** spectrum on the BFU → band energies → log2 on the SFU → INT8 network on the TME decides how much of each band is voice/music → inverse FFT on the BFU.
- **Voice correction (PC):** after the FPGA removed the noise: hum/rumble cut below 80 Hz, steady speaking level, soft peak limiter.

More: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

---

## What you need

| | |
|---|---|
| Board | **PYNQ-Z2** with the PYNQ image (tested: v2.5) on a microSD card |
| Connection | Ethernet cable from the board to your PC (a USB-Ethernet adapter is fine) |
| PC | Linux (tested: Ubuntu 22.04), Python 3.8+ — **or** Docker |
| FPGA design | included: `board/overlay/fulcrum.bit` + `.hwh` (copied to the board automatically) |

First-time board setup (flash the SD card, network, login): **[docs/BOARD_SETUP.md](docs/BOARD_SETUP.md)**.

---

## Install — way 1: manual (Python virtual environment)

```bash
git clone https://github.com/Adeeb-ali/fulcrum.git
cd fulcrum
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./fulcrum-clean --check
```

`./fulcrum-clean` uses `.venv` automatically. `--check` tests everything, one line per test (real output):

```
  [ok] PC: Python packages (numpy, scipy, pillow, imageio-ffmpeg, pexpect)
  [ok] board answers at 192.168.2.99
  [ok] SSH login works (board Python 3.6.5, numpy 1.13.3)
  [ok] board free memory: 399 MB
  [ok] board free disk: 5582 MB
  [ok] Fulcrum bitstream loads; TME, BFU and SFU give the right answers

READY - try:  ./fulcrum-clean samples/dirty_photo.png
```

## Install — way 2: Docker

```bash
git clone https://github.com/Adeeb-ali/fulcrum.git
cd fulcrum
docker build -t fulcrum-ai-cleaner .

# check the setup (--network host so the container can reach the board)
docker run --rm -it --network host fulcrum-ai-cleaner --check

# clean a file in the current folder; results are written next to it
docker run --rm -it --network host -v "$PWD:/work" fulcrum-ai-cleaner "my video.mp4"

# or with docker compose
docker compose run --rm cleaner --check
```

Details, Windows/macOS notes, other board addresses: [docs/DOCKER.md](docs/DOCKER.md).

---

## Use it

```bash
./fulcrum-clean samples/dirty_photo.png                  # try the samples first
./fulcrum-clean samples/dirty_voice.wav --sound voice
./fulcrum-clean samples/dirty_video.webm

./fulcrum-clean "holiday.jpg"                            # a photo
./fulcrum-clean ~/Pictures/old_scans/                    # every photo/video/sound file in a folder
./fulcrum-clean "clip.mp4" --picture fast                # 3x faster video, slightly less clean
./fulcrum-clean "big.jpg" --size 1920                    # keep photos bigger (default: 1280 px long side)
./fulcrum-clean --resume clip                            # re-attach to a job still running on the board
./fulcrum-clean --help
```

**Results** are written **next to your file** (and copied to `~/Desktop/Fulcrum_cleaned/` if you have a Desktop):

| input | you get |
|---|---|
| video | `NAME_CLEANED_on_FULCRUM.webm`, `NAME_BEFORE_AFTER.webm` (side by side), `NAME_ORIGINAL.webm`, `NAME_sound_BEFORE.wav`, `NAME_sound_AFTER_FULCRUM.wav` |
| photo | `NAME_CLEANED_on_FULCRUM.png`, `NAME_BEFORE_AFTER.png` |
| sound | `NAME_sound_AFTER_FULCRUM.wav`, `NAME_sound_BEFORE.wav`, `NAME_BEFORE_then_AFTER_10s.wav` |

**How long it takes** (the board's small ARM CPU moves the data, so keep videos short):

| what | speed | example |
|---|---|---|
| video, quality model (default) | 14.4 s per frame (640x360) | 10 s video → ~72 min |
| video, `--picture fast` | 4.6 s per frame | 10 s video → ~23 min |
| photo 1280x720 | ~3 min | 481x321 → 30 s |
| voice | 1.5x real time | 1 min → 40 s |
| music | 0.8x real time | 1 min → 75 s |

**Settings** (environment variables):

| variable | default | meaning |
|---|---|---|
| `FULCRUM_BOARD` | `xilinx@192.168.2.99` | user@address of the board |
| `FULCRUM_BOARD_PASSWORD` | PYNQ default | board password (not needed with an SSH key) |
| `FULCRUM_BOARD_DIR` | `/home/xilinx/fulcrum-ai-cleaner` | where the code goes on the board |
| `FULCRUM_COPY_TO` | `~/Desktop/Fulcrum_cleaned` | extra copy of the results (`""` = none) |
| `FULCRUM_JOBS` | `./jobs` | work folders on the PC |
| `FULCRUM_DATA` | `./data` | datasets (training / tests only) |

---

## Repository layout

```
fulcrum/
├── fulcrum-clean          the command you run
├── cleaner/               PC side: cli.py (steps 1-6), prepare.py, finalize.py, core.py (the INT8 maths), paths.py
├── board/                 board side: run_job.py, selftest.py, fulcrum.py (engine drivers), overlay/ (bitstream)
│   └── tools/             speed benchmarks for developers
├── models/                trained models: *_int8.npz (used on the FPGA) + *_float.pt (training checkpoints)
├── samples/               small dirty files to try
├── showcase/              the evidence: before/after pictures, sound, video, all logs and reports
├── tests/                 build the scored test inputs (clean truth known)
├── training/              re-train the four models
├── baselines/             compare with published cleaners (FFDNet, RNNoise)
├── data/                  datasets download script (not in git)
├── docs/                  board setup, Docker, how it works, training
├── Dockerfile, docker-compose.yml
├── LICENSE
└── requirements.txt / requirements-train.txt
```

## The models

| model | file | network | trained on |
|---|---|---|---|
| picture, quality | `models/video_quality_int8.npz` | 2x2 blocks, conv 4→32 (x5) →4, 6 layers | BSDS500 photos + grain + JPEG |
| picture, fast | `models/video_int8.npz` | 2x2 blocks, conv 4→16→16→16→4 | BSDS500 photos + grain |
| voice (16 kHz) | `models/voice_int8.npz` | 7 frames x 40 mel bands → 256 → 256 → 40 band gains | Speech Commands v2 + ESC-50 noise |
| music (32 kHz) | `models/music_int8.npz` | same as voice | GTZAN songs + ESC-50 noise |

All weights are INT8 (|w| ≤ 119, the TME's limit), activations INT8, requantisation `(acc·M + 2^23) >> 24`.
Re-train: [docs/TRAINING.md](docs/TRAINING.md).

## Reproduce the results

```bash
./data/get_data.sh bunny bsds esc50 speech          # public datasets (see data/README.md)
.venv/bin/python tests/make_test_photo_voice.py     # scored photo + voice tests
.venv/bin/python tests/make_test_video.py           # scored 10 s video test
./fulcrum-clean tests/generated/TEST_dirty_photo.png tests/generated/TEST_dirty_photo_big.jpg
./fulcrum-clean tests/generated/TEST_dirty_voice.wav --sound voice
./fulcrum-clean tests/generated/TEST_noisy_video.mkv --picture fast   # ~23 min
```
The score vs the clean original is printed at the end of each run.

## Honest limits

- **Speed:** offline cleaning, not real time for video. The TME itself is busy only ~1 s of the 4.5 s per frame; the rest is the board's ARM CPU moving data in Python.
- **Video size:** videos are processed at 640x360 (portrait 368x640). Video colour is smoothed on the PC; only the brightness goes through the AI (photos: all three colour planes).
- **Music:** the gain is small when the noise is broadband (rain, fire) because it sounds like the music itself.
- **Quality vs big models:** the published FFDNet (76x more compute) is still ~2 dB better on pictures; RNNoise is better on very loud noise, ours on light noise ([comparison](showcase/benchmarks/pretrained_comparison.log)).
- Cleaning removes noise; it does not sharpen blur or add detail the camera never captured.

## License

Code, models and the FPGA bitstream: [MIT](LICENSE). The datasets used for training and testing keep their own licences (below).

## Credits

Datasets: BSDS500 (Berkeley), Google Speech Commands v2 (CC BY 4.0), ESC-50 (CC BY-NC 3.0), GTZAN, Big Buck Bunny (CC BY 3.0, Blender Foundation).
Baselines: FFDNet (Zhang et al. 2018, weights from KAIR), RNNoise (Xiph).
