# How it works

## The six steps of one job

| step | where | file | what happens |
|---|---|---|---|
| 1 prepare | PC | `cleaner/prepare.py` | video → brightness frames (640x360) + mono sound; photo → Y, Cb, Cr planes (≤1280 px); sound → 16 kHz (voice) or 32 kHz (music) |
| 2 send | PC → board | `cleaner/cli.py` | ssh/scp: code, models, bitstream (first time only), the job |
| 3 clean | **board** | `board/run_job.py` | the INT8 networks on the Fulcrum engines; results checked against numpy |
| 4 fetch | board → PC | `cleaner/cli.py` | cleaned frames / planes / sound back |
| 5 finalize | PC | `cleaner/finalize.py` | colour back on, voice correction, encode `.webm` / `.png` / `.wav`, scores if the truth is known |
| 6 deliver | PC | `cleaner/cli.py` | files next to the input (+ copy folder), the before/after opens |

The board job runs detached (`nohup`), so a long video keeps going even if the PC disconnects (`--resume`).

## The Fulcrum engines used

Fulcrum is a set of HLS accelerators on the PYNQ-Z2's FPGA (Zynq-7020); `board/fulcrum.py` is the driver.

| engine | what it does here |
|---|---|
| **TME** (tensor matrix engine) | INT8 × INT8 → INT32 matrix products: every layer of every network. Limits: weights ≤ 119, K ≤ 2048, M·N ≤ 65536 |
| **BFU** (butterfly unit) | 512-point complex FFT and inverse FFT of the sound frames |
| **SFU** (special function unit) | log2 of the band energies (fixed point Q16.16) |

## Picture cleaner

```
frame (Y, 0..255) ─► 2x2 blocks → 4 channels at half size ─► −128 (INT8)
   ─► conv3x3 + ReLU (TME) ─► ... ─► conv3x3 → 4 channels = the noise ─► clean = frame − noise ─► back to full size
```
- The 3x3 patches are laid out directly in the TME's blocked input format (`core.blocked_cols`), so the ARM does no reshuffling per product.
- Big pictures are cleaned in strips of 256 rows with 16 rows overlap — the result is identical to one piece and fits the board's 512 MB.
- Photos: the same network on Y, Cb and Cr (measured: +0.6 dB over smoothing the colour).
- Fast model: 4 layers × 16 channels. Quality model: 6 layers × 32 channels (3.2x the work), also trained on JPEG blocking.

## Sound cleaner

```
sound ─► 512-point frames, hop 256, sqrt-Hann ─► FFT (BFU) ─► 40 mel band energies ─► log2 (SFU)
   ─► 7 frames of context = 280 numbers ─► INT8 MLP 280→256→256→40 (TME) ─► sigmoid = share of voice per band
   ─► gain per frequency bin (floor 0.08) ─► inverse FFT (BFU) ─► overlap-add
```
Voice correction afterwards (PC, `core.voice_correct`): rumble/hum cut below ~80 Hz, speech level to −20 dBFS
(boost ≤ 30 dB), soft limiter above −3 dBFS.

## Checks on every job

- Picture: every 15th frame (fast) / 100th frame (quality) is computed again in numpy on the board: must be **bit-identical**.
- Photo: a 48-row strip, TME vs numpy, bit-identical.
- Sound: the network output on the first 20 s, TME vs numpy, bit-identical; the whole chain vs all-numpy ≥ 40 dB
  (the FFT is fixed point, so not bit-exact).

## Where the time goes

Per 640x360 frame with the fast model: **4.5 s**, of which the TME computes ~1.05 s. The rest is the ARM Cortex-A9
in Python building the patches and copying buffers. Faster ARM code (C, NEON) or a DMA-fed TME would be the next step.
