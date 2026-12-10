# Night Vision on FPGA

**A dark photo goes in; the FPGA brightens it, cleans it and finds the objects; a small language model, also on the FPGA, writes what is in the photo; the PC speaks it.**
Every step is timed, and every FPGA result is checked bit for bit against software.

```
dark photo
  → 1 brighten   Zero-DCE++ (pretrained, INT8)            Fulcrum FPGA: TME
  → 2 clean      Fulcrum picture cleaner (INT8)           Fulcrum FPGA: TME      → the photo people see
  → 3 detect     YOLOX-nano (pretrained, INT8, 80 objects) Fulcrum FPGA: TME      → boxes on the brightened photo
  → switch the FPGA to the TinyChat-Z2 bitstream
  → 4 describe   SmolLM2-135M-Instruct (INT8)             TinyChat FPGA: whole token step
  → 5 speak      Piper text-to-speech                     PC
  → result card (dark | cleaned + boxes, text, latency of every step) + demo video
```

No model was trained for this: Zero-DCE++ and YOLOX-nano are the authors' published weights, converted to INT8
(post-training quantization, calibrated on 96 ExDark training photos). The language model only sees the detector's
object list (for example "two people on the left and a car on the right"); it does not see the pixels.

## Results

### Does brightening help the AI see in the dark?

ExDark test split (2,563 real low-light photos, 12 object classes), mAP@0.5, INT8 models exactly as they run on the FPGA:

| Input to the detector | INT8 (FPGA maths) | float (original models) |
| --- | ---: | ---: |
| dark photo | 39.3 | 42.9 |
| **brightened (Zero-DCE++)** | **43.1** | 44.8 |
| brightened + Fulcrum cleaner | 40.6 | - |

Brightening raises detection in 10 of the 12 classes (+3.8 mAP). The cleaner makes the photo nicer for people but
smooths details the detector uses, so the detector looks at the brightened photo and the card shows the cleaned one.
INT8 costs 1.7 to 3.6 mAP against the float originals; brightening on the FPGA wins it back (INT8 brightened 43.1 vs
float on the dark photo 42.9). Per class: [`results/exdark_map.txt`](results/exdark_map.txt),
[`results/exdark_map_float.txt`](results/exdark_map_float.txt).

### INT8 vs the original float models

| | INT8 vs float |
| --- | --- |
| Brightening (Zero-DCE++), 100 validation photos | mean difference 0.51 grey levels (of 255) |
| Detection (YOLOX-nano), 100 validation photos | INT8 finds 95.1 % of the boxes float finds |

### What the language model writes

SmolLM2-135M only gets the detector's object list. Two prompt styles are generated for every photo:

| style | example (objects: two traffic lights on the right and a person on the left) |
| --- | --- |
| describe | "As the lights turn green, a young couple on the left, with a child in the backseat, are crossing the road..." |
| faithful | "In this night, I can see two traffic lights on the right and a person on the left." |

*describe* reads like a scene explanation but a 135M model often adds details that are not in the photo (here: the
couple, the child); *faithful* never adds anything but is plain. The card shows and speaks *describe* with the true
object list under it; `REPORT.md` has both.

### On the board

![Night Vision on the FPGA](../showcase/nightvision/nightvision_before_after.jpg)

Demo with voice: [nightvision_demo.mp4](../showcase/nightvision/nightvision_demo.mp4). All 24 cards and spoken descriptions: [showcase/nightvision/](../showcase/nightvision/).


PYNQ-Z2, 24 ExDark test photos (2 per class), median per photo
([full report](results/board_exdark24_REPORT.md)):

| step | runs on | time | ARM-only (no FPGA) |
| --- | --- | ---: | ---: |
| 1 brighten (Zero-DCE++) | Fulcrum FPGA (TME) | 6.8 s | 8.5 s |
| 2 clean (Fulcrum cleaner) | Fulcrum FPGA (TME) | 6.7 s | 20.3 s |
| 3 detect (YOLOX-nano) | Fulcrum FPGA (TME) | 13.1 s | 16.8 s |
| switch FPGA to TinyChat and back | | 0.42 s + 0.33 s | |
| 4 describe (SmolLM2-135M) | TinyChat FPGA | 8.2 s (12.7 tok/s) | |
| 5 speak (Piper) | PC | about 1.5 s | |
| **whole chain** | | **36 s** | |

- **FPGA == ARM numpy, bit for bit: True.** Every brightened, cleaned and detected value is identical.
- The LLM text from the FPGA is the same, token for token, as the TinyChat golden model on the PC.
- The detector found objects in 18 of the 24 photos.
- The FPGA vision is 1.7x faster than the ARM alone (26.6 s vs 45.6 s). On the board, the TME does about 5 s of
  the vision work. The rest is ARM numpy around it: int64 requantisation and SiLU tables on a 32-bit CPU (about
  9 s), im2col and moving data. Moving requantisation into the TME hardware is the next speed step.
- TinyChat load (bitstream + 172 MB weights) takes 11 s once; after that, a switch between the two FPGA designs
  takes under half a second.

## How to run

Setup (once): the cleaner's setup ([main README](../README.md)), then

```bash
python3 -m venv .venv-nv && .venv-nv/bin/pip install -r nightvision/requirements.txt
PY=.venv-nv/bin/python bash nightvision/get_data.sh        # models, ExDark, voice; builds the INT8 models
```

The board also needs TinyChat-Z2 v2 (bitstream + 172 MB weights) in `/home/xilinx/jupyter_notebooks/optimised_tinyllm`
(or set `TINYCHAT_DIR`).

```bash
.venv-nv/bin/python nightvision/pc/nightvision.py my_night_photos/          # on the board
.venv-nv/bin/python nightvision/pc/nightvision.py photo.jpg --pc            # no board: same integers in numpy
.venv-nv/bin/python nightvision/pc/nightvision.py photo.jpg --no-llm        # vision only
```

Results go to `nightvision/results/<name>/`: `card_*.png`, `cleaned_*.png`, `speech_*.wav`, `demo.webm`,
`report.json`, `REPORT.md`, `board.log`.

### Tests and evaluation (PC)

```bash
python nightvision/export/export_int8.py           # float graph == PyTorch, then INT8 export
python nightvision/eval/check_int8.py 100          # INT8 vs float on validation photos
python nightvision/eval/fake_board.py              # board TME code on a software TME == numpy, whole pipeline identical
python nightvision/eval/exdark_map.py              # the mAP table above (add --float for the original models)
```

## How the INT8 conversion works

- Each model is rebuilt as a small graph of integer ops (`nv_core.py`): conv (dense or depthwise), residual add,
  concat, nearest upsample, max-pool. BatchNorm is folded into the weights.
- **Every product is an INT8 matrix product on the TME.** Depthwise convs are packed 8 channels at a time as a
  block-diagonal product so they run on the TME too.
- **Per-channel scales and zero points** for every activation: YOLOX-nano's channels differ by 100x in size, and one
  scale per layer lost almost all detections (10 % agreement); per channel gives 95 %. The input channel scales are
  folded into the next layer's INT8 weights, so the TME still only sees int8 x int8.
- SiLU and tanh use integer lookup tables; the Zero-DCE++ curve (8 iterations) is applied in Q15 integers.
- The same integers come out on the PC (numpy) and on the board (TME): `fake_board.py` checks the board code on a
  software copy of the TME, and the board compares one photo with an ARM-only numpy run.

## Files

| File | |
| --- | --- |
| `nv_core.py` | INT8 graph runner, Zero-DCE++ curve, YOLOX decode + NMS, object list → words (PC and board, Python 3.6) |
| `pipeline.py` | one photo through brighten → clean → detect, timed, with a fingerprint of all integer results |
| `board/run_nightvision.py` | board: Fulcrum phase, ARM check, TinyChat phase, overlay switch timing |
| `pc/nightvision.py` | the command: prepare → board (or `--pc`) → speech, cards, video, report |
| `pc/llm_golden.py` | TinyChat-Z2 golden model on the PC (same tokens as the FPGA) |
| `export/float_models.py`, `export/export_int8.py` | the two models in PyTorch; conversion to INT8 |
| `eval/` | `check_int8.py`, `fake_board.py`, `exdark_map.py` |
| `models/yolox_nano_int8.npz` | YOLOX-nano INT8 (Apache-2.0, Megvii) |
| `models/dce_int8.npz` | made by `get_data.sh` (not in git: the Zero-DCE++ weights are not under an open licence) |

## Credits and licences

- **YOLOX-nano**: Ge et al., *YOLOX: Exceeding YOLO Series in 2021*; Megvii, Apache-2.0.
- **Zero-DCE++**: Li, Guo, Loy, *Learning to Enhance Low-Light Image via Zero-Reference Deep Curve Estimation*, TPAMI 2021;
  weights downloaded from the authors' repository at setup, not redistributed.
- **ExDark**: Loh and Chan, *Getting to Know Low-light Images with The Exclusively Dark Dataset*, CVIU 2019;
  non-commercial research use; the 24 board test photos appear only as results in `showcase/nightvision/`.
- **SmolLM2-135M-Instruct**: Hugging Face, Apache-2.0, running on TinyChat-Z2.
- **Speech**: Piper (GPL-3.0, used as a separate program), voice en_US-libritts_r-medium (LibriTTS-R, CC BY 4.0).
