# Re-training the models

Not needed to use the cleaner — the trained models are in `models/`. A PC without a GPU is enough.

```bash
.venv/bin/pip install -r requirements-train.txt
./data/get_data.sh                       # BSDS500, ESC-50, Speech Commands v2, GTZAN, Big Buck Bunny (~5 GB)
```

| model | command | time (8-core CPU) | writes |
|---|---|---|---|
| picture, fast | `.venv/bin/python training/train_video.py` | a few min | `models/video_int8.npz` |
| picture, quality | `.venv/bin/python training/train_video.py --quality` | ~17 min | `models/video_quality_int8.npz` |
| voice | `.venv/bin/python training/train_audio.py` | ~8 min | `models/voice_int8.npz` |
| music | `.venv/bin/python training/train_audio.py --music` | ~4 min (needs ~8 GB RAM) | `models/music_int8.npz` |

Each run also writes `*_float.pt` and a report in `showcase/benchmarks/`, and prints the score on data never used
for training (BSDS500 test photos; Speech Commands test words; ESC-50 fold 5 noises), for the float and the INT8 model.

Score only: `train_video.py [--quality] eval`. Voice at several input SNRs: `training/eval_voice.py [models/x.npz ...]`.

## INT8 rules (so the TME can run it)

- weights per output channel scaled to **|w| ≤ 119**, biases INT32
- activations INT8 (0..127 after ReLU), scale from the 99.99th percentile on calibration data
- requantisation `(acc · M + 2^23) >> 24`, M an integer per channel
- picture input enters as `pixel − 128` with the bias corrected, the last layer outputs the noise in pixel units

## Comparing with published cleaners

```bash
./baselines/get_baselines.sh                         # RNNoise (build) + FFDNet weights
.venv/bin/python baselines/compare_pretrained.py     # needs the TEST job cleaned once on the board
```
Result: [showcase/benchmarks/pretrained_comparison.log](../showcase/benchmarks/pretrained_comparison.log).
