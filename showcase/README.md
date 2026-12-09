# Showcase — measured on the Fulcrum FPGA

Every result here was produced **on the PYNQ-Z2 board** by `./fulcrum-clean`, with inputs whose clean original is
known (built by `tests/`), so each one has a score. The board logs and JSON reports are in [benchmarks/](benchmarks/).

## Photos

**Heavy colour grain** (BSDS500 test photo, never seen in training, grain σ = 20) — PSNR **22.21 → 31.46 dB**, 30 s on the board

![photo grain](photos/zoom_photo_grain.png)

Full size: [photo_grain_BEFORE_AFTER.png](photos/photo_grain_BEFORE_AFTER.png)

**Phone-style photo** (1280x720, grain + JPEG quality 70) — PSNR **28.81 → 33.13 dB**, 173 s on the board

![photo phone](photos/zoom_photo_phone.png)

Full size: [photo_phone_jpeg_BEFORE_AFTER.png](photos/photo_phone_jpeg_BEFORE_AFTER.png)

## Video

Big Buck Bunny + camera grain (σ = 20) with a noisy voice track. Quality model: brightness PSNR **25.69 → 30.08 dB**
(90 frames, 14.4 s/frame); fast model on the full 10 s: **25.69 → 29.50 dB** (300 frames, 4.5 s/frame, 20/20 checked frames bit-exact).

![video frame](video/zoom_video_frame.png)

▶ **[video_BEFORE_AFTER.webm](video/video_BEFORE_AFTER.webm)** — left original, right cleaned; the sound switches from original to cleaned halfway
(download it if your browser does not play it in place).

## Voice

10 spoken words recorded far too quietly (−49 dBFS), with 50 Hz mains hum, rain and a vacuum cleaner.
SI-SDR **3.48 → 8.29 dB**, hum removed, level corrected to −24 dBFS (peak −3 dBFS, no clipping). 7 s on the board for 10 s of sound.

![voice spectrogram](voice/voice_spectrogram_BEFORE_AFTER.png)

🔊 **[voice_BEFORE_then_AFTER.wav](voice/voice_BEFORE_then_AFTER.wav)** — 10 s dirty, short pause, the same 10 s cleaned
(the first half is very quiet: that is the problem being fixed). Separate files: [before](voice/voice_BEFORE.wav), [after](voice/voice_AFTER_FULCRUM.wav).

Voice model on 100 never-heard clips ([voice_eval.txt](benchmarks/voice_eval.txt)):

| input SNR | −5 dB | 0 dB | 5 dB | 10 dB | 20 dB |
|---|---|---|---|---|---|
| gain | +2.4 dB | +3.7 dB | +4.4 dB | +3.9 dB | +0.1 dB (clean speech untouched) |

## Music

A jazz excerpt + rain / engine / fire noise at 5 dB, 32 kHz: SI-SDR **4.98 → 5.75 dB** (+0.8 dB), 0.8x real time,
TME bit-exact ([log](benchmarks/fpga_run_music.log)). On 100 test mixtures the music model gains +1.4 to +3.9 dB
([train_music.log](benchmarks/train_music.log)); broadband noise that sounds like the music is the hard case.
(The song is from GTZAN, so the audio is not published here.)

## Against published cleaners (PC, same inputs)

| | dirty | **ours (INT8, on the FPGA)** | published model |
|---|---|---|---|
| picture, TEST video | 25.69 | **29.48** | FFDNet 31.26 (76x more compute) |
| picture, BSDS σ = 20 | 22.25 | **27.67** (fast model) | FFDNet 29.94 |
| voice, 0 dB | −0.01 | **5.16** | RNNoise 6.05 |
| voice, 5 dB | 5.00 | **9.68** | RNNoise 7.77 |
| voice, 10 dB | 10.00 | **13.80** | RNNoise 8.83 |

[pretrained_comparison.log](benchmarks/pretrained_comparison.log)

## Proof that the FPGA did the work

On every job the board computes part of the work a second time in plain numpy and compares:

| run | check | result |
|---|---|---|
| 10 s video, fast model | 20 frames, whole frame | 20/20 bit-identical |
| photos | 48-row strip of each photo | bit-identical |
| voice / music | network output, first 20 s | bit-identical; full chain vs numpy 41-46 dB (fixed-point FFT) |

Logs: [fpga_run_test_video_10s.log](benchmarks/fpga_run_test_video_10s.log), [fpga_run_video.log](benchmarks/fpga_run_video.log),
[fpga_run_photos_voice.log](benchmarks/fpga_run_photos_voice.log), [fpga_run_music.log](benchmarks/fpga_run_music.log).

---
Test material: BSDS500 (Berkeley), Big Buck Bunny (CC BY 3.0, Blender Foundation), Google Speech Commands v2 (CC BY 4.0), ESC-50 (CC BY-NC 3.0).
