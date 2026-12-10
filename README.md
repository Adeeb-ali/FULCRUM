# Fulcrum AI Cleaner + Night Vision

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) ![Board: PYNQ-Z2](https://img.shields.io/badge/board-PYNQ--Z2-orange) ![AI: INT8 on FPGA](https://img.shields.io/badge/AI-INT8%20on%20FPGA-green) ![Verified: bit-exact](https://img.shields.io/badge/FPGA%20vs%20software-bit--exact-brightgreen) ![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue) ![Hardware: fulcrum--rtl](https://img.shields.io/badge/hardware-fulcrum--rtl-lightgrey)

**Small INT8 neural networks running on a custom FPGA accelerator (Fulcrum) on a PYNQ-Z2 board.** Two applications:

1. **AI Cleaner.** Clean dirty videos, photos, voice recordings and music.
2. **Night Vision.** A dark photo is brightened, cleaned and searched for objects on the FPGA. A small language model, also running on the FPGA, then writes what is in the photo, and the PC speaks it.

| AI Cleaner: dirty photo → cleaned on the FPGA | Night Vision: dark photo → brightened and objects found on the FPGA |
|---|---|
| ![Before and after: photo cleaned on the Fulcrum FPGA](showcase/photos/zoom_photo_grain.png) | ![Night Vision on the FPGA](showcase/nightvision/nightvision_before_after.jpg) |

🎬 **[Night Vision demo video with voice (MP4)](showcase/nightvision/nightvision_demo.mp4)**: six photos, each with the FPGA's description, spoken.

```bash
./fulcrum-clean "my video.mp4"                          # AI Cleaner: picture grain + noise in the voice
./fulcrum-clean "photo.jpg"                             # grain and colour speckles
./fulcrum-clean --sound voice "interview.wav"           # noise, mains hum, too-quiet voice
.venv-nv/bin/python nightvision/pc/nightvision.py night_photos/    # Night Vision: see, describe, speak
```

The neural networks run on the FPGA's own engines (matrix engine **TME**, FFT engine **BFU**, math engine **SFU**).
**Every job checks that the FPGA's answers are bit-for-bit equal to a software reference.**
The hardware (HLS, Vivado, board tests) is in its own repository: **[fulcrum-rtl](https://github.com/Adeeb-ali/fulcrum-rtl)**.

## Contents

- [Highlights](#highlights)
- [Results: AI Cleaner](#results-ai-cleaner-measured-on-the-board)
- [Results: Night Vision](#results-night-vision-measured-on-the-board)
- [How it works](#how-it-works)
- [What you need](#what-you-need)
- [Install](#install--way-1-manual-python-virtual-environment)
- [Use it](#use-it)
- [Night Vision: setup and use](#night-vision-setup-and-use)
- [Repository layout](#repository-layout)
- [The models](#the-models)
- [Verification and tests](#verification-and-tests)
- [Reproduce the results](#reproduce-the-results)
- [Honest limits](#honest-limits)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license) and [Credits](#credits)

## Highlights

| | |
|---|---|
| Custom accelerator | 5 engines on a Zynq-7020 (TME INT8 matrix, BFU FFT, SFU math functions, TMU tensor math, Keccak SHA-3), 100 MHz, see [fulcrum-rtl](https://github.com/Adeeb-ali/fulcrum-rtl) |
| Two FPGA designs, one board | Fulcrum (vision) and TinyChat-Z2 (language model) swap in under 0.5 s |
| Bit-exact | FPGA results == software reference, checked on every job |
| Pretrained models, INT8 | Zero-DCE++ and YOLOX-nano converted to INT8 with per-channel scales; no retraining |
| Measured, not claimed | every number below comes from a log or report in this repository |

---

## Results: AI Cleaner (measured on the board)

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

## Results: Night Vision (measured on the board)

Dark photo → **brighten** (Zero-DCE++) → **clean** (Fulcrum cleaner) → **detect** (YOLOX-nano, 80 object types) on the Fulcrum FPGA →
FPGA switches to TinyChat-Z2 → **describe** (SmolLM2-135M) → **speak** (Piper, on the PC). Details: **[nightvision/](nightvision/README.md)**.

**Does brightening help the AI see in the dark?** ExDark test split, 2,563 real low-light photos, 12 classes, mAP@0.5:

| detector input | INT8 (FPGA maths) | float (original models) |
|---|---:|---:|
| dark photo | 39.3 | 42.9 |
| **brightened on the FPGA** | **43.1** | 44.8 |
| brightened + cleaned | 40.6 | - |

**On the board** (PYNQ-Z2, 24 ExDark test photos, 2 per class, median per photo):

| step | runs on | time | ARM only |
|---|---|---:|---:|
| brighten | Fulcrum FPGA | 6.8 s | 8.5 s |
| clean | Fulcrum FPGA | 6.7 s | 20.3 s |
| detect | Fulcrum FPGA | 13.1 s | 16.8 s |
| switch FPGA design (there and back) | | 0.42 s + 0.33 s | |
| describe, SmolLM2-135M | TinyChat FPGA | 8.2 s (12.7 tok/s) | |
| speak | PC | ~1.5 s | |
| **whole chain** | | **~36 s** | |

- FPGA == ARM software, bit for bit: **True**.
- The LLM text on the FPGA is the same, token for token, as the golden model on the PC.
- Objects were found in 18 of the 24 photos.
- Full per-photo report: [nightvision/results/board_exdark24_REPORT.md](nightvision/results/board_exdark24_REPORT.md).

![Night Vision: dark photo vs FPGA result](showcase/nightvision/nightvision_before_after.jpg)

**Hear it.** The FPGA language model's description of each photo, spoken by Piper. GitHub opens the MP3 in its player; click the photo name to see the full result card.

| photo | objects found on the FPGA | what the FPGA language model said | listen |
|---|---|---|---|
| [Bus](showcase/nightvision/card_08_Bus_2015_02384.jpg) | a bus in the middle | "As the bus drifts through the night, the stars twinkle like diamonds in the dark sky, casting an ethereal glow over the deserted streets. The bus's windows are bathed in a soft, golden light, and the air is heavy with the scent of smoke and ozone." | [▶ listen](showcase/nightvision/speech_08_Bus_2015_02384.mp3) |
| [Car](showcase/nightvision/card_09_Car_2015_02830.jpg) | a car on the right | "As the car pulls into the parking lot, the driver's eyes adjust to the dim light, and the driver's gaze falls upon the stars twinkling above. The car's hood swings open, revealing a sleek black sedan with a sleek black roof, and the driver's eyes lock onto the stars, a reminder of the vast expanse of space beyond the horizon." | [▶ listen](showcase/nightvision/speech_09_Car_2015_02830.mp3) |
| [Cat](showcase/nightvision/card_11_Cat_2015_03471.jpg) | a cat in the middle | "As the moon rises over the city, a cat stirs in the middle of the night, its fur ruffled by the gentle breeze. The cat's eyes, a deep brown, seem to hold a world of mystery, as if it's waiting for something to happen." | [▶ listen](showcase/nightvision/speech_11_Cat_2015_03471.mp3) |
| [Dog](showcase/nightvision/card_18_Dog_2015_05566.jpg) | a dog in the middle and a person on the left | "As the sun dipped below the horizon, casting a warm glow over the sleepy town, a lone dog named Max sat on the porch, his ears perked up, his tail wagging wildly. The air was filled with the sweet scent of blooming flowers, and the sound of crickets provided a soothing background melody." | [▶ listen](showcase/nightvision/speech_18_Dog_2015_05566.mp3) |
| [Motorbike](showcase/nightvision/card_19_Motorbike_2015_06153.jpg) | three motorcycles across the picture and two bicycles across the picture | "In a dark, stormy night, three motorcycles glide across the picture, their motorcycles swerving wildly as they speed through the darkness, their bicycles weaving in and out of the shadows, creating a mesmerizing display of light and shadow." | [▶ listen](showcase/nightvision/speech_19_Motorbike_2015_06153.mp3) |
| [People](showcase/nightvision/card_22_People_2015_06707.jpg) | a person in the middle | "As the night air clings to the person's skin, a warm glow emanates from the room, casting a golden light on their face. The person's eyes, though still closed, seem to hold a deep sadness, as if the weight of their past is slowly lifting." | [▶ listen](showcase/nightvision/speech_22_People_2015_06707.mp3) |

![Result card from the board](showcase/nightvision/card_11_Cat_2015_03471.jpg)

<details>
<summary><b>All 24 board results</b>: every photo, every step's time, card and voice</summary>

PYNQ-Z2, Fulcrum FPGA for vision and TinyChat FPGA for the text, on 24 ExDark test photos (2 per class, picked at random with a fixed seed).
FPGA == ARM software, bit for bit: **True**. Log: [board_run24.log](nightvision/results/board_run24.log).

| # | photo (ExDark class) | objects found | brighten | clean | detect | describe | total | card | voice |
|---:|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | Bicycle 2015_00483 | three bicycles on the left | 6.3 s | 6.3 s | 13.8 s | 8.4 s (58 tok, 12.4 tok/s) | 37.2 s | [card](showcase/nightvision/card_01_Bicycle_2015_00483.jpg) | [▶ mp3](showcase/nightvision/speech_01_Bicycle_2015_00483.mp3) |
| 2 | Bicycle 2015_00643 | a bicycle on the left | 6.4 s | 6.4 s | 12.5 s | 6.6 s (60 tok, 12.6 tok/s) | 34.3 s | [card](showcase/nightvision/card_02_Bicycle_2015_00643.jpg) | [▶ mp3](showcase/nightvision/speech_02_Bicycle_2015_00643.mp3) |
| 3 | Boat 2015_01130 | a boat on the left | 6.5 s | 6.5 s | 13.4 s | 7.4 s (69 tok, 12.3 tok/s) | 36.2 s | [card](showcase/nightvision/card_03_Boat_2015_01130.jpg) | [▶ mp3](showcase/nightvision/speech_03_Boat_2015_01130.mp3) |
| 4 | Boat 2015_01255 | a boat in the middle | 6.1 s | 6.1 s | 12.7 s | 8.4 s (80 tok, 12.1 tok/s) | 35.5 s | [card](showcase/nightvision/card_04_Boat_2015_01255.jpg) | [▶ mp3](showcase/nightvision/speech_04_Boat_2015_01255.mp3) |
| 5 | Bottle 2015_01744 | a bottle on the right, a person on the left and a traffic light in the middle | 6.0 s | 6.1 s | 12.8 s | 8.0 s (64 tok, 12.5 tok/s) | 35.2 s | [card](showcase/nightvision/card_05_Bottle_2015_01744.jpg) | [▶ mp3](showcase/nightvision/speech_05_Bottle_2015_01744.mp3) |
| 6 | Bottle 2015_01750 | *nothing found* | 7.2 s | 7.2 s | 13.8 s | 8.2 s (78 tok, 12.4 tok/s) | 38.6 s | [card](showcase/nightvision/card_06_Bottle_2015_01750.jpg) | [▶ mp3](showcase/nightvision/speech_06_Bottle_2015_01750.mp3) |
| 7 | Bus 2015_02347 | *nothing found* | 2.1 s | 1.9 s | 12.8 s | 8.2 s (78 tok, 12.3 tok/s) | 27.1 s | [card](showcase/nightvision/card_07_Bus_2015_02347.jpg) | [▶ mp3](showcase/nightvision/speech_07_Bus_2015_02347.mp3) |
| 8 | Bus 2015_02384 | a bus in the middle | 7.4 s | 7.1 s | 13.0 s | 8.4 s (80 tok, 12.2 tok/s) | 38.0 s | [card](showcase/nightvision/card_08_Bus_2015_02384.jpg) | [▶ mp3](showcase/nightvision/speech_08_Bus_2015_02384.mp3) |
| 9 | Car 2015_02830 | a car on the right | 7.6 s | 7.1 s | 13.1 s | 7.7 s (73 tok, 12.4 tok/s) | 37.9 s | [card](showcase/nightvision/card_09_Car_2015_02830.jpg) | [▶ mp3](showcase/nightvision/speech_09_Car_2015_02830.mp3) |
| 10 | Car 2015_02899 | two cars across the picture | 7.5 s | 7.2 s | 13.1 s | 8.0 s (76 tok, 12.2 tok/s) | 38.2 s | [card](showcase/nightvision/card_10_Car_2015_02899.jpg) | [▶ mp3](showcase/nightvision/speech_10_Car_2015_02899.mp3) |
| 11 | Cat 2015_03471 | a cat in the middle | 7.1 s | 6.8 s | 13.2 s | 8.4 s (80 tok, 12.1 tok/s) | 37.7 s | [card](showcase/nightvision/card_11_Cat_2015_03471.jpg) | [▶ mp3](showcase/nightvision/speech_11_Cat_2015_03471.mp3) |
| 12 | Cat 2015_03740 | *nothing found* | 5.5 s | 5.1 s | 13.0 s | 8.3 s (78 tok, 12.3 tok/s) | 34.0 s | [card](showcase/nightvision/card_12_Cat_2015_03740.jpg) | [▶ mp3](showcase/nightvision/speech_12_Cat_2015_03740.mp3) |
| 13 | Chair 2015_04306 | a chair in the middle | 7.5 s | 7.2 s | 13.1 s | 6.1 s (53 tok, 12.2 tok/s) | 36.0 s | [card](showcase/nightvision/card_13_Chair_2015_04306.jpg) | [▶ mp3](showcase/nightvision/speech_13_Chair_2015_04306.mp3) |
| 14 | Chair 2015_04409 | *nothing found* | 4.0 s | 3.8 s | 13.2 s | 8.3 s (78 tok, 12.3 tok/s) | 31.3 s | [card](showcase/nightvision/card_14_Chair_2015_04409.jpg) | [▶ mp3](showcase/nightvision/speech_14_Chair_2015_04409.mp3) |
| 15 | Cup 2015_04829 | five people across the picture, a dining table in the middle and a chair on the left | 6.2 s | 6.2 s | 13.1 s | 9.5 s (80 tok, 12.1 tok/s) | 37.4 s | [card](showcase/nightvision/card_15_Cup_2015_04829.jpg) | [▶ mp3](showcase/nightvision/speech_15_Cup_2015_04829.mp3) |
| 16 | Cup 2015_04852 | a wine glass in the middle | 6.2 s | 6.1 s | 13.0 s | 6.0 s (52 tok, 12.7 tok/s) | 33.6 s | [card](showcase/nightvision/card_16_Cup_2015_04852.jpg) | [▶ mp3](showcase/nightvision/speech_16_Cup_2015_04852.mp3) |
| 17 | Dog 2015_05388 | *nothing found* | 7.5 s | 7.3 s | 13.2 s | 8.2 s (78 tok, 12.3 tok/s) | 38.3 s | [card](showcase/nightvision/card_17_Dog_2015_05388.jpg) | [▶ mp3](showcase/nightvision/speech_17_Dog_2015_05388.mp3) |
| 18 | Dog 2015_05566 | a dog in the middle and a person on the left | 7.5 s | 7.2 s | 13.1 s | 8.9 s (80 tok, 12.1 tok/s) | 39.0 s | [card](showcase/nightvision/card_18_Dog_2015_05566.jpg) | [▶ mp3](showcase/nightvision/speech_18_Dog_2015_05566.mp3) |
| 19 | Motorbike 2015_06153 | three motorcycles across the picture and two bicycles across the picture | 7.6 s | 7.2 s | 13.3 s | 6.0 s (46 tok, 12.7 tok/s) | 36.2 s | [card](showcase/nightvision/card_19_Motorbike_2015_06153.jpg) | [▶ mp3](showcase/nightvision/speech_19_Motorbike_2015_06153.mp3) |
| 20 | Motorbike 2015_06198 | a car on the left and a person on the left | 4.1 s | 3.6 s | 13.1 s | 6.0 s (47 tok, 12.4 tok/s) | 29.1 s | [card](showcase/nightvision/card_20_Motorbike_2015_06198.jpg) | [▶ mp3](showcase/nightvision/speech_20_Motorbike_2015_06198.mp3) |
| 21 | People 2015_06669 | two people across the picture | 7.6 s | 7.1 s | 13.2 s | 8.4 s (80 tok, 12.2 tok/s) | 38.5 s | [card](showcase/nightvision/card_21_People_2015_06669.jpg) | [▶ mp3](showcase/nightvision/speech_21_People_2015_06669.mp3) |
| 22 | People 2015_06707 | a person in the middle | 7.7 s | 7.1 s | 13.1 s | 6.4 s (57 tok, 12.4 tok/s) | 36.4 s | [card](showcase/nightvision/card_22_People_2015_06707.jpg) | [▶ mp3](showcase/nightvision/speech_22_People_2015_06707.mp3) |
| 23 | Table 2015_07306 | *nothing found* | 7.9 s | 7.6 s | 13.1 s | 8.2 s (78 tok, 12.3 tok/s) | 38.9 s | [card](showcase/nightvision/card_23_Table_2015_07306.jpg) | [▶ mp3](showcase/nightvision/speech_23_Table_2015_07306.mp3) |
| 24 | Table 2015_07322 | two people across the picture | 5.5 s | 4.9 s | 13.1 s | 8.4 s (80 tok, 12.1 tok/s) | 34.0 s | [card](showcase/nightvision/card_24_Table_2015_07322.jpg) | [▶ mp3](showcase/nightvision/speech_24_Table_2015_07322.mp3) |

</details>

<details>
<summary><b>Everything the language model wrote</b>: both prompt styles, all 24 photos</summary>

*describe* is shown on the cards and spoken; it reads well but often invents details (people, names, weather) that are not in the photo.
*faithful* only rewrites the detector's object list, so it never invents anything.

| # | objects | *describe* style | *faithful* style |
|---:|---|---|---|
| 1 | three bicycles on the left | As the sun sets, the three bicycles on the left are a stark contrast to the warm glow of the city skyline. The bicycles are a mix of sleek, high-performance vehicles and vintage, vintage-inspired contraptions, with a few modern, sleek models on the right. | In this night, I can see three bicycles on the left. |
| 2 | a bicycle on the left | As the sun sets, a lone bicycle drifts lazily along the winding road, its tires creaking softly in the breeze. The rider, a young woman with a bright smile, is lost in thought, her eyes fixed on the horizon, as the bicycle's wheels scrape the wet pavement. | In this night, I can see a bicycle on the left. |
| 3 | a boat on the left | As the boat slips smoothly into the darkness, the stars begin to twinkle like diamonds in the sky, casting an ethereal glow over the deserted island. The boat's hull creaks softly, and the sound of the waves gently lapping against the shore fills the air, creating a soothing melody that lulls the crew to sleep. | In this night, I can see a boat on the left. |
| 4 | a boat in the middle | As the boat slips beneath the waves, the stars begin to twinkle like diamonds in the darkening sky, casting an ethereal glow over the scene. The boat, a sturdy vessel, is gliding smoothly through the water, its sails billowing behind it like a ghostly cloak. | In this night, I can see a boat in the middle. |
| 5 | a bottle on the right, a person on the left and a traffic light in the middle | As the night air fills the small café, a lone figure stands at the edge of the bar, sipping a cold coffee and staring out the window at the cityscape below. The traffic light is a stark contrast to the peaceful atmosphere, with a single car speeding by, its headlights illuminating the darkening sky. | In this night, I can see a bottle on the right, a person on the left, and a traffic light in the middle. |
| 6 | *nothing found* | In a dimly lit alleyway, a lone figure stands frozen, their eyes fixed on the darkness, as if lost in thought. The air is heavy with the scent of smoke and decay, and the only sound is the faint whisper of a faint wind. | In this night, I can see nothing clear. |
| 7 | *nothing found* | In a dimly lit alleyway, a lone figure stands frozen, their eyes fixed on the darkness, as if lost in thought. The air is heavy with the scent of smoke and decay, and the only sound is the faint whisper of a faint wind. | In this night, I can see nothing clear. |
| 8 | a bus in the middle | As the bus drifts through the night, the stars twinkle like diamonds in the dark sky, casting an ethereal glow over the deserted streets. The bus's windows are bathed in a soft, golden light, and the air is heavy with the scent of smoke and ozone. | In this night, a bus is seen in the middle. |
| 9 | a car on the right | As the car pulls into the parking lot, the driver's eyes adjust to the dim light, and the driver's gaze falls upon the stars twinkling above. The car's hood swings open, revealing a sleek black sedan with a sleek black roof, and the driver's eyes lock onto the stars, a reminder of the vast expanse of space beyond the horizon. | In this night, I can see a car on the right. |
| 10 | two cars across the picture | As the two cars zip across the city, the sky is painted with hues of orange and pink, and the stars twinkle like diamonds in the darkening sky. The two cars, each with a different color, are racing against time, their engines roaring to life as they zip across the city, their chrome and paintwork a testament to their speed and determination. | In this night, I can see two cars across the picture. |
| 11 | a cat in the middle | As the moon rises over the city, a cat stirs in the middle of the night, its fur ruffled by the gentle breeze. The cat's eyes, a deep brown, seem to hold a world of mystery, as if it's waiting for something to happen. | In this night, I can see a cat in the middle. |
| 12 | *nothing found* | In a dimly lit alleyway, a lone figure stands frozen, their eyes fixed on the darkness, as if lost in thought. The air is heavy with the scent of smoke and decay, and the only sound is the faint whisper of a faint wind. | In this night, I can see nothing clear. |
| 13 | a chair in the middle | As the sun sets, a lone figure sits in a chair, their eyes fixed on the stars above, their gaze lost in thought. The air is heavy with the scent of smoke and incense, and the only sound is the soft hum of the night air. | In this night, I can see a chair in the middle. |
| 14 | *nothing found* | In a dimly lit alleyway, a lone figure stands frozen, their eyes fixed on the darkness, as if lost in thought. The air is heavy with the scent of smoke and decay, and the only sound is the faint whisper of a faint wind. | In this night, I can see nothing clear. |
| 15 | five people across the picture, a dining table in the middle and a chair on the left | In a dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly lit, dimly | In this night photo, I can see five people across the picture, a dining table in the middle, and a chair on the left. |
| 16 | a wine glass in the middle | In the dimly lit evening, a lone wine glass sits atop a small wooden table, its surface adorned with a few bottles of fine vintages. The atmosphere is one of quiet contemplation, as the stars begin to twinkle in the night sky. | In this night, I can see a wine glass in the middle. |
| 17 | *nothing found* | In a dimly lit alleyway, a lone figure stands frozen, their eyes fixed on the darkness, as if lost in thought. The air is heavy with the scent of smoke and decay, and the only sound is the faint whisper of a faint wind. | In this night, I can see nothing clear. |
| 18 | a dog in the middle and a person on the left | As the sun dipped below the horizon, casting a warm glow over the sleepy town, a lone dog named Max sat on the porch, his ears perked up, his tail wagging wildly. The air was filled with the sweet scent of blooming flowers, and the sound of crickets provided a soothing background melody. | In this night, I can see a dog and a person on the left. |
| 19 | three motorcycles across the picture and two bicycles across the picture | In a dark, stormy night, three motorcycles glide across the picture, their motorcycles swerving wildly as they speed through the darkness, their bicycles weaving in and out of the shadows, creating a mesmerizing display of light and shadow. | In this night, I can see three motorcycles and two bicycles across the picture. |
| 20 | a car on the left and a person on the left | As the car pulls into the parking lot, the driver's eyes scan the road, taking in the vibrant colors of the city, and the person on the left, a young woman, looks up, her eyes sparkling with excitement. | In this night, I can see a car on the left and a person on the left. |
| 21 | two people across the picture | As the sun sets, the two people in the picture are both asleep, their faces a stark contrast to the warm glow of the setting sun. They are both in a deep, dark room, their eyes closed, and their bodies are frozen in a state of deep sleep. | In this night, I can see two people across the picture. |
| 22 | a person in the middle | As the night air clings to the person's skin, a warm glow emanates from the room, casting a golden light on their face. The person's eyes, though still closed, seem to hold a deep sadness, as if the weight of their past is slowly lifting. | In this night, I can see a person in the middle. |
| 23 | *nothing found* | In a dimly lit alleyway, a lone figure stands frozen, their eyes fixed on the darkness, as if lost in thought. The air is heavy with the scent of smoke and decay, and the only sound is the faint whisper of a faint wind. | In this night, I can see nothing clear. |
| 24 | two people across the picture | As the sun sets, the two people in the picture are both asleep, their faces a stark contrast to the warm glow of the setting sun. They are both in a deep, dark room, their eyes closed, and their bodies are frozen in a state of deep sleep. | In this night, I can see two people across the picture. |

</details>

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

## Night Vision: setup and use

```bash
python3 -m venv .venv-nv && .venv-nv/bin/pip install -r nightvision/requirements.txt
PY=.venv-nv/bin/python bash nightvision/get_data.sh       # pretrained models, ExDark, voice; builds the INT8 models

.venv-nv/bin/python nightvision/pc/nightvision.py my_night_photos/     # on the board
.venv-nv/bin/python nightvision/pc/nightvision.py photo.jpg --pc       # no board: same integer maths in numpy
.venv-nv/bin/python nightvision/pc/nightvision.py photo.jpg --no-llm   # vision only
```

The board also needs TinyChat-Z2 v2 (bitstream + 172 MB INT8 weights) in `/home/xilinx/jupyter_notebooks/optimised_tinyllm`
(or set `TINYCHAT_DIR`). Results go to `nightvision/results/<name>/`:

| file | contents |
|---|---|
| `card_*.png` | dark photo, cleaned photo with boxes, the AI's text and the latency of every step |
| `cleaned_*.png` | the brightened and cleaned photo |
| `speech_*.wav` | the description, spoken |
| `demo.webm` | all cards with the speech, as one video |
| `report.json`, `REPORT.md`, `board.log` | every number of the run |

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
│   └── nightvision/       24 board result cards, spoken descriptions (MP3), demo video
├── tests/                 build the scored test inputs (clean truth known)
├── training/              re-train the four models
├── baselines/             compare with published cleaners (FFDNet, RNNoise)
├── nightvision/           Night Vision: nv_core.py (INT8 graphs), pipeline.py, board/, pc/, export/, eval/, results/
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

## Verification and tests

| check | what it proves | command |
|---|---|---|
| board self-test | bitstream loads; TME, BFU and SFU give the right answers | `./fulcrum-clean --check` |
| bit-exact on every job | the FPGA's integers == the software reference | automatic (in each report) |
| float graph == PyTorch | the Night Vision re-implementations match the original models | `python nightvision/export/export_int8.py` |
| INT8 vs float | brightening within 0.51 grey levels; INT8 finds 95.1 % of float's boxes | `python nightvision/eval/check_int8.py 100` |
| board code on a software TME | the board's TME driver == numpy on all 124 layer shapes | `python nightvision/eval/fake_board.py` |
| accuracy on a public dataset | mAP@0.5 on 2,563 ExDark test photos | `python nightvision/eval/exdark_map.py [--float]` |

## Reproduce the results

```bash
./data/get_data.sh bunny bsds esc50 speech          # public datasets (see data/README.md)
.venv/bin/python tests/make_test_photo_voice.py     # scored photo + voice tests
.venv/bin/python tests/make_test_video.py           # scored 10 s video test
./fulcrum-clean tests/generated/TEST_dirty_photo.png tests/generated/TEST_dirty_photo_big.jpg
./fulcrum-clean tests/generated/TEST_dirty_voice.wav --sound voice
./fulcrum-clean tests/generated/TEST_noisy_video.mkv --picture fast   # ~23 min

PY=.venv-nv/bin/python bash nightvision/get_data.sh                    # Night Vision mAP table
.venv-nv/bin/python nightvision/eval/exdark_map.py
```
The score vs the clean original is printed at the end of each run.

## Honest limits

- **Speed:** offline cleaning, not real time for video. The TME itself is busy only ~1 s of the 4.5 s per frame; the rest is the board's ARM CPU moving data in Python.
- **Video size:** videos are processed at 640x360 (portrait 368x640). Video colour is smoothed on the PC; only the brightness goes through the AI (photos: all three colour planes).
- **Music:** the gain is small when the noise is broadband (rain, fire) because it sounds like the music itself.
- **Quality vs big models:** the published FFDNet (76x more compute) is still ~2 dB better on pictures; RNNoise is better on very loud noise, ours on light noise ([comparison](showcase/benchmarks/pretrained_comparison.log)).
- Cleaning removes noise; it does not sharpen blur or add detail the camera never captured.
- **Night Vision speed:** ~36 s per photo, not live video. The TME works ~5 s of the 27 s of vision; the rest is ARM numpy around it (int64 requantisation on a 32-bit CPU, im2col, data moves).
- **Night Vision words:** SmolLM2-135M only gets the detector's object list, not the pixels. Its *describe* style often adds details that are not in the photo; the *faithful* style never does but is plain. Both are saved.
- **Detection:** INT8 costs 1.7 to 3.6 mAP against the float models; small or very dark objects are missed (nothing found in 6 of 24 board photos).

## Roadmap

- Requantisation and activation tables inside the TME (removes most of the ARM time in Night Vision)
- Depthwise convolution as a native TME mode (fewer, larger calls)
- Live camera input once one frame fits in about a second
- A vision-language model that sees the pixels, so the description cannot invent objects

## Contributing

Issues and pull requests are welcome. Please:
1. Keep the FPGA path bit-exact: every change to the INT8 maths must pass `--check`, `nightvision/eval/fake_board.py` and the bit-exact check in a board run.
2. Keep the board code Python 3.6 / numpy 1.13 compatible (PYNQ 2.5 image).
3. Report numbers only from a log or report you commit with the change.
4. Do not commit third-party datasets or photos without the right to redistribute them.

## Citation

```bibtex
@misc{fulcrum_ai_cleaner,
  author = {Adeeb Ali},
  title  = {Fulcrum AI Cleaner and Night Vision: INT8 neural networks on a custom FPGA accelerator},
  year   = {2026},
  url    = {https://github.com/Adeeb-ali/FULCRUM}
}
```

## License

Code, the cleaner's models and the FPGA bitstream: [MIT](LICENSE). Third-party parts keep their own licences:

| part | licence | in this repository |
|---|---|---|
| YOLOX-nano weights (Megvii), as `nightvision/models/yolox_nano_int8.npz` | Apache-2.0 | yes, converted to INT8 |
| Zero-DCE++ weights (Li et al.) | no licence given | no: downloaded and converted locally by `get_data.sh` |
| SmolLM2-135M-Instruct (Hugging Face) | Apache-2.0 | no: part of TinyChat-Z2 on the board |
| Piper text-to-speech | GPL-3.0 | no: installed with pip, run as a separate program |
| Voice en_US-libritts_r-medium | CC BY 4.0 | no: downloaded by `get_data.sh` |
| ExDark dataset (Loh and Chan) | non-commercial research use | the 24 board test photos appear only as results in `showcase/nightvision/`, credited; the dataset is downloaded with `get_data.sh` |
| training / test datasets of the cleaner | see Credits | no |

## Credits

Datasets: BSDS500 (Berkeley), Google Speech Commands v2 (CC BY 4.0), ESC-50 (CC BY-NC 3.0), GTZAN, Big Buck Bunny (CC BY 3.0, Blender Foundation).
Baselines: FFDNet (Zhang et al. 2018, weights from KAIR), RNNoise (Xiph).

Night Vision: YOLOX (Ge et al. 2021, Megvii), Zero-DCE++ (Li, Guo and Loy, TPAMI 2021), ExDark (Loh and Chan, CVIU 2019),
SmolLM2 (Hugging Face), Piper (Rhasspy), LibriTTS-R.
