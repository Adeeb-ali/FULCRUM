# data/

Public datasets, **only needed to re-train the models or to rebuild the scored tests**.
Cleaning your own files does not need anything here. Download with `./data/get_data.sh`.

| folder | dataset | used for | licence |
|---|---|---|---|
| `video/` | Big Buck Bunny 10 s, 640x360 | the scored test video and photo | CC BY 3.0, (c) Blender Foundation |
| `images_bsds500/` | BSDS500, 500 photos | training + scoring the picture models | research / education use |
| `sounds_esc50/` | ESC-50, 2000 environmental sounds | noise for training + scoring the sound models | CC BY-NC 3.0 |
| `speech_commands_v2/` | Google Speech Commands v2, 105k spoken words | clean voice for the voice model | CC BY 4.0 |
| `music_gtzan/` | GTZAN, 1000 song excerpts | clean music for the music model | research use |

Keep them elsewhere with `export FULCRUM_DATA=/path/to/datasets`.
