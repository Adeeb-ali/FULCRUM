#!/bin/bash
# Downloads the public datasets used to TRAIN the models and BUILD the scored tests.
# Not needed to clean your own files (the trained models are already in models/).
#   ./data/get_data.sh                 everything (~5 GB download)
#   ./data/get_data.sh bunny bsds      only some:  bunny bsds esc50 speech gtzan
set -e
cd "$(dirname "$0")"; mkdir -p downloads
get()   { echo "== $2"; wget -c -nv -O "downloads/$2" "$1"; }
untar() { [ -e "$2/.done" ] && { echo "skip $2"; return; }; mkdir -p "$2"; tar -xf "downloads/$1" -C "$2" && touch "$2/.done"; }
unz()   { [ -e "$2/.done" ] && { echo "skip $2"; return; }; mkdir -p "$2"; unzip -q -o "downloads/$1" -d "$2" && touch "$2/.done"; }

ds_bunny()  { mkdir -p video; [ -s video/Big_Buck_Bunny_360_10s_1MB.mp4 ] || wget -nv -O video/Big_Buck_Bunny_360_10s_1MB.mp4 \
                https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/360/Big_Buck_Bunny_360_10s_1MB.mp4; }
ds_bsds()   { get https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz bsds500.tgz && untar bsds500.tgz images_bsds500; }
ds_esc50()  { get https://github.com/karoldvl/ESC-50/archive/master.zip esc50.zip && unz esc50.zip sounds_esc50; }
ds_speech() { get http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz speech_v2.tar.gz && untar speech_v2.tar.gz speech_commands_v2; }
ds_gtzan()  { get https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz gtzan.tar.gz && untar gtzan.tar.gz music_gtzan; }

for s in ${@:-bunny bsds esc50 speech gtzan}; do ds_$s; done
echo "data ready in $(pwd)"; du -sh */ 2>/dev/null
