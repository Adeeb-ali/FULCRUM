#!/bin/sh
# Downloads the two published cleaners we compare against (PC only, not needed for the FPGA cleaner).
#   RNNoise (Xiph, BSD licence, commit 70f1d25 = v0.2 model) -> builds baselines/downloads/rnnoise_demo
#   FFDNet gray weights (KAIR, MIT)   -> baselines/downloads/ffdnet_gray.pth
set -e
cd "$(dirname "$0")"; mkdir -p downloads; cd downloads
if [ ! -x rnnoise_demo ]; then
  [ -d rnnoise_src ] || git clone https://github.com/xiph/rnnoise.git rnnoise_src
  (cd rnnoise_src && git checkout -q 70f1d25 && ./autogen.sh && ./configure && make -j4)
  cp rnnoise_src/examples/rnnoise_demo .
fi
[ -f ffdnet_gray.pth ] || wget -O ffdnet_gray.pth https://github.com/cszn/KAIR/releases/download/v1.0/ffdnet_gray.pth
echo "baselines ready in $(pwd)"
