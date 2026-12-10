#!/usr/bin/env bash
# Night Vision: download the pretrained models, the ExDark dataset and the speech voice, then build the INT8 models.
#   bash nightvision/get_data.sh            (about 1.7 GB; needs the training env: pip install -r nightvision/requirements.txt)
# Everything goes to data/nightvision/ (not in git).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
D=data/nightvision; mkdir -p $D/voice; cd $D

# YOLOX-nano (Megvii, Apache-2.0)
[ -f yolox_nano.pth ] || curl -L -o yolox_nano.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth
# Zero-DCE++ (Li et al., TPAMI 2021) - original weights from the authors' repository
[ -f zero_dce_pp_Epoch99.pth ] || curl -L -o zero_dce_pp_Epoch99.pth https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE_extension/main/Zero-DCE++/snapshots_Zero_DCE++/Epoch99.pth
# ExDark (Loh & Chan, CVIU 2019) - research use, see https://github.com/cs-chan/Exclusively-Dark-Image-Dataset
if [ ! -d ExDark ]; then
  $PY -m gdown 1BHmPgu8EsHoFDDkMGLVoXIlCth2dW6Yx -O ExDark.zip && unzip -q ExDark.zip && rm -f ExDark.zip
fi
if [ ! -d ExDark_Annno ]; then
  $PY -m gdown 1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i -O ExDark_Annno.zip && unzip -q ExDark_Annno.zip && rm -f ExDark_Annno.zip
fi
rm -rf __MACOSX
[ -f imageclasslist.txt ] || curl -L -o imageclasslist.txt https://raw.githubusercontent.com/cs-chan/Exclusively-Dark-Image-Dataset/master/Groundtruth/imageclasslist.txt
# speech voice: Piper en_US-libritts_r-medium (dataset LibriTTS-R, CC BY 4.0)
for f in en_US-libritts_r-medium.onnx en_US-libritts_r-medium.onnx.json; do
  [ -f voice/$f ] || curl -L -o voice/$f https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium/$f
done
cd - >/dev/null
# INT8 models for the FPGA (calibrated on 96 ExDark training photos, about 2 minutes)
$PY nightvision/export/export_int8.py
