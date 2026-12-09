# Fulcrum AI Cleaner - the PC side in a container. The PYNQ-Z2 board stays on your network.
#
#   docker build -t fulcrum-ai-cleaner .
#   docker run --rm -it --network host fulcrum-ai-cleaner --check
#   docker run --rm -it --network host -v "$PWD:/work" fulcrum-ai-cleaner "my video.mp4"
#
# Works on x86-64 and ARM64 hosts (the Debian ffmpeg is used, so no bundled binary is needed).
FROM python:3.10-slim

LABEL org.opencontainers.image.title="fulcrum-ai-cleaner" \
      org.opencontainers.image.description="Clean dirty videos, photos, voice and music with INT8 AI on the Fulcrum FPGA (PYNQ-Z2)" \
      org.opencontainers.image.source="https://github.com/Adeeb-ali/fulcrum" \
      org.opencontainers.image.licenses="MIT"

# ssh/scp to the board, ping for the connection check, ffmpeg (VP9 + Opus) for video/sound, a font for the labels
RUN apt-get update \
 && apt-get install -y --no-install-recommends openssh-client iputils-ping ffmpeg fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY cleaner/ cleaner/
COPY board/ board/
COPY models/ models/
COPY samples/ samples/

# FULCRUM_JOBS       work folders inside the mounted folder, so --resume works with a new container
# FULCRUM_COPY_TO    no Desktop inside a container: results only next to the input files
# IMAGEIO_FFMPEG_EXE use the system ffmpeg on every CPU architecture
# HOME               writable for ssh, also when the container runs as your own user (--user)
ENV FULCRUM_JOBS=/work/.fulcrum_jobs \
    FULCRUM_COPY_TO="" \
    IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg \
    HOME=/tmp \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /work
ENTRYPOINT ["python", "/app/cleaner/cli.py"]
CMD ["--help"]
