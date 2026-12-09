# Running the PC side in Docker

The board stays a real board on your network; Docker only packages the **PC side** (Python, ffmpeg, ssh).
Do the [board setup](BOARD_SETUP.md) first — the PC must be able to `ping 192.168.2.99`.

## Way A: docker run

```bash
docker build -t fulcrum-ai-cleaner .

# 1. check the PC <-> board connection
docker run --rm -it --network host fulcrum-ai-cleaner --check

# 2. clean files in the current folder (mounted at /work; results are written next to the files)
docker run --rm -it --network host -v "$PWD:/work" fulcrum-ai-cleaner "my video.mp4"
docker run --rm -it --network host -v "$PWD:/work" fulcrum-ai-cleaner photos/ --size 1920
docker run --rm -it --network host -v "$PWD:/work" fulcrum-ai-cleaner talk.wav --sound voice

# 3. another board address / password
docker run --rm -it --network host -e FULCRUM_BOARD=xilinx@192.168.1.50 -e FULCRUM_BOARD_PASSWORD=secret \
       -v "$PWD:/work" fulcrum-ai-cleaner clip.mp4
```

A short alias (put it in `~/.bashrc`):
```bash
alias fulcrum-clean='docker run --rm -it --network host --user "$(id -u):$(id -g)" -v "$PWD:/work" fulcrum-ai-cleaner'
fulcrum-clean my_video.mp4
```

## Way B: docker compose

`docker-compose.yml` is in the repository root. Put your files in the repository folder (or change the volume), then:

```bash
docker compose build
docker compose run --rm cleaner --check
docker compose run --rm cleaner "my video.mp4"
docker compose run --rm cleaner samples/dirty_photo.png
```
Board settings can go in a `.env` file next to `docker-compose.yml`:
```
FULCRUM_BOARD=xilinx@192.168.2.99
FULCRUM_BOARD_PASSWORD=xilinx
```

## Notes

- Files must be **inside the mounted folder** (`/work`); give paths relative to it.
- `--network host` lets the container reach the board exactly like the PC does (Linux). On **Docker Desktop
  (Windows / macOS)** leave it out: the container still reaches the board through the PC's network.
- Work folders go to `.fulcrum_jobs/` inside the mounted folder, so `--resume JOB` works with a new container.
- Inside Docker nothing is copied to a Desktop and nothing is opened: open the `*_BEFORE_AFTER.*` file yourself.
- `--user "$(id -u):$(id -g)"` keeps the result files owned by you instead of root.
- SSH key instead of a password: mount it read-only at the container's home, `-v ~/.ssh:/tmp/.ssh:ro`
  (still set `FULCRUM_BOARD_PASSWORD`: the board's `sudo` needs it to load the FPGA).
