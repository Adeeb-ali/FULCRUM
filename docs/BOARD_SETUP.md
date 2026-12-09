# Board setup (once)

Everything here is done **once**. After that, `./fulcrum-clean --check` tells you if the board is ready.

## 1. What you need

- PYNQ-Z2 board + its power supply (or a USB cable that gives enough current)
- microSD card, 16 GB or more
- Ethernet cable; if your PC has no Ethernet port, a USB-to-Ethernet adapter
- a Linux PC (Ubuntu 22.04 tested) — or any PC with Docker

## 2. Put PYNQ on the SD card

1. Download the PYNQ-Z2 image from <http://www.pynq.io/boards.html> (tested with **v2.5**; newer images also work).
2. Write it to the microSD card, for example with balenaEtcher or:
   ```bash
   unzip pynq_z2_v2.5.zip
   sudo dd if=pynq_z2_v2.5.img of=/dev/sdX bs=4M status=progress conv=fsync   # sdX = your card! check with lsblk
   ```
3. On the board: set the **boot jumper to SD**, put the card in, connect power.
   After ~1 minute the LEDs blink: the board is up.

## 3. Connect the board to the PC

Plug the Ethernet cable **directly** from the board to the PC (or to the same router).
A fresh PYNQ board has the fixed address **192.168.2.99**. Give your PC an address in the same network:

**Ubuntu, with the command line** (replace `enx00e04c...` with your interface name from `ip -br link`):
```bash
nmcli connection add type ethernet ifname enx00e04c6809d4 con-name pynq ipv4.method manual ipv4.addresses 192.168.2.10/24
nmcli connection up pynq
ping -c 3 192.168.2.99
```
**Ubuntu, with the mouse:** Settings → Network → the wired connection → ⚙ → IPv4 → Manual → Address `192.168.2.10`, Netmask `255.255.255.0` → Apply, then switch the connection off and on.

**Board on your router instead?** Find its address in the router's list of devices and use it:
`export FULCRUM_BOARD=xilinx@<address>`.

## 4. Log in once

```bash
ssh xilinx@192.168.2.99        # PYNQ image default password: xilinx
exit
```
The cleaner logs in by itself with the password. If you changed the password: `export FULCRUM_BOARD_PASSWORD=...`

**Optional — SSH key instead of a password** (faster, and you can change the board password):
```bash
ssh-keygen -t ed25519                 # if you have no key yet
ssh-copy-id xilinx@192.168.2.99
```
The board also needs `sudo` for the FPGA; the cleaner gives sudo the password from `FULCRUM_BOARD_PASSWORD`.

## 5. Check

```bash
./fulcrum-clean --check
```
The first `--check` copies the code, the models and the Fulcrum bitstream (4 MB) to `/home/xilinx/fulcrum-ai-cleaner/`
on the board, loads the bitstream and tests the three engines the cleaner uses (TME, BFU, SFU) against numpy.

## Troubleshooting

| you see | do this |
|---|---|
| `[FAIL] board answers at 192.168.2.99` | board on? cable in? PC address set (step 3)? `ip -br addr` must show `192.168.2.10/24` **UP** on the cable's interface |
| it worked, then stopped | the USB-Ethernet adapter was unplugged or the PC went to sleep: plug in, `nmcli connection up pynq` |
| `[FAIL] SSH login` | wrong password: `export FULCRUM_BOARD_PASSWORD=...`; or a new board at the same address: the cleaner already ignores old host keys |
| `[FAIL] board free memory` | `ssh xilinx@192.168.2.99 sudo reboot`, wait 1 minute |
| `[FAIL] board free disk` | old jobs: `ssh xilinx@192.168.2.99 rm -rf /home/xilinx/fulcrum-ai-cleaner/jobs/*` |
| `[FAIL] Fulcrum bitstream` | another program uses the FPGA (a Jupyter notebook): close it or reboot the board |
| a long video job lost the PC | the board keeps working: `./fulcrum-clean --resume <job name>` (the name is printed in step 1) |
