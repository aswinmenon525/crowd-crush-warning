# ESP32-CAM camera node — setup task

**Goal:** get the ESP32-CAM streaming video over Wi-Fi so that
`src/crowd_risk.py` can read it as a live source. No Python changes needed —
the pipeline already accepts a stream URL.

**Done when:** this command runs and produces an annotated video:

```bash
python src/crowd_risk.py --source http://<CAM-IP>:81/stream --detector yolo \
    --weights yolo11n.pt --imgsz 1280 --conf 0.15 --grid 4x3 \
    --calib-frames 400 --auto-scale 0.45 --max-frames 600 \
    --annotate outputs/live.mp4
```

---

## Hardware

| Item | Notes |
|---|---|
| ESP32-CAM, AI-Thinker, OV2640 | the board with the silver camera module |
| ESP32-CAM-MB programmer board | strongly recommended; without it you need an FTDI adapter and manual GPIO0 jumpering |
| 5 V supply + USB cable | 1 A is enough. Use a **short, thick** cable — thin cables cause brownouts |

---

## Step 1 — Arduino IDE

- Install Arduino IDE
- File → Preferences → Additional Board Manager URLs:
  `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
- Tools → Board → Boards Manager → search `esp32` → install
- Tools → Board → **AI Thinker ESP32-CAM**

## Step 2 — the sketch

- File → Examples → ESP32 → Camera → **CameraWebServer**
- Near the top, uncomment `#define CAMERA_MODEL_AI_THINKER` and comment out
  every other camera model
- Fill in Wi-Fi credentials:

```cpp
const char* ssid     = "YOUR_WIFI";
const char* password = "YOUR_PASSWORD";
```

**Do not commit the sketch with real Wi-Fi credentials in it.** Put them in a
`secrets.h` (already gitignored) or blank them before pushing.

## Step 3 — upload

With the MB programmer board: plug in via USB, select the COM port, click
Upload. Press the RST button if it stalls at "Connecting...".

Without it (FTDI adapter): connect GPIO0 to GND before powering on, upload,
then remove the jumper and press RST.

## Step 4 — get the IP

- Tools → Serial Monitor, baud **115200**
- Press RST on the board
- It prints something like:

```
WiFi connected
Camera Ready! Use 'http://192.168.1.50' to connect
```

- Open that address in a browser. Click **Start Stream**. If you see video, the
  camera node is done.

## Step 5 — set the resolution

In the web UI, set resolution to **VGA (640x480)**, not UXGA.

The ESP32-CAM cannot push high resolution at a usable frame rate. 1600x1200 at
2 fps is worse for optical flow than 640x480 at 12 fps, because flow compares
*consecutive* frames and a long gap between them makes the velocity field
meaningless.

Also turn the **flash LED off** — it draws a lot of current and causes resets.

---

## Mounting matters more than you would think

- The camera **must not move at all**. Any shake becomes fake optical flow and
  corrupts every velocity reading. Clamp or tape it down.
- Mount it **high and angled downward**. The flatter the angle, the worse the
  perspective distortion and the less meaningful the density figures.
- Aim at a spot where people actually walk through — a corridor, a stairwell
  exit, a canteen queue.

---

## Known trade-offs to record for the report

- **Low resolution.** People will be small in frame; the same detection problem
  we already hit at 640 px. Mount closer or more overhead to compensate.
- **Wi-Fi jitter.** Dropped and delayed frames add noise to optical flow. The
  pipeline auto-reconnects after 50 consecutive misses, but the gap still
  distorts that window.
- **No reported frame rate.** MJPEG streams do not advertise fps, so the code
  assumes 10 fps. Speeds are in px/s, so this scales `Var(v)` — keep the same
  assumption across any runs you compare.
- **Extra network hop.** The camera link is local Wi-Fi, not the congested
  cellular uplink the design protects against. Worth one sentence in the report
  so the distinction is explicit.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Brownout detector was triggered` | Short thick USB cable; flash LED off; add a 470–1000 uF cap across 5 V and GND |
| Stuck at `Connecting...` during upload | Press RST; check GPIO0 is grounded (if no MB board) |
| Camera init failed | Wrong camera model defined; reseat the ribbon cable |
| Stream opens in browser but Python cannot read it | Use port **81** and path `/stream`, not port 80 |
| Stream very slow | Drop to VGA or lower; move closer to the router |

---

## What to report back

- The camera IP and the exact stream URL
- The resolution and roughly what frame rate the browser shows
- One screenshot of the browser stream
- Whether `--annotate` produced a playable video

That is enough for the rest of the pipeline to be pointed at it.
