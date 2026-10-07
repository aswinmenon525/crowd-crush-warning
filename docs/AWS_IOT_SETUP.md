# AWS IoT Core — setup task

**Goal:** the Raspberry Pi publishes its crowd risk results to AWS IoT Core
over secure MQTT. The Python code is already written (`src/aws_iot.py`,
switched on with `--aws-iot`). This task is the AWS account side and the
first test run.

YOLO still runs **on the Pi**. Nothing here sends video to the cloud, only
numbers.

**Done when:** JSON messages from the Pi appear in the AWS console's
MQTT test client on topic `crowd/CAM01/data`.

---

## What the code expects

| Setting | Value |
|---|---|
| Region | `ap-south-1` (Mumbai) |
| Thing name / MQTT client ID | `crowd-edge-01` |
| Topic | `crowd/CAM01/data` |
| Endpoint | `a264uoglal81p-ats.iot.ap-south-1.amazonaws.com` |
| Device certificate | `/home/pi/aws-iot/device.pem.crt` |
| Private key | `/home/pi/aws-iot/private.pem.key` |
| Amazon root CA | `/home/pi/aws-iot/AmazonRootCA1.pem` |

If any of these is different on your side, don't edit the code. Every one
can be overridden on the command line, e.g. `--aws-endpoint`,
`--aws-cert`, `--aws-key`, `--aws-ca`, `--aws-thing`, `--camera-id`.

---

## Step 1 — check the endpoint (AWS console)

Region selector (top right) → **Asia Pacific (Mumbai) ap-south-1**.

IoT Core → **Settings** → *Device data endpoint*. It must match the
endpoint in the table above. If it doesn't, use yours with `--aws-endpoint`
in Step 6.

## Step 2 — check the Thing and certificate (AWS console)

IoT Core → **Manage → All devices → Things** → `crowd-edge-01`
→ **Certificates** tab → open the certificate:

- Status must be **Active**
- **Things** tab lists `crowd-edge-01`
- **Policies** tab has a policy attached (Step 3)

Do **not** create a new Thing or certificate if these already exist.

## Step 3 — check the policy (AWS console)

Open the attached policy. It must allow at least the following. Replace
`<ACCOUNT_ID>` with the 12-digit account ID (top-right menu in the console):

```json
{
  "Version": "2012-10-17",
  "Statement": [
    { "Effect": "Allow", "Action": "iot:Connect",
      "Resource": "arn:aws:iot:ap-south-1:<ACCOUNT_ID>:client/crowd-edge-01" },
    { "Effect": "Allow", "Action": "iot:Publish",
      "Resource": "arn:aws:iot:ap-south-1:<ACCOUNT_ID>:topic/crowd/CAM01/data" }
  ]
}
```

If the policy is missing or doesn't allow these, the Pi will fail to
connect or its messages will be silently dropped. This is the most common
cause of "it connects but nothing shows up".

## Step 4 — certificate files on the Pi

The three files must be on the Pi at `/home/pi/aws-iot/`:

```bash
ls -l /home/pi/aws-iot/
chmod 600 /home/pi/aws-iot/private.pem.key
```

**Keep the private key secret.**
- Copy it to the Pi only directly: USB stick, or `scp` from the machine
  that downloaded it.
- Never send it over WhatsApp, email or Discord.
- Never commit it to git (`.gitignore` already blocks `*.pem`, `*.key`,
  `*.crt`).
- If it was ever shared publicly, deactivate that certificate in the
  console and make a new one.

The root CA (`AmazonRootCA1.pem`) is public and can be downloaded on the
Pi directly:

```bash
curl -o /home/pi/aws-iot/AmazonRootCA1.pem https://www.amazontrust.com/repository/AmazonRootCA1.pem
```

## Step 5 — get the code on the Pi

```bash
git clone https://github.com/aswinmenon525/crowd-crush-warning.git
cd crowd-crush-warning
pip install -r requirements.txt
```

If you already cloned it: `git pull` then `pip install awsiotsdk`.

## Step 6 — test without the camera

In the AWS console: IoT Core → **MQTT test client** → *Subscribe to a
topic* → `crowd/CAM01/data` → **Subscribe**. Leave the tab open.

On the Pi:

```bash
python src/make_test_video.py
mv test_crowd.mp4 data/
python src/crowd_risk.py --source data/test_crowd.mp4 --detector blob \
    --grid 6x4 --calib-frames 250 --persist 10 --auto-scale 0.45 --aws-iot
```

**Working** looks like:
- terminal prints `[aws] connected to ... as 'crowd-edge-01'`
- messages appear in the MQTT test client, about one every 5 frames
- at the end: `[aws] sent N, ...` with N > 0

**Not working:**

| Terminal says | Meaning |
|---|---|
| `certificate file(s) not found` | wrong paths, see Step 4 |
| `connect failed` repeating | inactive certificate, missing `iot:Connect` in policy, wrong endpoint, or no internet |
| connected but nothing in test client | policy missing `iot:Publish`, or subscribed to the wrong topic or region |

## Step 7 — live camera

Same as the normal live command, with `--aws-iot` added:

```bash
python src/crowd_risk.py --source http://<CAM-IP>:81/stream --detector yolo \
    --weights yolo11n.pt --imgsz 1280 --conf 0.15 --grid 4x3 \
    --calib-frames 400 --auto-scale 0.45 --aws-iot
```

`risk` reads `"CALIB"` for the first `--calib-frames` frames while
thresholds are learned, then SAFE / WARNING / STALLED / CRITICAL.

---

## Message format

```json
{
  "device": "crowd-edge-01",
  "camera": "CAM01",
  "timestamp": "2026-10-07T17:36:01Z",
  "frame": 550,
  "t_s": 36.67,
  "people_count": 162,
  "density": 0.36,
  "density_zone": 8,
  "risk": "CRITICAL",
  "processing": "LOCAL",
  "zones": { "count": [...], "rho": [...], "var": [...], "P": [...], "state": [...] }
}
```

- `people_count`: everyone detected in the frame
- `density`: the **highest** zone density, people/m², and `density_zone`
  says which zone
- `risk`: the worst zone state
- `zones`: the full per-zone values

---

## Send back to Aswin

1. A screenshot of the MQTT test client showing messages arriving
2. The terminal output of the Step 6 run, especially the `[aws]` lines
3. Anything you had to change: endpoint, file paths, or the policy
