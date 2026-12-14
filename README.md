# Safexpress CCTV monitor (parcel damage + hazardous stacking + loitering)

One pipeline per camera stream. Runs on a Jetson Orin connected to your CCTV (RTSP), NOT inside the camera.

## Honest status
| Task | Works today? | What it needs |
|---|---|---|
| Loitering / restricted-zone / after-hours | YES, with the pretrained model (detects people) | Draw zones in config.yaml, test on real footage |
| Hazardous stacking | Logic done and tested (height, lean, blocked clearance) | Train Model A on labelled stack/pallet/parcel footage; calibrate height |
| Parcel damage | Logic done (crop -> vote over frames) | Train Model B on labelled damaged-parcel crops |

No trained Safexpress weights exist yet. Accuracy is unknown until measured on your footage.

## Run the demo now (laptop or Jetson)
    pip install -r requirements.txt
    python tests/test_rules.py                       # checks the rule logic
    python monitor.py --video sample.mp4 --camera cam01   # recorded clip, loitering works with pretrained model
    python monitor.py                                # live RTSP cameras from config.yaml
Set `device: cpu` on a laptop. Alerts go to alerts/alerts.jsonl plus a still in alerts/images/.

## Make it real
1. Get written approval (Security, HR, Legal) before using real footage of staff.
2. Label frames in CVAT (SAM 2 assisted). Scene classes: person, parcel, pallet, stack, forklift. Damage classes in data/damage.yaml. Split by day/camera/consignment, never by frame.
3. Train free on Kaggle/Colab: `python train.py scene --data data/scene.yaml` and `python train.py damage --data data/damage.yaml`.
4. On the Jetson: `./export_jetson.sh`, then point config.yaml to models/scene.engine and models/damage.engine.
5. Calibrate: place a pole of known height at two floor rows, enter `[row, pixels_per_metre]` twice in height_calibration.
6. Shadow mode for weeks: system logs, humans compare. Measure precision, recall, false alerts per shift. Tune thresholds.

## Limits (by design)
- Reports events (zone, time, rule), never identity or intent. No face recognition. Every alert says needs_human_review.
- Damage: only visible, external, close/large enough parcels. Wide CCTV misses small dents and punctures.
- Stack lean/height are approximate from one camera; perspective adds error. Verify against a tape measure.
- Dwell timers use track IDs; an ID switch resets the timer (missed alert, not a false one).
- One scene-model instance per camera (tracker state is per instance). Budget Jetson memory; benchmark 8 streams before buying more.
- Licence: Ultralytics code is AGPL-3.0; internal company use may need their commercial licence. Check with your supervisor, or swap in an Apache-licensed detector (RF-DETR/RT-DETR).
