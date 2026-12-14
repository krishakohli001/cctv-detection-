# CCTV monitor (parcel damage + hazardous stacking + loitering)

One pipeline per camera stream. Runs on a Jetson Orin connected to your CCTV (RTSP), NOT inside the camera.

##
| Task | Works today? | What it needs |
|---|---|---|
| Loitering / restricted-zone / after-hours | YES, with the pretrained model (detects people) | Draw zones in config.yaml, test on real footage |
| Hazardous stacking | Logic done and tested (height, lean, blocked clearance) | Train Model A on labelled stack/pallet/parcel footage; calibrate height |
| Parcel damage | Logic done (crop -> vote over frames) | Train Model B on labelled damaged-parcel crops |

No trained weights exist yet. Accuracy is unknown until measured on your footage.



