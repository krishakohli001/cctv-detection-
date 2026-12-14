#!/usr/bin/env bash
# Run ON the Jetson (TensorRT engines are device-specific). INT8 needs calibration images from the data yaml.
set -e
yolo export model=runs/scene/weights/best.pt  format=engine half=True imgsz=960  device=0
yolo export model=runs/damage/weights/best.pt format=engine half=True imgsz=640  device=0
mkdir -p models
cp runs/scene/weights/best.engine  models/scene.engine
cp runs/damage/weights/best.engine models/damage.engine
echo "Now set models.scene / models.damage in config.yaml"
