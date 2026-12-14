"""Fine-tune pretrained weights (never from scratch). Usage:
  python train.py scene  --data data/scene.yaml  --device 0     # Model A (segmentation)
  python train.py damage --data data/damage.yaml --device 0     # Model B (detection)
Free GPU: Kaggle/Colab. Keep the test split untouched until the final report."""
import argparse
from ultralytics import YOLO

P = {"scene": ("yolo11s-seg.pt", 960, 100), "damage": ("yolo11s.pt", 1280, 150)}
a = argparse.ArgumentParser()
a.add_argument("which", choices=P)
a.add_argument("--data", required=True)
a.add_argument("--device", default="0")
a.add_argument("--batch", type=int, default=16)
a = a.parse_args()
base, imgsz, epochs = P[a.which]
YOLO(base).train(data=a.data, imgsz=imgsz, epochs=epochs, batch=a.batch, device=a.device,
                 patience=30, project="runs", name=a.which,
                 fliplr=0.5, flipud=0.0, degrees=0.0, shear=0.0)  # no rotation/shear: they fake lean and damage
print("Best weights: runs/%s/weights/best.pt" % a.which)
