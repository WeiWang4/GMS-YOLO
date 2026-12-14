"""Evaluate a detection checkpoint on the chosen split and report AP by IoU."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO
from _nms import ensure_nms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    ensure_nms(args.device)
    metrics = YOLO(args.weights).val(
        data=args.data, split=args.split, imgsz=args.imgsz, iou=0.70, conf=0.001,
        device=args.device, batch=args.batch, workers=args.workers,
    ).box
    for label, value in zip(("P", "R", "mAP50", "mAP50-95"), metrics.mean_results()):
        print(f"{label}: {100 * value:.4f}%")
    ap = metrics.all_ap
    for i in range(10):
        value = f"{100 * ap[:, i].mean():.4f}%" if len(ap) else "NA"
        print(f"AP@{0.50 + i * 0.05:.2f}: {value}")


if __name__ == "__main__":
    main()
