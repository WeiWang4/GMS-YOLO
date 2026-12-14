# -*- coding: utf-8 -*-
"""GMS-YOLO training script
Usage:
    python scripts/train.py --data data.yaml
Options: --epochs --imgsz --batch --workers --device --seed --name
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    ap = argparse.ArgumentParser(description='GMS-YOLO training')
    ap.add_argument('--data', default=str(ROOT / 'data.yaml'))
    ap.add_argument('--model', default=str(ROOT / 'models/GMS-YOLO.yaml'))
    ap.add_argument('--iou', choices=('siou', 'ciou'), default='siou')
    ap.add_argument('--patience', type=int, default=100)
    ap.add_argument('--pretrained', nargs='?', const=True, default=False, metavar='WEIGHTS')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--device', default='0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--name', default=None)
    args = ap.parse_args()

    os.environ['ULTRALYTICS_IOU_LOSS'] = args.iou
    from ultralytics import YOLO
    from _nms import ensure_nms

    ensure_nms(args.device)
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        lr0=0.001,
        lrf=0.01,
        nbs=64,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        amp=True,
        cos_lr=False,
        pretrained=args.pretrained,
        resume=False,
        deterministic=True,
        plots=True,
        val=True,
        save=True,
        project=str(ROOT / 'runs/detect'),
        name=args.name or f'{Path(args.model).stem}_{args.iou}_s{args.seed}',
        exist_ok=False,
        optimizer="AdamW",
        patience=args.patience,
    )


if __name__ == '__main__':
    main()
