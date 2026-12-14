# -*- coding: utf-8 -*-
"""GMS-YOLO fused-model benchmark (batch=1, model forward only).
Usage:
    python scripts/benchmark.py --weights runs/detect/xxx/weights/best.pt
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops


def main():
    ap = argparse.ArgumentParser(description='GMS-YOLO benchmark')
    ap.add_argument('--weights', required=True)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    if args.iters < 1:
        ap.error('--iters must be positive')

    device = torch.device(args.device)
    model = YOLO(args.weights).model.to(device).float().eval()
    model.fuse()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    gflops = get_flops(model, args.imgsz)

    x = torch.rand(1, 3, args.imgsz, args.imgsz, device=device)
    with torch.inference_mode():
        for _ in range(10):
            model(x)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(args.iters):
            model(x)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        fps = args.iters / (time.perf_counter() - t0)

    print(f'Parameters: {params:.3f} M')
    print(f'GFLOPs ({args.imgsz}x{args.imgsz}): {gflops:.2f}')
    print(f'FPS (batch=1): {fps:.1f}')
    print(f'Latency per frame: {1000 / fps:.1f} ms')


if __name__ == '__main__':
    main()
