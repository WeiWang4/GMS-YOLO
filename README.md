# GMS-YOLO: A Lightweight Framework for Early-Stage Maize Tassel Detection and Edge Deployment in Field Images

GMS-YOLO extends YOLO11n with DFC-equipped C3GhostV3, C2GAM, and MSECA. The supplied model configuration averages the three MSECA branch outputs before sigmoid. Evaluation-mode fusion folds the averaging weights into a single convolution. Historical serialized SUM modules retain their original inference behavior.

## Installation

Use Python 3.11 and choose matching PyTorch and torchvision builds for your CPU or CUDA environment. The repository includes its modified Ultralytics implementation.

```bash
python -m pip install -r requirements.txt
```

## Training and evaluation

Set the dataset root in `data.yaml` to a YOLO-format dataset. Training defaults to SIoU and random initialization. To initialize from an existing compatible checkpoint, pass `--pretrained path/to/checkpoint.pt`. For a CIoU ablation, set `--iou ciou` and select the relevant YAML.

```bash
python scripts/train.py --data data.yaml --seed 0
python scripts/train.py --data data.yaml --model models/ablations/ab_ghost_c2gam_mseca.yaml --iou ciou
python scripts/val.py --data data.yaml --weights path/to/best.pt --split test
python scripts/predict.py --weights path/to/best.pt --source path/to/images
python scripts/benchmark.py --weights path/to/best.pt --device cpu
```

## Raspberry Pi 5

Install `ncnn` on the Raspberry Pi for NCNN execution. The benchmark accepts PyTorch checkpoints and exports the requested NCNN FP16 backend on the device when needed.

```bash
python scripts/benchmark_rpi5_edge.py --models yolo11n=path/to/yolo11n.pt gms_yolo=path/to/gms_yolo.pt --test-dir path/to/images/test --data data.yaml --threads 4 --warmup 5 --cycles 5
```

Supply your own YOLO-format dataset and compatible model checkpoints to run the examples.

## Manuscript

Wei Wang, Xinwei Zhang, Zeen Wang, Longfei Wang, and Cheng Qian. *GMS-YOLO: A Lightweight Framework for Early-Stage Maize Tassel Detection and Edge Deployment in Field Images*. Manuscript prepared for *Scientific Reports*.

Archived release (Zenodo DOI): https://doi.org/10.5281/zenodo.21996481

## License

AGPL-3.0. See [LICENSE](LICENSE).
