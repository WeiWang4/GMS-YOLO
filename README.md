# GMS-YOLO: A Lightweight Framework for Early-Stage Maize Tassel Detection and Edge Deployment in Field Images

GMS-YOLO extends YOLO11n with DFC-equipped C3GhostV3, C2GAM, branch-averaged MSECA, and SIoU bounding-box regression (with DFL retained) for early-stage maize tassel detection and CPU edge deployment. Evaluation-mode fusion collapses reparameterizable Ghost branches and the parallel 1D MSECA branches into equivalent single convolutions without changing inference outputs.

## Installation

Use Python 3.11 and install matching PyTorch and torchvision builds for your CPU or CUDA environment. The repository bundles the customized Ultralytics implementation.

```bash
python -m pip install -r requirements.txt
```

## Public Datasets

Pre-partitioned YOLO-format datasets (`class 0: tassel`, each including a ready-to-use `data.yaml`) are provided as assets in the [v1.2.0 GitHub Release](https://github.com/WeiWang4/GMS-YOLO/releases/tag/v1.2.0):

| Archive | Region & Cultivar | Split (Train / Val / Test) | Total Images | Notes |
| --- | --- | --- | --- | --- |
| `DatasetA_Chuzhou_1000_Split.zip` | Chuzhou, Anhui (FN168) | 800 / 100 / 100 | 1,000 | Public 8:1:1 subset of original field images |
| `DatasetB_Yunnan_455_Aug1911_Split.zip` | Yuanjiang, Yunnan (YL007) | 1,820 / 45 / 46 | 1,911 | Complete 455 original images (364 / 45 / 46) with training-only 5× augmentation |

After extracting an archive, set `path:` in its `data.yaml` to the extracted folder path.

## Training and Evaluation

Training defaults to `SIoU` (`--iou siou`) and random initialization (`--pretrained` omitted). To initialize from a compatible checkpoint, pass `--pretrained path/to/checkpoint.pt`. For CIoU ablations, set `--iou ciou` and select the corresponding YAML under `models/ablations/`.

```bash
python scripts/train.py --data /path/to/data.yaml --model models/GMS-YOLO.yaml --iou siou --seed 0
python scripts/train.py --data /path/to/data.yaml --model models/ablations/ab_ghost_c2gam_mseca.yaml --iou ciou --seed 0
python scripts/val.py --data /path/to/data.yaml --weights path/to/best.pt --split test
python scripts/predict.py --weights path/to/best.pt --source path/to/images
python scripts/benchmark.py --weights path/to/best.pt --device cpu
```

## Raspberry Pi 5 Edge Benchmarking

Install `ncnn` on the Raspberry Pi 5 for NCNN FP16 execution. The benchmark script loads PyTorch checkpoints and exports the NCNN FP16 model on-device when needed.

```bash
python scripts/benchmark_rpi5_edge.py --models yolo11n=path/to/yolo11n.pt gms_yolo=path/to/gms_yolo.pt --test-dir path/to/images/test --data /path/to/data.yaml --threads 4 --warmup 5 --cycles 5
```

## Manuscript

Wei Wang, Xinwei Zhang, Zeen Wang, Longfei Wang, and Cheng Qian. *GMS-YOLO: A Lightweight Framework for Early-Stage Maize Tassel Detection and Edge Deployment in Field Images*. Manuscript prepared for *Scientific Reports*.

Archived release (Zenodo Concept DOI): https://doi.org/10.5281/zenodo.21996480

## License

AGPL-3.0. See [LICENSE](LICENSE).
