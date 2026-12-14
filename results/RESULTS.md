# Source package and verification

The package provides the AVG reference implementation, model configurations, and command-line tools for training, validation, inference, and benchmarking. The [Dataset B filename lists](../splits/dataset_b/) describe the original 455-image EXIF-corrected split (364 training, 45 validation, 46 test).

The [original Raspberry Pi 5 report](../benchmarks/rpi5_report.json) records 184 stored test images over five cycles. It identifies the historical SE checkpoint at 14.43 FPS (NCNN FP16) and 5.09 FPS (PyTorch CPU). It separately identifies a historical RepGhost + DFC checkpoint at 13.61 and 4.62 FPS. These measurements describe the artifacts named in that report.

In a float32 smoke test with synthetic inputs, the AVG model ran forward in training and evaluation modes. At 640 × 640, the maximum absolute error in the raw head tensors before and after fusion was (4.77 × 10^{-7}). The decoded tensor, which includes pixel-coordinate scaling, showed a maximum absolute error of (6.10 × 10^{-5}) on CPU and passed a relative and absolute tolerance check (both (10^{-5})).

The numerical comparison tables and final model artifacts await a provenance match between the manuscript, datasets, and recorded checkpoints. This source snapshot makes no claim to reproduce the manuscript metrics.
