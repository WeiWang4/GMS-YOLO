"""Use TorchNMS only where the installed torchvision NMS cannot run."""

import torch
import torchvision


def ensure_nms(device):
    targets = ["cpu"]
    if torch.cuda.is_available() and str(device).lower() not in {"cpu", "mps"}:
        targets.append("cuda")
    if str(device).lower() == "mps":
        targets.append("mps")
    for target in targets:
        try:
            torchvision.ops.nms(
                torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=target),
                torch.ones(1, device=target),
                0.5,
            )
        except (RuntimeError, NotImplementedError) as exc:
            from ultralytics.utils.nms import TorchNMS

            print(f"torchvision NMS unavailable on {target}: {exc}. Using TorchNMS.")
            torchvision.ops.nms = TorchNMS.nms
            return
