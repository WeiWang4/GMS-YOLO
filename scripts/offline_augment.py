"""Training-only offline augmentation (four Albumentations pipelines, one output each per image).

Apply ONLY to the training split after the 8:1:1 partition:
    python scripts/offline_augment.py --images DATA/images/train --labels DATA/labels/train
Outputs <stem>_bright / _rotate / _shadow / _contrast images and YOLO labels next to the originals.
"""
import argparse
from pathlib import Path

import albumentations as A
import cv2

BBOX = A.BboxParams(format="yolo", label_fields=["cls"], min_visibility=0.3)
PIPELINES = {
    "bright": A.Compose([A.RandomBrightnessContrast(brightness_limit=(-0.2, 0.2), contrast_limit=0, p=1.0)], bbox_params=BBOX),
    "rotate": A.Compose([A.Rotate(limit=30, border_mode=cv2.BORDER_CONSTANT, fill=0, p=1.0)], bbox_params=BBOX),
    "shadow": A.Compose([A.RandomShadow(num_shadows_limit=(1, 4), shadow_dimension=3, p=1.0)], bbox_params=BBOX),
    "contrast": A.Compose([A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=(-0.2, 0.2), p=1.0)], bbox_params=BBOX),
}


def read_labels(path):
    boxes, cls = [], []
    if path.exists():
        for line in path.read_text().split("\n"):
            p = line.split()
            if len(p) == 5:
                cls.append(int(p[0]))
                boxes.append([min(max(float(v), 0.0), 1.0) for v in p[1:]])
    return boxes, cls


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import random
    import numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)

    img_dir, lbl_dir = Path(args.images), Path(args.labels)
    originals = [p for p in sorted(img_dir.iterdir())
                 if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not any(p.stem.endswith("_" + k) for k in PIPELINES)]
    for img_path in originals:
        img = cv2.imread(str(img_path))
        boxes, cls = read_labels(lbl_dir / f"{img_path.stem}.txt")
        for name, pipe in PIPELINES.items():
            out = pipe(image=img, bboxes=boxes, cls=cls)
            stem = f"{img_path.stem}_{name}"
            cv2.imwrite(str(img_dir / f"{stem}{img_path.suffix}"), out["image"])
            (lbl_dir / f"{stem}.txt").write_text(
                "".join(f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, (x, y, w, h) in zip(out["cls"], out["bboxes"])))
    print(f"Augmented {len(originals)} images -> {len(originals) * len(PIPELINES)} new samples")


if __name__ == "__main__":
    main()
