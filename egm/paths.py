"""Project paths. Override the data root with the EGM_DATA environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("EGM_DATA", ROOT / "data"))
PROCESSED = DATA / "processed"
RUNS = ROOT / "runs"

COCO = DATA / "coco2014"
VG = DATA / "visual_genome"
SPLITS = DATA / "splits"

LABELS = ["supported", "contradicted", "unverifiable"]
SUP, CON, UNV = 0, 1, 2
NOT_SUP = -1          # M-HalDetect "inaccurate": contradicted or unverifiable, not known which


def coco_image(image_id: int, split: str) -> Path:
    return COCO / split / f"COCO_{split}_{image_id:012d}.jpg"
