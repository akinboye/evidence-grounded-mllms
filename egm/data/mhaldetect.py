"""Phase 2 data: M-HalDetect human labels (Gunjal et al., 2024), proposal Sec. 5.2.

  ACCURATE   -> supported (0)
  INACCURATE -> not supported (-1: contradicted or unverifiable, not separated by M-HalDetect)
  ANALYSIS, UNSURE -> excluded

Splits (by image, so no image is in two splits):
  train / dev   from train_raw.json (dev: 10%, for hyperparameter tuning)
  test          val_raw.json (real MLLM outputs, for the synthetic-to-real experiment)
Images that appear in any test benchmark (data/splits/mhaldetect_drop_ids.txt) are removed.

Output: data/processed/mhaldetect_{train,dev,test}.jsonl.gz in the same format as synthetic:
  {"image", "coco_id", "context", "claims": [{"text", "label", "type": "mhaldetect"}]}
Usage: python -m egm.data.mhaldetect
"""
from __future__ import annotations

import gzip
import json
import random
import re
from collections import Counter

from egm.paths import DATA, NOT_SUP, PROCESSED, SPLITS, SUP

LABEL_MAP = {"ACCURATE": SUP, "INACCURATE": NOT_SUP}


def load(path, drop):
    out = []
    for x in json.load(open(path, encoding="utf-8")):
        cid = int(re.search(r"(\d{12})", x["image"]).group(1))
        if cid in drop:
            continue
        claims = [{"text": a["text"].strip(), "label": LABEL_MAP[a["label"]], "type": "mhaldetect"}
                  for a in x["annotations"] if a["label"] in LABEL_MAP and len(a["text"].strip()) > 3]
        if claims:
            q = x["question"].replace("<image>", "").strip()
            out.append({"image": f"coco2014/val2014/{x['image']}", "coco_id": cid, "context": q, "claims": claims})
    return out


def write(name, rows):
    c = Counter("supported" if cl["label"] == SUP else "not_supported" for r in rows for cl in r["claims"])
    with gzip.open(PROCESSED / f"mhaldetect_{name}.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{name:5} {len(rows):6} responses, {len({r['coco_id'] for r in rows}):5} images  {dict(c)}")


def main(seed: int = 0, dev_frac: float = 0.1) -> None:
    drop = {int(x) for x in open(SPLITS / "mhaldetect_drop_ids.txt").read().split()}
    PROCESSED.mkdir(parents=True, exist_ok=True)
    train = load(DATA / "m_haldetect" / "train_raw.json", drop)
    test = load(DATA / "m_haldetect" / "val_raw.json", drop)
    imgs = sorted({r["coco_id"] for r in train})
    random.Random(seed).shuffle(imgs)
    dev_imgs = set(imgs[:int(len(imgs) * dev_frac)])
    # keep test images out of train/dev too (M-HalDetect reuses some images across its files)
    test_imgs = {r["coco_id"] for r in test}
    write("train", [r for r in train if r["coco_id"] not in dev_imgs and r["coco_id"] not in test_imgs])
    write("dev", [r for r in train if r["coco_id"] in dev_imgs and r["coco_id"] not in test_imgs])
    write("test", test)


if __name__ == "__main__":
    main()
