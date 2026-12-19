"""Stream the large COCO and Visual Genome annotation files once and keep only the
Phase 1 subset images, so later steps never load multi-GB JSON into memory.

Output: data/processed/annotations_subset.jsonl.gz, one line per COCO train image:
  {"coco_id", "vg_id", "width", "height",
   "coco": [{"category", "bbox", "iscrowd"}],
   "objects": {vg_object_id: {"name", "bbox", "attributes": [...]}},
   "relations": [{"subject": id, "predicate", "object": id}]}

Usage: python -m egm.data.compact
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict

import ijson

from egm.paths import COCO, PROCESSED, SPLITS, VG


def _norm(s: str) -> str:
    return " ".join(s.lower().strip().split())


def main() -> None:
    pairs = [l.split("\t") for l in open(SPLITS / "synthetic_vg_to_coco.tsv").read().split("\n") if l.strip()]
    vg_to_coco = {int(v): int(c) for v, c in pairs}
    coco_ids = set(vg_to_coco.values())
    print(f"subset: {len(coco_ids)} COCO images, {len(vg_to_coco)} VG images")

    # --- COCO instances (exhaustive for its 80 categories) -------------------------------
    recs: dict[int, dict] = {c: {"coco_id": c, "vg_id": None, "coco": [], "objects": {}, "relations": []}
                             for c in coco_ids}
    with open(COCO / "annotations" / "instances_train2014.json", "rb") as f:
        cats = {c["id"]: c["name"] for c in ijson.items(f, "categories.item")}
    with open(COCO / "annotations" / "instances_train2014.json", "rb") as f:
        for im in ijson.items(f, "images.item"):
            if im["id"] in recs:
                recs[im["id"]].update(width=im["width"], height=im["height"])
    with open(COCO / "annotations" / "instances_train2014.json", "rb") as f:
        for a in ijson.items(f, "annotations.item", use_float=True):
            if a["image_id"] in recs:
                recs[a["image_id"]]["coco"].append({"category": cats[a["category_id"]],
                                                    "bbox": [round(v, 1) for v in a["bbox"]],
                                                    "iscrowd": a["iscrowd"]})
    print("  COCO instances done")

    # --- Visual Genome: objects, attributes, relations ----------------------------------
    # (one VG image per COCO image; when two VG images map to one COCO id, keep the first)
    chosen: dict[int, int] = {}
    for v, c in sorted(vg_to_coco.items()):
        chosen.setdefault(c, v)
    keep_vg = {v: c for c, v in chosen.items()}
    for v, c in keep_vg.items():
        recs[c]["vg_id"] = v

    def stream(name, prefix):
        with open(VG / f"{name}.json", "rb") as f:
            for item in ijson.items(f, prefix, use_float=True):
                img = item.get("image_id") or item.get("image", {}).get("image_id")
                if img in keep_vg:
                    yield recs[keep_vg[img]], item

    for rec, item in stream("objects", "item"):
        for o in item["objects"]:
            if o.get("names"):
                rec["objects"][o["object_id"]] = {"name": _norm(o["names"][0]),
                                                  "bbox": [o["x"], o["y"], o["w"], o["h"]], "attributes": []}
    print("  VG objects done")
    for rec, item in stream("attributes", "item"):
        for o in item.get("attributes", []):
            attrs = [_norm(a) for a in o.get("attributes") or [] if a.strip()]
            if not attrs:
                continue
            obj = rec["objects"].setdefault(o["object_id"], {"name": _norm(o["names"][0]),
                                                            "bbox": [o["x"], o["y"], o["w"], o["h"]],
                                                            "attributes": []})
            obj["attributes"] = sorted(set(obj["attributes"]) | set(attrs))
    print("  VG attributes done")
    for rec, item in stream("relationships", "item"):
        for r in item["relationships"]:
            s, o = r["subject"], r["object"]
            for x in (s, o):
                if x["object_id"] not in rec["objects"]:
                    nm = x.get("name") or (x.get("names") or [""])[0]
                    if nm:
                        rec["objects"][x["object_id"]] = {"name": _norm(nm), "bbox": [x["x"], x["y"], x["w"], x["h"]],
                                                          "attributes": []}
            if s["object_id"] in rec["objects"] and o["object_id"] in rec["objects"]:
                rec["relations"].append({"subject": s["object_id"], "predicate": _norm(r["predicate"]),
                                         "object": o["object_id"]})
    print("  VG relationships done")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "annotations_subset.jsonl.gz"
    stats = defaultdict(int)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for c in sorted(recs):
            r = recs[c]
            r["objects"] = {str(k): v for k, v in r["objects"].items()}
            stats["coco_boxes"] += len(r["coco"])
            stats["vg_objects"] += len(r["objects"])
            stats["vg_attributes"] += sum(len(o["attributes"]) for o in r["objects"].values())
            stats["vg_relations"] += len(r["relations"])
            f.write(json.dumps(r) + "\n")
    print(f"wrote {out} ({out.stat().st_size / 2**20:.0f} MB): " + ", ".join(f"{k} {v}" for k, v in stats.items()))


if __name__ == "__main__":
    main()
