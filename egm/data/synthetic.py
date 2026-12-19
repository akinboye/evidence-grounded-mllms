"""Phase 1 synthetic claims from COCO + Visual Genome annotations (proposal Sec. 5.2).

Every claim gets a label under the proposal's definitions:
  supported     the annotations entail it
  contradicted  the annotations contain information inconsistent with it
  unverifiable  the image cannot settle it (names, intent, off-frame state, hidden attributes)

Claim types (for per-type error analysis): object, attribute, count, relation, unverifiable.
Contradictions are only made where the annotations really rule the claim out:
  object     COCO's 80 categories are exhaustively labelled, so an absent category is absent
  count      COCO instance counts (no crowd boxes), claimed count changed
  attribute  a VG attribute swapped within a mutually exclusive group (red -> blue),
             only if the object has no attribute from the new value
  relation   a spatial VG predicate replaced by its opposite (on -> under), only when the
             subject name is unique in the image

To limit wording shortcuts (checked by the claim-only control), supported and contradicted
claims of a type share templates, and unverifiable claims reuse the same sentence shapes.

Also writes evidence-conflict pairs: a text context that states a supported or a
contradicted fact about the image (conflict = 0 / 1), for the conflict flag.

Output: data/processed/synthetic_{train,val,test}.jsonl.gz, one image per line:
  {"image": path, "coco_id", "claims": [{"text", "label", "type"}],
   "conflicts": [{"context", "conflict"}]}
Usage: python -m egm.data.synthetic [--per-image 12] [--seed 0]
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import Counter

from egm.paths import CON, LABELS, PROCESSED, SUP, UNV, coco_image

# Mutually exclusive attribute groups: one value rules out the others.
ATTR_GROUPS = {
    "color": ["red", "blue", "green", "yellow", "black", "white", "orange", "pink", "purple", "brown", "gray"],
    "state_open": ["open", "closed"],
    "state_full": ["empty", "full"],
    "pose": ["standing", "sitting", "lying"],
    "wetness": ["wet", "dry"],
}   # (left out: relative large/small, young/old, and on/off, which VG uses ambiguously)
COLOR_ALIASES = {"grey": "gray"}
ATTR_TO_GROUP = {v: g for g, vs in ATTR_GROUPS.items() for v in vs}
OPPOSITE_PRED = {"on": "under", "under": "on", "above": "below", "below": "above",
                 "in front of": "behind", "behind": "in front of",
                 "left of": "right of", "right of": "left of", "on top of": "under"}
NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

# Non-visual properties: sentence shapes match visual claims, but no image settles them.
HIDDEN_ATTRS = ["expensive", "brand new", "heavy", "broken inside", "borrowed", "for sale", "warm to the touch",
                "made in Italy", "about ten years old", "recently repaired", "a gift", "very valuable"]
NAMES = ["John", "Maria", "David", "Aisha", "Wei", "Carlos", "Emma", "Kofi", "Priya", "Lucas"]
INTENTS = ["is about to leave", "is waiting for a friend", "is thinking about work", "is planning a trip",
           "is late for a meeting", "has just finished lunch", "is feeling tired", "is going home"]
OFF_FRAME = ["There is a parking lot behind the photographer.", "It started raining right after this photo.",
             "The photo was taken on a Monday.", "There is a school just outside the frame.",
             "The photographer is standing on a balcony.", "The event in the photo lasted three hours.",
             "Music is playing nearby.", "The scene is in Canada."]
PERSONS = {"man", "woman", "person", "boy", "girl", "child", "lady", "guy", "player", "people", "kid"}


IRREGULAR = {"person": "people", "man": "men", "woman": "women", "child": "children", "mouse": "mice",
             "knife": "knives", "sheep": "sheep", "skis": "skis", "scissors": "scissors", "foot": "feet",
             "tooth": "teeth", "leaf": "leaves", "shelf": "shelves", "glasses": "glasses", "jeans": "jeans"}
PLURAL_WORDS = set(IRREGULAR.values()) | {"pants", "shorts", "trees", "clouds"}
# Predicates that read as "X is <pred> Y"; verb predicates read as "X <pred> Y"; others are skipped.
PREPS = {"on", "in", "near", "behind", "beside", "next to", "under", "above", "below", "inside", "at",
         "by", "against", "over", "in front of", "on top of", "left of", "right of", "along", "across",
         "around", "underneath", "beneath", "inside of", "on side of", "attached to", "covered in", "parked on",
         "sitting on", "standing on", "hanging on", "lying on", "walking on", "riding", "holding", "wearing",
         "carrying", "eating", "watching", "using", "playing", "covering", "growing on", "mounted on"}
VERBS = {"has": "have", "wears": "wear", "holds": "hold", "covers": "cover", "carries": "carry"}


def article(w: str) -> str:
    return ("an " if w[0] in "aeiou" else "a ") + w


def is_plural(w: str) -> bool:
    last = w.split()[-1]
    return last in PLURAL_WORDS or (last.endswith("s") and not last.endswith(("ss", "us", "is")))


def plural(w: str) -> str:
    *head, last = w.split()
    if is_plural(w):
        p = last
    elif last in IRREGULAR:
        p = IRREGULAR[last]
    elif last.endswith(("s", "sh", "ch", "x")):
        p = last + "es"
    elif last.endswith("y") and last[-2:-1] not in "aeiou":
        p = last[:-1] + "ies"
    else:
        p = last + "s"
    return " ".join(head + [p])


def be(w: str) -> str:
    return "are" if is_plural(w) else "is"


def relation_text(s: str, pred: str, o: str) -> str | None:
    if pred in PREPS:
        return f"The {s} {be(s)} {pred} the {o}."
    if pred in VERBS:
        return f"The {s} {VERBS[pred] if is_plural(s) else pred} the {o}."
    return None


def object_claims(rec, all_cats, rng):
    present = {a["category"] for a in rec["coco"]}
    out = []
    for c in rng.sample(sorted(present), min(2, len(present))):
        out.append((f"There is {article(c)} in the image.", SUP, "object"))
    absent = sorted(set(all_cats) - present)
    for c in rng.sample(absent, min(2, len(absent))):
        out.append((f"There is {article(c)} in the image.", CON, "object"))
    return out


def count_claims(rec, rng):
    if any(a["iscrowd"] for a in rec["coco"]):
        return []
    counts = Counter(a["category"] for a in rec["coco"])
    out = []
    for c, n in rng.sample(sorted(counts.items()), min(2, len(counts))):
        if n > 6:
            continue
        for k, lab in ((n, SUP), (rng.choice([k for k in range(1, 7) if k != n]), CON)):
            noun = c if k == 1 else plural(c)
            out.append((f"There {'is' if k == 1 else 'are'} {NUM[k]} {noun} in the image.", lab, "count"))
    return out


def attribute_claims(rec, rng):
    objs = list(rec["objects"].values())
    names = Counter(o["name"] for o in objs)
    out = []
    cand = [(o, COLOR_ALIASES.get(a, a)) for o in objs if names[o["name"]] == 1 and len(o["name"]) < 25
            for a in o["attributes"] if COLOR_ALIASES.get(a, a) in ATTR_TO_GROUP
            and not set(ATTR_GROUPS[ATTR_TO_GROUP[COLOR_ALIASES.get(a, a)]]) & set(o["name"].split())]
    for o, a in rng.sample(cand, min(2, len(cand))):
        n = o["name"]
        out.append((f"The {n} {be(n)} {a}.", SUP, "attribute"))
        have = {COLOR_ALIASES.get(x, x) for x in o["attributes"]}
        alts = [v for v in ATTR_GROUPS[ATTR_TO_GROUP[a]] if v not in have]
        if alts:
            out.append((f"The {n} {be(n)} {rng.choice(alts)}.", CON, "attribute"))
    return out


def relation_claims(rec, rng):
    objs = rec["objects"]
    names = Counter(o["name"] for o in objs.values())
    out = []
    rels = [r for r in rec["relations"]
            if str(r["subject"]) in objs and str(r["object"]) in objs
            and objs[str(r["subject"])]["name"] != objs[str(r["object"])]["name"]]
    spatial = [r for r in rels if r["predicate"] in OPPOSITE_PRED and names[objs[str(r["subject"])]["name"]] == 1]
    for r in rng.sample(spatial, min(2, len(spatial))):
        s, o = objs[str(r["subject"])]["name"], objs[str(r["object"])]["name"]
        out.append((relation_text(s, r["predicate"], o), SUP, "relation"))
        out.append((relation_text(s, OPPOSITE_PRED[r["predicate"]], o), CON, "relation"))
    other = [r for r in rels if r["predicate"] not in OPPOSITE_PRED
             and (r["predicate"] in PREPS or r["predicate"] in VERBS)]
    for r in rng.sample(other, min(1, len(other))):
        s, o = objs[str(r["subject"])]["name"], objs[str(r["object"])]["name"]
        out.append((relation_text(s, r["predicate"], o), SUP, "relation"))
    return out


def unverifiable_claims(rec, rng, n):
    names = [o["name"] for o in rec["objects"].values() if len(o["name"]) < 25] or \
            [a["category"] for a in rec["coco"]] or ["scene"]
    people = sorted({n for n in names if n in PERSONS and not is_plural(n)})
    # countable things: COCO categories present in the image (VG names include "sky", "water", "nose")
    things = sorted({a["category"] for a in rec["coco"] if a["category"] != "person"}) or \
             sorted({n for n in names if n not in PERSONS}) or ["scene"]
    out = []

    def hidden():
        t = rng.choice(things)
        return f"The {t} {be(t)} {rng.choice(HIDDEN_ATTRS)}."

    makers = [hidden, hidden,   # same sentence shape as attribute claims
              lambda: rng.choice(OFF_FRAME),
              lambda: f"There are {NUM[rng.randint(2, 5)]} {plural(rng.choice(things))} outside the frame."]
    if people:
        makers += [lambda: f"The {rng.choice(people)} is named {rng.choice(NAMES)}.",
                   lambda: f"The {rng.choice(people)} {rng.choice(INTENTS)}.",
                   lambda: f"The {rng.choice(people)} is {rng.randint(19, 70)} years old."]
    for _ in range(n):
        out.append((rng.choice(makers)(), UNV, "unverifiable"))
    return out


def conflict_pairs(claims, rng):
    """Context that states a fact about the image: conflict = 1 if the image contradicts it."""
    sup = [c for c in claims if c[1] == SUP and c[2] != "relation"]
    con = [c for c in claims if c[1] == CON]
    out = []
    for text, _, _ in rng.sample(sup, min(1, len(sup))):
        out.append({"context": f"Report: {text}", "conflict": 0})
    for text, _, _ in rng.sample(con, min(1, len(con))):
        out.append({"context": f"Report: {text}", "conflict": 1})
    return out


def build(rec, all_cats, rng, per_image):
    claims = (object_claims(rec, all_cats, rng) + count_claims(rec, rng)
              + attribute_claims(rec, rng) + relation_claims(rec, rng))
    rng.shuffle(claims)
    claims = claims[:per_image]
    # about a third unverifiable, as in the proposal's three-way task
    claims += unverifiable_claims(rec, rng, max(1, len(claims) // 2))
    seen, uniq = set(), []
    for c in claims:
        if c[0] not in seen:
            seen.add(c[0])
            uniq.append(c)
    return {"image": str(coco_image(rec["coco_id"], "train2014").relative_to(PROCESSED.parent)),
            "coco_id": rec["coco_id"],
            "claims": [{"text": t, "label": l, "type": ty} for t, l, ty in uniq],
            "conflicts": conflict_pairs(uniq, rng)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-image", type=int, default=12, help="max visual claims per image (before unverifiable)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.05)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    recs = [json.loads(l) for l in gzip.open(PROCESSED / "annotations_subset.jsonl.gz", "rt", encoding="utf-8")]
    all_cats = sorted({a["category"] for r in recs for a in r["coco"]})
    rng.shuffle(recs)
    n_val, n_test = int(len(recs) * args.val_frac), int(len(recs) * args.test_frac)
    splits = {"test": recs[:n_test], "val": recs[n_test:n_test + n_val], "train": recs[n_test + n_val:]}

    for name, rs in splits.items():
        stats, types = Counter(), Counter()
        path = PROCESSED / f"synthetic_{name}.jsonl.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for r in rs:
                ex = build(r, all_cats, rng, args.per_image)
                if not ex["claims"]:
                    continue
                stats.update(LABELS[c["label"]] for c in ex["claims"])
                types.update(f"{c['type']}/{LABELS[c['label']][:3]}" for c in ex["claims"])
                stats["conflict_pairs"] += len(ex["conflicts"])
                f.write(json.dumps(ex) + "\n")
        print(f"{name:5} {len(rs):6} images  " + ", ".join(f"{k} {v}" for k, v in stats.items()))
        if name == "train":
            print("      by type: " + ", ".join(f"{k} {v}" for k, v in sorted(types.items())))


if __name__ == "__main__":
    main()
