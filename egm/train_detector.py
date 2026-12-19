"""Train / evaluate the grounding detector (proposal Sec. 5.2 and 6.1.2).

Phase 1 (synthetic):
  python -m egm.train_detector --train synthetic_train --val synthetic_val --out runs/det_syn
Phase 2 (M-HalDetect, starting from Phase 1):
  python -m egm.train_detector --train mhaldetect_train --val mhaldetect_dev \
      --init runs/det_syn/best.pt --out runs/det_syn_mhal
Claim-only control:  add --no-image
Evaluate only:       python -m egm.train_detector --eval-only --init runs/det_syn/best.pt \
                         --val synthetic_test mhaldetect_test
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from egm import metrics
from egm.data.loader import make_loader, read_jsonl
from egm.models.detector import DetectorConfig, GroundingDetector, detector_loss
from egm.paths import ROOT


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def to(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def run_batch(model, b):
    feats = model.encode_images(b["pixel_values"])
    out = model(b["claim_ids"], b["claim_pad"], feats, b["img_index"], b.get("ctx_ids"), b.get("ctx_pad"))
    conf = None
    if "conf_ids" in b:
        conf = model(b["conf_ids"], b["conf_pad"], feats, b["conf_index"])["h_conflict"]
    return out, conf


@torch.no_grad()
def evaluate(model, loader, dev, amp_dtype) -> dict:
    model.eval()
    probs, labels, types, conf_p, conf_y = [], [], [], [], []
    for b in loader:
        b = to(b, dev)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=dev.type == "cuda"):
            out, conf = run_batch(model, b)
        probs.append(GroundingDetector.probs({k: v.float() for k, v in out.items()}).cpu())
        labels.append(b["labels"].cpu())
        types += b["types"]
        if conf is not None:
            conf_p.append(torch.sigmoid(conf.float()).cpu())
            conf_y.append(b["conf_labels"].cpu())
    P, Y = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    res = {"n_claims": len(Y)}
    res["not_supported"] = metrics.detection(Y != 0, 1 - P[:, 0])           # positive = hallucination
    if (Y >= 1).any() and not (Y == -1).any():
        res["three_way"] = metrics.three_way(Y, P)
    by_type = defaultdict(lambda: ([], []))
    for t, y, p in zip(types, Y, P[:, 0]):
        by_type[t][0].append(y != 0)
        by_type[t][1].append(1 - p)
    res["by_type_acc"] = {t: float(np.mean((np.array(p) >= 0.5) == np.array(y))) for t, (y, p) in by_type.items()}
    if conf_p:
        res["conflict"] = metrics.detection(torch.cat(conf_y).numpy(), torch.cat(conf_p).numpy())
    return res


def headline(res):
    """Model-selection score: 3-way macro F1 where available, else not-supported F1."""
    return res["three_way"]["macro_f1"] if "three_way" in res else res["not_supported"]["f1"]


def fmt(res):
    s = f"F1(not sup) {res['not_supported']['f1']:.3f} AUROC {res['not_supported'].get('auroc', float('nan')):.3f}"
    if "three_way" in res:
        s += f" | 3-way acc {res['three_way']['accuracy']:.3f} macroF1 {res['three_way']['macro_f1']:.3f}"
    if "conflict" in res:
        s += f" | conflict AUROC {res['conflict'].get('auroc', float('nan')):.3f}"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--init", help="checkpoint to start from (trainable weights)")
    ap.add_argument("--out", default="runs/detector")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-images", type=int, default=16)
    ap.add_argument("--max-claims", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--no-image", action="store_true", help="claim-only control")
    ap.add_argument("--conflict-weight", type=float, default=0.5)
    ap.add_argument("--limit", type=int, help="use only N training images")
    ap.add_argument("--val-limit", type=int, help="use only N images per validation split")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--encoder", default=None, help="override encoder (tests)")
    args = ap.parse_args()

    seed_all(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = DetectorConfig(d_model=args.d_model, layers=args.layers, use_image=not args.no_image)
    ckpt = torch.load(args.init, map_location="cpu") if args.init else None
    if ckpt:
        cfg = DetectorConfig(**{**ckpt["config"], "use_image": not args.no_image})
    if args.encoder:
        cfg.encoder = args.encoder
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(cfg.encoder)
    model = GroundingDetector(cfg).to(dev)
    if ckpt:
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        assert not unexpected, unexpected
        print(f"loaded {args.init}")

    def load(names, limit):
        recs = [r for n in names for r in read_jsonl(n)]
        return recs[:limit] if limit else recs

    vals = {n: make_loader(load([n], args.val_limit), processor, args.batch_images, False, workers=args.workers)
            for n in args.val}
    if args.eval_only:
        results = {n: evaluate(model, l, dev, amp_dtype) for n, l in vals.items()}
        for n, r in results.items():
            print(f"{n}: {fmt(r)}")
        json.dump(results, open(out_dir / "eval.json", "w"), indent=1, default=float)
        return

    train = load(args.train, args.limit)
    labels = np.array([c["label"] for r in train for c in r["claims"]])
    n_sup, n_not = (labels == 0).sum(), (labels != 0).sum()
    n_con, n_unv = (labels == 1).sum(), (labels == 2).sum()
    # weighted cross-entropy for class imbalance: positive class of h_sup is "supported"
    pw_sup = torch.tensor(n_not / max(n_sup, 1), device=dev)
    pw_con = torch.tensor(n_unv / max(n_con, 1), device=dev) if n_con else None
    print(f"train: {len(train)} images, {len(labels)} claims (sup {n_sup}, con {n_con}, unv {n_unv}, "
          f"not-sup-unknown {(labels == -1).sum()}); pos_weight sup {pw_sup.item():.2f}")
    tl = make_loader(train, processor, args.batch_images, True, args.max_claims, args.workers, args.seed)

    params = [p for n, p in model.named_parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in params) / 1e6:.1f}M")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * len(tl)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))

    best, log = -1, open(out_dir / "log.jsonl", "a")
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, run = time.time(), []
        for b in tl:
            b = to(b, dev)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=dev.type == "cuda"):
                out, conf = run_batch(model, b)
            out = {k: v.float() for k, v in out.items()}
            loss = detector_loss(out, b["labels"], pos_weight_sup=pw_sup, pos_weight_con=pw_con)
            if conf is not None:
                loss = loss + args.conflict_weight * F.binary_cross_entropy_with_logits(conf.float(),
                                                                                       b["conf_labels"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            run.append(loss.item())
            if step % 50 == 0:
                print(f"  ep {ep} step {step}/{total} loss {np.mean(run[-50:]):.4f} "
                      f"({(time.time() - t0) / len(run):.2f} s/batch)", flush=True)
        results = {n: evaluate(model, l, dev, amp_dtype) for n, l in vals.items()}
        score = headline(results[args.val[0]])
        for n, r in results.items():
            print(f"epoch {ep} {n}: {fmt(r)}")
        log.write(json.dumps({"epoch": ep, "train_loss": float(np.mean(run)), "results": results},
                             default=float) + "\n")
        log.flush()
        # plain Python types only, so torch.load(weights_only=True) can read the checkpoint
        state = {"model": model.trainable_state_dict(), "config": model.config_dict(), "args": vars(args),
                 "epoch": ep, "val": json.loads(json.dumps(results, default=float))}
        torch.save(state, out_dir / "last.pt")
        if score > best:
            best = score
            torch.save(state, out_dir / "best.pt")
            print(f"  new best {score:.4f} -> {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
