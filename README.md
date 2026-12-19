# Evidence-Grounded MLLMs — implementation

Code for the proposal *Evidence-Grounded Multimodal Large Language Models: Hallucination
Detection, Uncertainty Estimation, and Abstention*. Hardware target: one 8 GB GPU (RTX 4060).

## Models
| Role | Model | Notes |
|---|---|---|
| Drafting MLLM | `llava-hf/llava-1.5-7b-hf` | 4-bit; standard hallucination-benchmark reference |
| Drafting MLLM | `qwen2.5vl:7b` via Ollama (digest 5ced39dfa4ba) | replaces Qwen-VL-Chat (9.6B); token log-probs via the Ollama API, no internals (VCD baseline runs on LLaVA only) |
| Detector encoders | `google/siglip-so400m-patch14-384` | frozen vision + text encoders |

## Layout
```
scripts/download_datasets.py   datasets (reduced, leakage-controlled)
scripts/download_models.py     models (+ --test smoke test)
egm/paths.py                   paths and label ids
egm/data/compact.py            stream COCO + VG annotations -> data/processed/annotations_subset.jsonl.gz
egm/data/synthetic.py          Phase 1 claims: supported / contradicted / unverifiable + conflict pairs
egm/data/mhaldetect.py         Phase 2 data: accurate -> supported, inaccurate -> not supported
egm/data/loader.py             image-grouped batches (each image encoded once per batch)
egm/models/detector.py         SigLIP + cross-attention fusion + hierarchical head + conflict head
egm/train_detector.py          training / evaluation (both phases, claim-only control)
egm/metrics.py                 F1, AUROC/AUPRC, ECE, Brier, reliability, risk-coverage, bootstrap CIs
egm/mllm.py                    LLaVA (Transformers) / Qwen (Ollama) wrapper: answers, token log-probs, samples
egm/claims.py                  answer -> atomic claims with character spans
egm/run_pope.py                Qwen2.5-VL-7B on POPE (answer, token prob, 3 samples) -> runs/pope_qwen-ollama.jsonl
egm/score_pope_detector.py     detector scores for POPE object claims
egm/analyze_uncertainty.py     calibration, combiners (with answer-identity control), abstention -> results/
egm/summarize_detectors.py     detector figure + POPE detector table
egm/run_rag.py                 InfoSeek retrieval pilot (never / always / uncertainty-triggered)
egm/figures.py                 method figures for the report
report/build_report.py         builds report/Evidence_Grounded_MLLMs_Report.docx from the results
```

## Run order
```
python -m egm.data.compact          # ~1 min
python -m egm.data.synthetic        # Phase 1 claims (18K/1K/1K images)
python -m egm.data.mhaldetect       # Phase 2 splits (test images removed)

# RQ1 / Sec. 6.1.2 synthetic-to-real transfer
python -m egm.train_detector --train synthetic_train --val synthetic_val mhaldetect_dev --out runs/det_syn
python -m egm.train_detector --train mhaldetect_train --val mhaldetect_dev --out runs/det_mhal
python -m egm.train_detector --train mhaldetect_train --val mhaldetect_dev --init runs/det_syn/best.pt --out runs/det_syn_mhal
python -m egm.train_detector --train synthetic_train --val synthetic_val --no-image --out runs/det_claim_only
python -m egm.train_detector --eval-only --init runs/det_syn_mhal/best.pt --val synthetic_test mhaldetect_test --out runs/det_syn_mhal
```
Or run everything above with `bash scripts/run_detector_experiments.sh`. Then:
```
python -m egm.run_pope --per-split 500 --samples 3
python -m egm.analyze_uncertainty --detector-tag syn_mhal
python -m egm.summarize_detectors
python -m egm.run_rag --n 150
python -m egm.figures && python -m report.build_report
```

## Status (submission, 2026-12-18)
- [x] Data pipeline, Phase 1 synthetic claims, Phase 2 M-HalDetect splits
- [x] Detector trained (SigLIP-Base, 8K synthetic images, 1 epoch) and evaluated: synthetic-only, M-HalDetect-only, synthetic -> M-HalDetect, claim-only control
- [x] POPE with Qwen2.5-VL-7B (Ollama); uncertainty estimator and abstention policy
- [x] InfoSeek retrieval pilot (text knowledge source)
- [x] Report with figures, tables and 59 references
- [ ] LLaVA-1.5-7B; AMBER, HallusionBench, MHaluBench; RDD2022 case study
- [ ] Image-crop and ChartQA retrieval; verify-retrieve-revise loop
- [ ] Baselines: prompted MLLM verifier, HalDet-LLaVA, VCD
- [ ] Full-size detector (SigLIP-So400m), prior-free synthetic sampling, multiple seeds
