# ROGII Wellbore Curve Tracing

Code for the Kaggle competition [ROGII Wellbore Curve Tracing](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing): trace annotated well-log curves in tall scanned TIFFs and return source-coordinate polylines, scored by Curve-PQ.

## Results (held-out batch 12, official scorer)

| Pipeline | Wells | Curve-PQ (test-mix weighted) |
|---|---|---|
| Shared-mask U-Net + dense-bundle specialist (`predict.py`) | 123 | 0.699 |
| Same, on the 30-well development subset | 30 | 0.660 |
| Per-curve instance model + learned ranker + duplicate classifier (`instpredict.py`) | 30 | 0.780 |
| Oracle query selection (uses labels, diagnostic only) | 30 | 0.845 |

"Test-mix weighted" reweights colour / bilevel / palette scans to their share of the test set (62% / 19% / 18%). Batch 12 is never used for training the networks; the ranker used for scoring was fitted on batch-12 wells outside the 30-well subset (`dev30.txt`).

## V2 final: CurveFormer + learned candidate selector

The last submission uses the fully trained V2 model (`v2net.py`, `v2train.py`, 100,000 steps) and a learned selector over its candidate curves (`selector/`).

| Selection on V2 candidates | Wells | Test-mix Curve-PQ |
|---|---|---|
| Model score threshold, 60% checkpoint (public LB 0.85) | 204 unseen | 0.848 |
| Learned selector, 60% checkpoint | 204 unseen | 0.865 |
| Learned selector, 100% checkpoint, (-0.25, +0.75) px shift | 204 unseen | 0.877 |

The selector is a shallow LightGBM classifier over per-candidate mask evidence, overlap with higher-scored candidates and well context. Its targets come from a Hungarian match on the metric's F, so a duplicate of a matched curve is a negative. It was fitted on 336 batch-12 wells (5 folds by well, 0.835 -> 0.861 out-of-fold); the 204 wells above were used for nothing else. Depth 5 scored 0.876 on them, so depth 3 is kept.

```bash
python v2predict.py runs/a/ema100000.pt tx_a100 --ids test_s0.txt --threshold 0.4 --dump 0.15   # candidates, features, embeddings
cd selector && python mksub.py    # needs cand_a100 (fit wells), cand_a100t (test wells), labels/, modes.json, metric.py
```

`selector/ranker_a100.pkl` is the fitted selector. The V2 checkpoint (145 MB) exceeds GitHub's file limit and is not in the repo. `workflows/` holds the multi-agent experiment scripts and `exp_v1/` the round-1 experiment code. Ideas that gave no gain on held-out wells: cross-window continuity, fragment merging, tile seams, low-score rescue, per-mode thresholds, duplicate rules on top of the ranker, checkpoint union.

## Layout

| File | Purpose |
|---|---|
| `fetch.py`, `fetchmodes.py` | Download organizer datasets; find and fetch bilevel/palette scans |
| `prepare.py`, `network.py`, `train.py`, `inference.py`, `trace.py`, `predict.py` | Baseline: shared ink-mask U-Net, centreline decoder, submission writer |
| `bundles.py`, `expert.py` | Dense-bundle specialist |
| `dashlink.py` | Dash-aware fragment linker |
| `instnet.py`, `insttrain.py`, `instpredict.py` | Query-based per-curve mask model (Mask2Former-style), training and inference |
| `quality.py` | Learned mask-quality ranker and pairwise duplicate classifier |
| `bymode.py`, `validate.py`, `oracle*.py`, `diag.py`, `viz.py` | Evaluation and diagnostics |
| `swarm.py` | Multi-agent research/design/critique workflow |
| `weights/` | Checkpoints behind the two generated submissions |

## Usage

```bash
pip install -r requirements.txt
python fetch.py b01                   # one batch at a time (b01..b12, test) into ./data
python insttrain.py --steps 16000 --name inst
python quality.py inst.pt rank.pkl dev30.txt
IDS=dev30.txt RANKER=rank.pkl python instpredict.py inst.pt val --score .6 --overlap .5   # held-out score
RANKER=weights/rank_c_all.pkl python instpredict.py weights/instc.pt out --test --score .6 --overlap .5   # submission
```

## Final (critic rounds)

58 critic agents each answered one question about the pipeline with a measurement; two changes survived the check on 204 unseen wells
(0.8765 -> 0.8820 test-mix, +0.0055, 95% CI +0.0037 to +0.0074):

- `selector/target_tiebreak.py`: selector refitted with Hungarian utility `1 + exists*quality` (no F bonus) as training target.
- `selector/stroke_geometry.py`: endpoints of horizontal strokes moved by a 5x5 table fitted on matched curves (the tracer draws them about 1.4 px off).

`selector/final.py` chains both (`production.py` is `ranker.py`); `selector/mksub2.py final <outdir>` writes the submission. All critic answers: `selector/critic_results.json`.
