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
