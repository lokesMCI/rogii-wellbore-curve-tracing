import asyncio
import json

CONTEXT = """
You are one research specialist in a team working on the Kaggle competition "ROGII Wellbore Curve Tracing"
(https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing). Deadline: about 20 hours from now. Code: https://github.com/lokesMCI/rogii-wellbore-curve-tracing (public; read README.md, v2net.py, v2train.py, v2predict.py, v2select.py, v2rank.py, data/metric.py).

Task: trace every annotated well-log curve in tall scanned TIFF images (RGB 62%, 1-bit 19%, palette 18% of the test set) as polylines.
Metric (Curve-PQ): per 1,600-row window, predicted and true curves are resampled every pixel, matched one-to-one (Hungarian) on a
point-F1 at 4 px tolerance; a pair counts only if F1 >= 0.5; score = 2*sum(F of counted pairs) / (n_true + n_pred). So every
spurious or duplicate predicted curve and every missed curve costs half a curve; fragments shorter than about a third of a curve score nothing.

Current model (v2): ConvNeXt-Tiny encoder, U-Net pixel decoder, 64 Mask2Former-style queries, each giving a mask plus separate
'exists' and 'quality' logits; half-resolution windows 864 rows tall; trained 100,000 steps on one Tesla T4. Each kept query mask is traced to a polyline.
Curves are kept if exists*quality >= 0.4.
Measured on held-out wells (official metric, test-mix weighted): 0.83 (colour 0.84, 1-bit 0.88, palette 0.74), about 0.4 missed and 0.9 spurious curves per window.
If, among the same candidates, the best candidate per true curve were chosen using the labels (an oracle, not a result), the score would be 0.93
(colour 0.96, 1-bit 0.93, palette 0.83). So candidate SELECTION costs 0.10 and is the main loss; mask quality on palette scans is second.
Already tried without gain: isotonic calibration of the score; a gradient-boosted ranker on per-candidate geometric features fitted on 130 calibration wells (0.808);
geometric duplicate suppression (hurts: real curves often coincide for long stretches). More training steps beyond 60% gave no gain.
Hard limits: one Tesla T4 (15 GB) for about 18 hours total, no LLM/VLM at inference, no leaderboard tuning.
"""

TOPICS = {
  "mask-scoring": "Scoring/ranking instance candidates: Mask Scoring R-CNN, MaskIoU heads, QueryInst/Mask2Former rescoring, quality focal loss, IoU-aware classification. What concretely makes a candidate's score predict its metric F better than exists*quality?",
  "dedup-set-prediction": "Duplicate predictions in DETR-style set prediction: why they arise, how DETR/Deformable-DETR/DN-DETR/H-DETR/Mask DINO suppress them, learned duplicate removal (relation networks, GossipNet, learned NMS), Matrix NMS, when two candidates are the same curve versus two coinciding curves.",
  "set-selection-optimisation": "Choosing a SET of candidates to maximise an expected PQ/F-style metric: expected-utility decoding, submodular or ILP set selection, count prediction (predict how many curves a window has, then take top-k), per-class or per-domain thresholds, minimum Bayes risk decoding.",
  "ensembling-tta": "Ensembling and test-time augmentation for query-based instance segmentation: checkpoint ensembles, model soups/SWA, flip and scale TTA, clustering candidates across models (weighted mask/box fusion analogues), consensus voting to both rescore and drop unconfirmed candidates.",
  "chart-line-extraction": "Line-chart and well-log digitisation literature: LineFormer, LineEX, ChartOCR, ChartDete, plot digitisers, seismic/well-log raster-to-vector papers. Which post-processing or model ideas transfer to selecting and cleaning traced curves?",
  "palette-bilevel": "Palette and 1-bit scans are the weakest group for mask quality (oracle 0.83 on palette). Research binarised/dithered/quantised document images: how thin-line instance separation is done without colour, augmentation and preprocessing (anti-aliasing, distance transforms, de-dithering) that could be applied at inference or in a short fine-tune.",
  "short-finetune": "What a 3-6 hour fine-tune on a T4 can realistically fix in a trained Mask2Former-like model: retraining only the existence/quality heads, one-to-many auxiliary matching, hard-negative mining of duplicates, higher unmatched-query weight, EMA/SWA of late checkpoints, larger input windows. Rank by expected gain per GPU hour.",
  "kaggle-intel": "Competition intelligence: read the competition's public Discussion and Code tabs, public notebooks, any write-ups or GitHub repos about this competition or its predecessor (ROGII wellbore geology/curve competitions). What do high scorers (0.90+) say they do: model type, resolution, post-processing, selection? Report only what you actually found, with links.",
  "crossings-identity": "Keeping curve identity through crossings and overlaps: lane detection (CondLaneNet, CLRNet), tracking-by-association, row-wise x-position heads, graph or Kalman linking of per-row detections, and how to merge fragments of one curve that were split across two queries (fragments under a third of a curve score zero).",
  "metric-critic": "Read data/metric.py in the repo carefully and act as the critic: derive which error types cost most under this exact metric (window alignment, min length 50, zone clipping, resampling, F>=0.5 gate), find any exploitable but legitimate properties (e.g. when dropping a low-confidence curve is always better, how window borders treat fragments), and list checks that would catch a silent scoring loss in the pipeline.",
}

SCHEMA = {
  "type": "object",
  "properties": {
    "proposals": {"type": "string", "description": "Markdown, at most 500 words: up to 5 concrete proposals ranked by expected gain, each with the source (paper/link), exactly what to implement, the input it needs (candidate table only / masks / retraining), hours of work, and expected gain."},
    "top_pick": {"type": "string", "description": "One sentence: the single change most likely to raise the held-out score within the limits."},
  },
  "required": ["proposals", "top_pick"],
}

async def main():
    await register_workflow({
        "name": "rogii-research",
        "description": "Ten research specialists propose ways to close the 0.83 -> 0.93 candidate-selection gap",
        "soft_time_limit_minutes": 40,
        "phases": [{"title": "research", "detail": "one topic per specialist", "labels": sorted(TOPICS)}],
    })
    async def one(name):
        try:
            return name, await agent(
                CONTEXT + "\nYour topic: " + TOPICS[name] + "\n\nSpend at most 35 minutes. Do web research (papers, repos) and read the repo files relevant to your topic. Do not train models or download the competition data. Do not open pull requests or push anything. Be specific and honest about uncertainty; do not invent citations.",
                phase="research", schema=SCHEMA, label=name)
        except WorkflowAgentError as error:
            return name, {"proposals": "FAILED: " + str(error), "top_pick": ""}
    results = await parallel([(lambda n=n: one(n)) for n in sorted(TOPICS)])
    for name, result in results:
        log("=== " + name + "\nTOP: " + result["top_pick"] + "\n" + result["proposals"])

asyncio.run(main())

