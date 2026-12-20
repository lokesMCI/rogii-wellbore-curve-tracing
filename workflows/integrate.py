import asyncio
import json

KIT2 = 'ATTACHMENT:"<attachment>/kit_a100.tgz"'
KIT = 'ATTACHMENT:"<attachment>/kit_a60.tgz"'

CONTEXT = """
You are one experimenter in a team working on the Kaggle competition "ROGII Wellbore Curve Tracing". Deadline is under 20 hours away,
so you have 55 minutes in total: get a measured number, do not polish.

Task of the competition: trace every annotated well-log curve in tall scanned images as polylines. Metric (Curve-PQ): per 1,600-row
window, predicted and true curves are resampled every pixel and matched one-to-one (Hungarian) on a point-F1 at 4 px tolerance; a pair
counts only if F1 >= 0.5; window score = 2*sum(F of counted pairs)/(n_true + n_pred); a well is the plain mean of its windows. Every
spurious or duplicate predicted curve and every missed curve costs half a curve.

Our model (Mask2Former-like, 64 queries per window tile) outputs per query a mask, traced to a polyline, plus 'exists' and 'quality'
scores. Production rule: keep a candidate when exists*quality >= 0.4. That scores about 0.83 on held-out wells (0.85 on the public
leaderboard); choosing the best candidate per true curve with the labels (an oracle, not a result) would give about 0.93.
So SELECTING / CLEANING candidates is the main loss, and that is what the team is attacking, one idea per experimenter.
Already tried without gain: isotonic calibration of exists*quality; a gradient-boosted classifier on within-window geometric features of
the polylines (worse than baseline, probably overfit); dropping a candidate whose symmetric F against a better kept one is high (hurts:
real curves often coincide for long stretches).

The kit (a tar.gz, attached below; extract it and read kit.py first, it documents everything) contains, for 336 held-out wells the
model never trained on: the candidates of every window (scores + polyline), 12 mask-evidence features per candidate, query embeddings,
the annotations, the official metric (metric.py) and a scorer. No images, no GPU and no torch are needed (numpy, pandas, scipy,
scikit-learn, lightgbm are enough; pip install what you need). 'python kit.py' writes and scores the baseline.

Rules, strictly:
- Report the official metric via kit.score(): the TEST-MIX weighted Curve-PQ over all 336 wells, and kit.paired(new, baseline).
- Annotations may be used only as training targets. Anything fitted (a model, a threshold, any constant chosen by looking at scores)
  must be chosen on folds other than the one it is applied to: use kit.FOLDS (5 fixed folds, split by well) and report the
  out-of-fold score. A number tuned and scored on the same wells is worthless to us; say so explicitly if you could not avoid it.
- The method must run at test time with only candidates/features/embeddings of the well (all windows of the well are available).
- Do not open pull requests, do not push anything, do not submit to Kaggle. Be honest: a measured 'no gain' is a useful result.
- Deliver: the numbers, and the complete code of your best variant as ONE self-contained Python file that imports kit and defines
  select(key) -> [(y, [curve, ...]), ...] (same structure as kit.baseline) plus whatever fitting it needs.


ROUND 2 (you are in it). Round 1 (26 experimenters) is finished. A second archive (attached below, extract it over the first so that
kit/cand_a100 and kit/round1 appear next to kit/cand_a60) contains: round1/RESULTS.txt (every experimenter's measured result, read it
first), round1/*.py (their code; well_context_features.py is the best so far: 0.8350 -> 0.8516 out-of-fold), and cand_a100: the
candidates, features and embeddings of the fully trained checkpoint for the same wells (kit.candidates(key, "a100") etc; its own
baseline at threshold 0.45 is 0.807 and its oracle 0.922, versus 0.835 / 0.914 for a60, the default).
Facts established in round 1, do not re-test them: fragments, tile seams, cross-window continuity, low-score rescue, per-mode
thresholds and edge windows give nothing. The loss is duplicates (two full-span near-copies of one curve) and confident false curves,
mostly in rgb. What worked: a learned candidate score whose TARGET is the per-window Hungarian assignment that prefers the
higher-scored candidate among duplicates, trained only on in-zone candidates of windows with annotations, with metric-like row weights;
duplicate handling conditioned on scores (exists_i+exists_j<1.5, or overlapped_share gates); a +0.75 px y shift of the polylines
(needs a float pack, kit.pack truncates to int). The metric clips predictions to the annotated zone and skips windows without
annotations, so out-of-zone candidates must not be training negatives.
Your result must be compared against BOTH kit.baseline (0.8350) and the round-1 best (0.8516): 'score' is your out-of-fold test-mix
score, 'baseline' is 0.8350 as you re-measured it. Start from round1/well_context_features.py unless your task says otherwise
(it takes about 10 minutes to fit; reuse its cache). The returned code must define select(key) that also works for wells that are not
in kit.FOLDS (test wells: use a model fitted on all 336 wells) and must not use annotations inside select.
"""

IDEAS = {
  "verify-best": "Independent verification. Re-run round1/well_context_features.py from scratch (delete any cache) and confirm 0.8516. Audit it for leakage line by line (is anything in select() or in the features derived from annotations or from the fold being scored? is the threshold really tuned on other folds?). Then test robustness: 3 different random seeds, and a different 5-fold split by well (your own, seed 1). Report the spread; 'score' = the mean over seeds on kit.FOLDS.",
  "gbm-plus-dup-rule": "Combine the round-1 best ranker with the conditional duplicate rule of round1/exists_sum_dup.py (and separately with round1/containment_suppression.py) applied to the ranker's kept set, constants chosen out-of-fold. Does the rule still add anything once the ranker has overlap features?",
  "gbm-pair-features": "Add explicit pairwise metric-F features to the round-1 best ranker: for each candidate, the max metric-style F (4 px, like metric._pair_f) against any higher-scored candidate in the window, that candidate's exists/quality/model score, the count of candidates with F>=0.6 against it, exists-sum with its nearest duplicate. Two-stage variant too: fit ranker, then recompute the features against candidates ranked by the stage-1 score and refit. Out-of-fold.",
  "joint-with-best-unary": "Take the joint per-window selection of round1/ilp_joint.py (unary utility - pairwise duplicate penalty, greedy + local search) but use the round-1 best ranker's out-of-fold probability as the unary and round1/pair_dup_classifier.py's duplicate probability as the pairwise term. Nested out-of-fold tuning of lambda/beta.",
  "expected-pq-on-best": "Apply the per-window expected-PQ prefix cut of round1/expected_pq_topk.py on top of the round-1 best ranker's probabilities (after calibrating them to expected matched F out-of-fold), instead of its fixed threshold. Report whether the adaptive cut adds to 0.8516.",
  "a100-consensus-features": "Two-checkpoint consensus as features. For each a60 candidate compute against the a100 candidates of the same window: the max metric-style F, the exists/quality of that best a100 match, the number of a100 candidates with F>=0.5 against it, and whether that a100 match is better matched by another a60 candidate. Add these to the round-1 best ranker and report out-of-fold.",
  "a100-ranker-and-union": "Fit the round-1 best ranker on the a100 candidates (kit.candidates(key,'a100'), kit.features(key,'a100'), kit.truth_f(key,'a100')): a100 has the better oracle (0.922 vs 0.914). Report its out-of-fold score. Then try the union: take the selected a100 set and add selected a60 candidates that match no selected a100 one (metric F < 0.5), and the reverse; out-of-fold.",
  "geometry-on-best": "Geometry on top of the round-1 best selection: apply round1/geometry_offset.py's sub-pixel shift (float pack) to the ranker's kept set, with the shift chosen out-of-fold; also test averaging the x of an a60 curve with its a100 match (metric F>=0.8) row by row, which may reduce localisation error (mean F of counted pairs is 0.94). Report the stacked out-of-fold score.",
  "coincident-emission": "Coincident curves. 720 missed true curves coincide with a kept candidate that is paired to another truth (oracle: emitting the kept curve twice gives +0.007, palette +0.023). Learn when to emit a kept candidate twice (or keep its near-duplicate): features from the duplicate candidate's exists, the pair's exists-sum, mask area/ink ratio (two overlaid curves may have thicker ink), well-level habit (share of windows of the well where two kept candidates coincide). Out-of-fold, on top of the round-1 best ranker.",
  "background-false-curves": "Confident false curves. 4,856 kept candidates touch no true curve at all (median score 0.835, long, mostly rgb) - the single largest loss (+0.031 if removed). Characterise them using only test-time information (straightness, x-position relative to the track boundaries inferred from other candidates, constant x = grid/track line, recurrence at the same x in all windows of the well, ink_prob, query index, embeddings) and build a filter on top of the round-1 best ranker, out-of-fold. Also report how many of them the round-1 best ranker already removes.",
  "well-adaptive-threshold": "Well-level adaptation. The ranker threshold is global. Test choosing the threshold per well from test-time statistics of that well (distribution of ranker probabilities, median kept count per window, share of windows where the kept count deviates from the well median), e.g. enforce count consistency across the windows of a well using the ranker's probabilities (round1/count_prior.py and crowded_windows.py did it with raw scores: +0.006). Out-of-fold on top of the round-1 best ranker.",
  "embedding-plus-gbm": "Stack the query embeddings with the round-1 best ranker: fit a small MLP on the 65-d embeddings (kit.embeddings) to the same target out-of-fold (round1/set_head.py found the gain of neural heads comes from the embeddings, +0.008), and feed its out-of-fold prediction as one extra feature into the ranker (proper nested stacking so the ranker never sees in-fold MLP outputs). Also pairwise embedding cosine to higher-scored candidates as features.",
  "bagging-and-capacity": "Model capacity and stability of the round-1 best ranker: number of trees/depth/learning-rate/regularisation chosen by NESTED cross-validation (inner folds only), bagging over 5 seeds, LightGBM vs HistGradientBoosting vs logistic on the same features and target, regression on matched-F vs classification. Report honest nested numbers and which configuration you would ship.",
  "mode-robustness": "Mode robustness of the round-1 best ranker. Palette (24 wells) and bilevel (34 wells) carry 38% of the test weight. Report per-mode out-of-fold gains with CIs; test whether a mode-specific threshold on the ranker probability, mode-specific models, or up-weighting bilevel/palette rows helps out-of-fold, and whether the ranker is ever worse than baseline on a mode. Recommend the safest configuration for the test set.",
}

SCHEMA = {
  "type": "object",
  "properties": {
    "baseline": {"type": "number", "description": "test-mix Curve-PQ of kit.baseline on the 336 wells as you measured it"},
    "score": {"type": "number", "description": "test-mix Curve-PQ of your best variant, out-of-fold, on the 336 wells (equal to baseline if nothing helped)"},
    "ci_low": {"type": "number", "description": "lower end of the paired-bootstrap 95% CI of (score - baseline)"},
    "ci_high": {"type": "number"},
    "out_of_fold": {"type": "boolean", "description": "true only if every fitted or tuned quantity was chosen on other folds than it was scored on"},
    "per_mode": {"type": "string", "description": "rgb / bilevel / palette scores, baseline -> yours"},
    "findings": {"type": "string", "description": "At most 250 words: what you measured, what helped and what did not, numbers included."},
    "code": {"type": "string", "description": "Complete self-contained Python file for the best variant (imports kit; defines select(key) and any fitting)."},
  },
  "required": ["baseline", "score", "ci_low", "ci_high", "out_of_fold", "per_mode", "findings", "code"],
}


async def main():
    await register_workflow({
        "name": "rogii-integration",
        "description": "One measured selection/cleaning experiment per agent on the candidate kit",
        "soft_time_limit_minutes": 60,
        "phases": [{"title": "integration", "detail": "one idea per experimenter", "labels": sorted(IDEAS)}],
    })

    async def one(name):
        try:
            return name, await agent(
                CONTEXT + "\nThe kit: " + KIT + "\nRound-2 archive: " + KIT2 + "\n\nYour idea (" + name + "): " + IDEAS[name],
                phase="integration", schema=SCHEMA, label=name)
        except WorkflowAgentError as error:
            return name, {"baseline": 0, "score": 0, "ci_low": 0, "ci_high": 0, "out_of_fold": False, "per_mode": "",
                          "findings": "FAILED: " + str(error), "code": ""}

    results = await parallel([(lambda n=n: one(n)) for n in sorted(IDEAS)])
    results.sort(key=lambda item: item[1]["score"] - item[1]["baseline"], reverse=True)
    for name, r in results:
        log(f"=== {name}: {r['baseline']:.4f} -> {r['score']:.4f} CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] oof={r['out_of_fold']}\n{r['per_mode']}\n{r['findings']}")
    import json
    json.dump({name: r for name, r in results}, open('/home/ubuntu/repos/rogii/exp_v2.json', 'w'))
    return {name: len(r['code']) for name, r in results}

asyncio.run(main())
