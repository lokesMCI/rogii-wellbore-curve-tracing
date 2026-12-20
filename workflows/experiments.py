import asyncio
import json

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
"""

IDEAS = {
  "diag-spurious": "DIAGNOSIS, no method needed. For the baseline's kept candidates classify every unpaired (spurious) one using kit.truth_f: duplicate (F>=0.5 with a true curve that another candidate won), fragment (precision>=0.8 but F<0.5), identity switch (F 0.3-0.5 with two true curves), background (best F<0.2), other. Likewise classify every missed true curve: candidate existed above 0.15 but below threshold / only fragments exist / nothing exists. Give counts per scan mode and the score that fixing each class alone would give (oracle edits). In 'code' return the analysis script.",
  "diag-fragments": "DIAGNOSIS + method. Per true curve compare the F of the best single candidate with the best F of a union of two (or three) candidates joined as one multi-part curve (a submitted curve may contain null gaps and counts as one curve). Report how much the oracle score rises if unions are allowed, per mode, and which geometric relation the union partners have (disjoint row ranges? tile seam? same rows side by side?). Then try a label-free merge rule and report its real score.",
  "continuity-rule": "Cross-window continuity (ByteTrack two-threshold idea). Curves continue across the 1,600-row window cuts. For every candidate find whether its end at the window's top/bottom edge continues a candidate of the adjacent window (x within a few px at the shared boundary, similar slope). Rule: keep if score>=t_high, or score>=t_low and continued by a confident neighbour; optionally demote border-touching candidates without continuation. Few parameters, chosen out-of-fold.",
  "chain-rescoring": "Seq-NMS style chain rescoring. Link candidates across adjacent windows into well-long chains by x-continuity at boundaries; rescore each candidate by a blend of its own exists*quality and its chain's mean/max score and chain length; threshold the new score. Tune blend and threshold out-of-fold.",
  "ranker-logistic": "Regularised correction of the baseline score. Fit logit(P(candidate is counted)) = a*logit(exists)+b*logit(quality)+small linear terms on the 12 mask-evidence features (kit.features) and curve length/row-span, with strong regularisation and well-grouped CV; target from kit.truth_f + Hungarian (counted pair, F>=0.5). Threshold the result. Compare with the baseline and report which features carry signal.",
  "ranker-gbm-f": "Gradient-boosted REGRESSION of expected matched F (0 when not the Hungarian-matched candidate or F<0.5) on: exists, quality, the 12 mask-evidence features, polyline geometry (length, row span, straightness, number of pieces), rank within window, number of candidates in the window. Shallow trees, monotone constraint on exists and quality, well-grouped CV. Threshold out-of-fold.",
  "expected-pq-topk": "Per-window adaptive cut (Lipton et al. optimal F thresholding). Calibrate s_i = P(counted)*E[F] from exists and quality (out-of-fold), then per window sort by s_i and keep the prefix k maximising expected 2*sum(s)/(n_hat+k) with n_hat an estimate of the number of true curves (e.g. sum of calibrated P). Always keep at least one candidate in a window that has any. Compare with the fixed 0.4 cut.",
  "per-mode-thresholds": "Per scan-mode (rgb/bilevel/palette) thresholds on exists*quality and per-mode minimum length (try 50..120), also thresholds on exists and quality separately (e>=a and q>=b) and on e^alpha*q^beta. Choose out-of-fold. Report per-mode optimum and the gain.",
  "count-prior": "Well-level curve-count prior. A well's tracks hold a fairly stable number of curves down the well. Estimate per well the typical count (e.g. median over windows of candidates with score>=0.5, possibly per x-band/track), then per window keep the top-k by score with k pulled toward that count, or add 'rank minus well count' as a penalty on the score. Parameters out-of-fold.",
  "containment-suppression": "Asymmetric containment suppression. Drop candidate B only if at least ~90% of B's points lie within 4 px of a better-scored kept candidate A AND B's row span is under ~50% of A's (two real coinciding curves usually both span the window; a duplicate fragment does not). Sweep the two constants out-of-fold; report spurious/missed changes per mode.",
  "fragment-merge": "Merge complementary fragments inside a window into ONE curve (parts separated by null). Merge A and B when their row ranges overlap under ~10%, the facing endpoints meet (row gap <= ~100, |dx| small relative to the gap), and neither spans the window; merged score = max or length-weighted mean; the merged curve then passes or fails the threshold once. Report real score change.",
  "tile-seams": "Scans wider than 2,560 px are processed in tiles (see FEATURES tile_left, owned_share, seam_left, seam_right in kit.py): a curve crossing a seam is cut into two candidates. Quantify: share of wells/windows that are tiled, baseline score on tiled vs untiled wells. Then stitch: join candidates of adjacent tiles whose polylines meet at the seam column into one curve, and report the score on tiled wells and overall.",
  "exists-sum-dup": "Conditional duplicate rule. One-to-one training splits the 'exists' probability between near-identical queries. For candidate pairs with mutual metric F >= ~0.8 (metric._pair_f on prepared curves, see kit.truth_f for how curves are prepared), drop the lower-scored one only if exists_1+exists_2 is below a threshold (~1.3) or if mask-evidence says the pair shares pixels (overlapped_share high); two real coinciding curves should both have exists near 1. Tune out-of-fold.",
  "pair-dup-classifier": "Learned pairwise duplicate classifier + greedy selection. For candidate pairs in a window build features (pair F both directions, share of length within 1 px and 4 px, max lateral gap, both scores, both exists, overlapped_share/argmax_share) and label = both match the same true curve (from kit.truth_f). Then greedy: add candidates by descending score*prod(1-P_dup with kept ones) while above a threshold. Grouped CV.",
  "geometry-offset": "Geometric precision of the traced polylines. kit.pack truncates coordinates with int(); points come every 2 native rows from half-resolution masks. Measure the signed mean x/y offset between paired predicted and true points; sweep global shifts of x and y by -1..1 px in 0.25 steps, rounding versus float output, and light smoothing of x along the curve (median/Savitzky-Golay of 3-9 points). Report mean F of counted pairs and the score.",
  "bridge-extend": "Gap bridging and end extension. The metric deletes every part with fewer than 50 consecutive in-zone samples and unbridged gaps lose recall. Within one candidate: bridge null gaps linearly when short (sweep the limit), drop tiny parts, and extend curve ends that stop within N px of the window border to the border along the local slope. Report score and mean F of counted pairs for each change separately.",
  "edge-windows": "Sparse and edge windows. Wells average windows unweighted, so short edge windows and 1-curve windows weigh as much as full ones. Break the baseline score down by number of true curves in the window, by annotated rows in the window, and by first/last window of the well. Then test: min_length 50 instead of 60; length threshold relative to the window's annotated rows is impossible at test time, so use candidate row-span features instead; always keep the best candidate in a window. Report gains.",
  "set-head": "Small set-aware rescoring network on CPU. Inputs per candidate: the 65-d query embedding (kit.embeddings), exists, quality, the 12 mask-evidence features; a 2-layer self-attention (or DeepSets) model over the candidates of one window predicts each candidate's matched F (0 for duplicates/spurious; target from kit.truth_f + Hungarian). Train with grouped 5-fold CV (torch CPU is fine, the data is small), threshold out-of-fold. Report against the baseline.",
  "mlp-embedding-ranker": "Per-candidate MLP / logistic model on the 65-d query embedding plus exists, quality and mask-evidence features, predicting P(counted). Check whether the embedding carries information beyond exists*quality (AUC of counted vs not, out-of-fold), then threshold and score. Strong regularisation, grouped CV.",
  "palette-focus": "Palette scans only (weakest mode, about 0.74 against 0.83 oracle). Characterise what goes wrong on palette wells: per-well baseline vs oracle (kit.truth_f), spurious/missed taxonomy, score distributions, whether one or two wells dominate. Then find the best palette-specific selection rule (threshold, min length, evidence features) out-of-fold within palette wells and report palette and overall test-mix scores. Note the palette well count; it is small, so give confidence intervals.",
  "bilevel-focus": "1-bit (bilevel) scans only. Same as a mode-specific study: per-well baseline vs oracle, error taxonomy, best bilevel-specific rule out-of-fold within bilevel wells; report bilevel and overall test-mix scores with confidence intervals.",
  "crowded-windows": "Crowded windows. Break the baseline down by the number of candidates above 0.15 and above 0.4 in the window (1-3, 4-6, 7-10, >10): score, missed, spurious, oracle. Test routing: a different threshold or rule in crowded windows versus sparse ones (bucket chosen from test-time-available counts only), chosen out-of-fold.",
  "evidence-rules": "Hand rules on mask evidence. Using kit.features, measure for each of the 12 features how well it separates counted from uncounted candidates at equal exists*quality (partial AUC within score bands). Then build a 2-3 parameter rule (e.g. keep if score>=t and (overlapped_share<=a or score>=t2); or score*stability^b) chosen out-of-fold and report.",
  "ilp-joint": "Joint set selection per window: choose the subset maximising sum(u_i) - sum over pairs(c_ij) - lambda*k, with u_i from the calibrated score and c_ij a duplicate penalty from asymmetric containment and shared mask pixels (overlapped_share); solve greedily or exactly (windows have at most a few dozen candidates). Calibrate out-of-fold and compare with thresholding.",
  "well-context-features": "Well-level context for a ranker. For each candidate add: score of the best x-matching candidate in the window above and below, number of windows of the well in which a candidate with similar x-position (same track position) is confident, the candidate's x-range relative to the well's typical track boundaries, its score rank relative to the well's median count. Fit a regularised model (logistic and a shallow GBM) with grouped CV on top of exists/quality and report.",
  "lowscore-rescue": "Recover missed curves. Among candidates with 0.15 <= exists*quality < 0.4, which ones are actually the unique match of a missed true curve (kit.truth_f)? Find test-time-available signals that identify them (covers ink no kept candidate covers: low overlapped_share and high ink_share/argmax_share; continues a confident curve from the adjacent window; long row span) and add those. Report missed/spurious and score changes out-of-fold.",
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
        "name": "rogii-experiments",
        "description": "One measured selection/cleaning experiment per agent on the candidate kit",
        "soft_time_limit_minutes": 60,
        "phases": [{"title": "experiments", "detail": "one idea per experimenter", "labels": sorted(IDEAS)}],
    })

    async def one(name):
        try:
            return name, await agent(
                CONTEXT + "\nThe kit: " + KIT + "\n\nYour idea (" + name + "): " + IDEAS[name],
                phase="experiments", schema=SCHEMA, label=name)
        except WorkflowAgentError as error:
            return name, {"baseline": 0, "score": 0, "ci_low": 0, "ci_high": 0, "out_of_fold": False, "per_mode": "",
                          "findings": "FAILED: " + str(error), "code": ""}

    results = await parallel([(lambda n=n: one(n)) for n in sorted(IDEAS)])
    results.sort(key=lambda item: item[1]["score"] - item[1]["baseline"], reverse=True)
    for name, r in results:
        log(f"=== {name}: {r['baseline']:.4f} -> {r['score']:.4f} CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] oof={r['out_of_fold']}\n{r['per_mode']}\n{r['findings']}")
    import json
    json.dump({name: r for name, r in results}, open('/home/ubuntu/repos/rogii/exp_v1.json', 'w'))
    return {name: len(r['code']) for name, r in results}

asyncio.run(main())
