# RouteGap v35 — Value-aware attention routes

## Question

Does a carrier-aware value discrepancy improve the evidence-coverage selector when the token budget and route-weight distribution are held fixed? In [v34](../v34/README.md), subtracting generic attention improved the original route-rescue score at 8 tokens by 1 point but did not beat adapted QC or a shuffled control. This experiment tests one next candidate rather than claiming a new state-of-the-art result.

## Method and controls

Inspired by the singleton deletion derivation in [CoRePrune, equations (4)–(6)](https://arxiv.org/pdf/2609.26484v1), define the local edge score at each head before output projection as

`E[h,i,j] = A[h,i,j] * ||V[h,j] - O[h,i]||_2`

where `O = A @ V` is the unprojected attention output. A fixed-attention single-source removal gives the local magnitude `E/(1-A)`. We intentionally omit that denominator in the ranking proxy. This avoids its amplification at nearly saturated edges. It does not estimate downstream causal transport or joint deletion exactly. A synthetic numerical unit check verifies the local deletion identity.

Compute these edges in vision layers 3, 7 and 11, using the actual pre-output value vectors. Average head scores, average receiver patches and sum sender patches within the 4×4 blocks to obtain 64×64 cell matrices. Remove same-cell edges at each layer. Combine scaled direct and two-step matrices exactly as in v33b. Apply the v34 column-mean subtraction.

- **qc** — adapted QC coverage baseline (same query utilities and affinity).
- **excess** — original v34 mean-subtracted attention.
- **shuffle_excess** — original v34 permuted control.
- **value_raw** — value-weighted routes, using the same scaling and subtraction as v34.
- **value_matched** — rank the off-diagonal signed value scores before clipping and use the sorted off-diagonal v34 weights in that order. This preserves the exact distribution of route weights and diagonal zeros. Thus a shared difference in score scale cannot explain a change relative to v34; per-source distributions can still differ.
- **shuffle_value_0/1/2** — three jointly row/column-permuted value_matched matrices (seed image_id+173 plus 0, 100003, 200003). Averages are computed across the three controls, not as three independent image sets. These preserve the same weight multiset and zero diagonal while disrupting spatial assignment.

All selectors retain either 8 or 16 original visual connector tokens at their existing positions. Lambda (0.35), contextual decoder layer (4), utility floor (0.5), prompt, frozen model and greedy rule are unchanged. Object annotations are used to form the evaluation questions and measure spatial overlap, never to construct the masks. The prior masks and decisions for qc, excess, shuffle_excess must be reproduced exactly and their margins within 0.002. This time the recomputed margins are retained.

## Dataset and interpretation

Reused development sample of 100 COCO images with 200 yes/no questions (one positive and one presumed-negative category per image). Negative labels are based on annotation absence; independent human review remains pending. No official QCPruner reproduction or POPE/GQA evaluation is claimed. Repeated tuning on this sample is exploratory. Preserve separate test images and freeze the method before independent evaluation.

Report balanced accuracy (BA), positive recall, negative specificity, changes in margins, resolved and introduced errors, and 95% paired percentile bootstrap intervals (10,000 image draws, seed 173, unadjusted). A tie of yes/no logits predicts no. The mean of shuffled predictions' correctness is an average across three seeds, not an ensemble prediction or an exhaustive permutation test. The full scoring pass precedes the pruned readout, so no latency or FLOP speedup is claimed.

## Reproduction

Prepare the same Python 3.12 environment and model as v33b. From the repository root:

~~~bash
mkdir -p runs/v33b runs/v34
cp results/v33b/manifest.json results/v33b/raw.csv results/v33b/run.json runs/v33b/
cp results/v34/raw.csv results/v34/run.json runs/v34/
python -m experimental.sample33b
python -m experimental.v35
python -m experimental.report35
~~~

The runner verifies asset hashes, parent snapshot hashes, exact prior masks, and the signed row prefix. A partial run can resume if the settings and files remain identical. For a summary-only check, copy the released raw CSV into a writable directory and pass that directory to `python -m experimental.report35`.

See [manifest](../v33b/manifest.json), [settings](run.json), [raw scores and masks](raw.csv) and [aggregate metrics](summary.csv).

## Results

Completed 100/100 images with 200 questions and two token budgets. All three archived mask sets and decisions matched exactly; maximum replay margin discrepancy was 0.0.

| Method | BA %, 8 tokens | BA %, 16 tokens |
|---|---:|---:|
| Full (64 tokens; archived v33b reference) | 78.50 | 78.50 |
| Adapted QC | 75.50 | 79.50 |
| v33b original route rescue | 74.00 | 79.00 |
| v34 excess | 75.00 | 79.00 |
| v34 shuffled excess | 76.00 | 79.00 |
| Value raw | 74.50 | 78.50 |
| Value matched | 75.50 | 78.50 |
| Value shuffled 0 | 76.50 | 79.00 |
| Value shuffled 1 | 75.00 | 79.00 |
| Value shuffled 2 | 75.50 | 78.50 |
| Mean of value shuffles | 75.67 | 78.83 |

At 8 tokens, value_matched reaches 55% positive recall and 96% specificity, equal to QC. Relative to QC, two questions were corrected and two newly failed (paired BA difference 0.0 points, 95% interval −2.0 to +2.0). Relative to v34, the gain is 0.5 points (−1.0 to +2.0). Compared with the mean of the matched shuffled controls, the difference is −0.17 points (−1.67 to +1.17). At 16 tokens, value_matched reaches 60% recall and 97% specificity, losing two QC-correct questions with no corrections. Its difference versus QC is −1.0 point (−2.5 to 0.0); versus the mean shuffled controls it is −0.33 points (−1.17 to +0.33).

The mean v34 route weight is 0.01941 across images; the raw value-weighted mean is 0.02708. Rank matching restores the exact per-image v34 weight distribution. The matched method kept the same mask as v34 for 155/200 questions at 8 tokens and 131/200 at 16 tokens. Its mean positive logit-margin deficit relative to QC at 8 tokens was 0.0218, smaller than v34's 0.1202. This descriptive margin result did not translate into improved BA over QC. The matched selector retains 216 target-intersecting cells across positive prompts at 8 tokens versus 213 for v34 and 225 for QC. Spatial overlap alone does not indicate transported evidence.

## Decision and next experiment

The matched Value+Attention proxy closes the observed eight-token accuracy gap but does not beat the adapted QC baseline or its matched shuffled controls at either budget. The raw variant is weaker. These numbers do not establish a benefit from route structure. The rank-based distribution match controls global weight magnitudes, not the joint distribution of weights by source, distance or receiver. Three permutations are a limited negative control.

The next step should keep the existing coverage objective and test whether the edge score predicts an actual object-specific intervention: compare changes in carrier features and answer margins when object access is removed or replayed, using sham masks and distance-matched controls. Analyze whether a useful proxy predicts the effect of blocking source-to-carrier communication beyond object overlap, feature similarity and generic attention. If the prediction fails, consider changing the route criterion to a query-conditioned contribution rather than continuing to tune the same weights on the 100 development images. The small changes across v33b–v35 are informative development results, not an independent performance trend.
