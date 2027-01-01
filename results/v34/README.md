# v34 — Does subtracting shared attention improve route selection?

## Motivation and one change

In [v33b](../v33b/README.md), the residual route term at eight tokens left 89 of 200 masks unchanged. It reduced positive recall by five points while gaining two points of specificity. This motivates a question: does attention shared across many receivers dilute carrier-specific information?

For every source j, subtract its mean route weight across the 63 other receivers from each entry in that column and clip negative values to zero. The diagonal was already zero. This is applied to the existing scaled one- and two-step route matrix before utility weighting. The resulting proxy can also shrink the effective route weight. A magnitude-matched control would be needed to distinguish that effect from removing shared attention.

All other settings follow v33b, including lambda 0.35, layer indices, prompts, image IDs and the frozen SmolVLM-256M-Instruct model. Reuse of the 100 development images is deliberate. This is an exploratory, post-hoc diagnostic. No new independent evaluation or official QCPruner reproduction is claimed.

## Reading that informed the test

- [LearnPruner, Figure 2a and accompanying discussion](https://arxiv.org/pdf/2604.23950) contrasts global and foreground-constrained selection. Its vision attention findings motivate checking whether broadly attended sources distract the selector. Our column subtraction is a new diagnostic here, not their method. No foreground labels enter selection.
- [QCPruner, equations 10–15 and section 4.1](https://arxiv.org/pdf/2609.19990v1) weights both targets and representatives and calibrates the utility floor per backbone. The adapted baseline uses layer index 4 and floor 0.5 without SmolVLM calibration. Keep these fixed here to isolate the route change.
- [CoRePrune, singleton and joint deletion derivations](https://arxiv.org/pdf/2609.26484v1) relates disruption to attention mass, value discrepancies and joint residuals. A future controlled alternative is to weight attention by the distance between the source value vector and the receiver's attention output. Test this against shuffled scores and an equal-scale control before combining changes.

## Protocol

One annotated-present and one presumed-absent question per image. A positive yes-minus-no logit margin predicts yes. Negative labels are annotation-based and await human review. The five methods per budget are adapted QC, original rescue, shuffled original rescue, above-mean rescue (excess), and its shuffled control. Shuffling uses the same seeded permutation on rows and columns. The three archived conditions must reproduce masks and decisions exactly and margins within 0.002. The script then uses their archived margins for paired comparisons.

[Summary](summary.csv) reports percentages, paired BA differences in percentage points and unadjusted percentile intervals from 10,000 image resamples (seed 173). Fixed and lost count individual questions. Same masks and average replacements use all 200 questions. Target cells sum retained cells intersecting the annotated object over 100 positive prompts. This spatial overlap cannot establish evidence transfer. [Raw rows](raw.csv) include all masks, margins and replay errors. See [settings](run.json) and the [parent manifest](../v33b/manifest.json).

## Reproduction

Follow the v33b environment instructions. From a fresh clone, copy results/v33b/{manifest.json,raw.csv,run.json} into runs/v33b/ and prepare the original COCO images with the sampler. Keep the archived raw CSV byte-identical. Run from the repository root.

~~~bash
mkdir -p runs/v33b
cp results/v33b/manifest.json results/v33b/raw.csv results/v33b/run.json runs/v33b/
python -m experimental.sample33b
python -m experimental.v34
python -m experimental.report34
~~~

To recompute the summary alone, copy results/v34/raw.csv to a writable directory and pass its path (directory) to python -m experimental.report34. No inference is needed for that step.

## Results and decision

All 100 images completed. Maximum absolute replay discrepancy was zero. Balanced accuracy (%) on the same 200 questions:

| Tokens | Adapted QC | Original rescue | Original shuffled | Excess | Excess shuffled |
|---:|---:|---:|---:|---:|---:|
| 8 | 75.5 | 74.0 | 76.0 | 75.0 | 76.0 |
| 16 | 79.5 | 79.0 | 79.0 | 79.0 | 79.0 |

At eight tokens, original rescue lost five positive detections versus QC and avoided two false positives. Excess recovered four positive detections in aggregate but lost both specificity points relative to original rescue. Six corrections and four regressions yield +1.0 point versus original rescue (95% paired interval −1.5 to +4.0). The average positive margin deficit versus QC shrank from 0.401 to 0.120 logits. Yet excess retained fewer target-intersecting cells than original rescue (213 versus 221) and matched QC masks more often (105 versus 89). Attenuation remains a plausible explanation.

At sixteen tokens, excess changed 88 masks versus original rescue without changing a single binary decision. At both budgets it corrected zero QC errors and introduced one, a −0.5 point difference (interval −1.5 to 0). Neither budget beat the shuffled excess control. These data provide no evidence that above-mean attention identifies useful routes. Keep QC as the reference. Next isolate signal strength with magnitude-matched controls and repeated shuffles, then check sensitivity to actual object interventions before expanding the method.
