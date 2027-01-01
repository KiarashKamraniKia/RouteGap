# RouteGap v36 — Object-specific route replay and query-sensitive contribution

## Question

The previous development experiments (v33b–v35) did not establish a benefit from the spatial assignment of attention- or value-weighted routes. Here we test whether the scores identify a measurable effect of source access and whether that effect matters to the model's answer. The goal is to validate a component of a future selector before further tuning its weights.

## Literature and scope

- [Pathways of Visual Information Flow in Vision-Language Models](https://arxiv.org/pdf/2607.03358), section on causal patching and attention knockouts, analyzes visual and text-mediated pathways and possible fallback behavior. Our four conditions intervene on distinct groups of **vision-encoder** receiver rows rather than on the visual/text decoder pathways in that paper. This is an adaptation of the existing RouteGap intervention in v17/v33a.
- [CoRePrune](https://arxiv.org/pdf/2609.26484v1), equations (4)–(6), derives local attention-output change from both removed mass and value discrepancy. The v35 proxy uses attention times the norm of the per-head value-output difference, without the renormalization denominator. Here we test its predictive relation to an observed intervention, rather than treating the proxy as evidence of causation.
- [Transformer Interpretability Beyond Attention Visualization](https://arxiv.org/pdf/2012.09838) motivates incorporating gradients to make relevance dependent on the output. The formula here is a different, simple first-order diagnostic on connector states, not a reproduction of their relevance propagation method.

## Sampling and sham

Freeze 40 images from the 100-image v33b development manifest using seed 173: shuffle IDs and take the first 40 for which the target segmentation can be translated by whole 64-pixel cell steps without clipping or overlap with target cells. Choose the eligible translation with least overlap with other annotated objects, then minimum Manhattan displacement and lexicographic tie-break. Select eight fixed random connector cells outside both target and sham source cells using seed 173 + image ID. The two masks have the exact same shape and number of pixels; some sham masks may cover other objects. COCO annotations are not exhaustive. Images are resized to 512×512 as in the parent experiment.

Use three inputs: original, target pixels replaced with gray (127), and translated sham pixels replaced with gray. Source cells encompass the corresponding segmentation; a source cell can also contain context. The source group and sham geometry use ground-truth annotations **for diagnostic interventions only**. This is an annotation-informed readout, not a deployable token selector or an independent benchmark.

## Four encoder conditions and controls

All branches use the same eight exterior readout tokens and original decoder positions. At each of 12 encoder layers, replay the current source-cell K/V from the independently propagated masked reference only for designated receiving rows in the original-input branch.

- 11: both receiving groups have normal access.
- 10: retained receivers have normal access; other exterior receivers use reference source K/V.
- 01: retained receivers use reference source K/V; other exterior receivers have normal access.
- 00: both exterior receiving groups use reference source K/V.
- target_ref: unmodified encoding of gray target-masked image.
- sham01: retained receivers use reference source K/V from the sham-masked image; other exterior receivers have normal access.
- sham_ref: unmodified encoding of sham-masked image.

The two binary digits refer to permission to access original source K/V. The intervention changes keys and values and hence softmax weights, preserving source positions and without directly replacing the current layer query vectors; downstream query states may change. Paths through multiple layers and alternate receivers can still contribute. This does not isolate an individual path or measure natural mediation. The all-off exterior features must match the target reference. Verify original and both reference branches against native encoding for every image, and on the first image check all four original-input target branches against the archived Engine.encode implementation. Tolerance 0.002 for all comparisons.

The output M is the yes-minus-no next-token logit margin under the same positive and negative category prompts as v33b. Negative labels are based on annotation absence and remain subject to human review. Direct replay effect = M11 − M01, indirect replay effect = M11 − M10, interaction = M11 − M01 − M10 + M00. These express the signed changes from these interventions, not an estimate of mediation under normal operation.

## Predictors and new mathematical diagnostic

For each of the eight retained cells i, compare the 11 state with the state from blocking direct access (01 or sham01). The feature response is the connector L2 difference. For an answer-level response, insert only the corresponding blocked state into the otherwise unmodified eight-token sequence. The difference of the intact and mixed margins is the observed single-carrier effect. Other states are kept fixed; these hybrid sequences are counterfactual and may be off-distribution.

Scores computed on the intact image include average route weights over the known source group (attention, value-aware v35), contextual feature similarity, inverse nearest-cell distance, and adapted QC query utility. We compute the gradient g_i of the intact eight-token answer margin with frozen weights. Compare two products, value times query utility and value times gradient norm, against their individual components and attention. The latter is motivated by the first-order bound:

`|delta M_i| ≈ |g_i · delta z_i| ≤ ||g_i||_2 ||delta z_i||_2`.

The inequality is for the linear approximation, not a bound on finite nonlinear output changes. Value-aware route mass is an unvalidated proxy for the feature displacement. Also report ||delta z|| and g · delta z using the actual counterfactual features. These last two metrics are diagnostic oracles: they use altered features and cannot be treated as label-free inference-time predictions.

Per-image Spearman correlations compare predictor rankings across eight cells, using absolute observed effects or feature changes and (for the directional diagnostic) signed effects. Constant vectors yield undefined correlations and are omitted with counts reported. Paired differences versus attention use only jointly defined cases. Confidence intervals use 10,000 image bootstrap resamples with seed 173; intervals are exploratory and unadjusted. Report target-minus-sham and positive-minus-negative signed contrasts. Both prompts share each image, so they are not independent samples.

## Reproduction

Use the frozen model and Python 3.12 environment from v33b, including pycocotools==2.0.11. Run from the repository root.

~~~bash
mkdir -p runs/v33b
cp results/v33b/manifest.json results/v33b/run.json runs/v33b/
python -m experimental.sample33b
python -m experimental.v36
python -m experimental.report36
~~~

The original COCO annotation, model and all selected JPEG hashes are checked. Signed rows resume under the same metadata. To regenerate the aggregate outputs without model inference, copy raw.csv, manifest.json and run.json into a writable directory and run `python -m experimental.report36 <directory>`.

[Manifest](manifest.json), [configuration](run.json), [raw margins and cell scores](raw.csv), [group contrasts](group_effects.csv), [predictor correlations](predictors.csv), [readout decisions](readout_decisions.csv).

## Results

All 40 images completed. Maximum native/branch feature discrepancy was 0.0001793; maximum 00 exterior-reference error and first-image legacy comparison error were both zero. Each region and prompt contributes 320 single-carrier counterfactual comparisons (40 images × 8 carriers), but uncertainty is computed at the image level. There are 19 sham masks with some overlap with other annotations; mean overlap fraction is 13.2%.

### Group-level intervention, positive prompt

Signed logit margin decrease (mean and exploratory paired 95% interval):

| Contrast | Mean | 95% interval |
|---|---:|---:|
| Target pixel removal | 0.406 | [-0.033, 0.901] |
| Sham pixel removal | -0.028 | [-0.369, 0.313] |
| Direct target access replay | 0.546 | [0.106, 1.039] |
| Indirect target access replay | -0.106 | [-0.278, 0.081] |
| Direct sham access replay | -0.053 | [-0.388, 0.287] |
| Direct target minus direct sham replay | 0.599 | [0.093, 1.183] |
| Four-cell interaction | 0.034 | [-0.189, 0.287] |

The positive-minus-negative query difference in the direct target effect is 0.587 [0.104, 1.131]. The target-minus-sham direct effect changes by 0.670 [0.141, 1.259] between the positive and negative prompts. These contrasts support further testing of question-specific source access under this intervention. Confounding by the location/content of the sham and different prompt wording remains possible. The group interaction does not replicate the v17 negative interaction on these natural scenes and this intervention. The exploratory intervals are unadjusted. Do not interpret this as confirmatory significance.

### Can a score predict the magnitude of a single-carrier effect?

Mean within-image Spearman rho, positive prompt, target source:

| Predictor | rho | 95% interval |
|---|---:|---:|
| Attention route | 0.142 | [0.013, 0.265] |
| Value-aware route | 0.143 | [0.019, 0.264] |
| Similarity | -0.101 | [-0.240, 0.041] |
| Inverse distance | 0.084 | [-0.036, 0.202] |
| Query utility | 0.321 | [0.198, 0.441] |
| Value × query utility | 0.279 | [0.170, 0.389] |
| Gradient norm | 0.537 | [0.432, 0.633] |
| Value × gradient norm | 0.549 | [0.444, 0.643] |
| Observed shift norm (oracle) | 0.499 | [0.415, 0.581] |
| Absolute directional derivative (oracle) | 0.812 | [0.739, 0.873] |

Value × gradient exceeds attention by 0.407 [0.265, 0.549], but exceeds gradient alone by only 0.012 [-0.022, 0.046]. The signed directional derivative yields rho 0.853 [0.790, 0.908]. It uses the actual counterfactual feature direction, so it is not a valid noninterventional selection score. For prediction of feature-displacement magnitude (before answer scoring), attention and value correlate only 0.155 and 0.132. Their difference has an interval containing zero. Thus v35's route proxy has weak correspondence with the measured feature effect; the gradient mainly identifies answer sensitivity. Sham and negative-query correlations reinforce this distinction: the gradient alone also predicts sham effects (rho 0.620 under the positive prompt). See [the paired predictor differences](paired_predictors.csv).

### Decision outcomes

The randomly fixed exterior readout excludes both the known object and sham source cells by design. In condition 11 it achieves 7.5% recall, 100% specificity and 53.75% BA; condition 01 achieves 2.5%, 100% and 51.25%. These intentionally weakened readouts should not be compared with the unrestricted v35 selector. The continuous margin contrasts are useful even when the binary decisions remain no. No accuracy-enhancing selector was evaluated in v36.

## Decision and next test

The group-level source intervention provides a useful signal on natural scenes. The old unsigned attention/value proxies predict only a small fraction of the ordering of answer effects, whereas the gradient and actual signed perturbation are much more informative. The added value term is not established beyond gradient alone; nor does gradient sensitivity prove object specificity. The four-cell interaction remains inconclusive. Avoid endlessly tuning a magnitude-only proxy on these same samples.

Next test a query-sensitive selector without annotation information, using gradients from the intact readout, comparing gradient-only, QC + gradient, and an approximate signed route score with the same distribution and shuffled controls. The signed approximation must infer a feature direction from intact activations; it must not use the actual masked/reference states at selection time. Keep the existing QC objective as a stable comparator and measure the additional backward-pass cost. A successful development candidate would then need frozen parameters, an independent multi-object sample, and official benchmark scoring. The present results motivate this change; they do not establish an improved benchmark method or its novelty.
