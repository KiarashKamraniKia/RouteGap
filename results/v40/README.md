# v40 — Can a student replace the gradient at inference?

The decision criterion for each student is observed balanced accuracy at least as high as the gradient teacher **and** lower mean single-question latency than the optimized full model. This exploratory screen cannot establish statistical equivalence or external generalization.

## Data separation

The training set is [v33b](../v33b/manifest.json), 100 multi-object COCO 2017 validation images with two binary questions each. We recompute gradient targets for both questions and require all teacher top-8 indices to match [v39](../v39/README.md). The student receives no correctness labels, boxes, masks or target locations. Training and inference use the question's category words. No student tuning uses v38.

For evaluation the sampler takes eligible images 209–308 in ascending image ID order. It applies v38 eligibility and seeded matching of absent categories, balancing category frequencies across positive and negative questions. The runner checks IDs and JPEG hashes against the previous 208 pilot, development and v38 images. Each test image contributes a present and a presumed-absent label. Missing annotations, related scenes and reuse of the same model, prompt and collection limit generalization. This is a custom binary COCO task.

## Models and ablations

- **Full** reads all 64 connector states once with the two-row yes/no projection from v39.
- **Teacher** differentiates the full yes-minus-no margin with respect to each connector state. It selects the eight highest gradient L2 norms, then performs a fresh read with the original positions.
- **Base** runs the first six of 30 frozen language layers on all 64 tokens. Per token it extracts log attention from category words (averaged over subwords) and the final prompt position for each head and layer, connector norm and maximum category cosine at the input and each layer. Features are standardized across the 64 tokens. A shared 116 → 32 → 1 GELU regressor predicts the standardized log gradient norm. The top eight original states are read with the same final decoder as Teacher.
- **Route** adds 116 standardized features. Each is an average of source features weighted by the receiver's row-normalized v33b route matrix. That matrix combines direct layer 11 vision attention with two-step attention via layers 3 and 7 (zero-based). It is a proxy for evidence transport. This student has more parameters than Base.
- **Shuffle** uses the same trained Route weights and permutes rows and columns of the route matrix together at inference. One seeded permutation per image is shared by the questions. This probes dependence on route alignment at fixed capacity. Distribution shift and a single permutation limit interpretation.

Both students use the same training schedule (seed 173, AdamW, learning rate 0.003, default weight decay 0.01, 20 epochs, batches of 16 questions, mean squared error over tokens). At evaluation only Teacher enables autograd. Each student uses an early full-sequence pass and restarts the decoder with eight tokens. This measures whether the extra scoring cost fits inside the saving on the second pass.

## Timing and uncertainty

CPU, float32, four PyTorch threads, batch one, warm-up on a training example. For each test image, time plain and route-enabled vision separately in randomized order, including JPEG loading and preprocessing. Require identical connector features. Randomize the five decoder paths within each question. Add the corresponding vision time to each question's decoder path for a single-question latency estimate. Route and Shuffle pay for the attention hooks and matrix products. Selector time includes prompt processing. Offline training, downloads, model initialization, logging and free-form generation are excluded. Timing reflects this host and one run.

Balanced accuracy (BA) averages recall and specificity. A positive margin predicts yes. [Summary](summary.csv) differences are method minus reference in percentage points or milliseconds. Negative time differences mean lower latency. Intervals are unadjusted paired percentiles across 10,000 whole-image bootstrap resamples (seed 173). Overlap counts teacher-selected tokens recovered per question.

## Reproduction

Follow [v33b](../v33b/README.md) for dependencies, the pinned model and COCO annotation file. Start with a fresh runs/v40 directory. The pilot JPEGs are needed only for overlap checks. The following commands fetch them using the existing sampler.

~~~bash
mkdir -p runs/v33b runs/v38 runs/v39
cp results/v33b/{manifest,run}.json runs/v33b/
cp results/v38/run.json runs/v38/
cp results/v39/raw.csv runs/v39/
python -m experimental.sample33b
python -c "from experimental.sample33b import fetch; [fetch(dict(id='000000'+i+'.jpg',positive='',negative='')) for i in '000776 001268 001353 001503 001993 002157 002431 002592'.split()]"
python -m experimental.sample40
python -m experimental.distill40
python -m experimental.v40
python -m experimental.report40 > runs/v40/summary.csv
~~~

To evaluate published weights, replace the distill40 command with
`cp results/v40/weights.json runs/v40/`. Training caches are disposable and local. Only load trusted, locally generated cache files. To regenerate metrics without the model run
`python -m experimental.report40 results/v40`.

[Manifest](manifest.json) · [Configuration and hashes](run.json) · [Student weights](weights.json) · [Signed scores, masks and timings](raw.csv)

## Results and decision

All 100 evaluation images and 200 questions completed. Every training top-8 mask matched the archived teacher. Offline preparation including teacher supervision took 135.0 s and fitting the two regressors took 0.28 s excluding initialization. The saved CSV summary reproduced byte-for-byte.

| Method | BA % | Recall % | Specificity % | Final tokens | Mean decoder path ms | Mean total ms | BA difference vs Teacher, pp [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 82 | 66 | 98 | 64 | 101.7 | 918.2 | −3 [−7, 1] |
| Teacher | 85 | 75 | 95 | 8 | 269.2 | 1085.7 | reference |
| Base | 84 | 69 | 99 | 8 | 75.6 | 892.1 | −1 [−5, 3] |
| Route | 85 | 71 | 99 | 8 | 76.3 | 895.8 | 0 [−4, 4] |
| Shuffle | 85 | 71 | 99 | 8 | 75.8 | 895.3 | 0 [−4, 4] |

Route met the observed screen. It saved 22.4 ms [13.0, 32.4] per question versus Full (2.44%) and 189.9 ms [180.3, 200.0] versus Teacher (17.49%). Base saved 26.2 ms [25.0, 27.4] versus Full but fell one point below Teacher. Image processing accounted for about 89% of Full latency. Route corrected nine teacher mistakes and introduced nine. It missed four more positive cases and avoided four false positives in aggregate. Its observed three-point gain over Full has interval [−1, 7].

**Route alignment remains unproven.** Route minus Base was +1 point [−1, 3] and Route minus Shuffle was 0 [−2, 2]. Route recovered 4.755 of eight teacher positions per question versus 4.815 for Base and 4.640 for Shuffle. Neither a benefit from the spatial assignment nor equal population accuracy with Teacher is established. Keep the split out of tuning. A focused next check would compare frozen models with a capacity-matched pooled-context control on fresh images, using paired inference and a prespecified acceptable accuracy loss.
