# v39 — Reducing the cost of Gradient top-8

Can we reduce per-question latency while keeping the [v37](../v37/README.md) decisions? We use its 100 development images and 200 object-presence questions. The [v38 replication](../v38/README.md) stays out of method development. This is an engineering and adaptive-compute screen on frozen SmolVLM-256M-Instruct. No new training, threshold search or benchmark claim.

## What changes

1. **Original** reproduces the v38 Gradient path on development data. It scores 64 visual states, differentiates the yes-minus-no logit margin with respect to those states and reads the eight highest gradient norms in original position order. The default model head projects every sequence position onto the whole vocabulary in both passes. The runner checks every top-8 mask against v37 and requires final margins within 0.002.
2. **Binary** keeps both passes and the same backward objective. For final hidden state h and output rows W, the only required margin is (W_yes − W_no) · h. The code projects h onto those two frozen rows and subtracts the results. Unused vocabulary and position scores have zero derivative in this objective. In real arithmetic this preserves the gradient. Floating-point differences can affect close rankings, so we check masks and decisions. This optimization depends on a fixed answer pair.
3. **Gate** uses Binary's full-sequence score. If the absolute margin is at least ln(19), the larger of the two probabilities normalized over yes and no is at least 0.95. Return that 64-token decision immediately. Otherwise compute the gradient and run top-8. This is an uncalibrated heuristic. All queries still build a forward graph. Only the fallback path performs backward and a second read. Gate has a variable final budget.
4. **Full** uses the same two-row projection with all 64 tokens once and autograd disabled. This is the matched latency reference for assessing actual acceleration.

## Relation to prior work

- [Wijmans et al., Cut Your Losses in Large-Vocabulary Language Models, §3](https://arxiv.org/pdf/2411.09009) analyze the vocabulary projection and avoid materializing the full training logit matrix. Our binary margin needs no softmax normalizer or training kernel. The saving here is relative to our existing eager implementation.
- [Schuster et al., Confident Adaptive Language Modeling, §§3–5](https://arxiv.org/pdf/2207.07061) study confidence-based early exit and risk calibration. We condition an extra backward and readout on the full score. We do not skip decoder layers or inherit CALM's guarantees.

## Measurement

Same image IDs, prompts, label conventions and model revision as [v33b](../v33b/README.md). Each image has one annotated positive and one presumed negative. Missing annotations remain possible. BA averages recall and specificity. Strictly positive margins predict yes. The screen requires no observed BA drop and lower mean latency versus Original. Paired percentile intervals use 10,000 resamples of whole images (seed 173), unadjusted. Equal sample accuracy alone cannot establish population noninferiority.

CPU float32, four PyTorch threads, batch one, one warm-up per method. Randomized order per question. Single-question totals add the same measured image loading, resizing and vision time to each individually timed decoder path. The path includes prompt preparation, scoring, backward when used, selection and final answer. Backward is averaged over all questions, counting skipped calls as zero. Intervals capture sample variability in this run, not machine-to-machine or repeated-run variability. Model loading, one-time head setup, logging and downloads are excluded. No GPU, peak-memory or FLOP estimates.

## Reproduction

Follow v33b setup for the pinned model, COCO 2017 validation annotations and Python dependencies. Use a fresh runs/v39 directory. From the repository root:

~~~bash
mkdir -p runs/v33b runs/v37
cp results/v33b/manifest.json results/v33b/run.json runs/v33b/
cp results/v37/raw.csv runs/v37/
python -m experimental.sample33b
python -m experimental.v39
python -m experimental.report39 > runs/v39/summary.csv
~~~

To check the published numbers without inference, run
`python -m experimental.report39 results/v39` and compare stdout with [summary.csv](summary.csv).
[Run configuration](run.json) · [Signed image rows](raw.csv) · [Sampling manifest](../v33b/manifest.json).

## Results and decision

All 100 development images completed. Times are mean milliseconds per question, including zeros for skipped backward calls. Each method uses the same 833.2 ms mean vision cost.

| Method | BA % | Recall % | Specificity % | Backward calls / 200 | Backward ms | Decoder path ms | Total ms | Total reduction vs Original |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 82.5 | 70 | 95 | 200 | 132.7 | 313.0 | 1146.2 | — |
| Binary | 82.5 | 70 | 95 | 200 | 111.7 | 263.5 | 1096.7 | 4.32% |
| Gate | 81.5 | 68 | 95 | 66 | 37.4 | 157.8 | 991.0 | 13.54% |
| Full | 78.5 | 61 | 96 | 0 | 0 | 100.0 | 933.2 | 18.58% |

**Keep Binary for future binary gradient comparisons.** It preserved 200/200 top-8 masks and decisions. The maximum absolute final margin difference was 0.0000105. Mean backward time fell by 15.85% and the decoder path by 15.83%. Mean total saving was 49.5 ms (paired 95% interval 47.4 to 51.6). Most time is spent on image processing. Binary still costs 163.5 ms more than matched Full. This is an output projection optimization and does not establish a contribution from route selection.

**Gate missed the no-loss criterion.** It skipped backward on 45 positive and 89 negative prompts, losing two correct detections with no corrections. BA changed by −1.0 percentage point (paired 95% interval −2.5 to 0). It saved 155.2 ms per question (145.4 to 164.8). Do not tune the threshold on these errors. A future fixed-budget method should estimate token importance before running the full decoder and compare to this optimized baseline.

These are development results. The v38 held-out accuracy belongs to another sample and cannot be used as the denominator for these timing or accuracy comparisons.
