# RouteGap v33b — Can attention routes recover missing visual evidence?

This exploratory test compares a query-conditioned coverage selector with two ways of using visual attention. All methods answer the same 200 questions about 100 multi-object COCO validation images. The comparison tests predictive performance on SmolVLM-256M-Instruct. It cannot establish causal transport, end-to-end acceleration or performance against the official QCPruner implementation.

## Results

Each image contributes one present and one presumed-absent category. Balanced accuracy (BA) is the mean of positive recall and negative specificity. The last column gives the paired BA difference from the adapted QC selector at the same budget, in percentage points, with an unadjusted 95% image bootstrap interval (10,000 draws, seed 173).

| Tokens | Method | Recall % | Specificity % | BA % | Difference vs QC [95% CI] |
|---:|:---|---:|---:|---:|---:|
| 64 | full | 61.0 | 96.0 | 78.5 | — |
| 8 | random | 15.0 | 100.0 | 57.5 | -18.0 [-23.5, -12.5] |
| 8 | uniform | 13.0 | 99.0 | 56.0 | -19.5 [-25.0, -14.0] |
| 8 | relevance | 45.0 | 99.0 | 72.0 | -3.5 [-8.0, +1.0] |
| 8 | visual | 31.0 | 96.0 | 63.5 | -12.0 [-17.0, -7.0] |
| 8 | qc | 55.0 | 96.0 | 75.5 | — |
| 8 | route_add | 51.0 | 99.0 | 75.0 | -0.5 [-3.5, +2.5] |
| 8 | route_rescue | 50.0 | 98.0 | 74.0 | -1.5 [-4.0, +1.0] |
| 8 | shuffle_rescue | 55.0 | 97.0 | 76.0 | +0.5 [-1.0, +2.5] |
| 16 | random | 20.0 | 100.0 | 60.0 | -19.5 [-24.5, -14.5] |
| 16 | uniform | 20.0 | 98.0 | 59.0 | -20.5 [-26.0, -15.0] |
| 16 | relevance | 49.0 | 99.0 | 74.0 | -5.5 [-10.0, -1.0] |
| 16 | visual | 49.0 | 98.0 | 73.5 | -6.0 [-10.5, -1.5] |
| 16 | qc | 62.0 | 97.0 | 79.5 | — |
| 16 | route_add | 61.0 | 97.0 | 79.0 | -0.5 [-2.5, +1.0] |
| 16 | route_rescue | 61.0 | 97.0 | 79.0 | -0.5 [-1.5, +0.0] |
| 16 | shuffle_rescue | 61.0 | 97.0 | 79.0 | -0.5 [-2.5, +1.0] |

The full row is the unpruned reference. Its zero delta fields in the CSV are placeholders for comparison with itself. A correct pair requires both answers to be correct. Rank measures whether the present-category margin exceeds the absent-category margin within the same image.

## What changed relative to coverage alone?
 
Neither route variant improved observed BA over the adapted QC baseline at either budget. The shuffled control matched or exceeded residual coverage. At 8 tokens, residual coverage lost five true positives while avoiding two false positives. Validate whether the route proxy predicts object-specific evidence before expanding this approach.

- At 8 tokens, residual coverage corrected 3 QC errors and introduced 6 new errors across 200 questions.
- At 16 tokens, residual coverage corrected 0 QC errors and introduced 1 new error across 200 questions.

## Protocol and controls

- Select eligible COCO 2017 validation images in ascending ID order. Skip the eight v33a pilot images. Require three or more annotations, at least two categories and no crowd annotations. The largest eligible singleton target excludes cats and dogs and covers at least 3% of the image and 4–18 connector cells.
- Use bipartite matching for absent questions. Positive and negative category frequencies match exactly. Annotation absence may miss real objects. Human review is pending. Treat these images as development data and check overlap before any future COCO-based evaluation.
- Resize each image to 512 × 512 with bicubic interpolation. Ask “Is there at least one {category} in this image? Answer yes or no.” Score the next-token logit for “ yes” minus “ no”. A strictly positive margin predicts yes. This is a restricted binary readout, not official POPE scoring.
- Full retains 64 tokens. Each pruned condition retains 8 or 16 original connector tokens with original decoder positions. Random and spatial grid masks are shared between questions. Relevance takes the highest utility tokens. Visual uses feature coverage with constant utility. Object region masks are used for evaluation only.
- QC adapts [QCPruner](https://arxiv.org/abs/2609.19990) to this model. Category subwords serve as anchors. Decoder layer 4 (zero-based) provides contextual cosine similarity and per-anchor normalized mean log attention. The utility floor is 0.5. For source j, c is the best nonnegative cosine similarity to a selected carrier weighted by its utility. Source utilities weight the sum.
- Route scores use pooled vision attention with same-cell edges removed. Average the scaled final-layer matrix A11 and the scaled two-step matrix A11 × (A3 + A7)/2. Scale each by its 98th percentile and clip to [0,1]. For each source, r is the maximum route score weighted by selected carrier utility.
- Greedy selection maximizes c for QC, 0.65c + 0.35r for route_add and c + 0.35(1 − c)r for route_rescue, summed with source weights. shuffle_rescue applies a shared permutation to both axes of the route matrix before weighting. A benefit over the shuffle control would require independent confirmation.

## Reproduction

Use Python 3.12, the repository requirements, pycocotools==2.0.11 and the frozen model under assets/model (revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3). Put the COCO instance file at assets/coco/annotations/instances_val2017.json. From the repository root, use a fresh runs/v33b directory for a new run. The sampler downloads the selected images.

~~~bash
python -m experimental.sample33b
python -m experimental.route33b --threads 4
python -m experimental.report33b --complete
python -m experimental.audit33b runs/v33b
~~~

To audit the published data without inference, run `python -m experimental.audit33b results/v33b`. The original run resumed after 14 signed rows. Resume checks the absolute script path and metadata, so start fresh after relocating the project. The first image checks native versus reconstructed full logits and batched versus single pruned logits at tolerance 0.002.

## Files and limitations

- [manifest.json](manifest.json) lists IDs, labels and target cells. **Keep this file and the raw scores hidden from the independent image reviewer until their labels are locked.**
- [run.json](run.json) records software versions, hashes and settings. [raw.csv](raw.csv) holds signed image rows with margins, masks and timings. [summary.csv](summary.csv) contains all aggregate metrics.
- The contextual scoring pass uses the full sequence before a second pruned readout. Timing columns include shared work or batches of methods. They do not measure per-method speedups.
- The single fixed sample, one prompt and one seed limit generalization. No parameter search or multiple-comparison correction was performed. Attention is a proxy. The four-cell intervention remains a separate experiment.
