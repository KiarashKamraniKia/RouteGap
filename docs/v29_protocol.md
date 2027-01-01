# v29 — balanced spatial coverage at a fixed budget

**Question.** With the same fixed original-order prompt, original position IDs and K=16, does genuinely two-dimensional coverage improve open-cell readout relative to the legacy stripe? Separately, does stratified exterior coverage improve readout relative to exterior-only random/Far/Near? Direct center access changes the question and must not be conflated with exterior routing.

**Design frozen before inference.** SmolVLM-256M-Instruct and the registered v17 data, crop and normalization remain unchanged. Use 160 systematic Train pairs (indices 0,2,...,318), all 80 Dev pairs, plain and shared textured backgrounds, both images per pair. This reuses development data; it is not an independent generalization test. No threshold fitting, prompt averaging, new model training, held-out test/OOD runs, or selection/lock. A wall-time stop can produce a verified prefix; report that honestly and resume the same ordered plan later if wanted. Never add results or change masks based on performance.

For each unit the phase is `divmod(seed % 4, 2)`. A spatial 4×4 grid selects one position in each 2×2 tile with that phase, yielding 16 positions including four center positions like the original stripe. The four phases jointly cover all 64 positions. The spatial exterior variant uses the same 12 exterior grid positions and replaces the four center positions with one diagonal-offset position in a deterministically seeded exterior tile in each quadrant. It covers all 12 exterior tiles, exactly 4 positions per quadrant, no center. This is a balanced-coverage comparison, not an exactly distance-matched comparison. The masks are identical across both images and backgrounds. Compare to original Far, Near (fixed 173 seed), legacy Uniform, Random and Outside (manifest seed), and Full (64 tokens). The colleague's separate 600-pair four-cell Near/Outside/K8/K20 interventions remain untouched; these are only open readouts on Train/Dev.

Implementation batches equal-length packed visual sequences while preserving original positions and individually computes Full; the first new unit checks each 16-token batched readout against the individual implementation and Full against the native path. Every plain readout checks six existing baselines against the archived Train corrected log / Dev log (absolute tolerance 0.002 and same decisions). New scores, mask indices, center counts and archived score error are per signed pair. Plain and texture differ in background, identical center crop. The original four-cell interaction remains the registered mechanism; v29 does not measure an interaction or infer causality from readout accuracy.

**Analysis.** Report exact class counts, balanced accuracy, paired separation and midpoint per split/background/policy. Paired bootstrap deltas on the same pairs (10,000 draws, unadjusted descriptive intervals): spatial grid vs legacy; exterior grid vs Outside/Far/Near, plus texture-minus-plain shifts. Class performance and support constraints separately. Do not privilege a method solely on one aggregate metric. No latency/FLOP claims from batched inference timings. Keep all phases and masks, and remember that replacing direct center coverage also changes distance/position. If results support a candidate, lock a follow-on policy on development data using an independently specified rule and evaluate a fresh independent set later.

Reproduction from cv11 + v23 (Train corrected/Dev archive) + v28 base, with pinned assets prepared:

```bash
python -m pytest -q tests/test_spatial29.py
python -m experimental.spatial29 --threads 4 --max-minutes 47
# preserve this run directory, then resume with same code, package versions, inputs and threads
python -m experimental.spatial29 --threads 4 --resume --max-minutes 47
python -m experimental.report29
```

Separate run dir `runs/v29/`. Do not merge the archive into Git or alter earlier runs without authorization.
