# RouteGap

**Measuring Evidence-Route Interactions under Visual Token Pruning**

Can a vision-language model use evidence from a region after its tokens are removed? RouteGap places a cat or a dog at the center of two otherwise identical canvases. Only exterior tokens reach the language model. Interventions in the vision encoder reveal how the retained positions and the other exterior positions jointly carry evidence from the center.

The reference experiment uses [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) and photographs from the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/). The model revision, prompts, split sizes and thresholds are fixed in [plan.json](configs/plan.json).

## Measure

Each cell controls access to the center for two groups of attention queries. Closed routes receive center keys and values from a shared reference.

| Cell | Retained positions | Other exterior positions |
| --- | --- | --- |
| 11 | Open | Open |
| 10 | Open | Closed |
| 01 | Closed | Open |
| 00 | Closed | Closed |

The answer margin is the cat logit minus the dog logit. For each cell, take half the difference between the margins on the cat and dog canvases. Call this paired contrast d. The interaction is **I = d₁₁ − d₁₀ − d₀₁ + d₀₀**.

A negative value means that opening both routes produces a smaller change than the sum of their individual changes on this scale. Classification accuracy is a separate outcome. The pair is the unit of analysis.

## Quick start

Run commands from the repository root on Linux or WSL with Python 3.12. This setup uses CPU inference.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q tests/test_embedded.py
```

The embedded test recomputes the [48-pair pilot](results/pilot/summary.json) from saved scores without fetching the model. It checks the decision and the count of 42 negative interactions. See the [local pilot criteria](docs/Pilot_lock.md).

## Reproduce the experiment

Download pinned assets, validate the splits and run the two-pair diagnostic first. Model weights and photographs stay local.

```bash
python prepare.py
python validate.py
python -m pytest -q tests
python run_pilot.py --split smoke --threads 2
python evaluate.py runs/smoke
```

The smoke run is diagnostic only. Run the pilot separately and check its decision before starting the held-out test.

```bash
python run_pilot.py --split pilot --threads 2
python evaluate.py runs/pilot
```

After a pilot GO decision, use the fixed 600 pairs with 16 far positions and replay interventions.

```bash
python run_pilot.py --split test --threads 2
python evaluate.py runs/test
python plot.py runs/test
```

Each run records per-pair scores in `raw.csv` and provenance in `run.json`. Evaluation writes `summary.json`. To resume an interrupted run, repeat its command with `--resume` and identical settings. Preserve the old directory if any provenance check fails.

## Sensitivity analysis

After the primary test, run `python ablate.py --device cpu` for all 11 paired comparisons. These reuse the same images across conditions. The script compares pair-level interactions using two-sided sign flips and applies Holm correction across the family. Read `runs/sensitivity.csv` after completion.

## Code map

| Location | Purpose |
| --- | --- |
| [routegap](routegap/) | Image construction, token selection, interventions, storage and statistics |
| [configs](configs/) | Pinned inputs and experiment parameters |
| [tests](tests/) | Numerical, data integrity and recovery tests |
| [train.py](train.py), [diagnostics.py](diagnostics.py), [benchmark.py](benchmark.py) | Probe fitting, diagnostic comparisons and timing |
| [experimental](experimental/) | Work in progress on answer bias and score fusion |

## Companion evaluation (v23)

This continuation requires the Stage7 cv11 checkpoint. A fresh clone can run the primary experiment and tests independently. Keep the checkpoint local. Copy the following files from cv11 into their matching paths in a separate checkout with prepared assets.

- `runs/test/run.json` for frozen configuration and provenance only
- `runs/train/raw.csv` for the six reference pairs
- `runs/bias18/train/{raw.csv,run.json}` for the original 320 pairs and both prompts

The original companion used a fixed seed of 173 for Random. The primary baseline uses the manifest seed of each pair. The repair reuses one mask for both images and both prompts, writes the indices and checks all 12 original-order margins against the six reference pairs. The reverse order has no independent reference in that checkpoint. The other five policies remain unchanged.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m experimental.random_fix23
python -m experimental.random_fix23 --full
python -m experimental.bias_eval18 dev
python -m experimental.bias_eval18 select
```

The full run stops if the maximum absolute difference exceeds 0.002. Restart with the same command to resume. Outputs live in `runs/random23/` and `runs/bias23/`. Never combine old fixed-seed rows with repaired rows.

Review `runs/bias23/selection.json` before running `python -m experimental.bias_eval18 lock`. The [selection protocol](experimental/design.md) fits thresholds only on training margins. It compares 36 combinations on 80 development pairs, requiring at least 79 correct dog predictions. Full is descriptive. An infeasible pool records no choice. A lock records the development choice, without running OOD or reading primary test outcomes. Development accuracy is a selection statistic, not a held-out estimate.

## Paired sensitivity report

Run `python -m experimental.paired24` after completing the primary test and the reverse, neutral and cut runs. It checks row integrity, image identities, retained positions and run configuration before writing paired contrasts, class-specific error transitions and input hashes to `runs/paired24/`. Accuracy uses the open 11 cell. Interaction uses all four cells. Intervals use 10,000 paired bootstrap draws and are unadjusted. Reserve familywise inference for the full 11-condition analysis.

## Held-out breed transfer (T07)

This diagnostic uses the exact v23 lock, corrected train CSV and development CSV from the companion checkpoint. Prepare the cv11 assets and metadata first. From the project root run:

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m experimental.ood25
python -m experimental.ood_report25
```

The first command resumes from signed rows and saves a checkpoint every 50 images. The second requires all 200 images. In `runs/ood25/summary.csv`, the primary contrast is the natural minus center-masked cat-minus-dog margin, multiplied by +1 for cats and −1 for dogs. Positive values indicate more evidence for the true class on the intact image. The central 256 × 256 pixels of the 512 × 512 canvas are replaced with a constant shade. This does not isolate a segmented animal.

Each locked policy is compared with its original-order, zero-threshold counterpart. Far averages two prompt margins. Near and Uniform use reversed order. Full uses all 64 positions as a reference. Gains and percentile intervals use 10,000 paired, class-stratified bootstrap samples. Intervals describe image variability within this sample of four breeds. They cannot establish generalization across breeds, datasets or models. This is a readout diagnostic, separate from the four-cell interaction analysis.

## Matched prompt control (v26)

[Results and limitations](results/v26.md) · [Planned multi-object evaluation](docs/multi_object_plan.md)

With the v25 checkpoint and its original raw CSV in place, run these commands from the repository root:

```bash
python -m experimental.ood26
python -m experimental.report26
```

This reuses the v25 inference engine in a separate output directory. Both prompt orders are evaluated at every token budget. Mean averages the two cat-minus-dog margins before the zero-threshold decision. The report checks all previously available margins against the archived v25 run. The two Full comparisons added after seeing v25 are exploratory.

## Texture sensitivity (v27)

[Texture results and replication audit](results/v27.md)

Run `python run_pilot.py --split test --texture --threads 2 --resume --out runs/ablation_texture`. Evaluate the completed run with `python evaluate.py runs/ablation_texture`. The archived v27 checkpoint contains all 12 periodic backups, the six-pair Python patch replication, and the paired report. From that checkpoint use `python -m experimental.texture27` to verify and reproduce the report.

## Visual pipeline audit (v28)

[Audit results, limitations and reproduction](results/v28.md) · [Machine-readable artifacts](results/v28/) · [Persian summary](results/v28/REPORT_FA.md).

The v28 diagnostic verifies the frozen 512×512 visual-token pipeline, reanalyzes the matched archived v17/v27 scores, and evaluates an eight-pair Train-only crop/texture control with actual encoder attention. It does not modify the primary mechanism or select a new policy. The cv11 and v27 checkpoints are required as documented in the audit. From the prepared checkpoint root:

```bash
python -m experimental.visual_audit28
python -m experimental.crop_audit28
python -m experimental.visual_probe28 --threads 2
python -m experimental.report28
```
