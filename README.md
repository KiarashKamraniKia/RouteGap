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

The experimental scripts depend on intermediate checkpoints. Keep them separate from the primary analysis. The random-policy seed alignment and separation of development selection from OOD evaluation remain unresolved. Do not use these scripts to select a policy on held-out data.
