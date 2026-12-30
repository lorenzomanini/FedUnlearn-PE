# UAI 2027 follow-up campaign

Follow-up experiments for the within-class CIFAR-100 study of the paper. They answer the experimental
points of the review of 29 December 2026. The original analysis is not touched: its twelve seeds, three
golds per seed and planned primary contrast stay in `experiments/configs/cifar100_within_class.py`.

| | Experiment | Question | Mode |
| --- | --- | --- | --- |
| 01 | [Frozen-mask replay](01_frozen_mask_replay/README.md) | Do the kept rows still determine the latent displacement? | essential |
| 02 | [Gold fidelity](02_gold_fidelity/README.md) | How far from retraining is each arm, once overshoot counts? | done on saved runs |
| 03 | [Matched diagonal](03_matched_diagonal/README.md) | Does the score beat a diagonal one that differs only in the ranking? | essential |
| 04 | [Deletion specificity](04_deletion_specificity/README.md) | Does own-class scoring matter when the deleted class changes? | essential |
| 05 | [Force diagnostic](05_force_diagnostic/README.md) | Are the covariance terms dropped by (A4) and (A0) small? | essential |
| 06 | [Global against quota](06_global_vs_quota/README.md) | Are swaps alike only because they inherit layer counts? | essential |
| 07 | [Recovery ablation](07_recovery_ablation/README.md) | Which stage moves the deleted class and its siblings? | full |
| 08 | [Numerical stability](08_numerical_stability/README.md) | Do solver, pool or mask draws change the conclusion? | full |
| 09 | [Published SSD](09_optional_ssd/README.md) | How does the full procedure compare with SSD? | optional |

Each mode includes the previous one.

## Run it

From the repository root on a Leonardo login node, with the November runs in
`stat_tests/CIFAR100_within_class` and the images in `data/`:

```bash
python -m experiments.configs.cifar100_within_class --download   # once, if data/ is empty
bash queue.sh smoke                   # one 30-minute GPU job; read its log before going on
bash queue.sh full --dry-run          # checks, cost, and the exact sbatch commands
bash queue.sh full                    # submit; the same command later submits only what is missing
bash queue.sh status full             # finished records per seed, failures, queued jobs
bash queue.sh analyze                 # tables and figures again; the campaign ends with this by itself
```

One submission creates three jobs: an array of gold models (36 tasks), an array of seeds (12 tasks), both
starting at once, and a CPU analysis that waits for the two arrays to end, whatever their outcome.
Defaults are the account, partition and QoS already used by `queue.sh`; override them in the environment:

| Variable | Default | Meaning |
| --- | --- | --- |
| `ACCOUNT`, `PARTITION`, `QOS` | `CASD_prod`, `boost_usr_prod`, `boost_qos_lprod` | GPU arrays; an empty value drops the option |
| `SMOKE_QOS` | `boost_qos_dbg` | smoke job |
| `ANALYSIS_PARTITION` | `lrd_all_serial` | CPU analysis |
| `THROTTLE` | `12` | running tasks per array |
| `VENV_PATH` | `venv` | Python environment |
| `UAI_CACHE` | `cached/uai2027` | checkpoints and bases, up to 22 GB (essential) or 67 GB (full) |
| `UAI_RESULTS` | `stat_tests/UAI2027` | records, tables, figures; about 1.5 GB to download |

The November runs are optional on the cluster. Only the twelve folders `seed_*_job_64920033` are used (765 MB, not in git).
Copy them before the first submission. Without them the 36 apple golds are retrained (12 more gold tasks, 5.6 GPU-h), the
retrained originals are not compared with November's, and Experiment 02 is not rebuilt there.

A single unit can be run by hand, for example Experiment 05 for the first seed:
`python -m experiments.uai2027.campaign seeds --task 0 --only 05`.

## Frozen design

Everything below was fixed on 29 December 2026, before any campaign model was trained. The machine-readable
version is `experiments/configs/uai2027.py`; the first submission writes it to `plan.json`, and any later run
with a different plan is refused. This is a saved plan, not a public preregistration.

- **Requests.** Apple, and three classes drawn once with `random.Random(20261229)` from superclasses other than
  apple's and the two vehicle superclasses: tiger, skunk, orchid. The sibling was drawn with the class. Pickup
  truck is the unrelated class everywhere, as in the paper.
- **Seeds.** 3003 to 3014, the paper's, with three golds per seed and request. Apple reuses the November golds.
- **Arms at 10%.** With the own-class layer counts: own class, sibling, unrelated, leverage, random, matched
  diagonal, off-diagonal ablation. With their own global top 10%: sibling, unrelated, leverage. For apple also the
  matched diagonal selected globally and the paper's original diagonal control.
- **Main endpoint.** Paired absolute distance to gold on the deleted class, in percentage points. Signed closure,
  retained accuracy and sibling gaps are always reported beside it.
- **Main contrast.** Own class minus sibling, one per new request: paired t test over twelve seeds, Holm over the
  three requests. Equivalence is claimed only if the 90% interval lies within ±5 pp.

Training, scoring, recovery and evaluation are the paper's functions in `experiments/within_class.py`. The only
change to the recipe's implementation is that images are decoded once into memory; tensors and order are the same.

## What is shared

The original model depends on the seed, not on the request, so one original, one rank-20 basis and one pass of
projected Jacobians per seed serve every experiment:

```
original ── basis (2,048 records) ── projected Jacobians of all 50,000 records
   │            │                          │
   │            └── scores ── masks ── recovered arms (03, 04, 06, 09) ── stages (07) ── repeats (08)
   │                            └── kept-row geometry (01)     └── force terms (05)
golds (trained separately) ── distances to gold for every arm (02 metrics)
```

Each unit writes its record last and atomically, with a key over everything that defines it: checkpoint hash, seed,
recipe, pool, estimator, rank, mask. A matching record is skipped. A record made from other inputs stops the job
instead of being mixed or overwritten. An interrupted job loses only the unit it was running: at most one training run
(ten minutes) or the rank-80 solve (48 minutes). A failing unit leaves its traceback in `failures/` while independent
units continue, and the job ends with an error. The hash of the code is stored but is not part of the key, so a bug fix does
not discard finished units; `metadata.json` lists every code version that contributed.

## Files

```
stat_tests/UAI2027/
  plan.json                 frozen design
  0N_name/                  seed_level.csv  summary.csv  contrasts.csv  table.tex  figure.pdf/png  metadata.json
  runs/seed_S/              original, basis, jacobian, reproduction
  runs/seed_S/REQUEST/      one record (.json) and predictions (.npz) per arm; masks, replay, force
  golds/REQUEST/seed_S/     gold_0..2
  logs/                     one log per unit, same layout; slurm/ holds the job logs
  failures/                 tracebacks of units that still fail
  source/DATE/              commit, diff and archive of the submitted code
  costs.csv, costs.tex      measured time and peak GPU memory by unit
```

`seed_level.csv` has one row per seed, request and arm. `contrasts.csv` has one paired contrast per row with its seeds,
intervals, tests and label. `metadata.json` records settings, statistics, versions and provenance.

## Cost

From the timings of the November job on the same GPUs. Two passes are new and scaled from them: the projected
Jacobians and the curvature drift.

| Mode | Golds | Seed jobs | Total | One seed job | Cache at its peak |
| --- | --- | --- | --- | --- | --- |
| essential | 16.9 GPU-h | 10.7 GPU-h | 27.6 GPU-h | 0.9 h | 22 GB |
| full | 16.9 GPU-h | 25.4 GPU-h | 42.3 GPU-h | 2.1 h | 67 GB |
| optional | 16.9 GPU-h | 26.0 GPU-h | 42.9 GPU-h | 2.2 h | 67 GB |

New timings use in-memory images, so they are reported apart from Table 6 of the paper and must not be mixed with it.
The November logs name the GPU `NVIDIA A100-SXM-64GB`, so the paper's "A100 (64 GB)" is physical memory, not a cap.

## Definitions

- **Gap**: accuracy of the arm minus the mean of the seed's three golds, in pp. **Distance**: its absolute value.
- **Closure**: (original − arm) / (original − gold mean) on the deleted class. **Overshoot**: closure above 1.
  Closure is averaged for a request only if every seed has a denominator of at least 5 pp.
- **Disagreement**: share of test images on which the predicted superclass differs from a gold model's, averaged
  over the three golds.
- **Loss AUC**: how well a lower loss separates the 500 training images of the deleted class from its 100 test images.
  It is a diagnostic, not an attack.
- **Intervals**: paired t over seeds, 95%, plus Bonferroni intervals over the family named in each README. The sign-flip
  p value enumerates all 4,096 sign patterns and assumes differences symmetric about zero under the null.
- **Labels**: *confirmatory* is the paper's planned primary contrast only; *follow-up* is everything planned here;
  anything added later must be called *exploratory*.

## Estimator, masks and seeds

What the code does, for the reproducibility points of the review. It is the same code for the November runs and here.

- **Solver.** Subspace iteration from a random orthonormal block. Each pass makes one block product `HQ`, takes the Ritz pairs
  of `Q` from it, and tests all relative residuals against 1e-3 with that same product. If the test fails, `HQ` is
  orthonormalized into the next `Q`. No product is spent on the test alone. The limit is 51 products; the records store how
  many were run (November: 51 in eleven seeds, 43 in seed 3010, the only one that converged). Ritz values below
  max(1e-6, 1e-5 × the largest) are dropped; none was. Each scoring class then costs one more block product.
- **Labels.** The Gauss-Newton products use the full predicted distribution, with no label sampling. Only the paper's diagonal
  control and the `label_draws` study sample labels: one per record and draw, from the model's own prediction.
- **Budget and ties.** 10% is the integer part of 11,186,772 / 10, or 1,118,677 weights. Sorting is stable and descending, so
  tied scores are taken in parameter order.
- **Layers.** Layer counts are per module: a layer's weight and bias are ranked together, and each BatchNorm layer is a module
  of its own. ResNet-18 has 41 modules.
- **Seeds.** 1000 × seed + offset + index, with the offsets in `SEED_OFFSETS`: gold order 100, gold initialization 200,
  curvature 300, recovery 400, random masks 500, and new ones from 350 and 600 up. The first gold shares the original's initialization.

## Limits

- One network, one dataset, one recipe. Three new requests are three observations about requests, not thirty-six.
- The originals are retrained. `reproduction.json` says for each seed whether the checkpoint equals the November one
  bit for bit; if not, the campaign is a rerun, and its arms must not be paired with November arms.
- Matched-utility comparisons use test curves and stay descriptive. No budget is selected on validation data.
- Nothing here measures information about the training data, certifies deletion or bounds privacy leakage.

## Checks

```bash
python validation/check_uai2027.py          # mathematics, runner, smoke command, published numbers, launcher
python validation/check_classical_queue.py  # the older queue.sh tasks still work
```
