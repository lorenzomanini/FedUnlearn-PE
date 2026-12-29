# 07 Reset, BatchNorm, recovery

**Question.** Which stage changes the deleted class and its siblings: the reset, the BatchNorm statistics or the weight
updates?

**Review.** "Is recovery responsible?" Strongly recommended.

**Protocol.** Own-class, sibling and random 10% masks, for every request. Each mask is evaluated
1. right after the reset;
2. after one training-mode pass over the retained data with all weights frozen, so that only BatchNorm statistics move;
3. after the normal recovery epoch (the arms of Experiment 04).

The original model with the pass of step 2 and no reset is the control. Steps 2 and 3 use the same record order, batch size
and mode, and both start from the same reset model.

**Needs.** `full` mode; golds of every request.

**Run.**
```bash
python -m experiments.uai2027.campaign seeds --task 0 --only 07
python -m experiments.uai2027.07_recovery_ablation.analyze
```

**Writes** to `stat_tests/UAI2027/07_recovery_ablation/`: `seed_level.csv`, `summary.csv`, `contrasts.csv`, `table.tex`
(siblings), `figure.pdf` (deleted class and siblings by stage), `metadata.json`.

**Statistics.** Paired differences between consecutive stages over seeds: (3 masks × 3 steps + 1 control) × 4 requests = 40
contrasts per metric for Bonferroni.

**Reading it.** The stage where sibling accuracy falls says whether the collateral damage comes from losing weights, from
statistics that no longer fit, or from training on data without the deleted class. The last difference is what weight updates
add beyond the BatchNorm pass; it is not a second step applied after it.

**Limits.** One recovery epoch, one budget. The stages interact, so the differences describe this order only.
