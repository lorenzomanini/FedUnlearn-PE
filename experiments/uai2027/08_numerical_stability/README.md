# 08 Numerical stability

**Question.** Do the unconverged solver, the curvature sample or the random mask draw change the conclusions?

**Review.** "Do numerical choices matter?", "compare top-20 masks recomputed from the converged leading part of rank 80", and
repeated random masks near the matched-utility crossing.

**Protocol, apple, twelve seeds.**
- *Solver.* Solve rank 80 with the paper's settings, keep its leading 20 directions, rescore, reselect, recover. Pool, target
  records and scoring rule are those of the rank-20 basis, so only the solve differs.
- *Pool.* Redraw the 2,048 curvature records with the same solver start and target records, and repeat the same steps.
- *Masks.* Random masks at 8, 10, 15, 20, 30 and 40% with the paper's draw, and four more draws at 10, 15, 20 and 30%, the
  range that brackets the 19.9% crossing. The matched-utility comparison is repeated with one mask per budget and with the mean of all masks.
- *Replay.* Experiment 01 for the own-class and one random mask in the full rank-80 basis.

**Needs.** `full` mode. The rank-80 basis takes 3.8 GB per seed and is deleted after use.

**Run.**
```bash
python -m experiments.uai2027.campaign seeds --task 0 --only 08
python -m experiments.uai2027.08_numerical_stability.analyze
```

**Writes** to `stat_tests/UAI2027/08_numerical_stability/`: `solves.csv` (principal angles, Ritz changes, residuals, overlaps),
`seed_level.csv`, `summary.csv`, `contrasts.csv`, `matched_utility.csv`, `random_mask_noise.csv`, `table.tex`, `figure.pdf`,
`metadata.json`. From the November runs alone it already writes `saved_rank_comparison.csv` and `saved_rank_summary.csv`.

**Statistics.** Paired over seeds; 2 recomputed bases per metric for Bonferroni. Mask noise is the pooled SD of five masks inside a
seed, shown beside the SD over seeds. The matched comparison here is a follow-up on retrained originals. It does not replace
the planned primary contrast.

**Result on the saved runs.** In 11 of 12 seeds rank 20 used all 51 block products without every residual reaching 1e-3
(largest 0.009). Against the rank-80 solve, the largest change among the 20 Ritz values averages 0.7% over seeds. The overlap of 66%
[62, 69] between rank-20 and rank-80 own-class masks mixes solver error with 60 extra directions; this experiment separates them.

**Limits.** One redrawn pool per seed shows whether sampling matters, not its full distribution.
