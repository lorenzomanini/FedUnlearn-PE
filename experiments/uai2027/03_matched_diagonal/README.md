# 03 Matched diagonal control

**Question.** Does the own-class score beat a diagonal score that differs only in the ranking? Within the score, what does
off-diagonal coupling contribute?

**Review.** Priority 3, essential for a claim about the selector; and "if the claim concerns off-diagonal coupling
specifically", the ablation in the fixed basis.

**Protocol.** The matched diagonal shares everything with the own-class arm except the score:

| | Own class | Matched diagonal | Original diagonal control |
| --- | --- | --- | --- |
| Curvature pool | 2,048 records | the same 2,048 | all 50,000 |
| Deleted-class records | all 500 | the same 500 | all 500 |
| Predictive labels | exact (GGN) | exact | one sampled label per record |
| Layer counts | its own | own-class counts | global top 10% |
| Initial values, recovery order, optimizer, BatchNorm | same | same | same |

The matched score is `([H_T]_ii / H_ii)²`, zero where either diagonal is not positive (counted in `offdiagonal_share.csv`).
`diagonal_global` (apple) lets the same estimator choose its own layers, which separates estimator from allocation. The
original control stays as a separate arm. The ablation sets the off-diagonal entries of the projected target matrix to zero
in the same basis, with the same normalizing eigenvalues and layer counts: `s_i = Σ_k U_ik² B_kk²`.

The exact diagonal is the limit of infinitely many label draws. For apple, masks from 1, 2, 4, 8, 16 and 32 sampled labels
per record, two replicates each, show how many draws a stable mask needs.

**Needs.** Seed job; golds of every request.

**Run.**
```bash
python -m experiments.uai2027.campaign seeds --task 0 --only 03
python -m experiments.uai2027.03_matched_diagonal.analyze
```

**Writes** to `stat_tests/UAI2027/03_matched_diagonal/`: `seed_level.csv`, `summary.csv`, `contrasts.csv`, `masks.csv`,
`label_draws.csv`, `offdiagonal_share.csv`, `table.tex`, `figure.pdf`, `metadata.json`. From the November matrices alone it
already writes `saved_offdiagonal_share.csv` and `saved_offdiagonal_summary.csv`.

**Statistics.** Paired over seeds within request. Family: 3 contrasts × 4 requests + 3 apple-only contrasts = 15 per metric.

**Result on the saved runs.** Off-diagonal entries hold 73% [70, 77] of `tr(B²)` for apple, 74% for orange and 76% for pickup
truck. Coupling therefore carries most of the total score. Whether it changes the masks or the outcome is what the ablation tests.

**Limits.** A difference supports this score as a ranking inside layers whose counts it chose itself. It is not a comparison
with SSD or DeepClean, which have their own interventions (Experiment 09). The ablation depends on the basis when Ritz
values are tied. A difference that is not significant is not equivalence.
