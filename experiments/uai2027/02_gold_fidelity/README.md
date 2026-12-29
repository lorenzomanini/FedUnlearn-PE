# 02 Gold fidelity and overshoot

**Question.** How far from retraining is each arm, once overshoot counts as error?

**Review.** "The operating point changes the answer", and priority 2, essential: absolute distance to gold, overshoot,
denominators, per-sibling gaps, and a stated interpolation rule.

**Protocol.** Reanalysis of the November runs: twelve standard seeds and the three regularized ones. No new training. For
each seed and arm, compare with the mean of that seed's three golds. For equal retained accuracy, the random sweep is
read at the own-class arm's retained accuracy in three ways:

1. preferred: interpolate target accuracy, then take the distance to gold;
2. sensitivity: interpolate the distances themselves;
3. sensitivity: as 1, but only between neighbouring budgets.

Campaign arms get the same metrics from the same function, `report.fidelity`.

The November grid, twelve standard seeds: own class, sibling, unrelated, leverage and the original diagonal at 8, 10 and 15%;
random at 8, 10, 15, 20, 30 and 40%; own class, sibling and unrelated again at ranks 40 and 80, at 8, 10 and 15%; recovery
without reset on the own-class 10% mask and on all weights. Three regularized seeds: own class, sibling, unrelated and leverage
at 8, 10 and 15%, and the same random sweep.

**Needs.** `stat_tests/CIFAR100_within_class` and `stat_tests/CIFAR100_within_class_regularized`.

**Run.** `python -m experiments.uai2027.02_gold_fidelity.analyze` (CPU, seconds)

**Writes** to `stat_tests/UAI2027/02_gold_fidelity/`: `seed_level.csv`, `summary.csv`, `contrasts.csv`,
`matched_utility.csv` (per seed and rule), `table.tex`, `figure.pdf`, `metadata.json`.

**Statistics.** The planned primary contrast (closure at equal retained accuracy, sorted rule) is recomputed unchanged and
is the only confirmatory line. Everything else is follow-up: 5 controls × 3 budgets = 15 contrasts per metric and cohort
for Bonferroni.

**Result on the saved runs** (standard recipe, 10% reset, twelve seeds)
- The published primary is reproduced: +0.121 closure [−0.108, 0.350], p = 0.270. In distance to gold the same comparison
  gives −2.1 pp [−7.5, 3.3]: neither an advantage nor equivalence.
- At equal count, own class is closer to gold than random by 10.3 pp [5.6, 15.0] and not distinguishable from the sibling
  score (+0.5 pp [−4.1, 5.1]).
- Own class overshoots in 2 of 12 seeds, the other arms in none. A single gold is itself 4.4 pp from the other two.
- On apple images the reset does not measurably reduce disagreement with retrained models: −0.3 pp [−2.3, 1.7] against no
  unlearning. On retained images it adds 4.4 pp [4.0, 4.8].

**Limits.** Closure denominators are 18 to 31 pp for apple, so closure is stable here but need not be elsewhere. Matching
uses test curves with one random mask per budget (Experiment 08 repeats the masks). The regularized cohort has three seeds.
