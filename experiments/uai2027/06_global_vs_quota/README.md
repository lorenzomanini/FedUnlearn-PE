# 06 Global masks against inherited layer counts

**Question.** Are sibling and unrelated masks close to the own-class mask only because they inherit its layer counts?

**Review.** "Does the quota matter?" and "remove the dependence of swap layer quotas on the apple score".

**Protocol.** Sibling, unrelated and leverage scores each give two 10% masks: one with the own-class layer counts, one that is
the score's own global top 10%. The own-class mask is global by definition. All masks reset the same number of weights and
get the same recovery. Chance overlap is computed module by module from the layer counts of the two masks.

**Needs.** Seed job; golds of every request. The quota masks are shared with Experiment 04, so nothing is trained twice.

**Run.**
```bash
python -m experiments.uai2027.campaign seeds --task 0 --only 06
python -m experiments.uai2027.06_global_vs_quota.analyze
```

**Writes** to `stat_tests/UAI2027/06_global_vs_quota/`: `seed_level.csv`, `summary.csv`, `contrasts.csv`, `masks.csv`,
`allocation_summary.csv` (overlap and share of resets by network stage), `table.tex`, `figure.pdf`, `metadata.json`.

**Statistics.** Paired over seeds within request. Family: global minus quota and own class minus global, for three scores and
four requests = 24 per metric.

**Reading it.** If overlap or outcome is alike only for quota masks, the similarity reported in the paper comes from the
allocation, and the specificity statement must say so. If the global masks also agree, the score itself does not separate the
classes. Overlap describes masks; only the distances to gold describe outcomes.

**Limits.** Leverage does not depend on the target at a fixed basis, but its quota version does, through the layer counts.
