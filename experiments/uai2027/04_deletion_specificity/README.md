# 04 Other deletion requests

**Question.** Does it matter that the score uses the class being deleted, when the deleted class itself changes?

**Review.** Priority 4, essential for any broader claim about specificity; "Limited specificity" among the five risks.

**Protocol.** Four real requests. Changing the scoring class alone never counts as a request: each deletes its own 500
records, recovers on the other 49,500 and is judged by golds retrained without that class.

| Deleted | Superclass | Sibling score | Unrelated score | Golds |
| --- | --- | --- | --- | --- |
| apple | fruit_and_vegetables | orange | pickup truck | November |
| tiger | large_carnivores | leopard | pickup truck | 36 new |
| skunk | medium_mammals | fox | pickup truck | 36 new |
| orchid | flowers | sunflower | pickup truck | 36 new |

The three new pairs were drawn once by a seeded generator, before any result for them existed; the rule is in
`plan.json` under `class_draw`. Golds use the November seeds for initialization and data order. Arms at 10% with the
own-class layer counts: own class, sibling, unrelated, leverage, random. Independent global masks are in Experiment 06.

**Needs.** Seed job, and the gold array (`campaign golds --task 0..35`, tiger first).

**Run.**
```bash
python -m experiments.uai2027.campaign golds --task 0                # tiger, first seed
python -m experiments.uai2027.campaign seeds --task 0 --only 04
python -m experiments.uai2027.04_deletion_specificity.analyze        # uses the requests and seeds that exist
```

**Writes** to `stat_tests/UAI2027/04_deletion_specificity/`: `seed_level.csv`, `summary.csv`, `contrasts.csv`,
`between_requests.csv`, `masks.csv` (overlap, chance overlap, share of resets by network stage), `table.tex`, `figure.pdf`,
`metadata.json`.

**Statistics.**
- Main contrast: own class minus sibling in distance to gold, one per new request. Paired t over twelve seeds, Holm over
  three requests, exact sign-flip beside it.
- Equivalence: only if the 90% interval lies inside ±5 pp, the margin declared in advance.
- Other contrasts are descriptive: 4 controls × 4 requests = 16 per metric for Bonferroni.
- Seeds and requests are never pooled. `between_requests.csv` gives the mean and range of three request means.

**What twelve seeds can show.** With the spread seen for apple in November (SD 7.3 pp), one contrast has 80% power for a
difference of 6.5 pp, or 7.9 pp at the strictest Holm step. If the two scores were truly equal, equivalence would be declared
about 45% of the time. An inconclusive result is likely and must be reported as inconclusive.

**Limits.** The new requests have no sweep of random budgets, so they cannot extend the primary utility claim. Three classes of one dataset,
one network and one recipe do not make a population of requests.
