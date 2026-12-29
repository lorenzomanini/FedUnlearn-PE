# 09 Selective Synaptic Dampening as published (optional)

**Question.** How does the full reset procedure compare with SSD run as its authors specify it?

**Review.** "Does the full method compete?" Needed only for a claim of practical benefit. Experiment 03 is a different
question: there only the score is replaced.

**Protocol.** SSD with its own importance (batch size 64, as in its code), dampening `λ = 1` and `α` in {2, 5, 10, 25, 50}. No reset and no
recovery epoch. Same originals, requests and golds as the other arms. The own-class arm is added at 8 and 15% for apple.

**Needs.** `optional` mode; golds of every request.

**Run.**
```bash
python -m experiments.uai2027.campaign seeds --task 0 --only 09
python -m experiments.uai2027.09_optional_ssd.analyze
```

**Writes** to `stat_tests/UAI2027/09_optional_ssd/`: `seed_level.csv`, `summary.csv`, `costs.csv` (seconds per request, own
importance or basis included), `table.tex`, `figure.pdf` (distance to gold against retained accuracy), `metadata.json`.

**Statistics.** Means and 95% intervals over seeds. No test between methods.

**Limits.** The whole `α` sweep is shown because choosing one value on these test curves would favour SSD. A fair ranking needs
equal tuning on validation data, which this does not have. DeepClean is not implemented; do not name it as a comparison.
