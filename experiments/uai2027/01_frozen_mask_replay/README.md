# 01 Frozen-mask replay

**Question.** After a fixed 10% reset, do the kept rows of the basis still determine the whole latent displacement?

**Review.** "A direct test of the fixed-reset result", replay each reset with the mask fixed. Priority 1, essential.

**Protocol.** For every seed and request, hold the rank-20 basis `U` and the mask fixed. Split the rows of `U` into kept
and reset. Masks: own class, sibling, unrelated, leverage and random, all with the own-class layer counts, plus the other
arms of the campaign. Random uses the arm's own mask and 20 more draws with the same layer counts. For each mask:

- share of the own-class score and of the leverage that is reset;
- Gram matrix of the kept rows, summed directly and as `I − U_RᵀU_R`, in float64;
- singular values of the kept rows from a chunked QR, which stays accurate if the Gram matrix is nearly singular;
- rank at 0.1, 0.01, 0.001 and 1e-6 (absolute; the full basis has all singular values equal to 1).

If the rank drops at some tolerance, the record gives the lost dimensions and the fraction of surrogate information
kept, Eq. (59), under six explicit observers: two force covariances, each without gradient, with it, and with an offset.
In `full` mode the replay is repeated for apple in the rank-80 basis.

**Needs.** Original, basis, projected Jacobians and masks of the seed job. No golds, no training of its own.

**Run.**
```bash
python -m experiments.uai2027.campaign seeds --task 0 --only 01      # one seed; queue.sh runs all
python -m experiments.uai2027.01_frozen_mask_replay.analyze
```

**Writes** to `stat_tests/UAI2027/01_frozen_mask_replay/`: `seed_level.csv` (one row per mask), `summary.csv`,
`contrasts.csv`, `table.tex`, `figure.pdf` (score mass against smallest singular value), `metadata.json`, and
`kept_information.csv` only if some rank drops.

**Statistics.** The 21 random masks are averaged inside each seed. Own class minus each control is then paired over
seeds: 4 controls × 4 requests = 16 contrasts per metric for Bonferroni.

**Reading it.**
- Three things are kept apart: score mass (what the ranking captured), rank (exact recoverability) and the smallest
  singular value (numerical conditioning). Score mass is never information removed.
- With full rank, Proposition 6 says that no information is lost in the noiseless fixed-mask surrogate, for every allowed
  force covariance. For a generic basis this is expected, so the comparison with random masks carries the news.
- A small singular value warns about finite precision or a noisy observer. A lost direction does not by itself prove a
  positive loss of information; `kept_information.csv` answers that for the stated observers only.
- This describes the basis before recovery. Real masks depend on the data and recovery changes weights and buffers.
