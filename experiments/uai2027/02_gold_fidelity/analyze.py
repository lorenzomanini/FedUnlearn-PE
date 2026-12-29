"""Experiment 02: distance to gold, overshoot and matched utility on the saved November runs.

    python -m experiments.uai2027.02_gold_fidelity.analyze

Needs no new training. The planned primary contrast is recomputed, never changed.
"""

from experiments.configs import uai2027 as plan
from experiments.uai2027 import report as r

COHORTS = {'standard': (plan.SAVED, plan.SEEDS),
           'regularized': (plan.SAVED.parent / 'CIFAR100_within_class_regularized', plan.SEEDS[:3])}
CONTROLS = ('sibling', 'unrelated', 'leverage', 'random', 'diagonal_unmatched')
BUDGETS = (8.0, 10.0, 15.0)
KEYS = ('target_accuracy_pct', 'target_gap_pp', 'target_distance_pp', 'closure', 'closure_denominator_pp',
        'retained_accuracy_pct', 'retained_gap_pp', 'siblings_gap_pp', 'gap_mushroom_pp', 'gap_orange_pp',
        'gap_pear_pp', 'gap_sweet_pepper_pp', 'retained_class_distance_pp', 'retained_class_worst_pp',
        'loss_auc', 'disagreement_target_pct', 'disagreement_siblings_pct', 'disagreement_retained_pct')


def november(cohort):
    """Every saved arm of a cohort as fidelity rows, plus the gold-to-gold reference per seed."""
    root, seeds = COHORTS[cohort]
    rows, references = [], []
    for seed in seeds:
        run = plan.saved_run(seed, root)
        if run is None:
            continue
        result, controls = r.read(run / 'results.json'), r.read(run.parent / 'controls' / 'results.json')
        golds = [(g['metrics'], run / 'predictions' / f'gold_{i}.npz') for i, g in enumerate(result['golds'])]
        entries = [('original', 0., result['original'], run / 'predictions' / 'original.npz')]
        for arm in result['arms']:
            budget = arm['parameter_budget_percent']
            entries.append((arm['arm'], budget, arm['metrics'],
                            run / 'predictions' / f"{arm['arm']}_{budget:g}.npz"))
        for arm in controls['arms'] if controls else []:
            stem = arm['arm']
            entries.append((stem.rpartition('_')[0] if stem[-1].isdigit() else stem, arm['parameter_budget_percent'],
                            arm['metrics'], run.parent / 'controls' / 'predictions' / f'{stem}.npz'))
        for name, budget, metrics, file in entries:
            for old, new in (('swap', 'sibling'), ('cross', 'unrelated'), ('diagonal', 'diagonal_unmatched')):
                name = name.replace(old, new)
            rows.append({'cohort': cohort, 'request': 'apple', 'seed': seed, 'arm': name, 'budget_percent': budget,
                         **r.fidelity('apple', metrics, result['original'], golds, file)})
        references.append({'cohort': cohort, 'request': 'apple', 'seed': seed, 'arm': 'gold_to_gold',
                           **r.gold_reference('apple', golds)})
    return rows, references


def matched_utility(rows):
    """Own-class score at 10% against the random sweep at equal retained accuracy, per seed."""
    out = []
    for seed in sorted({row['seed'] for row in rows}):
        own = next((x for x in rows if (x['seed'], x['arm'], x['budget_percent']) == (seed, 'core', 10.)), None)
        sweep = sorted((x for x in rows if x['seed'] == seed and x['arm'] == 'random'), key=lambda x: x['budget_percent'])
        for rule in ('sorted', 'adjacent') if own and len(sweep) > 1 else ():
            point = r.crossing(own, sweep, rule)
            if point is None:
                continue
            after = abs(point['target_accuracy_pct'] - own['target_gold_pct'])  # distance of the hypothetical point
            out.append({'seed': seed, 'rule': rule, 'matched_random_budget_percent': point['budget_percent'],
                        'random_target_accuracy_pct': point['target_accuracy_pct'],
                        'random_distance_after_interpolating_accuracy_pp': after,
                        'random_interpolated_distance_pp': point['target_distance_pp'],
                        'closure': own['closure'] - point['closure'] if 'closure' in point else None,
                        'extra_target_drop_pp': point['target_accuracy_pct'] - own['target_accuracy_pct'],
                        'distance_after_interpolating_accuracy_pp': own['target_distance_pp'] - after,
                        'interpolated_distance_pp': own['target_distance_pp'] - point['target_distance_pp']})
    return out


def main():
    rows, references, matched = [], [], {}
    for cohort in COHORTS:
        cohort_rows, cohort_references = november(cohort)
        rows += cohort_rows
        references += cohort_references
        matched[cohort] = matched_utility(cohort_rows)
    if not rows:
        raise r.MissingResults(f'no saved runs in {plan.SAVED}')
    summary = r.summarize(rows, KEYS, by=('cohort', 'arm', 'budget_percent'), closure_rule=False)
    summary += r.summarize_plain(references, ('target_distance_pp', 'disagreement_target_pct',
                                              'disagreement_siblings_pct', 'disagreement_retained_pct'), by=('cohort', 'arm'))
    contrasts = []
    for cohort, budget, control, key in ((c, b, x, k) for c in COHORTS for k in (
            'target_distance_pp', 'closure', 'retained_accuracy_pct', 'siblings_gap_pp', 'disagreement_target_pct')
            for b in BUDGETS for x in CONTROLS):
        difference = r.paired(rows, 'core', control, key, cohort=cohort, budget_percent=budget)
        if difference:
            contrasts.append(r.contrast(difference, cohort=cohort, comparison=f'core - {control}', metric=key,
                                        rule='same count', budget_percent=budget, label='follow-up',
                                        family=len(CONTROLS) * len(BUDGETS)))
    for cohort, points in matched.items():
        for rule in ('sorted', 'adjacent'):
            for key in ('closure', 'extra_target_drop_pp', 'distance_after_interpolating_accuracy_pp', 'interpolated_distance_pp'):
                difference = {p['seed']: p[key] for p in points if p['rule'] == rule and p[key] is not None}
                planned = cohort == 'standard' and rule == 'sorted' and key == 'closure'
                if difference:
                    contrasts.append(r.contrast(
                        difference, cohort=cohort, comparison='core - random at equal retained accuracy', metric=key,
                        rule=rule, budget_percent=10., label='confirmatory' if planned else 'follow-up'))
        # What the reset changed at all, and how far it stays from the disagreement between retrained models.
        chosen = [x for x in rows + references if x['cohort'] == cohort and (x['arm'], x.get('budget_percent')) in (
            ('core', 10.), ('original', 0.), ('gold_to_gold', None))]
        for other in ('original', 'gold_to_gold'):
            for key in ('target_distance_pp', 'disagreement_target_pct', 'disagreement_retained_pct'):
                difference = r.paired(chosen, 'core', other, key)
                if difference:
                    contrasts.append(r.contrast(difference, cohort=cohort, comparison=f'core - {other}', metric=key,
                                                rule='against a reference', budget_percent=10., label='follow-up'))
    out = r.folder('02')
    r.write_csv(out / 'seed_level.csv', rows + references)
    r.write_csv(out / 'matched_utility.csv', [{'cohort': c, **p} for c, points in matched.items() for p in points])
    r.write_csv(out / 'summary.csv', summary)
    r.write_csv(out / 'contrasts.csv', contrasts)
    r.write_metadata('02', 'planned primary: confirmatory; everything else: follow-up on saved runs', {
        **plan.STATISTICS, 'family': 'five controls at three budgets (15) per metric and cohort',
        'interpolation': ('preferred: interpolate target accuracy at the arm\'s retained accuracy, then take the '
                          'distance to gold; sensitivity: interpolate the distances themselves'),
        'matched_curve': 'retained accuracy is measured on the test images, so the comparison is descriptive of these curves'},
        inputs=[str(root) for root, _ in COHORTS.values()])
    pick = {(x['cohort'], x['arm'], x.get('budget_percent')): x for x in summary}
    arms = [('original', 0.), *((arm, 10.) for arm in ('core', *CONTROLS))]
    noise = pick['standard', 'gold_to_gold', None]
    r.write_table(out / 'table.tex', ['Reset (10%)', 'Apple %', 'Gap pp', 'Distance pp', 'Closure', 'RMS to 1',
                                      'Overshoots', 'Retained %', 'Siblings pp', 'Disagree %'],
                  [[r.LABELS[arm], *(r.number(x[f'{k}_mean'], d, s) for k, d, s in (
                      ('target_accuracy_pct', 1, 0), ('target_gap_pp', 1, 1), ('target_distance_pp', 1, 0), ('closure', 2, 0))),
                    r.number(x['closure_rms_distance_to_one'], 2), f"{x['overshoots']}/{x['n']}",
                    *(r.number(x[f'{k}_mean'], d, s) for k, d, s in (
                        ('retained_accuracy_pct', 1, 0), ('siblings_gap_pp', 1, 1), ('disagreement_target_pct', 1, 0)))]
                   for arm, budget in arms for x in [pick['standard', arm, budget]]]
                  + [None, ['Gold to other golds', '--', '--', r.number(noise['target_distance_pp_mean'], 1), *['--'] * 5,
                            r.number(noise['disagreement_target_pct_mean'], 1)]],
                  'Means over 12 seeds, standard recipe. Distance: mean of per-seed |arm - gold mean|. '
                  'Disagreement: apple test images, averaged over three golds.')
    figure(rows, contrasts, out)


def figure(rows, contrasts, out):
    if not r.plt:
        return
    fig, (left, right) = r.plt.subplots(1, 2, figsize=(6.75, 2.6), layout='constrained')
    arms = ['original', 'core', *CONTROLS]
    for i, arm in enumerate(arms):
        values = [x['target_gap_pp'] for x in rows if x['cohort'] == 'standard' and x['arm'] == arm
                  and x['budget_percent'] == (0. if arm == 'original' else 10.)]
        r.dots(left, -i, values, arm)
        left.annotate(f'{sum(v < 0 for v in values)}/{len(values)}', (0, -i), xycoords=('axes fraction', 'data'),
                      xytext=(2, 0), textcoords='offset points', va='center', fontsize=6.5, color=r.GRAY)
    r.rows_axis(left, [r.LABELS[arm] for arm in arms])
    r.corner(left, 'overshoot')
    left.set_xlim(left=-12)
    r.reference(left, 0, 'gold mean', vertical=True)
    left.set(xlabel='Apple accuracy minus gold (pp)', title='(a) Signed gap to retraining, 10% reset')
    random = 'core - random at equal retained accuracy'
    shown = [(r.LABELS[c], c, dict(rule='same count', comparison=f'core - {c}', metric='target_distance_pp')) for c in CONTROLS]
    shown += [('Random, equal utility', 'random', dict(rule='sorted', comparison=random, metric='distance_after_interpolating_accuracy_pp')),
              ('... distances interpolated', 'random', dict(rule='sorted', comparison=random, metric='interpolated_distance_pp')),
              ('... adjacent budgets', 'random', dict(rule='adjacent', comparison=random, metric='distance_after_interpolating_accuracy_pp'))]
    for i, (_, arm, wanted) in enumerate(shown):
        row = next(c for c in contrasts if c['cohort'] == 'standard' and c['budget_percent'] == 10.
                   and all(c[k] == v for k, v in wanted.items()))
        r.dots(right, -i, [float(x.split(':')[1]) for x in row['per_seed'].split()], arm)
    r.rows_axis(right, [name for name, _, _ in shown])
    r.reference(right, 0, 'equal', vertical=True)
    r.corner(right, 'own class closer')
    right.set(xlabel='Difference in distance to gold (pp)', title='(b) Own class minus control')
    r.save_figure(out / 'figure', fig)


if __name__ == '__main__':
    main()
