"""Experiment 01: what a fixed 10% reset leaves of the scored subspace.

    python -m experiments.uai2027.01_frozen_mask_replay.analyze
"""

import numpy as np

from experiments.configs import uai2027 as plan
from experiments.uai2027 import report as r

ARMS = plan.EXPERIMENT_ARMS['04']
KEYS = ('own_score_mass_pct', 'leverage_reset_pct', 'sigma_min', 'condition_number', 'min_eigenvalue')


def line(request, seed, arm, draw, record):
    """One mask. Score mass, recoverability (rank) and conditioning stay in separate columns."""
    return {'request': request, 'seed': seed, 'arm': arm, 'draw': draw, 'basis_rank': record['rank'],
            'own_score_mass_pct': 100 * record['own_score_mass'],
            'leverage_reset_pct': 100 * record['reset_leverage_fraction'],
            'sigma_min': record['sigma_min'], 'sigma_max': record['sigma_max'],
            'condition_number': record['condition_number'],
            'min_eigenvalue': record['min_eigenvalue_direct_gram'],
            'min_eigenvalue_by_subtraction': record['min_eigenvalue_subtraction'],
            'orthonormality_error': record['orthonormality_error'],
            **{f'rank_at_{t}': rank for t, rank in record['rank_at_tolerance'].items()}}


def main():
    rows, kept = [], []
    solved = [(request, seed, record['replay'], []) for request, seed, record
              in r.unit_records('stability_rank', ('apple',), required=False) if 'replay' in record]
    for request, seed, arms, draws in [(a, b, c['arms'], c['random_draws']) for a, b, c in r.unit_records('replay')] + solved:
        for arm, draw, record in [(arm, 0, v) for arm, v in arms.items()] + [('random', i + 1, v) for i, v in enumerate(draws)]:
            rows.append(line(request, seed, arm, draw, record))
            for tolerance, observers in record.get('kept_information_fraction', {}).items():
                kept += [{'request': request, 'seed': seed, 'arm': arm, 'draw': draw, 'basis_rank': record['rank'],
                          'tolerance': tolerance, 'lost_dimensions': record['rank'] - record['rank_at_tolerance'][tolerance],
                          'observer': name, 'kept_information_fraction': value} for name, value in observers.items()]
    rank = min(row['basis_rank'] for row in rows)
    main_rows = [row for row in rows if row['basis_rank'] == rank]
    # Random is averaged over its draws inside each seed before any comparison.
    by_seed = [row for row in main_rows if row['arm'] != 'random']
    for request, seed in dict.fromkeys((row['request'], row['seed']) for row in main_rows):
        draws = [row for row in main_rows if (row['request'], row['seed'], row['arm']) == (request, seed, 'random')]
        by_seed.append({**draws[0], 'draw': 'mean', **{k: float(np.mean([d[k] for d in draws])) for k in KEYS}})
        own = r.find(main_rows, request=request, seed=seed, arm='core')
        own['random_draws_with_smaller_sigma_min_pct'] = 100 * float(np.mean([d['sigma_min'] < own['sigma_min'] for d in draws]))
    summary = r.summarize_plain(by_seed, KEYS, ('request', 'arm'))
    tolerances = [k for k in rows[0] if k.startswith('rank_at_')]
    for entry in summary:
        members = [row for row in main_rows if (row['request'], row['arm']) == (entry['request'], entry['arm'])]
        entry.update({f'masks_with_full_{t}': f"{sum(m[t] == rank for m in members)}/{len(members)}" for t in tolerances})
        entry['smallest_sigma_min'] = min(m['sigma_min'] for m in members)
    pairs = [('core', arm) for arm in ARMS[1:]]
    contrasts = r.compare(by_seed, pairs, ('sigma_min', 'own_score_mass_pct'), label='follow-up',
                          family=len(pairs) * len(plan.REQUESTS))
    out = r.folder('01')
    r.write_csv(out / 'seed_level.csv', rows)
    r.write_csv(out / 'summary.csv', summary)
    r.write_csv(out / 'contrasts.csv', contrasts)
    if kept:
        r.write_csv(out / 'kept_information.csv', kept)
    strict = tolerances[-1]
    r.write_table(out / 'table.tex', ['Request', 'Reset (10%)', 'Score mass %', 'Leverage %', r'$\sigma_{\min}$', 'Condition', 'Full rank'],
                  [None if entry is None else [entry['request'], r.LABELS[entry['arm']], r.number(entry['own_score_mass_pct_mean'], 1),
                                               r.number(entry['leverage_reset_pct_mean'], 1), r.number(entry['sigma_min_mean'], 3),
                                               r.number(entry['condition_number_mean'], 2), entry[f'masks_with_full_{strict}']]
                   for request in plan.REQUESTS for entry in [
                       x for arm in ARMS for x in [r.find(summary, request=request, arm=arm)] if x] + [None]][:-1],
                  f'Fixed basis (rank {rank}) and fixed mask, before recovery. Full rank: singular values above {strict[8:]}. '
                  'With full rank the kept rows determine the whole displacement (Prop. 6), whatever the score mass.')
    r.write_metadata('01', 'follow-up', {
        'unit': plan.STATISTICS['unit'], 'random': 'mean of 1 + 20 quota-matched draws inside each seed',
        'family': '4 controls x 4 requests = 16 per metric (Bonferroni)', 'tolerances': plan.CONFIG['rank_tolerances'],
        'numerics': 'float64; singular values from a chunked QR of the kept rows, Gram computed directly and by subtraction'},
        rank_deficient_masks=len({(k['request'], k['seed'], k['arm'], k['draw'], k['tolerance']) for k in kept}))
    figure(by_seed, out)


def figure(rows, out):
    if not r.plt:
        return
    fig, axes = r.plt.subplots(1, len(plan.REQUESTS), figsize=(6.75, 2.1), layout='constrained', sharex=True, sharey=True)
    for ax, request in zip(axes, plan.REQUESTS):
        for arm in ARMS:
            points = [(row['own_score_mass_pct'], row['sigma_min']) for row in rows if (row['request'], row['arm']) == (request, arm)]
            if points:
                ax.scatter(*zip(*points), s=16, marker=r.MARKERS[arm], color=r.COLORS.get(arm, r.GRAY), alpha=.75,
                           edgecolors='white', linewidths=.4, label=r.LABELS[arm])
        ax.set(title=f'Delete {request}', xlim=(0, 100), ylim=(-.05, 1.02))
        ax.axhline(0, color=r.GRAY, linewidth=1, dashes=(6, 4))
    axes[0].annotate('0: a direction is lost', (2, 0), xytext=(0, 3), textcoords='offset points', fontsize=6.5, color=r.GRAY)
    axes[0].set_ylabel('Smallest singular value\nof the kept rows')
    fig.supxlabel('Own-class score mass reset (%)', fontsize=7.5, color='#444444')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncols=len(ARMS))
    r.save_figure(out / 'figure', fig)


if __name__ == '__main__':
    main()
