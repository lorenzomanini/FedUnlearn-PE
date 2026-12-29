"""Experiment 08: do the solver, the curvature pool or the random draw change the conclusion?

    python -m experiments.uai2027.08_numerical_stability.analyze

Without campaign results it still compares the saved rank-20 and rank-80 spectra and masks.
"""

import numpy as np

from experiments.configs import uai2027 as plan
from experiments.uai2027 import report as r

KEYS = ('target_distance_pp', 'closure', 'retained_accuracy_pct', 'siblings_gap_pp')
SOLVES = {'core_leading_rank': 'Leading 20 of rank 80', 'core_redrawn_pool': 'Redrawn 2,048 records'}


def saved_comparison():
    """Ritz values, residuals and 10% masks of the November rank-20 and rank-80 solves."""
    rows = []
    for seed in plan.SEEDS:
        run = plan.saved_run(seed)
        controls = run and r.read(run.parent / 'controls' / 'results.json')
        if not controls or '80' not in controls['scoring']:
            continue
        base, wide = r.read(run / 'score_diagnostics.json'), controls['scoring']['80']
        low, high = np.array(base['evals_H'], float), np.array(wide['evals_H'], float)
        k, bits = len(low), {}
        for name, file in (('core_10', run), ('swap_10', run), ('rank_80_core_10', run.parent / 'controls'),
                           ('rank_80_swap_10', run.parent / 'controls')):
            with np.load(file / 'masks.npz') as stored:
                bits[name] = np.unpackbits(stored[name], count=int(stored['parameter_numels'].sum())).astype(bool)
        share = lambda a, b: 100 * float((bits[a] & bits[b]).sum() / bits[a].sum())
        rows.append({'seed': seed, 'max_relative_change_of_leading_ritz_values_pct': 100 * float(np.abs(high[:k] / low - 1).max()),
                     'relative_gap_after_last_kept_pct': 100 * float(1 - high[k] / high[k - 1]),
                     'block_products_rank20': base['diagnostics']['subspace']['operator_calls'],
                     'block_products_rank80': wide['diagnostics']['subspace']['operator_calls'],
                     'all_residuals_below_tolerance_rank20': base['diagnostics']['subspace']['converged'],
                     'max_residual_rank20': max(base['diagnostics']['retained_eigenpair_relative_residuals']),
                     'max_residual_leading20_of_rank80': max(wide['diagnostics']['retained_eigenpair_relative_residuals'][:k]),
                     'own_mask_overlap_rank20_vs_rank80_pct': share('core_10', 'rank_80_core_10'),
                     'own_vs_sibling_overlap_rank20_pct': share('core_10', 'swap_10'),
                     'own_vs_sibling_overlap_rank80_pct': share('rank_80_core_10', 'rank_80_swap_10')})
    return rows


def mask_noise(rows):
    """Spread over random masks inside a seed against the spread over seeds, per budget."""
    out = []
    for budget in plan.CONFIG['repeat_budgets']:
        for key in ('target_accuracy_pct', 'closure', 'retained_accuracy_pct', 'target_distance_pp'):
            groups = {}
            for row in rows:
                if row['budget_percent'] == budget and row[key] is not None:
                    groups.setdefault(row['seed'], []).append(row[key])
            groups = [v for v in groups.values() if len(v) > 1]
            if len(groups) > 1:
                within = float(np.mean([np.var(v, ddof=1) for v in groups]))
                out.append({'budget_percent': budget, 'metric': key, 'seeds': len(groups), 'draws_per_seed': len(groups[0]),
                            'sd_between_masks_within_seed': within ** .5,
                            'sd_between_seeds_of_one_mask': float(np.mean([np.std([g[i] for g in groups], ddof=1)
                                                                           for i in range(min(map(len, groups)))])),
                            'range_within_seed_mean': float(np.mean([max(v) - min(v) for v in groups]))})
    return out


def matched(own_rows, sweeps):
    """Own class minus random at equal retained accuracy, with one mask or the mean of all masks per budget."""
    out = []
    for own in own_rows:
        points = [row for row in sweeps if row['seed'] == own['seed']]
        for masks in ('one mask', 'mean of masks'):
            sweep = []
            for budget in plan.CONFIG['sweep_budgets']:
                same = [p for p in points if p['budget_percent'] == budget and (masks != 'one mask' or p['draw'] == 0)]
                if same:
                    sweep.append({k: float(np.mean([p[k] for p in same])) for k in (
                        'budget_percent', 'retained_accuracy_pct', 'target_accuracy_pct', 'closure', 'target_distance_pp')
                        if all(p[k] is not None for p in same)})
            point = r.crossing(own, sweep, 'sorted') if len(sweep) > 1 else None
            if point:
                out.append({'seed': own['seed'], 'masks': masks, 'matched_random_budget_percent': point['budget_percent'],
                            'closure': own['closure'] - point['closure'] if 'closure' in point else None,
                            'distance_after_interpolating_accuracy_pp':
                                own['target_distance_pp'] - abs(point['target_accuracy_pct'] - own['target_gold_pct'])})
    return out


def main():
    out, saved = r.folder('08'), saved_comparison()
    if saved:
        r.write_csv(out / 'saved_rank_comparison.csv', saved)
        r.write_csv(out / 'saved_rank_summary.csv', r.summarize_plain(
            [{'cohort': 'standard', **row} for row in saved], [k for k in saved[0] if k != 'seed'], ('cohort',)))
    solves = [{'request': request, 'seed': seed, 'solve': name, **{k: v for k, v in record.items() if isinstance(v, float)},
               'max_principal_angle_degrees': max(record['principal_angle_degrees']),
               'max_ritz_change_pct': 100 * max(map(abs, record['ritz_relative_change'])),
               'score_correlation': record['score_agreement']['log_score_correlation']}
              for name in ('stability_rank', 'stability_pool') for request, seed, record in r.unit_records(name, ('apple',), required=False)]
    if not solves:
        raise r.MissingResults('solver and mask repeats come with the full mode; saved-spectrum comparison written')
    draws = {'random': (10., 0), **{plan.repeat_name(*pair): pair for pair in plan.random_repeats()}}
    rows = r.campaign_rows(('core', *SOLVES, *draws), ('apple',))
    sweeps = [{**row, 'budget_percent': draws[row['arm']][0], 'draw': draws[row['arm']][1]} for row in rows if row['arm'] in draws]
    noise, points = mask_noise(sweeps), matched([row for row in rows if row['arm'] == 'core'], sweeps)
    contrasts = r.compare(rows, [(name, 'core') for name in SOLVES], KEYS, label='follow-up', family=len(SOLVES), requests=('apple',))
    for masks in ('one mask', 'mean of masks'):
        for key in ('closure', 'distance_after_interpolating_accuracy_pp'):
            difference = {p['seed']: p[key] for p in points if p['masks'] == masks and p[key] is not None}
            if len(difference) > 1:
                contrasts.append(r.contrast(difference, request='apple', metric=key, family=1, label='follow-up (rerun, not the planned primary)',
                                            comparison=f'core - random at equal retained accuracy, {masks}'))
    r.write_csv(out / 'solves.csv', solves)
    r.write_csv(out / 'seed_level.csv', rows)
    r.write_csv(out / 'summary.csv', r.summarize_plain(solves, [k for k in solves[0] if k not in ('request', 'seed', 'solve')], ('solve',)))
    r.write_csv(out / 'contrasts.csv', contrasts)
    r.write_csv(out / 'matched_utility.csv', points)
    if noise:
        r.write_csv(out / 'random_mask_noise.csv', noise)
    pick = lambda solve, key: r.interval([s[key] for s in solves if s['solve'] == solve])
    r.write_table(out / 'table.tex', ['Recomputed basis', 'Own-mask overlap %', 'Largest angle, deg', 'Score corr.', 'Own/sibling overlap %', 'Distance change pp'],
                  [[label, r.number(100 * pick(solve, 'core_mask_overlap')['mean'], 1), r.number(pick(solve, 'max_principal_angle_degrees')['mean'], 1),
                    r.number(pick(solve, 'score_correlation')['mean'], 3), r.number(100 * pick(solve, 'core_sibling_overlap')['mean'], 1),
                    '--' if c is None else f"{r.number(c['mean'], 1, True)} {r.bounds(c, 1)}"]
                   for (arm, label), solve in zip(SOLVES.items(), ('stability_rank', 'stability_pool'))
                   for c in [r.find(contrasts, comparison=f'{arm} - core', metric='target_distance_pp')] if any(s['solve'] == solve for s in solves)],
                  'Apple, 10% reset. Overlap with the campaign mask from the original rank-20 basis; means over seeds.')
    r.write_metadata('08', 'follow-up', {**plan.STATISTICS, 'matched_utility': 'sorted interpolation, as in the planned primary, on the regenerated originals',
                                         'mask_noise': 'SD over random masks inside a seed (pooled variance) against SD over seeds'})
    figure(solves, noise, out)


def figure(solves, noise, out):
    if not r.plt:
        return
    fig, (left, right) = r.plt.subplots(1, 2, figsize=(6.75, 1.9), layout='constrained')
    entries = [(f'{label}:\n{text}', [100 * s[key] for s in solves if s['solve'] == solve], arm)
               for label, solve in (('Leading 20 of rank 80', 'stability_rank'), ('Redrawn pool', 'stability_pool'))
               for key, text, arm in (('core_mask_overlap', 'same mask as before', 'core'), ('core_sibling_overlap', 'own against sibling', 'sibling'))]
    entries = [e for e in entries if e[1]]
    for i, (_, values, arm) in enumerate(entries):
        r.dots(left, -i, values, arm)
    r.rows_axis(left, [name for name, _, _ in entries], header=False)
    left.set(xlabel='Overlap of 10% masks (%)', title='(a) Recomputed basis')
    chosen = [n for n in noise if n['metric'] == 'target_accuracy_pct']
    for key, name, color, marker in (('sd_between_masks_within_seed', 'masks, same seed', r.COLORS['random'], 's'),
                                     ('sd_between_seeds_of_one_mask', 'seeds', r.GRAY, 'o')):
        right.plot([n['budget_percent'] for n in chosen], [n[key] for n in chosen], color=color, marker=marker, markersize=4,
                   linewidth=1.5, label=name)
    right.set(xlabel='Random reset budget (%)', ylabel='SD of target accuracy (pp)', title='(b) Mask noise and seed noise', ylim=(0, None))
    right.legend()
    r.save_figure(out / 'figure', fig)


if __name__ == '__main__':
    main()
