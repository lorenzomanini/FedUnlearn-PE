"""Experiment 03: a diagonal score that differs from the own-class score only in the ranking.

    python -m experiments.uai2027.03_matched_diagonal.analyze

Without campaign results it still writes the off-diagonal share of the saved projected matrices.
"""

import numpy as np

from experiments.configs import uai2027 as plan
from experiments.uai2027 import report as r

ARMS = plan.EXPERIMENT_ARMS['03']
PAIRS = [('core', 'diagonal'), ('core', 'ablation'), ('diagonal', 'random')]
APPLE_PAIRS = [('core', 'diagonal_global'), ('core', 'diagonal_unmatched'), ('diagonal', 'diagonal_global')]
KEYS = ('target_distance_pp', 'closure', 'retained_accuracy_pct', 'siblings_gap_pp')


def saved_matrices():
    """Off-diagonal share of tr(B^2) in the November rank-20 matrices, one row per class and seed."""
    rows = []
    for seed in plan.SEEDS:
        run = plan.saved_run(seed)
        if run is None:
            continue
        stored = r.read(run / 'score_diagnostics.json')
        evals, target = np.array(stored['evals_H'], float), np.array(stored['projected_target'], float)
        matrices = {'apple': target / np.sqrt(np.outer(evals, evals)),
                    'orange': np.array(stored['diagnostics']['control']['whitened_target'], float),
                    'pickup_truck': np.array(stored['diagnostics']['cross_control']['whitened_target'], float)}
        rows += [{'seed': seed, 'scored_class': name, 'trace_B2': float((B ** 2).sum()),
                  'offdiagonal_share_pct': 100 * float(1 - (np.diag(B) ** 2).sum() / (B ** 2).sum())}
                 for name, B in matrices.items()]
    return rows


def main():
    out, saved = r.folder('03'), saved_matrices()
    if saved:
        r.write_csv(out / 'saved_offdiagonal_share.csv', saved)
        r.write_csv(out / 'saved_offdiagonal_summary.csv',
                    r.summarize_plain(saved, ('trace_B2', 'offdiagonal_share_pct'), ('scored_class',)))
    rows = r.campaign_rows(ARMS)
    masks = r.mask_rows(ARMS)
    draws = [{'seed': seed, 'labels_per_record': d['labels_per_record'], 'comparison': name, 'overlap_pct': 100 * value}
             for _, seed, record in r.unit_records('label_draws', ('apple',), required=False) for d in record['draws']
             for name in ('overlap_with_exact', 'overlap_between_replicates') for value in d[name]]
    summary = r.summarize(rows, ('target_accuracy_pct', *KEYS, 'loss_auc', 'disagreement_target_pct'))
    family = len(PAIRS) * len(plan.REQUESTS) + len(APPLE_PAIRS)
    contrasts = (r.compare(rows, PAIRS, KEYS, label='follow-up', family=family)
                 + r.compare(rows, APPLE_PAIRS, KEYS, label='follow-up', family=family, requests=('apple',)))
    r.write_csv(out / 'seed_level.csv', rows)
    r.write_csv(out / 'summary.csv', summary)
    r.write_csv(out / 'contrasts.csv', contrasts)
    r.write_csv(out / 'masks.csv', masks)
    if draws:
        r.write_csv(out / 'label_draws.csv', draws)
    share = [{'request': q, 'seed': s, 'offdiagonal_share_pct': 100 * x['offdiagonal_share_of_trace_B2'],
              'diagonal_undefined_count': x['diagonal_undefined_count']} for q, s, x in r.unit_records('masks')]
    r.write_csv(out / 'offdiagonal_share.csv', share)
    overlap = r.summarize_plain(masks, ('overlap_with_core_pct', 'overlap_by_chance_pct'), ('request', 'arm'))
    r.write_table(out / 'table.tex', ['Request', 'Reset (10%)', 'Overlap % (chance)', 'Distance pp', 'Own minus this, pp', 'Retained %', 'Siblings pp'],
                  [[request, r.LABELS[arm],
                    f"{r.number(o['overlap_with_core_pct_mean'], 1)} ({r.number(o['overlap_by_chance_pct_mean'], 1)})",
                    r.number(x['target_distance_pp_mean'], 1),
                    '--' if c is None else f"{r.number(c['mean'], 1, True)} {r.bounds(c, 1)}",
                    r.number(x['retained_accuracy_pct_mean'], 1), r.number(x['siblings_gap_pp_mean'], 1, True)]
                   for request in plan.REQUESTS for arm in ARMS
                   for x, o in [(r.find(summary, request=request, arm=arm), r.find(overlap, request=request, arm=arm))] if x and o
                   for c in [r.find(contrasts, request=request, comparison=f'core - {arm}', metric='target_distance_pp')]],
                  'Distance: mean per-seed |arm - gold mean| on the deleted class. Contrast: paired over seeds, 95% t interval; negative favours the own-class score.')
    r.write_metadata('03', 'follow-up', {
        **plan.STATISTICS, 'family': f'{family} contrasts per metric (Bonferroni)',
        'matched': 'same 2,048 pool, 500 target records, layer counts, reset values, recovery order and buffers',
        'estimators': 'matched diagonal: exact expectation over predicted labels; unmatched: one sampled label per record on all 50,000'})
    figure(contrasts, draws, out)


def figure(contrasts, draws, out):
    if not r.plt:
        return
    fig, axes = r.plt.subplots(1, 3, figsize=(6.75, 2.0), layout='constrained')
    for name, color, text in (('overlap_with_exact', r.COLORS['core'], 'with the exact diagonal'),
                              ('overlap_between_replicates', r.GRAY, 'between two replicates')):
        labels = sorted({d['labels_per_record'] for d in draws if d['comparison'] == name})
        values = [[d['overlap_pct'] for d in draws if (d['comparison'], d['labels_per_record']) == (name, k)] for k in labels]
        if values:
            axes[0].fill_between(labels, [min(v) for v in values], [max(v) for v in values], color=color, alpha=.12, linewidth=0)
            axes[0].plot(labels, [np.mean(v) for v in values], color=color, linewidth=1.5, marker='o', markersize=4, label=text)
    if draws:
        axes[0].set_xscale('log', base=2)
        axes[0].set_xticks(labels, labels)
        axes[0].minorticks_off()
        axes[0].legend(loc='lower right')
    axes[0].set(xlabel='Sampled labels per record', ylabel='Mask overlap (%)', title='(a) Label draws, apple')
    for ax, (first, second), title in zip(axes[1:], PAIRS, ('(b) Own class minus diagonal', '(c) Own class minus ablation')):
        r.forest(ax, list(plan.REQUESTS), [r.find(contrasts, request=q, comparison=f'{first} - {second}', metric='target_distance_pp')
                                          for q in plan.REQUESTS], second)
        r.reference(ax, 0, 'equal', vertical=True)
        r.corner(ax, 'own class closer')
        ax.set(xlabel='Difference in distance to gold (pp)', title=title)
    r.save_figure(out / 'figure', fig)


if __name__ == '__main__':
    main()
