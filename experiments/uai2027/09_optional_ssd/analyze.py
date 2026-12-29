"""Experiment 09, optional: Selective Synaptic Dampening as published, next to the reset arms.

    python -m experiments.uai2027.09_optional_ssd.analyze

Needed only for a claim about practical performance. The alpha sweep is shown whole: choosing one
value on these test curves would favour SSD.
"""

from experiments.configs import uai2027 as plan
from experiments.uai2027 import report as r

KEYS = ('target_accuracy_pct', 'target_distance_pp', 'closure', 'retained_accuracy_pct', 'siblings_gap_pp', 'loss_auc')


def main():
    ssd = {f'ssd_{alpha:g}': alpha for alpha in plan.CONFIG['ssd_alphas']}
    rows = r.campaign_rows(('original', 'core', 'core_8', 'core_15', 'random', *ssd))
    if not any(row['arm'] in ssd for row in rows):
        raise r.MissingResults('SSD runs only in the optional mode')
    summary, out = r.summarize(rows, KEYS), r.folder('09')
    seconds = [record['importance_seconds'] for _, _, record in r.unit_records(next(iter(ssd)))]
    costs = [{'method': 'ssd', 'mean_seconds_per_request': r.interval(seconds)['mean'],
              'includes': 'importance on all records and on the deleted class; no recovery'}]
    basis = [record for seed in plan.SEEDS for record in [r.read(plan.seed_dir(plan.RESULTS, seed) / 'basis.json')] if record]
    recovery = [record['recovery_seconds'] for _, _, record in r.unit_records('core')]
    costs.append({'method': 'own-class score', 'mean_seconds_per_request':
                  r.interval([b['timings']['subspace_seconds'] + b['timings']['target_request_seconds'] for b in basis])['mean']
                  + r.interval(recovery)['mean'], 'includes': 'rank-20 basis, target products, reset and one recovery epoch'})
    r.write_csv(out / 'seed_level.csv', rows)
    r.write_csv(out / 'summary.csv', summary)
    r.write_csv(out / 'costs.csv', costs)
    r.write_table(out / 'table.tex', ['Request', 'Method', 'Target %', 'Distance pp', 'Retained %', 'Siblings pp', 'Loss AUC'],
                  [[x['request'], f"SSD, alpha {ssd[x['arm']]:g}" if x['arm'] in ssd else r.LABELS.get(x['arm'], x['arm'].replace('core_', 'Own class, ') + '%'),
                    *(r.number(x[f'{k}_mean'], d, s) for k, d, s in (('target_accuracy_pct', 1, 0), ('target_distance_pp', 1, 0),
                                                                    ('retained_accuracy_pct', 1, 0), ('siblings_gap_pp', 1, 1), ('loss_auc', 3, 0)))]
                   for x in summary], 'Means over seeds. SSD uses its own importance, dampening and no recovery epoch.')
    r.write_metadata('09', 'follow-up, optional', {**plan.STATISTICS, 'ssd': 'alpha sweep at lambda 1, batch size 64, as in the published code'})
    if r.plt:
        fig, axes = r.plt.subplots(1, len(plan.REQUESTS), figsize=(6.75, 2.1), layout='constrained', sharey=True)
        for ax, request in zip(axes, plan.REQUESTS):
            pick = lambda names: [e for name in names for e in [r.find(summary, request=request, arm=name)] if e]
            for names, label, color, marker in ((ssd, 'SSD, alpha sweep', r.GRAY, 'v'), (('core_8', 'core', 'core_15'), 'Own-class reset', r.COLORS['core'], 'o'),
                                                (('random',), 'Random reset', r.COLORS['random'], 's')):
                points = pick(names)
                ax.plot([p['retained_accuracy_pct_mean'] for p in points], [p['target_distance_pp_mean'] for p in points],
                        color=color, marker=marker, markersize=4, linewidth=1, label=label)
            ax.set_title(f'Delete {request}')
        axes[0].set(ylabel='Distance to gold (pp)', ylim=(0, None))
        fig.supxlabel('Retained test accuracy (%)', fontsize=7.5, color='#444444')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncols=3)
        r.save_figure(out / 'figure', fig)


if __name__ == '__main__':
    main()
