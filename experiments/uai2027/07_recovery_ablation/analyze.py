"""Experiment 07: which stage moves the deleted class and its siblings?

    python -m experiments.uai2027.07_recovery_ablation.analyze
"""

import numpy as np

from experiments.configs import uai2027 as plan
from experiments.uai2027 import report as r

STAGES = {'original': 'Original', 'after_reset': 'Reset', 'after_recalibration': 'BatchNorm', 'after_recovery': 'Recovery'}
KEYS = ('target_accuracy_pct', 'siblings_accuracy_pct', 'other_superclasses_accuracy_pct', 'retained_accuracy_pct', 'target_distance_pp')


def record_name(arm, stage):
    return {'original': 'original', 'after_recovery': arm}.get(stage, f'{arm}_{stage}')


def main():
    names = ['original', 'original_recalibrated', *(record_name(arm, stage) for arm in plan.STAGE_ARMS
                                                    for stage in STAGES if stage != 'original')]
    rows = r.campaign_rows(names)
    if not any(row['arm'].endswith('after_reset') for row in rows):
        raise r.MissingResults('the stage records come with the full mode')
    order = list(STAGES)
    pairs = [(record_name(arm, b), record_name(arm, a)) for arm in plan.STAGE_ARMS for a, b in zip(order, order[1:])]
    pairs.append(('original_recalibrated', 'original'))
    family = len(pairs) * len(plan.REQUESTS)
    contrasts = r.compare(rows, pairs, KEYS, label='follow-up', family=family)
    summary = r.summarize(rows, (*KEYS, 'closure', 'siblings_gap_pp'))
    out = r.folder('07')
    r.write_csv(out / 'seed_level.csv', rows)
    r.write_csv(out / 'summary.csv', summary)
    r.write_csv(out / 'contrasts.csv', contrasts)
    table = []
    for request in plan.REQUESTS:
        for arm in plan.STAGE_ARMS:
            changes = [r.find(contrasts, request=request, metric='siblings_accuracy_pct',
                              comparison=f'{record_name(arm, b)} - {record_name(arm, a)}') for a, b in zip(order, order[1:])]
            if all(changes):
                table.append([request, r.LABELS[arm], *(f"{r.number(c['mean'], 1, True)} {r.bounds(c, 1)}" for c in changes)])
        control = r.find(contrasts, request=request, metric='siblings_accuracy_pct', comparison='original_recalibrated - original')
        if control:
            table.append([request, 'None (original)', '--', f"{r.number(control['mean'], 1, True)} {r.bounds(control, 1)}", '--'])
    r.write_table(out / 'table.tex', ['Request', 'Mask (10%)', 'Reset - original', 'BatchNorm pass - reset', 'Recovery - BatchNorm pass'], table,
                  'Differences in sibling accuracy (pp) between stages, paired 95% t intervals over seeds. The BatchNorm pass '
                  '(one pass over retained data, weights frozen) and the recovery epoch both start from the same reset model, '
                  'so the last column is what updating the weights adds.')
    r.write_metadata('07', 'follow-up', {**plan.STATISTICS, 'family': f'{family} contrasts per metric (Bonferroni)',
                                         'recalibration': 'same record order, batch size and training mode as recovery; no gradients'})
    figure(rows, out)


def figure(rows, out):
    if not r.plt:
        return
    fig, axes = r.plt.subplots(2, len(plan.REQUESTS), figsize=(6.75, 3.2), layout='constrained', sharex=True, sharey='row')
    for column, request in enumerate(plan.REQUESTS):
        for ax, group in zip(axes[:, column], ('target', 'siblings')):
            pick = lambda name, key: [row[key] for row in rows if (row['request'], row['arm']) == (request, name)]
            for arm in plan.STAGE_ARMS:
                values = [pick(record_name(arm, stage), f'{group}_accuracy_pct') for stage in STAGES]
                if all(values):
                    ax.plot(range(len(STAGES)), [np.mean(v) for v in values], color=r.COLORS[arm], marker=r.MARKERS[arm],
                            markersize=4, linewidth=1.5, markeredgecolor='white', markeredgewidth=.6, label=r.LABELS[arm])
            control = pick('original_recalibrated', f'{group}_accuracy_pct')
            if control:
                ax.plot([2], [np.mean(control)], linestyle='none', marker='X', markersize=5, color=r.GRAY, label='No reset, BatchNorm only')
            gold = pick('original', f'{group}_gold_pct')
            if gold:
                r.reference(ax, float(np.mean(gold)), 'gold')
            ax.set_xticks(range(len(STAGES)), STAGES.values(), rotation=30, ha='right')
            ax.margins(y=.15)
        axes[0, column].set_title(f'Delete {request}')
    axes[0, 0].set_ylabel('Deleted class (%)')
    axes[1, 0].set_ylabel('Siblings (%)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncols=4)
    r.save_figure(out / 'figure', fig)


if __name__ == '__main__':
    main()
