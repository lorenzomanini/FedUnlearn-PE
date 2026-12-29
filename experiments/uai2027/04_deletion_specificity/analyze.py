"""Experiment 04: does own-class scoring matter when the class that is really deleted changes?

    python -m experiments.uai2027.04_deletion_specificity.analyze
"""

import numpy as np

from experiments.configs import uai2027 as plan
from experiments.uai2027 import report as r

ARMS = plan.EXPERIMENT_ARMS['04']
CONTROLS = ARMS[1:]
KEYS = ('target_distance_pp', 'closure', 'retained_accuracy_pct', 'siblings_gap_pp', 'disagreement_target_pct')
MARGIN = plan.STATISTICS['equivalence']['margin_pp']


def main():
    rows, masks = r.campaign_rows(('original', *ARMS)), r.mask_rows(ARMS)
    summary = r.summarize(rows, ('target_accuracy_pct', 'target_gold_pct', 'target_gap_pp', *KEYS, 'closure_denominator_pp',
                                 'retained_gap_pp', 'retained_change_pp', 'siblings_change_pp', 'retained_class_distance_pp',
                                 'retained_class_worst_pp', 'loss_auc', 'gold_loss_auc'))
    planned = r.holm(r.compare(rows, [('core', 'sibling')], ('target_distance_pp',), requests=plan.NEW_REQUESTS,
                               label='follow-up, main contrast', family=len(plan.NEW_REQUESTS)))
    for row in planned:  # TOST at 5%: the 90% interval inside the declared margin
        row['equivalent_within_5pp'] = -MARGIN < row['ci90_low'] and row['ci90_high'] < MARGIN
    family = len(CONTROLS) * len(plan.REQUESTS)
    others = [row for row in r.compare(rows, [('core', arm) for arm in CONTROLS], KEYS, label='follow-up, descriptive', family=family)
              if not (row['metric'] == 'target_distance_pp' and row['comparison'] == 'core - sibling' and row['request'] in plan.NEW_REQUESTS)]
    contrasts = planned + others
    between = []
    for metric in KEYS:
        for control in CONTROLS:
            means = {q: c['mean'] for q in plan.NEW_REQUESTS
                     for c in [r.find(contrasts, request=q, comparison=f'core - {control}', metric=metric)] if c}
            if means:
                between.append({'metric': metric, 'comparison': f'core - {control}', 'requests': len(means),
                                'mean_of_request_means': float(np.mean(list(means.values()))),
                                'smallest': min(means.values()), 'largest': max(means.values()),
                                'per_request': ' '.join(f'{q}:{v:+.4g}' for q, v in means.items()),
                                'note': 'requests are the unit here (n = 3); seeds are never pooled across them'})
    out = r.folder('04')
    r.write_csv(out / 'seed_level.csv', rows)
    r.write_csv(out / 'summary.csv', summary)
    r.write_csv(out / 'contrasts.csv', contrasts)
    r.write_csv(out / 'between_requests.csv', between)
    r.write_csv(out / 'masks.csv', masks)
    overlap = r.summarize_plain(masks, ('overlap_with_core_pct', 'overlap_by_chance_pct'), ('request', 'arm'))
    table = []
    for request in (*plan.NEW_REQUESTS, 'apple'):
        own, sibling = (r.find(summary, request=request, arm=arm) for arm in ('core', 'sibling'))
        contrast = r.find(contrasts, request=request, comparison='core - sibling', metric='target_distance_pp')
        if own and sibling and contrast:
            shared = r.find(overlap, request=request, arm='sibling')
            table.append([f"{request} ({plan.REQUESTS[request]['members'][plan.REQUESTS[request]['sibling']]})",
                          r.number(own['target_distance_pp_mean'], 1), r.number(sibling['target_distance_pp_mean'], 1),
                          f"{r.number(contrast['mean'], 1, True)} {r.bounds(contrast, 1)}", r.number(contrast.get('p_holm'), 3),
                          f"{r.number(shared['overlap_with_core_pct_mean'], 0)} ({r.number(shared['overlap_by_chance_pct_mean'], 0)})",
                          f"{own['overshoots']}/{own['n']}", r.number(own['retained_change_pp_mean'], 1, True),
                          r.number(own['siblings_gap_pp_mean'], 1, True)])
    r.write_table(out / 'table.tex', ['Deleted (sibling)', 'Own pp', 'Sibling pp', 'Difference pp', 'Holm p', 'Overlap % (chance)',
                                      'Overshoots', 'Retained change pp', 'Sibling gap pp'], table,
                  'Distances to gold on the deleted class, 10% reset, core layer counts. Paired 95% t intervals over seeds; '
                  'Holm over the three new requests. Apple is the original request and is not part of that family.')
    r.write_metadata('04', 'follow-up', {**plan.STATISTICS, 'descriptive_family': f'{family} contrasts per metric (Bonferroni)'},
                     class_draw=plan.CLASS_DRAW, requests=plan.REQUESTS)
    figure(contrasts, out)


def figure(contrasts, out):
    if not r.plt:
        return
    fig, axes = r.plt.subplots(1, len(CONTROLS), figsize=(6.75, 1.9), layout='constrained', sharex=True)
    requests = (*plan.NEW_REQUESTS, 'apple')
    for ax, control in zip(axes, CONTROLS):
        r.forest(ax, requests if ax is axes[0] else [''] * len(requests), [
            r.find(contrasts, request=q, comparison=f'core - {control}', metric='target_distance_pp') for q in requests], control)
        ax.axvspan(-MARGIN, MARGIN, color=r.GRAY, alpha=.08, linewidth=0)
        ax.axvline(0, color=r.GRAY, linewidth=1, dashes=(6, 4), zorder=1)
        r.corner(ax, 'own closer')
        ax.set_title(f'Own minus {r.LABELS[control].lower()}')
    fig.supxlabel(f'Difference in distance to gold (pp); shaded: declared margin of {MARGIN:g} pp', fontsize=7.5, color='#444444')
    r.save_figure(out / 'figure', fig)


if __name__ == '__main__':
    main()
