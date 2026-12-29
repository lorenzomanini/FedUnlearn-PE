"""Experiment 06: are swap masks alike only because they inherit the deleted class's layer counts?

    python -m experiments.uai2027.06_global_vs_quota.analyze
"""

from experiments.configs import uai2027 as plan
from experiments.uai2027 import report as r

SCORES = ('sibling', 'unrelated', 'leverage')
ARMS = plan.EXPERIMENT_ARMS['06']
KEYS = ('target_distance_pp', 'closure', 'retained_accuracy_pct', 'siblings_gap_pp')


def main():
    rows, masks = r.campaign_rows(ARMS), r.mask_rows(ARMS)
    summary = r.summarize(rows, ('target_accuracy_pct', *KEYS))
    pairs = [(f'{score}_global', score) for score in SCORES] + [('core', f'{score}_global') for score in SCORES]
    family = len(pairs) * len(plan.REQUESTS)
    contrasts = r.compare(rows, pairs, KEYS, label='follow-up', family=family)
    stages = [k for k in dict.fromkeys(k for m in masks for k in m) if k.startswith('share_')]
    masks = [{**{stage: 0. for stage in stages}, **m} for m in masks]  # a stage without resets has share 0
    allocation = r.summarize_plain(masks, ('overlap_with_core_pct', 'overlap_by_chance_pct', *stages), ('request', 'arm'))
    out = r.folder('06')
    r.write_csv(out / 'seed_level.csv', rows)
    r.write_csv(out / 'summary.csv', summary)
    r.write_csv(out / 'contrasts.csv', contrasts)
    r.write_csv(out / 'masks.csv', masks)
    r.write_csv(out / 'allocation_summary.csv', allocation)
    r.write_table(out / 'table.tex', ['Request', 'Score', 'Overlap % quota', 'Overlap % global', 'Distance quota', 'Distance global', 'Global minus quota, pp'],
                  [[request, r.LABELS[score], *(r.number(r.find(allocation, request=request, arm=a)['overlap_with_core_pct_mean'], 1) for a in (score, f'{score}_global')),
                    *(r.number(r.find(summary, request=request, arm=a)['target_distance_pp_mean'], 1) for a in (score, f'{score}_global')),
                    f"{r.number(c['mean'], 1, True)} {r.bounds(c, 1)}"]
                   for request in plan.REQUESTS for score in SCORES
                   for c in [r.find(contrasts, request=request, comparison=f'{score}_global - {score}', metric='target_distance_pp')] if c],
                  'Overlap with the own-class mask. Quota: core layer counts. Global: the score picks its own top 10%.')
    r.write_metadata('06', 'follow-up', {**plan.STATISTICS, 'family': f'{family} contrasts per metric (Bonferroni)'})
    figure(masks, allocation, stages, out)


def figure(masks, allocation, stages, out):
    if not r.plt:
        return
    fig, (left, right) = r.plt.subplots(1, 2, figsize=(6.75, 2.5), layout='constrained')
    names, position = [], 0
    for request in plan.REQUESTS:
        for score in SCORES:
            quota, free = (r.find(allocation, request=request, arm=a) for a in (score, f'{score}_global'))
            if quota and free:
                low, high = free['overlap_with_core_pct_mean'], quota['overlap_with_core_pct_mean']
                left.plot([low, high], [-position] * 2, color='#c2c2c2', linewidth=1.5, zorder=1)
                left.scatter([high], [-position], s=22, color=r.GRAY, zorder=3, label='own-class layer counts' if not position else None)
                left.scatter([low], [-position], s=22, color='white', edgecolors=r.GRAY, linewidths=1.4, zorder=3, label="score's own top 10%" if not position else None)
                left.scatter([quota['overlap_by_chance_pct_mean']], [-position], s=20, color=r.GRAY, marker='|', label='chance' if not position else None)
                names.append(f'{request}: {r.LABELS[score].lower()}')
                position += 1
    r.rows_axis(left, names, header=False)
    left.set(xlabel='Overlap with the own-class mask (%)', title='(a) Mask overlap', xlim=(0, 102))
    fig.legend(*left.get_legend_handles_labels(), loc='outside upper left', ncols=3)
    arms = [arm for arm in ('core', *(f'{s}_global' for s in SCORES))]
    ramp = ['#cce3fd', '#9dc8f7', '#6aabf1', '#257de0', '#1757ac', '#0e3d7e']
    for i, arm in enumerate(arms):
        start = 0.
        row = r.find(allocation, request='apple', arm=arm)
        for stage, color in zip(stages, ramp) if row else ():
            width = row[f'{stage}_mean']
            right.barh(-i, width, left=start, height=.5, color=color, edgecolor='white', linewidth=1.5,
                       label=stage[6:-4] if not i else None)
            start += width
    r.rows_axis(right, [r.LABELS[arm] for arm in arms], header=False)
    right.set(xlabel='Share of resets by network stage (%)', title='(b) Where the resets fall, apple')
    right.legend(loc='upper center', bbox_to_anchor=(.5, -.28), ncols=min(6, len(stages)), handlelength=.8, columnspacing=.8)
    r.save_figure(out / 'figure', fig)


if __name__ == '__main__':
    main()
