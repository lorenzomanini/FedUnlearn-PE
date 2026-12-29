"""Experiment 05: size of the covariance terms that Theorem 1 leaves out, at the scoring point.

    python -m experiments.uai2027.05_force_diagnostic.analyze

Runs the convex refit check first if its output is missing (CPU, under a minute).
"""

import importlib

from experiments.configs import uai2027 as plan
from experiments.uai2027 import report as r

VARIANTS = {'primary': 'Primary', 'offset': 'With residual gradient', 'pool_normalizer': 'Pool normalizer',
            'reduced_rank': f"Rank {plan.CONFIG['reduced_rank']}", 'half_sample': 'Half samples', 'stratified': 'Class counts fixed'}
FULL = f"{max(plan.CONFIG['drift_steps']):g}"  # curvature drift over one full deletion


def flatten(request, seed, variant, result):
    row = {'request': request, 'seed': seed, 'variant': variant, **{
        k: result.get(k) for k in ('status', 'reason', 'scheme', 'normalizer', 'rank', 'alpha', 'A_condition',
                                   'target_gradient_norm', 'full_gradient_norm')}, **result.get('exact', {}),
           **{f'monte_carlo_{k}': v for k, v in result.get('monte_carlo', {}).items()}}
    for step, terms in result.get('drift', {}).items():
        row.update({f'{k}_at_{step}': terms[k] for k in ('drift_norm', 'drift_ratio', 'information_covariance_with_cross_and_drift')})
    if 'exact' in result:
        row['information_cross_over_static'] = row['information_covariance_with_cross'] / row['information_covariance_static']
        for step in result.get('drift', {}):
            row[f'information_all_over_static_at_{step}'] = (row[f'information_covariance_with_cross_and_drift_at_{step}']
                                                            / row['information_covariance_static'])
    return row


def main():
    out = r.folder('05')
    if not (out / 'convex_refit.csv').is_file():
        importlib.import_module('experiments.uai2027.05_force_diagnostic.convex_refit').main()
    rows = [flatten(request, seed, variant, result) for request, seed, record in r.unit_records('force')
            for variant, result in record['variants'].items()]
    keys = ['static_norm', 'cross_norm', 'ratio', 'whitened_ratio', 'information_cross_over_static',
            *(k for k in rows[0] if k.startswith(('drift_ratio', 'drift_norm', 'information_all')))]
    summary = r.summarize_plain(rows, keys, ('request', 'variant'))
    for entry in summary:
        members = [row for row in rows if (row['request'], row['variant']) == (entry['request'], entry['variant'])]
        values = [row['ratio'] for row in members if row.get('ratio') is not None]
        entry.update(failed=sum(row['status'] != 'ok' for row in members),
                     ratio_min=min(values, default=None), ratio_max=max(values, default=None))
    r.write_csv(out / 'seed_level.csv', rows)
    r.write_csv(out / 'summary.csv', summary)
    failures = [row for row in rows if row['status'] != 'ok']
    if failures:
        r.write_csv(out / 'failed_cases.csv', failures)
    r.write_table(out / 'table.tex', ['Request', 'Variant', 'Static norm', '(A4) norm', '(A4) / static', 'Range', '(A0) / static', 'Failed'],
                  [[request, name, *(('--' if e[f'{k}_mean'] is None else f"{e[f'{k}_mean']:.2e}") for k in ('static_norm', 'cross_norm')),
                    r.number(e['ratio_mean'], 3), '--' if e['ratio_min'] is None else f"{e['ratio_min']:.3f} to {e['ratio_max']:.3f}",
                    r.number(e.get(f'drift_ratio_at_{FULL}_mean'), 3), f"{e['failed']}/{e['n']}"]
                   for request in plan.REQUESTS for variant, name in VARIANTS.items()
                   for e in [r.find(summary, request=request, variant=variant)] if e],
                  'Frobenius norms of the covariance-derivative terms over alpha_T, exact resampling covariance, means over seeds. '
                  '(A4): cross-covariance of curvature action and force. (A0): curvature drift along the response. '
                  'Neither ratio says anything about Gaussianity or finite training.')
    r.write_metadata('05', 'follow-up; the convex refit and the curvature drift were added while the pipeline was built, before any campaign outcome', {
        'unit': plan.STATISTICS['unit'], 'exact': 'closed-form covariance of the resampled mean (no Monte Carlo error)',
        'monte_carlo': f"{plan.CONFIG['resamples']} resamples, delete-one-block jackknife over {plan.CONFIG['resample_blocks']} blocks",
        'variants': VARIANTS, 'drift_steps': plan.CONFIG['drift_steps']}, failed_cases=len(failures))
    figure(rows, summary, out)


def figure(rows, summary, out):
    if not r.plt:
        return
    fig, (left, right) = r.plt.subplots(1, 2, figsize=(6.75, 2.3), layout='constrained')
    for i, request in enumerate(plan.REQUESTS):
        for shift, key, name, color, marker in ((.14, 'ratio', 'cross-covariance, (A4)', r.GRAY, 'D'),
                                                (-.3, f'drift_ratio_at_{FULL}', 'curvature drift, (A0)', r.COLORS['core'], 'o')):
            values = [row[key] for row in rows if (row['request'], row['variant']) == (request, 'primary') and row.get(key) is not None]
            if values:
                r.dots(left, -i + shift, values, color=color, marker=marker)
            if not i:
                left.plot([], [], linestyle='none', marker=marker, color=color, label=name)
    r.rows_axis(left, list(plan.REQUESTS), header=False)
    left.set_ylim(-len(plan.REQUESTS) + .2, .6)
    left.set(xlabel='Size relative to the static term', title='(a) Omitted terms, primary setting')
    left.legend(loc='lower left', bbox_to_anchor=(-.02, 1.08), ncols=2, handletextpad=.2)
    for i, variant in enumerate(VARIANTS):
        values = [e['ratio_mean'] for e in summary if e['variant'] == variant and e['ratio_mean'] is not None]
        right.scatter(values, [-i] * len(values), s=16, marker='D', color=r.GRAY, alpha=.7, linewidths=0)
    r.rows_axis(right, list(VARIANTS.values()), header=False)
    right.set(xlabel='(A4) term relative to the static term', title='(b) Sensitivity; one mark per request')
    for ax in (left, right):
        ax.set_xlim(left=0)
    r.save_figure(out / 'figure', fig)


if __name__ == '__main__':
    main()
