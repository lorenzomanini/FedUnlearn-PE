"""Loading, fidelity metrics, paired statistics and writers shared by every analysis.

    python -m experiments.uai2027.report          # all experiments that have results
    python -m experiments.uai2027.report 02 05    # some of them

CPU only. Reads campaign records (UAI_RESULTS) and the saved November runs (UAI_SAVED), and
writes one folder per experiment. Nothing here changes an input.
"""

import argparse
import csv
from datetime import datetime, timezone
from functools import lru_cache
import importlib
from itertools import combinations, product
import json
from pathlib import Path
import platform
import subprocess
import sys
import traceback

import numpy as np
import scipy
from scipy import stats

from experiments.configs import uai2027 as plan

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'legend.fontsize': 7,
        'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#c2c2c2', 'xtick.color': '#666666', 'ytick.color': '#666666',
        'axes.labelcolor': '#444444', 'axes.grid': True, 'axes.axisbelow': True,
        'grid.color': '#e7e7e7', 'grid.linewidth': 0.6, 'legend.frameon': False,
        'axes.titlelocation': 'left'})
except ImportError:
    plt = None  # tables are still written; rerun where matplotlib exists to draw the figures

# Core and random keep the colors of analysis/plot_primary_contrast.py; every other score is gray
# and told apart by its marker. Three hues pass the palette validator for all pairs.
COLORS = {'core': '#0072B2', 'random': '#D55E00', 'sibling': '#009E73'}
GRAY, INK = '#666666', '#191919'
MARKERS = {'core': 'o', 'random': 's', 'sibling': 'D', 'unrelated': 'v', 'leverage': '^',
           'diagonal': 'P', 'ablation': 'X', 'diagonal_unmatched': 'h', 'diagonal_global': 'p'}
LABELS = {'original': 'Original', 'core': 'Own class', 'sibling': 'Sibling', 'unrelated': 'Unrelated',
          'leverage': 'Leverage', 'random': 'Random', 'diagonal': 'Matched diagonal',
          'ablation': 'Off-diagonal removed', 'sibling_global': 'Sibling, global',
          'unrelated_global': 'Unrelated, global', 'leverage_global': 'Leverage, global',
          'diagonal_global': 'Matched diagonal, global', 'diagonal_unmatched': 'Diagonal, unmatched'}


class MissingResults(RuntimeError):
    """An analysis has no input yet; the others still run."""


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


# ---------------------------------------------------------------- fidelity to retraining

@lru_cache(maxsize=None)
def predicted(path):
    with np.load(path) as stored:
        return stored['logits'].argmax(1), stored['fine_labels']


def _groups(request, fine):
    target, members = plan.REQUESTS[request]['target'], list(plan.REQUESTS[request]['members'])
    return {'target': fine == target, 'siblings': np.isin(fine, members) & (fine != target),
            'retained': fine != target}


def disagreement(request, file, others):
    """Percent of test images with another predicted superclass, averaged over the gold models."""
    if file is None or not Path(file).is_file() or not all(Path(o).is_file() for o in others):
        return {}
    mine, fine = predicted(str(file))
    return {f'disagreement_{name}_pct': float(np.mean(
        [100 * (mine != predicted(str(other))[0])[mask].mean() for other in others]))
        for name, mask in _groups(request, fine).items()}


def fidelity(request, metrics, original, golds, file=None):
    """Distance to the mean of the seed's golds, with signed closure and collateral damage beside it.

    ``golds`` is [(metrics, prediction file)]. Gaps are model minus gold mean in percentage points;
    a distance is the absolute gap.
    """
    spec, target = plan.REQUESTS[request], str(plan.REQUESTS[request]['target'])

    def accuracy(m, group):
        if group == 'retained':
            parts = m['siblings'], m['other_superclasses']
            return 100 * sum(p['count'] * p['accuracy'] for p in parts) / sum(p['count'] for p in parts)
        return 100 * m[group]['accuracy']

    row = {}
    for group in ('target', 'retained', 'siblings', 'other_superclasses'):
        mine, gold = accuracy(metrics, group), float(np.mean([accuracy(g, group) for g, _ in golds]))
        row.update({f'{group}_accuracy_pct': mine, f'{group}_gold_pct': gold, f'{group}_gap_pp': mine - gold,
                    f'{group}_change_pp': mine - accuracy(original, group)})
    row['target_distance_pp'] = abs(row['target_gap_pp'])
    denominator = accuracy(original, 'target') - row['target_gold_pct']
    row['closure_denominator_pp'] = denominator
    row['closure'] = (accuracy(original, 'target') - row['target_accuracy_pct']) / denominator if denominator else None
    row['overshoot'] = bool(denominator) and row['closure'] > 1
    classes = {c: 100 * v['accuracy'] for c, v in metrics['per_fine_class'].items()}
    gaps = {c: v - 100 * np.mean([g['per_fine_class'][c]['accuracy'] for g, _ in golds])
            for c, v in classes.items() if c != target}
    row.update({f'gap_{name}_pp': gaps[str(c)] for c, name in spec['members'].items() if str(c) != target})
    row['retained_class_distance_pp'] = float(np.mean(np.abs(list(gaps.values()))))
    row['retained_class_worst_pp'] = float(min(gaps.values()))
    row['loss_auc'] = metrics['membership']['loss_auc']
    row['gold_loss_auc'] = float(np.mean([g['membership']['loss_auc'] for g, _ in golds]))
    return {**row, **disagreement(request, file, [f for _, f in golds])}


def gold_reference(request, golds):
    """How far one gold is from the mean of the others: the scale of retraining noise."""
    accuracy = [100 * g['target']['accuracy'] for g, _ in golds]
    rest = [np.mean(accuracy[:i] + accuracy[i + 1:]) for i in range(len(accuracy))]
    pairs = [disagreement(request, a[1], [b[1]]) for a, b in combinations(golds, 2)]
    return {'target_accuracy_pct': float(np.mean(accuracy)),
            'target_distance_pp': float(np.mean(np.abs(np.subtract(accuracy, rest)))),
            **{key: float(np.mean([p[key] for p in pairs])) for key in (pairs[0] if pairs else {})}}


# ---------------------------------------------------------------- campaign records

@lru_cache(maxsize=None)
def golds(request, seed):
    """[(metrics, prediction file)]: campaign golds, or the saved November ones for apple."""
    folder = plan.gold_dir(plan.RESULTS, request, seed)
    found = [(read(folder / f'gold_{i}.json'), folder / f'gold_{i}.npz')
             for i in range(plan.CONFIG['num_gold_models'])]
    if all(record for record, _ in found):
        return [(record['metrics'], file) for record, file in found]
    saved = plan.saved_run(seed) if request == 'apple' else None
    if saved is None:
        return []
    return [(gold['metrics'], saved / 'predictions' / f'gold_{i}.npz')
            for i, gold in enumerate(read(saved / 'results.json')['golds'])]


def campaign_rows(names, requests=tuple(plan.REQUESTS)):
    """One fidelity row per (request, seed, arm) whose records and golds all exist."""
    rows = []
    for request, seed in product(requests, plan.SEEDS):
        folder = plan.seed_dir(plan.RESULTS, seed) / request
        original, references = read(folder / 'original.json'), golds(request, seed)
        if original is None or not references:
            continue
        for name in names:
            record = read(folder / f'{name}.json')
            if record is not None:
                rows.append({'request': request, 'seed': seed, 'arm': name,
                             'budget_percent': record.get('budget_percent'),
                             **fidelity(request, record['metrics'], original['metrics'], references,
                                        folder / f'{name}.npz')})
    if not rows:
        raise MissingResults(f'no recovered arm with gold references in {plan.RESULTS}')
    return rows


def unit_records(name, requests=tuple(plan.REQUESTS), required=True):
    """[(request, seed, record)] of one diagnostic, for the seeds that have it."""
    found = [(request, seed, read(plan.seed_dir(plan.RESULTS, seed) / request / f'{name}.json'))
             for request, seed in product(requests, plan.SEEDS)]
    found = [entry for entry in found if entry[2] is not None]
    if required and not found:
        raise MissingResults(f'no {name}.json in {plan.RESULTS}/runs')
    return found


def mask_rows(arms):
    """Overlap with the own-class mask, chance overlap, and the share of resets in each network stage."""
    rows = []
    for request, seed, record in unit_records('masks'):
        for arm, mask in record['arms'].items():
            if arm in arms:
                stages = {}
                for module, count in mask['selected_per_module'].items():
                    stage = module.split('.')[0]
                    stage = 'stem' if stage in ('conv1', 'bn1') else stage
                    stages[stage] = stages.get(stage, 0) + 100 * count / mask['selected']
                rows.append({'request': request, 'seed': seed, 'arm': arm,
                             **{f'{k}_pct': 100 * mask[k] for k in ('overlap_with_core', 'overlap_by_chance', 'own_score_mass')},
                             'log_score_correlation': record['agreement_with_core'].get(
                                 arm.replace('_global', ''), {}).get('log_score_correlation'),
                             **{f'share_{stage}_pct': value for stage, value in stages.items()}})
    return rows


# ---------------------------------------------------------------- statistics

def interval(values, family=1):
    """Mean with a paired t interval, exact sign-flip p, and a Bonferroni interval for ``family``."""
    x = np.asarray([v for v in values if v is not None], float)
    n, blank = len(x), dict.fromkeys(('sd', 'ci95_low', 'ci95_high', 'ci90_low', 'ci90_high',
                                      'bonferroni_low', 'bonferroni_high', 'p_t', 'p_signflip'))
    mean = float(x.mean()) if n else None
    if n < 2:
        return {'n': n, 'mean': mean, **blank}
    sd = float(x.std(ddof=1))
    error = sd / np.sqrt(n)
    half = lambda level: float(stats.t.ppf(1 - level / 2, n - 1) * error)
    # 2^n sign patterns: 4,096 for 12 seeds. Beyond 16 values the exact test is not asked for.
    flips = np.abs(np.array(list(product((-1, 1), repeat=n))) @ x) / n if n <= 16 else None
    return {'n': n, 'mean': mean, 'sd': sd, 'ci95_low': mean - half(.05), 'ci95_high': mean + half(.05),
            'ci90_low': mean - half(.1), 'ci90_high': mean + half(.1),
            'bonferroni_low': mean - half(.05 / family), 'bonferroni_high': mean + half(.05 / family),
            'p_t': float(2 * stats.t.sf(abs(mean) / error, n - 1)) if error else float(mean == 0),
            'p_signflip': None if flips is None else float((flips >= abs(mean) - 1e-12).mean())}


def summarize_plain(rows, keys, by):
    """Mean, SD and 95% interval over seeds for each group."""
    out = []
    for group in dict.fromkeys(tuple(row[k] for k in by) for row in rows):
        members = [row for row in rows if tuple(row[k] for k in by) == group]
        entry = {**dict(zip(by, group)), 'n': len(members)}
        for key in keys:
            result = interval([row.get(key) for row in members])
            entry.update({f'{key}_{field}': result[field] for field in ('mean', 'sd', 'ci95_low', 'ci95_high')})
        out.append(entry)
    return out


def summarize(rows, keys, by=('request', 'arm'), closure_rule=True):
    """The same for recovered arms, with overshoots and the root mean square distance of closure to 1.

    ``closure_rule`` hides closure averages of a group with a denominator below the planned minimum.
    """
    out = summarize_plain(rows, keys, by)
    for entry in out:
        members = [row for row in rows if all(row[k] == entry[k] for k in by)]
        small = sum(abs(row['closure_denominator_pp']) < plan.CLOSURE_MINIMUM_GAP_PP for row in members)
        entry.update(overshoots=sum(row['overshoot'] for row in members), seeds_with_denominator_below_5pp=small)
        hide = small and closure_rule or any(row['closure'] is None for row in members)
        entry['closure_rms_distance_to_one'] = None if hide else float(np.sqrt(
            np.mean([(1 - row['closure']) ** 2 for row in members])))
        if hide:
            entry.update({key: None for key in entry if key.startswith('closure_') and 'denominator' not in key})
    return out


def paired(rows, first, second, key, **fixed):
    """{seed: first - second} over seeds that have both."""
    pick = {(r['seed'], r['arm']): r[key] for r in rows
            if r.get(key) is not None and all(r.get(k) == v for k, v in fixed.items())}
    seeds = sorted({seed for seed, _ in pick})
    return {s: pick[s, first] - pick[s, second] for s in seeds if (s, first) in pick and (s, second) in pick}


def contrast(differences, *, label, family=1, **names):
    """One line of contrasts.csv. ``family`` is the number of contrasts the Bonferroni interval covers."""
    return {**names, 'label': label, 'family_size': family, **interval(differences.values(), family),
            'positive_seeds': sum(v > 0 for v in differences.values()),
            'per_seed': ' '.join(f'{s}:{v:+.4g}' for s, v in differences.items())}


def compare(rows, pairs, keys, *, label, family, requests=tuple(plan.REQUESTS)):
    """One contrast per metric, request and (first, second) arm pair with at least two complete seeds."""
    out = []
    for key, request, (first, second) in product(keys, requests, pairs):
        difference = paired(rows, first, second, key, request=request)
        if len(difference) > 1:
            out.append(contrast(difference, request=request, comparison=f'{first} - {second}', metric=key,
                                label=label, family=family))
    return out


def crossing(arm, sweep, rule):
    """Random sweep read at the arm's retained accuracy, or None if no budgets bracket it.

    'sorted' is the planned rule (sort by retained accuracy); 'adjacent' uses the first pair of
    neighbouring budgets that brackets the arm.
    """
    at = arm['retained_accuracy_pct']  # closure is missing when the original already equals gold
    keys = [k for k in ('budget_percent', 'target_accuracy_pct', 'closure', 'target_distance_pp')
            if all(row.get(k) is not None for row in sweep)]
    x = np.array([row['retained_accuracy_pct'] for row in sweep])
    if rule == 'sorted':
        order = np.argsort(x, kind='stable')
        if not x.min() <= at <= x.max():
            return None
        return {k: float(np.interp(at, x[order], np.array([row[k] for row in sweep])[order])) for k in keys}
    for a, b, low, high in zip(sweep, sweep[1:], x, x[1:]):
        if low != high and min(low, high) <= at <= max(low, high):
            weight = (at - low) / (high - low)
            return {k: a[k] + weight * (b[k] - a[k]) for k in keys}
    return None


def find(rows, **wanted):
    """First row with these values, or None."""
    return next((row for row in rows if all(row.get(k) == v for k, v in wanted.items())), None)


def seeds_of(row):
    """Per-seed values stored in a contrast."""
    return [float(entry.split(':')[1]) for entry in row['per_seed'].split()]


def forest(ax, names, contrasts, arm, header=True):
    """Named rows of contrasts; a missing one leaves its row empty."""
    for i, row in enumerate(contrasts):
        if row is not None:
            dots(ax, -i, seeds_of(row), arm)
    rows_axis(ax, names, header)


def holm(rows):
    """Add Holm-adjusted p values over the given contrasts."""
    ordered, running = sorted(rows, key=lambda r: r['p_t']), 0.
    for i, row in enumerate(ordered):
        running = max(running, min(1., (len(rows) - i) * row['p_t']))
        row['p_holm'] = running
    return rows


# ---------------------------------------------------------------- writers

def folder(number):
    path = plan.RESULTS / plan.EXPERIMENTS[number][0]
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, restval='')
        writer.writeheader()
        writer.writerows([{k: f'{v:.6g}' if isinstance(v, float) else v for k, v in row.items()} for row in rows])


def number(value, digits=2, sign=False):
    if value is None:
        return '--'
    return f'{round(value, digits) + 0.:{"+" if sign else ""}.{digits}f}'.replace('-', '$-$')  # + 0. drops the sign of -0


def bounds(row, digits=2, prefix='ci95'):
    low, high = row[f'{prefix}_low'], row[f'{prefix}_high']
    return '--' if low is None else f'[{number(low, digits)}, {number(high, digits)}]'


def write_table(path, header, rows, note):
    """Booktabs tabular to \\input; the note says what the columns are."""
    escape = lambda text: text if '$' in text else text.replace('%', r'\%').replace('_', r'\_').replace('&', r'\&')
    line = lambda cells: ' & '.join(escape(str(cell)) for cell in cells) + r' \\'
    lines = [f'% {note}', r'\begin{tabular}{l' + 'r' * (len(header) - 1) + '}', r'\toprule', line(header), r'\midrule']
    lines += [r'\midrule' if row is None else line(row) for row in rows]
    path.write_text('\n'.join([*lines, r'\bottomrule', r'\end{tabular}', '']))


def save_figure(path, fig):
    for suffix in ('.pdf', '.png'):
        fig.savefig(path.with_suffix(suffix), dpi=300)
    plt.close(fig)


@lru_cache(maxsize=None)
def provenance():
    """Which code, GPUs and jobs produced the campaign records."""
    records = [read(p) for p in sorted(plan.RESULTS.glob('runs/**/*.json')) + sorted(plan.RESULTS.glob('golds/**/*.json'))]
    seen = lambda key: sorted({str(r['runtime'][key]) for r in records})
    return {'campaign_records': len(records), **{key: seen(key) for key in ('code', 'gpu', 'torch', 'slurm_job')}} if records else {}


def write_metadata(number_, label, statistics, **extra):
    git = lambda *args: subprocess.run(['git', *args], capture_output=True, text=True).stdout.strip()
    folder_name, mode, question = plan.EXPERIMENTS[number_]
    text = json.dumps({
        'experiment': folder_name, 'question': question, 'label': label, 'statistics': statistics, **extra,
        'generated': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'command': f'python -m experiments.uai2027.{folder_name}.analyze',
        'plan_fingerprint': plan.fingerprint(plan=plan.PLAN), 'git_commit': git('rev-parse', 'HEAD'),
        'git_uncommitted_changes': bool(git('status', '--porcelain')), 'provenance': provenance(),
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                     'matplotlib': matplotlib.__version__ if plt else None}}, indent=2, default=str)
    (folder(number_) / 'metadata.json').write_text(text + '\n')


# ---------------------------------------------------------------- figure pieces

def dots(ax, position, values, arm=None, vertical=False, color=None, marker=None):
    """One row: seeds as small points, their mean and 95% interval as a larger mark beside them."""
    color, marker = color or COLORS.get(arm, GRAY), marker or MARKERS.get(arm, 'o')
    result, side = interval(values), 1 if vertical else -1
    seeds = position + side * (.24 + np.linspace(-.05, .05, len(values)))
    ax.scatter(*((seeds, values) if vertical else (values, seeds)), s=8, color=color, alpha=.45,
               linewidths=0, marker=marker)
    if result['ci95_low'] is None:
        return
    error = [[result['mean'] - result['ci95_low']], [result['ci95_high'] - result['mean']]]
    ax.errorbar(*((position, result['mean']) if vertical else (result['mean'], position)),
                **{'yerr' if vertical else 'xerr': error}, color=color, marker=marker, markersize=5.5,
                markeredgecolor='white', markeredgewidth=.8, elinewidth=1.5, zorder=3)


def rows_axis(ax, names, header=True):
    """Named rows from top to bottom at 0, -1, ...; ``header`` leaves room for a reference label."""
    ax.set_yticks([-i for i in range(len(names))], names)
    ax.set_ylim(-len(names) + .4, 1.1 if header else .6)
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0, labelcolor=INK)


def corner(ax, text):
    """What the left side of a difference plot means."""
    ax.annotate(text, (0, 1), xycoords='axes fraction', xytext=(2, -2), textcoords='offset points',
                va='top', fontsize=6.5, color=GRAY)


def reference(ax, value, text, vertical=False):
    """A dashed reference line that carries its own name."""
    (ax.axvline if vertical else ax.axhline)(value, color=GRAY, linewidth=1, dashes=(6, 4), zorder=1)
    place = dict(xy=(value, 1), xycoords=('data', 'axes fraction'), xytext=(3, -2), va='top') if vertical else dict(
        xy=(1, value), xycoords=('axes fraction', 'data'), xytext=(0, 2), ha='right')
    ax.annotate(text, textcoords='offset points', color=GRAY, fontsize=6.5, **place)


# ---------------------------------------------------------------- costs and runner

def costs():
    """GPU time by unit, from the campaign's own records. Reported apart from the paper's Table 6."""
    groups = {}
    for path in [*plan.RESULTS.glob('runs/**/*.json'), *plan.RESULTS.glob('golds/**/*.json')]:
        record, name = read(path), path.stem
        if name in ('basis_rank', 'basis_pool'):
            continue  # already inside stability_rank and stability_pool
        if name == 'original' and path.parent.name in plan.REQUESTS:
            name = 'evaluation_of_original'
        elif 'recovery_seconds' in record:
            name = 'recovered_arm'
        elif name.startswith('gold_'):
            name = 'gold'
        elif 'after_' in name or name == 'original_recalibrated':
            name = 'stage_evaluation'
        groups.setdefault(name, []).append((record['elapsed_seconds'], record['runtime']['peak_gpu_gb']))
    rows = [{'unit': name, 'count': len(v), 'mean_seconds': float(np.mean([s for s, _ in v])),
             'gpu_hours': sum(s for s, _ in v) / 3600,
             'peak_gpu_gb': max((g for _, g in v if g is not None), default=None)} for name, v in sorted(groups.items())]
    if rows:
        rows.append({'unit': 'total', 'count': sum(r['count'] for r in rows),
                     'gpu_hours': sum(r['gpu_hours'] for r in rows)})
        write_csv(plan.RESULTS / 'costs.csv', rows)
        write_table(plan.RESULTS / 'costs.tex', ['Unit', 'Count', 'Mean s', 'GPU h', 'Peak GB'],
                    [[r['unit'], r['count'], number(r.get('mean_seconds'), 1), number(r['gpu_hours'], 2),
                      number(r.get('peak_gpu_gb'), 1)] for r in rows],
                    'Campaign timings with in-memory images; not comparable with the November timings.')
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('experiments', nargs='*', help='two-digit numbers; default all')
    args, failed = parser.parse_args(argv), []
    for key in args.experiments or plan.EXPERIMENTS:
        name = plan.EXPERIMENTS[key][0]
        try:
            importlib.import_module(f'experiments.uai2027.{name}.analyze').main()
            print(f'{key}: wrote {folder(key)}')
        except MissingResults as reason:
            print(f'{key}: waiting ({reason})')
        except Exception:
            traceback.print_exc()
            failed.append(key)
    costs()
    if failed:
        sys.exit(f'analysis failed for {failed}')


if __name__ == '__main__':
    from experiments.uai2027 import report  # the copy the analyses import, whose MissingResults they raise
    report.main()
