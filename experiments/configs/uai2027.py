"""Frozen plan of the UAI 2027 follow-up campaign (Experiments 01-08).

Requests, arms, seeds, endpoints and statistics were fixed on 2026-12-29, before any
campaign model was trained. The paper's confirmatory analysis is untouched: it stays in
PRIMARY_CONTRAST (experiments/configs/cifar100_within_class.py).

No torch import: queue.sh calls this module on a login node.
    python -m experiments.configs.uai2027 describe
    python -m experiments.configs.uai2027 status full
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from experiments.configs.cifar100_within_class import CONFIG as PAPER_CONFIG, CONFIRMATORY_SEEDS

RESULTS = Path(os.environ.get('UAI_RESULTS', 'stat_tests/UAI2027'))          # small, download these
CACHE = Path(os.environ.get('UAI_CACHE', 'cached/uai2027'))                  # checkpoints, bases
SAVED = Path(os.environ.get('UAI_SAVED', 'stat_tests/CIFAR100_within_class'))  # November runs, read-only

SEEDS = tuple(CONFIRMATORY_SEEDS)
MODES = ('essential', 'full', 'optional')  # each mode includes the previous one

# Pickup truck is the unrelated scoring class of every request, as in the paper.
REQUESTS = {
    'apple': {'target': 0, 'sibling': 53, 'unrelated': 58, 'superclass': 'fruit_and_vegetables',
              'members': {0: 'apple', 51: 'mushroom', 53: 'orange', 57: 'pear', 83: 'sweet_pepper'}},
    'tiger': {'target': 88, 'sibling': 42, 'unrelated': 58, 'superclass': 'large_carnivores',
              'members': {3: 'bear', 42: 'leopard', 43: 'lion', 88: 'tiger', 97: 'wolf'}},
    'skunk': {'target': 75, 'sibling': 34, 'unrelated': 58, 'superclass': 'medium_mammals',
              'members': {34: 'fox', 63: 'porcupine', 64: 'possum', 66: 'raccoon', 75: 'skunk'}},
    'orchid': {'target': 54, 'sibling': 82, 'unrelated': 58, 'superclass': 'flowers',
               'members': {54: 'orchid', 62: 'poppy', 70: 'rose', 82: 'sunflower', 92: 'tulip'}},
}
NEW_REQUESTS = ('tiger', 'skunk', 'orchid')
# Apple comes last: its golds already exist and are retrained only if the saved ones are missing.
GOLD_REQUESTS = NEW_REQUESTS + ('apple',)
CLASS_DRAW = {
    'rule': ("rng = random.Random(20261229); draw 3 superclasses from those left after excluding "
             "fruit_and_vegetables (apple) and vehicles_1/vehicles_2 (pickup truck and its "
             "neighbours); inside each, rng.sample(members, 2) gives target and sibling"),
    'drawn_on': '2026-12-29',
    'draws': 1,
    'outcomes_seen_for_these_classes': 'none',
}

# Every arm resets 10% of the scalars and recovers for one epoch on retained data.
ARMS = {
    'core': 'own-class score, global top 10%; defines the layer quotas',
    'sibling': 'sibling-class score, core layer quotas',
    'unrelated': 'pickup-truck score, core layer quotas',
    'leverage': 'leverage, core layer quotas',
    'random': 'uniform within layer, core layer quotas',
    'diagonal': 'exact diagonal GGN ratio on the same pool and target records, core layer quotas',
    'ablation': 'own-class score with the off-diagonal of the projected target matrix set to zero, core layer quotas',
    'sibling_global': 'sibling-class score, global top 10%',
    'unrelated_global': 'pickup-truck score, global top 10%',
    'leverage_global': 'leverage, global top 10%',
}
APPLE_ARMS = {
    'diagonal_global': 'same exact diagonal, global top 10%: separates the estimator from the allocation',
    'diagonal_unmatched': "the paper's control: one sampled label per record, all 50,000 records, global top 10%",
}
STAGE_ARMS = ('core', 'sibling', 'random')  # Experiment 07 masks
# Recovered arms each experiment reads; `campaign.py --only 03` trains just these.
EXPERIMENT_ARMS = {
    '03': ('core', 'diagonal', 'ablation', 'random', 'diagonal_global', 'diagonal_unmatched'),
    '04': ('core', 'sibling', 'unrelated', 'leverage', 'random'),
    '06': ('core', 'sibling', 'unrelated', 'leverage', 'sibling_global', 'unrelated_global', 'leverage_global'),
    '07': STAGE_ARMS,
}

CONFIG = {
    **PAPER_CONFIG,
    'spectral_batch_size': 32,  # value used by the confirmatory runs, written out
    'budget': 10.0,
    'jacobian_batch_size': 256,
    # Experiment 01
    'rank_tolerances': [1e-1, 1e-2, 1e-3, 1e-6],
    'replay_random_masks': 20,
    # Experiment 03
    'label_draws': [1, 2, 4, 8, 16, 32],
    'label_replicates': 2,
    # Experiment 05
    'resamples': 2000,
    'resample_blocks': 20,
    'reduced_rank': 10,
    'drift_steps': [0.5, 1.0],  # fractions of a full deletion, for the curvature drift along -A^-1 g
    # Experiment 08
    'stability_rank': 80,
    'sweep_budgets': [8.0, 10.0, 15.0, 20.0, 30.0, 40.0],
    'repeat_budgets': [10.0, 15.0, 20.0, 30.0],
    'repeat_draws': 5,
    # Optional
    'ssd_alphas': [2.0, 5.0, 10.0, 25.0, 50.0],
    'ssd_lambda': 1.0,
    'ssd_batch_size': 64,
    'optional_core_budgets': [8.0, 15.0],
}

# seed * 1000 + offset + index. The first six reproduce experiments/within_class.py.
SEED_OFFSETS = {'gold_training': 100, 'gold_initialization': 200, 'curvature': 300,
                'pool_redraw': 350, 'recovery': 400, 'random_selection': 500,
                'replay_random': 600, 'label_draws': 700, 'resampling': 800, 'random_repeat': 900}

STATISTICS = {
    'unit': 'original-training seed, paired within request; golds are averaged within seed first',
    'main_endpoint': 'absolute target-to-gold accuracy distance in percentage points (lower is closer)',
    'reported_beside_it': ['signed closure', 'retained accuracy', 'sibling accuracy gap to gold'],
    'main_contrast': 'core minus sibling (core layer quotas), one per new request',
    'test': 'two-sided paired t over 12 seeds, Holm over the three new requests, alpha 0.05',
    'sign_flip': ('exact two-sided test on the mean over all 2^n sign assignments; assumes the '
                  'paired differences are symmetric about zero under the null'),
    'equivalence': {'margin_pp': 5.0, 'procedure': 'TOST at 0.05: the 90% t interval lies inside the margin'},
    'other_contrasts': 'descriptive; raw 95% t intervals plus Bonferroni intervals over the stated family',
    'between_requests': 'mean and range of the per-request means (n = 3 new requests); seeds are never pooled as tasks',
    'closure_rule': 'averaged for a request only if every seed has |original - gold| >= 5 pp on the target class',
    'missing_data': 'complete pairs only; n is printed with every interval',
    'labels': {'confirmatory': 'PRIMARY_CONTRAST of the paper, unchanged',
               'follow-up': 'everything specified here', 'exploratory': 'anything added later'},
}
CLOSURE_MINIMUM_GAP_PP = 5.0

EXPERIMENTS = {
    '01': ('01_frozen_mask_replay', 'essential', 'Do the kept rows still determine the latent displacement?'),
    '02': ('02_gold_fidelity', 'essential', 'How far from gold is each arm, once overshoot counts?'),
    '03': ('03_matched_diagonal', 'essential', 'Does the core score beat a diagonal score that differs only in the ranking?'),
    '04': ('04_deletion_specificity', 'essential', 'Does own-class scoring matter when the deleted class changes?'),
    '05': ('05_force_diagnostic', 'essential', 'Are the covariance terms dropped by (A4) and (A0) small?'),
    '06': ('06_global_vs_quota', 'essential', "Are swaps similar only because they inherit apple's layer counts?"),
    '07': ('07_recovery_ablation', 'full', 'Which stage causes the target and sibling changes?'),
    '08': ('08_numerical_stability', 'full', 'Do solver, pool or mask draws change the conclusion?'),
    '09': ('09_optional_ssd', 'optional', 'How does the full procedure compare with SSD as published?'),
}

PLAN = {'campaign': 'uai2027', 'frozen_on': '2026-12-29', 'seeds': list(SEEDS), 'golds_per_seed': 3,
        'requests': REQUESTS, 'class_draw': CLASS_DRAW, 'arms': ARMS, 'apple_arms': APPLE_ARMS,
        'stage_arms': list(STAGE_ARMS), 'config': CONFIG, 'seed_offsets': SEED_OFFSETS,
        'statistics': STATISTICS,
        'experiments': {k: {'folder': v[0], 'mode': v[1], 'question': v[2]} for k, v in EXPERIMENTS.items()}}

# Real data and network, tiny settings: `bash queue.sh smoke` on the cluster.
SMOKE_CONFIG = {**CONFIG, 'train_epochs': 1, 'spectral_rank': 4, 'stability_rank': 8,
                'spectral_num_power_iters': 2, 'spectral_max_samples': 128, 'reduced_rank': 2,
                'replay_random_masks': 2, 'label_draws': [1, 2], 'resamples': 100,
                'resample_blocks': 5, 'repeat_draws': 2, 'ssd_alphas': [2.0, 10.0]}

# Mean seconds over the 12 confirmatory seeds on an A100 (job 64920033). They include on-the-fly
# image decoding, so they are an upper bound for the in-memory loader. The Jacobian pass is new:
# 50,000/2,048 times one measured rank-20 product, without its backward half being credited. The
# curvature drift is four such passes over the 2,048-record pool per request.
MEASURED_SECONDS = {'original': 567, 'gold': 564, 'basis': 730, 'jacobian': 350, 'exact_diagonal': 105,
                    'curvature_drift': 58, 'label_draws': 211, 'unmatched_diagonal': 65, 'arm': 22.5, 'evaluation': 5,
                    'forward_epoch': 8, 'rank80': 2901, 'ssd_importance': 30}


def freeze(results=None, config=CONFIG):
    """Write plan.json once. Any later run whose plan differs from it is refused."""
    path = Path(results or RESULTS) / 'plan.json'
    plan = json.loads(json.dumps({**PLAN, 'config': config}))
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=path.parent)  # array tasks may start together
        with os.fdopen(handle, 'w') as stream:
            json.dump(plan, stream, indent=2)
        os.replace(temporary, path)
        path.chmod(0o644)
    if json.loads(path.read_text()) != plan:
        raise SystemExit(f'{path} differs from the plan in this checkout. The plan must not change '
                         'mid-campaign: restore it, or set UAI_RESULTS and UAI_CACHE to new folders.')


def fingerprint(**parts):
    """Stable short hash of everything that determines an artifact."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:20]


def derived_seed(seed, purpose, index=0):
    return seed * 1000 + SEED_OFFSETS[purpose] + index


def request_arms(request):
    return list(ARMS) + (list(APPLE_ARMS) if request == 'apple' else [])


def random_repeats(config=CONFIG):
    """(budget, draw) of Experiment 08; draw 0 uses the paper's own mask seeds."""
    pairs = [(budget, 0) for budget in config['sweep_budgets']]
    pairs += [(budget, draw) for budget in config['repeat_budgets']
              for draw in range(1, config['repeat_draws'])]
    return [pair for pair in pairs if pair != (config['budget'], 0)]  # that one is the `random` arm


def repeat_name(budget, draw):
    return f'random_{budget:g}_draw{draw}'


def seed_dir(results, seed):
    return Path(results) / 'runs' / f'seed_{seed}'


def gold_dir(results, request, seed):
    return Path(results) / 'golds' / request / f'seed_{seed}'


def saved_run(seed, saved=None):
    """The November confirmatory run of this seed, or None."""
    runs = sorted(Path(saved or SAVED).glob(f'seed_{seed}_job_*/experiment/results.json'))
    return runs[-1].parent if runs else None


def seed_outputs(seed, mode, results=None, config=CONFIG):
    """Every record a finished seed job leaves behind; queue.sh submits only seeds missing one."""
    root = seed_dir(results or RESULTS, seed)
    files = [root / f'{name}.json' for name in ('original', 'basis', 'jacobian', 'reproduction')]
    for request in REQUESTS:
        files += [root / request / f'{name}.json' for name in
                  ('original', 'masks', 'replay', 'force', *request_arms(request))]
    files.append(root / 'apple' / 'label_draws.json')
    if mode in ('full', 'optional'):
        for request in REQUESTS:
            files += [root / request / f'{arm}_{stage}.json' for arm in STAGE_ARMS
                      for stage in ('after_reset', 'after_recalibration')]
            files.append(root / request / 'original_recalibrated.json')
        files += [root / 'apple' / f'{repeat_name(*pair)}.json' for pair in random_repeats(config)]
        files += [root / 'apple' / f'{name}.json' for name in
                  ('stability_rank', 'stability_pool', 'core_leading_rank', 'core_redrawn_pool')]
    if mode == 'optional':
        files += [root / request / f'ssd_{alpha:g}.json' for request in REQUESTS for alpha in config['ssd_alphas']]
        files += [root / 'apple' / f'core_{budget:g}.json' for budget in config['optional_core_budgets']]
    return files


def gold_outputs(index, results=None):
    request, seed = gold_task(index)
    return [gold_dir(results or RESULTS, request, seed) / f'gold_{i}.json' for i in range(CONFIG['num_gold_models'])]


def gold_task(index):
    """Array index -> (request, seed); all seeds of the first new request come first."""
    return GOLD_REQUESTS[index // len(SEEDS)], SEEDS[index % len(SEEDS)]


def pending(stage, mode='essential'):
    if stage == 'seeds':
        return [i for i, seed in enumerate(SEEDS) if not all(f.is_file() for f in seed_outputs(seed, mode))]
    tasks = []
    for index in range(len(GOLD_REQUESTS) * len(SEEDS)):
        request, seed = gold_task(index)
        if request == 'apple' and saved_run(seed):
            continue
        if not all(f.is_file() for f in gold_outputs(index)):
            tasks.append(index)
    return tasks


def estimate(mode):
    """GPU hours of a complete campaign from measured stage times (see MEASURED_SECONDS)."""
    s = MEASURED_SECONDS
    arms = sum(len(request_arms(r)) for r in REQUESTS)
    seed = (s['original'] + s['basis'] + s['jacobian'] + s['exact_diagonal'] + s['label_draws']
            + s['unmatched_diagonal'] + len(REQUESTS) * s['curvature_drift'] + arms * s['arm'])
    if mode in ('full', 'optional'):
        recalibration = s['forward_epoch'] + s['evaluation']
        seed += len(REQUESTS) * (len(STAGE_ARMS) * (s['evaluation'] + recalibration) + recalibration)
        seed += len(random_repeats()) * s['arm'] + s['rank80'] + s['basis'] + 2 * s['arm']
    if mode == 'optional':
        seed += s['ssd_importance'] + len(REQUESTS) * len(CONFIG['ssd_alphas']) * s['evaluation']
        seed += len(CONFIG['optional_core_budgets']) * s['arm']
    golds = len(NEW_REQUESTS) * CONFIG['num_gold_models'] * s['gold']
    n = len(SEEDS)
    return {'gold_gpu_hours': n * golds / 3600, 'seed_gpu_hours': n * seed / 3600,
            'total_gpu_hours': n * (golds + seed) / 3600, 'hours_per_seed_job': seed / 3600,
            'hours_per_gold_job': CONFIG['num_gold_models'] * s['gold'] / 3600,
            'peak_cache_gb': n * 1.4 + 4.9 + (n * 3.8 if mode != 'essential' else 0)}


def status(mode):
    lines = []
    for index, seed in enumerate(SEEDS):
        files = seed_outputs(seed, mode)
        lines.append(f'seeds[{index}] seed {seed}: {sum(f.is_file() for f in files)}/{len(files)} records')
    for request in NEW_REQUESTS:
        tasks = [i for i in range(len(GOLD_REQUESTS) * len(SEEDS)) if gold_task(i)[0] == request]
        done = sum(f.is_file() for i in tasks for f in gold_outputs(i))
        lines.append(f'golds {request}: {done}/{len(tasks) * CONFIG["num_gold_models"]} models')
    apple = sum(saved_run(seed) is not None for seed in SEEDS)
    lines.append(f'golds apple: saved November references for {apple}/{len(SEEDS)} seeds')
    failures = sorted((RESULTS / 'failures').glob('*.txt')) if (RESULTS / 'failures').is_dir() else []
    lines += [f'failure report: {path}' for path in failures]
    return '\n'.join(lines)


def preflight(mode):
    """Cheap login-node checks that write nothing; returns (errors, warnings)."""
    errors, warnings = [], []
    for name in ('train', 'test', 'meta'):
        if not Path('data/cifar-100-python', name).is_file():
            errors.append(f'data/cifar-100-python/{name} is missing: run '
                          'python -m experiments.configs.cifar100_within_class --download on a login node')
    missing = [seed for seed in SEEDS if saved_run(seed) is None]
    if missing:
        warnings.append(f'no saved November run for seeds {missing}: their apple golds will be retrained '
                        f'and the reproduction check skipped. Copy {SAVED} to avoid this.')
    existing = next(p for p in (CACHE.absolute(), *CACHE.absolute().parents) if p.is_dir())
    needed, free = estimate(mode)['peak_cache_gb'], shutil.disk_usage(str(existing)).free / 1e9
    if free < needed:
        errors.append(f'{CACHE} has {free:.0f} GB free, {needed:.0f} GB needed; set UAI_CACHE to a larger area')
    warnings.append(f'{CACHE} grows to about {needed:.0f} GB. The file system has room, but a project or home '
                    'quota may be smaller: check yours, or set UAI_CACHE.')
    return errors, warnings


def outlook(mode):
    """Cost of the whole campaign and an upper bound for what is still missing."""
    cost, golds, seeds = estimate(mode), pending('golds'), pending('seeds', mode)
    left = len(golds) * cost['hours_per_gold_job'] + len(seeds) * cost['hours_per_seed_job']
    return (f"{mode} campaign: {cost['gold_gpu_hours']:.1f} GPU-h of golds + {cost['seed_gpu_hours']:.1f} GPU-h of "
            f"seed jobs = {cost['total_gpu_hours']:.1f} GPU-h\n"
            f"one seed job {cost['hours_per_seed_job']:.1f} h, one gold job {cost['hours_per_gold_job']:.1f} h\n"
            f'still missing: {len(golds)} gold and {len(seeds)} seed tasks, at most {left:.1f} GPU-h')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['describe', 'pending', 'status', 'estimate', 'preflight', 'freeze'])
    parser.add_argument('mode', nargs='?', choices=MODES, default='essential')
    parser.add_argument('--stage', choices=['golds', 'seeds'])
    args = parser.parse_args(argv)
    if args.action == 'describe':
        print(json.dumps(PLAN, indent=2))
    elif args.action == 'pending':
        print(','.join(map(str, pending(args.stage, args.mode))))
    elif args.action == 'status':
        print(status(args.mode))
    elif args.action == 'estimate':
        print(outlook(args.mode))
    elif args.action == 'freeze':
        freeze()
    else:
        errors, warnings = preflight(args.mode)
        for warning in warnings:
            print(f'WARNING: {warning}')
        for error in errors:
            print(f'ERROR: {error}')
        raise SystemExit(1 if errors else 0)


if __name__ == '__main__':
    main()
