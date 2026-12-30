"""Checks of the UAI 2027 campaign. CPU only, no downloads, no scheduler, temporary folders only.

    .venv/bin/python validation/check_uai2027.py                  # every part, under two minutes
    .venv/bin/python validation/check_uai2027.py maths launcher   # some parts

maths     propositions, estimators and statistics against brute force
runner    synthetic seeds end to end: resume, kill, isolated failure, refusals, all analyses
smoke     the cluster's own smoke command on a fake CIFAR-100 folder
saved     Experiment 02 reproduces the published November numbers; the campaign's seeds redraw a November mask
launcher  queue.sh with a fake Slurm: arrays, dependencies, resume, dry run, refusals, workers
"""
import csv
import importlib
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from unittest import mock
import warnings

import numpy as np
from scipy import stats
import torch
from torch import nn
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from experiments import within_class as wc
from experiments.configs import uai2027 as plan
from experiments.uai2027 import campaign as cp, geometry as geo, report as r
from fisherunlearn.information.spectral_wip import core_score_from_subspace

# CIFAR-100's fine-to-coarse mapping; Campaign refuses a dataset whose superclasses differ from the plan.
COARSE = [4, 1, 14, 8, 0, 6, 7, 7, 18, 3, 3, 14, 9, 18, 7, 11, 3, 9, 7, 11, 6, 11, 5, 10, 7, 6, 13, 15, 3, 15, 0, 11,
          1, 10, 12, 14, 16, 9, 11, 5, 5, 19, 8, 8, 15, 13, 14, 17, 18, 10, 16, 4, 17, 4, 2, 0, 17, 4, 18, 17, 10, 3,
          2, 12, 12, 16, 12, 1, 9, 19, 2, 10, 0, 1, 16, 12, 9, 13, 15, 13, 16, 19, 2, 4, 6, 19, 5, 5, 8, 19, 18, 1, 2,
          15, 6, 0, 17, 8, 14, 13]
CONFIG = {**plan.SMOKE_CONFIG, 'train_epochs': 6, 'spectral_num_power_iters': 40, 'batch_size': 64,
          'learning_rate': 0.05, 'jacobian_batch_size': 512}


def close(a, b, rtol=1e-6, atol=0.):
    assert np.allclose(a, b, rtol=rtol, atol=atol), (a, b)


def refuses(error, function, *args, **options):
    try:
        function(*args, **options)
    except error:
        return
    raise AssertionError(f'{function} did not raise {error}')


# ---------------------------------------------------------------- maths

def maths(folder):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    kept_information(rng)
    estimators(rng)
    force(rng)
    refits(folder)
    statistics(rng)


def kept_information(rng):
    # Corollary 2: one reset of 90% of the score mass leaves 1% or 81% of the information.
    w = np.sqrt([.9, .1])
    F = np.outer(w, w)
    for c, kept in ((1., .01), (1 / 81, .81)):
        inputs = dict(A=np.eye(2), F=F, G=F + c * (np.eye(2) - F), g=np.zeros(2), alpha=.01)
        full = geo.surrogate_information(**inputs)['total']
        close(full, 2 * .01 ** 2)
        close(geo.surrogate_information(**inputs, V=np.eye(2)[:, 1:])['total'] / full, kept)

    # Eq. (59) against numerical derivatives of the Gaussian path, seen through a rank-3 projection.
    rank, alpha, h = 5, .3, 1e-4
    A, F, G = (x @ x.T / rank for x in rng.normal(size=(3, rank, 3 * rank)))
    g, mu, V = rng.normal(size=rank), rng.normal(size=rank), rng.normal(size=(rank, 3))

    def moments(t):
        inverse = np.linalg.inv(A + alpha * (t - 1) * F)
        return -V.T @ inverse @ (alpha * (t - 1) * g + mu), V.T @ inverse @ G @ inverse @ V

    (low_mean, low), (high_mean, high), middle = moments(1 - h), moments(1 + h), moments(1)[1]
    slope, covariance_slope = (high_mean - low_mean) / (2 * h), (high - low) / (2 * h)
    expected = (slope @ np.linalg.solve(middle, slope)
                + .5 * np.trace(np.linalg.matrix_power(np.linalg.solve(middle, covariance_slope), 2)))
    close(geo.surrogate_information(A, F, G, g, alpha, mu, V)['total'], expected)
    # Proposition 6: kept rows of full rank see the displacement through an invertible map.
    close(geo.surrogate_information(A, F, G, g, alpha, mu, rng.normal(size=(rank, rank)))['total'],
          geo.surrogate_information(A, F, G, g, alpha, mu)['total'])

    basis = torch.linalg.qr(torch.randn(5000, 6)).Q
    reset = torch.zeros(5000, dtype=torch.bool)
    reset[torch.randperm(5000)[:500]] = True
    record, _, singular = geo.kept_row_geometry(basis, reset, [1e-1, 1e-6], chunk=777)
    close(singular, torch.linalg.svdvals(basis[~reset].double()).numpy())
    close([record['min_eigenvalue_direct_gram'], record['min_eigenvalue_subtraction']], singular[-1] ** 2, atol=1e-6)
    assert record['rank_at_tolerance'] == {'0.1': 6, '1e-06': 6} and record['kept_count'] == 4500
    # A direction that lives on one reset weight is lost, and only that one.
    local = torch.zeros(5000, 3)
    local[0, 0], local[1:, 1:] = 1, torch.linalg.qr(torch.randn(4999, 2)).Q
    record, right, _ = geo.kept_row_geometry(local, torch.arange(5000) == 0, [1e-1, 1e-6], chunk=777)
    assert record['rank_at_tolerance'] == {'0.1': 2, '1e-06': 2} and record['sigma_min'] < 1e-12
    close(np.abs(right[:, -1]), [1, 0, 0], atol=1e-12)

    shapes = {'a': (3, 4), 'b': (5,), 'c': (2, 2, 3)}
    bits = rng.random(29) < .4
    assert (wc.mask_bits(cp.coordinates(bits, shapes), shapes) == bits).all()


def estimators(rng):
    # Exact diagonal GGN against J'CJ, and sampled labels against the exact expectation.
    net = nn.Sequential(nn.Linear(4, 5), nn.Tanh(), nn.Linear(5, 3))
    data = TensorDataset(torch.randn(30, 4), torch.randint(3, (30,)))
    brute = 0.
    for x, _ in data:
        J = torch.stack([torch.cat([p.reshape(-1) for p in torch.autograd.grad(z, net.parameters(), retain_graph=True)])
                         for z in net(x[None])[0]])
        pi = net(x[None])[0].softmax(0)
        brute = brute + (J * ((torch.diag(pi) - pi[:, None] * pi) @ J)).sum(0).detach() / len(data)
    close(geo.diagonal_operator(net, 'cpu', 8)(data), brute, rtol=1e-4, atol=1e-7)
    sampled = geo.diagonal_operator(net, 'cpu', 8, sampled=True)
    mean = sum(sampled(data) for _ in range(400)) / 400
    close(torch.linalg.norm(mean - brute) / torch.linalg.norm(brute), 0, atol=.05)
    close(geo.diagonal_ratio(torch.tensor([2., 1., 0.]), torch.tensor([4., 0., 1.])), [.25, 0, 0])
    # The off-diagonal ablation of Experiment 03 is sum_k U_ik^2 (F_kk / lambda_k)^2.
    U, evals, F = torch.linalg.qr(torch.randn(50, 4)).Q, torch.tensor([4., 3., 2., 1.]), torch.randn(4, 4)
    F = F @ F.T
    close(core_score_from_subspace(U, evals, torch.diag(F.diagonal()))['diag_flat'], U ** 2 @ (F.diagonal() / evals) ** 2, rtol=1e-4)

    # On softmax regression the Gauss-Newton matrix is the Hessian, so autograd checks every projection.
    torch.set_default_dtype(torch.float64)
    x, y, model = torch.randn(200, 4), torch.randint(0, 3, (200,)), nn.Linear(4, 3)
    basis, direction = torch.linalg.qr(torch.randn(15, 5)).Q, rng.normal(size=5)
    point = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    loss = lambda t: nn.functional.cross_entropy(x @ t[:12].reshape(3, 4).T + t[12:], y)
    hessian = lambda t: basis.T @ torch.autograd.functional.hessian(loss, t) @ basis
    W, p = geo.record_terms(*geo.projected_jacobian(model, TensorDataset(x, y), basis, 'cpu', 64))
    close(geo.mean_curvature(W, np.arange(200)), hessian(point))
    close(p.mean(0), basis.T @ torch.autograd.functional.jacobian(loss, point))
    step = 1e-4 * basis @ torch.as_tensor(direction)
    K = geo.curvature_drift(model, TensorDataset(x, y), basis, direction, [1e-3], 'cpu')[1e-3]
    close(K, (hessian(point + step) - hessian(point - step)) / 2e-4, rtol=1e-4, atol=1e-7)
    torch.set_default_dtype(torch.float32)


def force(rng):
    # Closed-form resampling covariance against redrawn records, for both sampling schemes.
    W = rng.normal(size=(460, 3, 4)) * [1, .8, .6, .4]
    p = np.einsum('ncr,ncs,s->nr', W, W, [1., -1., .5, 2.]) + rng.normal(size=(460, 4))
    groups, target, retained = rng.integers(5, size=460), np.arange(60), np.arange(60, 460)
    for scheme in ('bootstrap', 'half'):
        found = geo.force_diagnostic(W, p, retained, target, groups, rng=rng, resamples=4000, blocks=20, scheme=scheme)
        for key in ('static_norm', 'cross_norm', 'ratio'):
            assert abs(found['monte_carlo'][key] - found['exact'][key]) < 5 * found['monte_carlo'][f'{key}_se'], (scheme, key)
    # Quadratic records can be refitted exactly and their curvature never drifts, so the kept term plus
    # the (A4) term must be the whole derivative. Forty times the records make the first order exact.
    # A large gradient on the deleted records makes the (A4) term comparable to the kept one.
    p[target] += [6., 5., 4., 3.]
    p, alpha, h, size = p - p.mean(0), 60 / 460, .05, 40
    found = geo.force_diagnostic(W, p, retained, target, groups, rng=rng, resamples=50, blocks=5)['exact']
    H = np.einsum('ncr,ncs->nrs', W, W)
    weights = rng.multinomial(400 * size, np.full(400, 1 / 400), size=20000) / (400 * size)
    curvature, gradient = np.tensordot(weights, H[retained], 1), weights @ p[retained]

    def refitted_covariance(t):
        A = (1 - alpha) * curvature + t * alpha * H[target].mean(0)
        return np.cov(np.linalg.solve(A, ((1 - alpha) * gradient + t * alpha * p[target].mean(0))[..., None])[..., 0].T)

    measured = size * np.linalg.norm(refitted_covariance(1 + h) - refitted_covariance(1 - h)) / (2 * h)
    static, cross = found['static_norm'], found['cross_norm']
    close(measured, alpha * np.sqrt(static ** 2 + cross ** 2 + 2 * static * cross * found['cosine']), rtol=.04)
    assert abs(measured / (alpha * static) - 1) > .3, 'too small an (A4) term to test anything'

    # The same quantities from their formulas, written out independently.
    (A, F, G), v = (x @ x.T for x in rng.normal(size=(3, 4, 9))), rng.normal(size=4)
    (C, K), inverse = rng.normal(size=(2, 4, 4)), np.linalg.inv(A)
    K, sigma = K + K.T, inverse @ G @ inverse
    terms = geo.compare_terms(A, F, G, C, v, .1, K)
    information = lambda M: .5 * .1 ** 2 * np.trace(np.linalg.matrix_power(np.linalg.inv(sigma) @ M, 2))
    kept, a4, a0 = inverse @ F @ sigma + sigma @ F @ inverse, inverse @ (C + C.T) @ inverse, -inverse @ K @ sigma - sigma @ K @ inverse
    norm = np.linalg.norm
    for key, value in {'static_norm': norm(kept), 'cross_norm': norm(a4), 'ratio': norm(a4) / norm(kept), 'drift_ratio': norm(a0) / norm(kept),
                       'cosine': (kept * a4).sum() / norm(kept) / norm(a4), 'information_covariance_static': information(kept),
                       'information_covariance_with_cross': information(kept + a4),
                       'information_covariance_with_cross_and_drift': information(kept + a4 + a0),
                       'information_core': 2 * .1 ** 2 * np.trace(inverse @ F @ inverse @ F),
                       'information_mean': .1 ** 2 * v @ np.linalg.inv(G) @ v}.items():
        close(terms[key], value)
    singular = geo.force_diagnostic(W * [0, 1, 1, 1], p, retained, target, groups, rng=rng, resamples=50, blocks=5)
    assert singular['status'] == 'failed' and 'not positive definite' in singular['reason']


def refits(folder):
    """Convex refits of all ten digits: (43) alone misses, and the (A4) and (A0) terms together close the gap."""
    refit = importlib.import_module('experiments.uai2027.05_force_diagnostic.convex_refit')
    with mock.patch.multiple(refit, DRAWS=1000, SIZES=(1,), STEPS=(.1,)), mock.patch.object(plan, 'RESULTS', folder):
        rows = refit.main()
    assert len(rows) == 10 and (folder / '05_force_diagnostic' / 'convex_refit.tex').stat().st_size
    for row in rows:
        assert row['converged'] and row['error_static_cross_and_drift'] < .1 < .4 < row['error_static'], row
        assert row['error_mean'] < .05 and row['drift_over_static'] > row['cross_over_static']


def statistics(rng):
    x = rng.normal(.4, 1, 12)
    found, test = r.interval(x, family=3), stats.ttest_1samp(x, 0)
    close([found['ci95_low'], found['ci95_high']], test.confidence_interval(.95))
    close([found['ci90_low'], found['ci90_high']], test.confidence_interval(.90))
    close([found['bonferroni_low'], found['bonferroni_high']], test.confidence_interval(1 - .05 / 3))
    close(found['p_t'], test.pvalue)
    exact = stats.permutation_test((x,), np.mean, permutation_type='samples', n_resamples=np.inf)
    close(found['p_signflip'], exact.pvalue)
    assert r.interval(rng.normal(size=48))['p_signflip'] is None and r.interval([1.])['ci95_low'] is None
    close([row['p_holm'] for row in r.holm([{'p_t': .01}, {'p_t': .04}, {'p_t': .03}])], [.03, .06, .06])

    sweep = [{'budget_percent': b, 'retained_accuracy_pct': a, 'target_accuracy_pct': t}
             for b, a, t in ((8, 80, 50), (10, 78, 46), (15, 79, 40), (20, 70, 30))]
    at = lambda value, rule: r.crossing({'retained_accuracy_pct': value}, sweep, rule)
    close(at(74, 'sorted')['budget_percent'], 15)       # between 20% (70) and 10% (78)
    close(at(74.5, 'adjacent')['budget_percent'], 17.5)  # between neighbours 15% (79) and 20% (70)
    assert at(69, 'sorted') is None and at(81, 'adjacent') is None


# ---------------------------------------------------------------- runner

def synthetic(per_class, seed):
    """Gaussian classes grouped into CIFAR-100's superclasses."""
    generator = torch.Generator().manual_seed(7)
    means = (1.2 * torch.randn(100, 16, generator=generator)
             + 1.5 * torch.randn(20, 16, generator=generator)[torch.tensor(COARSE)])
    fine = torch.arange(100).repeat_interleave(per_class)
    x = means[fine] + .8 * torch.randn(len(fine), 16, generator=torch.Generator().manual_seed(seed))
    data = TensorDataset(x, torch.tensor(COARSE)[fine])
    data.fine_targets, data.targets = fine.tolist(), [COARSE[f] for f in fine.tolist()]
    data.fine_to_coarse, data.fine_classes, data.classes = COARSE, list(map(str, range(100))), list(map(str, range(20)))
    return data


def network():
    return nn.Sequential(nn.Linear(16, 24), nn.BatchNorm1d(24), nn.ReLU(), nn.Linear(24, 20))


def synthetic_campaign(folder, config=CONFIG, factory=network):
    return cp.Campaign(config, folder / 'results', folder / 'cache', None, synthetic(20, 1), synthetic(10, 2), factory, 'cpu')


def stamps(folder):
    """Modification time of every record; reading them proves that none is half-written."""
    return {f: (f.stat().st_mtime_ns, json.loads(f.read_text())['key']) for f in folder.rglob('*.json')}


def analyse(results, *experiments, **env):
    """report.py in its own process, as on the cluster. The slow refits have their own check, refits()."""
    (results / '05_force_diagnostic').mkdir(parents=True, exist_ok=True)
    (results / '05_force_diagnostic' / 'convex_refit.csv').touch()
    done = subprocess.run([sys.executable, '-m', 'experiments.uai2027.report', *experiments], cwd=ROOT, text=True,
                          capture_output=True, env={**os.environ, 'UAI_RESULTS': str(results), **env})
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def runner(folder):
    results, runs = folder / 'results', folder / 'results' / 'runs'
    c, first = synthetic_campaign(folder), plan.SEEDS[:2]
    for task in range(len(plan.GOLD_REQUESTS) * len(plan.SEEDS)):
        request, seed = plan.gold_task(task)
        if seed in first:
            c.attempt(f'golds_{request}_seed_{seed}', cp.run_golds, c, request, seed)
            assert all(f.is_file() for f in plan.gold_outputs(task, results))
    for seed in first:
        cp.run_seed(c, seed, 'optional')
        assert all(f.is_file() for f in plan.seed_outputs(seed, 'optional', results, CONFIG))
    assert not c.failed

    intervention(synthetic_campaign(folder))

    before = stamps(runs)
    cp.run_seed(synthetic_campaign(folder), first[0], 'optional')
    assert stamps(runs) == before, 'resume recomputed a finished unit'

    # SIGKILL in the middle of a seed: what was finished stays, the rest is computed on resume.
    seed = plan.SEEDS[2]
    process = subprocess.Popen([sys.executable, __file__, '--interrupted', str(folder)])
    while len(list((runs / f'seed_{seed}').rglob('*.json'))) < 15:
        assert process.poll() is None, 'the seed finished before it could be interrupted'
        time.sleep(.01)
    process.kill()
    process.wait()
    before, wanted = stamps(runs / f'seed_{seed}'), plan.seed_outputs(seed, 'essential', results, CONFIG)
    assert not all(f.is_file() for f in wanted)
    cp.run_seed(synthetic_campaign(folder), seed)
    after = stamps(runs / f'seed_{seed}')
    assert all(f.is_file() for f in wanted) and all(after[f] == before[f] for f in before)

    # One broken unit must not stop the others, and its report disappears once it works.
    seed, c = plan.SEEDS[3], synthetic_campaign(folder)
    with mock.patch.object(geo, 'force_diagnostic', side_effect=RuntimeError('boom')):
        cp.run_seed(c, seed, only=['01', '05'])
    reports = list((results / 'failures').glob('*.txt'))
    assert len(c.failed) == len(reports) == len(plan.REQUESTS) and 'boom' in reports[0].read_text()
    assert all((runs / f'seed_{seed}' / request / 'replay.json').is_file() for request in plan.REQUESTS)
    c = synthetic_campaign(folder)
    cp.run_seed(c, seed, only=['01', '05'])
    assert not c.failed and not list((results / 'failures').glob('*.txt'))

    # Changed settings and a changed original are refused, never mixed with stored records.
    refuses(SystemExit, synthetic_campaign, folder, {**CONFIG, 'learning_rate': .06})
    (folder / 'cache' / f'seed_{seed}' / 'original.pt').unlink()
    other = synthetic_campaign(folder, factory=lambda: (torch.rand(1), network())[1])
    refuses(cp.StaleArtifact, cp.run_seed, other, seed, only=['01'])

    reproduction(synthetic_campaign(folder), folder)
    output = analyse(results, UAI_CACHE=str(folder / 'cache'), UAI_SAVED=str(folder / 'none'))
    for key, (name, _, _) in plan.EXPERIMENTS.items():
        if key != '02':  # needs the November runs; see saved()
            assert f'{key}: wrote' in output, output
            for file in ('seed_level.csv', 'summary.csv', 'table.tex', 'metadata.json', 'figure.pdf'):
                assert (results / name / file).stat().st_size, (name, file)
    assert table(results / 'costs.csv')[-1]['unit'] == 'total'

    # Distance to gold, recomputed from the stored predictions alone.
    row = r.find(table(results / '04_deletion_specificity' / 'seed_level.csv'), request='tiger', seed=str(first[0]), arm='core')

    def accuracy(file, target=plan.REQUESTS['tiger']['target']):
        with np.load(file) as stored:
            picked = stored['fine_labels'] == target
            return 100 * (stored['logits'][picked].argmax(1) == COARSE[target]).mean()

    golds = [accuracy(plan.gold_dir(results, 'tiger', first[0]) / f'gold_{i}.npz') for i in range(3)]
    mine, start = (accuracy(runs / f'seed_{first[0]}' / 'tiger' / f'{name}.npz') for name in ('core', 'original'))
    close(float(row['target_distance_pp']), abs(mine - np.mean(golds)), rtol=1e-4)
    close(float(row['closure']), (start - mine) / (start - np.mean(golds)), rtol=1e-4)


def intervention(c):
    """Masks share the intended layer counts; recovery starts from initial values where reset, original elsewhere."""
    run = cp.SeedRun(c, plan.SEEDS[0])
    for request in plan.REQUESTS:
        arms = json.loads((run.dir / request / 'masks.json').read_text())['arms']
        assert list(arms) == plan.request_arms(request) and len({arm['selected'] for arm in arms.values()}) == 1
        same = {name for name, arm in arms.items() if arm['selected_per_module'] == arms['core']['selected_per_module']}
        assert same >= {'core', 'sibling', 'unrelated', 'leverage', 'random', 'diagonal', 'ablation'}
        assert (c.fine[c.retained(request)] != plan.REQUESTS[request]['target']).all()
    bits, flat = run.bits('apple', 'core'), lambda state: torch.cat([state[name].reshape(-1) for name in run.shapes]).numpy()
    expected, seen = np.where(bits, flat(run.initial), flat(run.original_state)), {}
    c.config = {**CONFIG, 'learning_rate': 0.}  # recovery then moves BatchNorm statistics only
    with mock.patch.object(run, 'evaluate', side_effect=lambda model, *_: seen.update(wc._state(model)) or {}):
        run.recover('apple', 'probe', bits)
    assert (flat(seen) == expected).all() and (flat(run.initial) != flat(run.original_state)).mean() > .9
    (run.dir / 'apple' / 'probe.json').unlink()


def reproduction(c, folder):
    """A November folder made from the campaign's own files must be recognized as identical."""
    seed, run = plan.SEEDS[0], cp.SeedRun(c, plan.SEEDS[0])
    saved = folder / 'november' / f'seed_{seed}_job_1'
    (saved / 'experiment' / 'predictions').mkdir(parents=True)
    (saved / 'controls').mkdir()
    (saved / 'experiment' / 'results.json').write_text('{}')
    (saved / 'experiment' / 'deleted_checkpoints.json').write_text(json.dumps(
        [{'file': f'{name}.pt', 'sha256': run.checkpoint[f'{name}_sha256']} for name in ('initial', 'original')]))
    shutil.copy(run.dir / 'apple' / 'original.npz', saved / 'experiment' / 'predictions')
    mask = lambda arm: cp.coordinates(run.bits('apple', arm), run.shapes)
    wc.save_masks(saved / 'experiment' / 'masks.npz', {'core_10': mask('core'), 'swap_10': mask('sibling'), 'cross_10': mask(
        'unrelated'), 'leverage_10': mask('leverage'), 'random_10': mask('random')}, run.shapes)
    wc.save_masks(saved / 'controls' / 'masks.npz', {'diagonal_10': mask('diagonal_unmatched')}, run.shapes)
    assert json.loads((run.dir / 'reproduction.json').read_text())['saved_run'] is None
    c.saved = folder / 'november'  # copied after this seed had already run without it
    record = run.reproduction()
    assert record['initial_identical'] and record['original_identical'] and record['max_logit_difference'] == 0
    assert list(record['mask_overlap_with_saved'].values()) == [1.] * 6
    c.saved = None  # and removed again: the comparison stays
    assert run.reproduction() == record


# ---------------------------------------------------------------- smoke, saved

def smoke(folder):
    """The cluster's smoke command; only the images, their checksum and the network are replaced."""
    rng, data = np.random.default_rng(0), folder / 'data' / 'cifar-100-python'
    data.mkdir(parents=True)
    for name, per_class in (('train', 6), ('test', 2)):
        fine = rng.permutation(np.repeat(np.arange(100), per_class)).tolist()
        (data / name).write_bytes(pickle.dumps({
            'data': rng.integers(256, size=(len(fine), 3072), dtype=np.uint8), 'fine_labels': fine,
            'coarse_labels': [COARSE[f] for f in fine]}))
    (data / 'meta').write_bytes(pickle.dumps({'fine_label_names': list(map(str, range(100))),
                                              'coarse_label_names': list(map(str, range(20)))}))
    tiny = lambda config: nn.Sequential(nn.Flatten(), nn.Linear(3 * 64 * 64, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 20))
    os.chdir(folder)
    try:
        with (mock.patch('torchvision.datasets.cifar.check_integrity', return_value=True),
              mock.patch.object(cp, 'create_resnet', tiny), mock.patch.dict(plan.REQUESTS)):
            cp.main(['smoke', '--device', 'cpu'])
    finally:
        os.chdir(ROOT)
    analyse(folder / 'stat_tests' / 'UAI2027_smoke', UAI_SAVED=str(folder / 'none'))  # as the smoke job does next


def saved(folder):
    if any(plan.saved_run(seed) is None for seed in plan.SEEDS):
        print('saved: SKIPPED, the November runs are not in this checkout')
        return
    analyse(folder, '02')
    out = folder / '02_gold_fidelity'
    contrasts, summary = table(out / 'contrasts.csv'), table(out / 'summary.csv')

    def check(expected, **wanted):
        row = r.find(contrasts, cohort='standard', budget_percent='10', **wanted)
        close([float(row[k]) for k in ('mean', 'ci95_low', 'ci95_high')], expected, atol=6e-4, rtol=0)
        return row

    matched = 'core - random at equal retained accuracy'
    primary = check([.121, -.108, .350], comparison=matched, metric='closure', rule='sorted', label='confirmatory')
    assert primary['n'] == '12' and round(float(primary['p_t']), 3) == .270 and round(float(primary['p_signflip']), 3) == .268
    check([.065, -.159, .288], comparison=matched, metric='closure', rule='adjacent')
    check([.422, .225, .620], comparison='core - random', metric='closure')
    check([-2.346, -2.942, -1.750], comparison='core - random', metric='retained_accuracy_pct')
    arm = lambda name: r.find(summary, cohort='standard', arm=name, budget_percent='10')
    close([float(arm(name)['closure_rms_distance_to_one']) for name in ('core', 'sibling', 'random')], [.536, .543, .869], atol=6e-4, rtol=0)
    assert [arm(name)['overshoots'] for name in ('core', 'sibling', 'random')] == ['2', '0', '0']
    # The campaign's seeds are November's, and with the matching code they redraw a saved mask bit for bit.
    for seed in plan.SEEDS:
        draw = lambda purpose, *index: plan.derived_seed(seed, purpose, *index)
        assert json.loads((plan.saved_run(seed) / 'protocol.json').read_text())['seeds'] == {
            'original_initialization': seed, 'original_training': seed, 'curvature': draw('curvature'),
            'gold_initialization': [seed, draw('gold_initialization', 1), draw('gold_initialization', 2)],
            'gold_training': [draw('gold_training', i) for i in range(3)],
            'recovery': draw('recovery'), 'random_selection': draw('random_selection')}
    file, position = plan.saved_run(seed) / 'masks.npz', plan.CONFIG['parameter_budgets'].index(plan.CONFIG['budget'])
    weights = {name: p.detach() for name, p in cp.create_resnet(plan.CONFIG).named_parameters()}
    shapes = {name: tuple(p.shape) for name, p in weights.items()}
    wc._seed(draw('random_selection', position))
    again = cp.find_random_params_matching(weights, cp.coordinates(wc.load_mask_bits(file, 'core_10'), shapes))
    assert np.array_equal(wc.mask_bits(again, shapes), wc.load_mask_bits(file, 'random_10'))


# ---------------------------------------------------------------- launcher

STUBS = {
    'sbatch': '''case "$*" in *"${SBATCH_FAILS:-never}"*) echo "sbatch: error: rejected" >&2; exit 1;; esac
n=$(($(ls "$STUB/jobs" | wc -l) + 1)); printf '%s\\n' "$@" > "$STUB/jobs/$n"; echo "$((1000 + n));leonardo"''',
    'squeue': '''printf '%s\\n' "$*" >> "$STUB/squeue_calls"; [ ! -f "$STUB/queued" ] || cat "$STUB/queued"''',
    'module': 'exit 0',
    'srun': 'echo "srun cpus=$SRUN_CPUS_PER_TASK" >> "$STUB/calls"; exec "$@"',
}
# Standard library only (-S), and a disk whose free space the test chooses.
LAUNCHER_PYTHON = '''[ "$1" = -c ] && exit 0
shift 2
exec "$REAL_PYTHON" -S -c "
import os, runpy, shutil, sys, types
shutil.disk_usage = lambda path: types.SimpleNamespace(free=1e9 * float(os.environ.get('FREE_GB', 1000)))
runpy.run_module('experiments.configs.uai2027', run_name='__main__')" "$@"'''
WORKER_PYTHON = '''echo "results=$UAI_RESULTS $*" >> "$STUB/calls"
if [ "$1" = - ]; then cat > /dev/null; echo /torchvision; fi
case "$*" in *"${PYTHON_FAILS:-never}"*) exit 3;; esac'''


def launcher(folder):
    # A clone with today's files, so that git, data and results behave as on the cluster.
    project, stub = folder / 'project', folder / 'stub'
    subprocess.run(['git', 'clone', '--quiet', '--shared', str(ROOT), str(project)], check=True)
    shutil.copy(ROOT / 'queue.sh', project)
    shutil.copytree(ROOT / 'experiments', project / 'experiments', dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    results, november = project / 'stat_tests' / 'UAI2027', folder / 'november'
    (stub / 'jobs').mkdir(parents=True)
    for name, body in STUBS.items():
        (stub / name).write_text(f'#!/bin/sh\n{body}\n')
        (stub / name).chmod(0o755)
    for venv in (project / 'venv' / 'bin', folder / 'worker' / 'bin'):
        venv.mkdir(parents=True)
        (venv / 'activate').write_text(':\n')
    for venv, body in ((project / 'venv', LAUNCHER_PYTHON), (folder / 'worker', WORKER_PYTHON)):
        (venv / 'bin' / 'python').write_text(f'#!/bin/sh\n{body}\n')
        (venv / 'bin' / 'python').chmod(0o755)
    clean = {k: v for k, v in os.environ.items() if not k.startswith(('SLURM_', 'UAI_', 'VENV'))}
    clean.update(PATH=f'{stub}{os.pathsep}{clean["PATH"]}', STUB=str(stub), UAI_SAVED=str(november),
                 REAL_PYTHON=sys.executable)

    def launch(*args, code=0, **env):
        """Run the launcher; return the submitted jobs as option dictionaries, and its output."""
        done = subprocess.run(['bash', 'queue.sh', *args], cwd=project, env={**clean, **env}, capture_output=True, text=True)
        assert done.returncode == code, (args, done.returncode, done.stdout, done.stderr)
        files = sorted((stub / 'jobs').iterdir(), key=lambda f: int(f.name))
        jobs = [dict(option.partition('=')[::2] for option in f.read_text().splitlines()) for f in files]
        for f in files:
            f.unlink()
        return jobs, done.stdout + done.stderr

    def finish(files):
        for f in files:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text('{}')

    assert launch('full', code=2)[0] == []  # CIFAR-100 is not there yet
    finish(project / 'data' / 'cifar-100-python' / name for name in ('train', 'test', 'meta'))
    assert '10 GB free' in launch('full', code=2, FREE_GB='10')[1]

    jobs, text = launch('full', '--dry-run')
    assert jobs == [] and text.count('sbatch --parsable') == 3 and not results.exists() and not (project / 'cached').exists()
    assert launch('full', '--dry', code=2)[0] == launch('nonsense', code=2)[0] == []
    assert launch('full', code=2, SLURM_ARRAY_TASK_ID='18')[0] == []  # sbatch queue.sh full

    # Without saved apple golds all four requests are trained; with them, only the new ones.
    assert launch('essential', '--dry-run')[1].count('47%12') == 1
    finish(november / f'seed_{seed}_job_1' / 'experiment' / 'results.json' for seed in plan.SEEDS)
    everything = lambda n: ','.join(map(str, range(n))) + '%12'
    (golds, seeds, analysis), _ = launch('essential')
    assert golds['--array'] == everything(36) and seeds['--array'] == everything(12) and '--array' not in analysis
    for job in (golds, seeds):
        assert [job[k] for k in ('--account', '--partition', '--qos', '--gres', '--cpus-per-task', '--mem')] == [
            'CASD_prod', 'boost_usr_prod', 'boost_qos_lprod', 'gpu:1', '8', '120G']
        assert job['--output'] == 'stat_tests/UAI2027/logs/slurm/%x-%A_%a.out'
    assert golds['--time'] == '02:00:00' and seeds['--time'] == '04:00:00'
    assert analysis['--dependency'] == 'afterany:1001:1002' and analysis['--partition'] == 'lrd_all_serial'
    assert '--gres' not in analysis and '--qos' not in analysis
    assert (results / 'logs' / 'slurm').is_dir()
    assert json.loads((results / 'plan.json').read_text()) == json.loads(json.dumps(plan.PLAN))
    with tarfile.open(next((results / 'source').glob('*/source.tar.gz'))) as archive:
        assert {'queue.sh', 'experiments/uai2027/campaign.py', 'experiments/configs/uai2027.py'} <= set(archive.getnames())

    # Queued jobs block a second submission; a rejected one stops the launcher.
    (stub / 'queued').write_text('1002_3 uai_seeds RUNNING\n')
    jobs, text = launch('essential', code=2)
    assert jobs == [] and 'still queued' in text and '--name=uai_golds,uai_seeds' in (stub / 'squeue_calls').read_text()
    assert 'uai_seeds RUNNING' in launch('status', 'full')[1]
    (stub / 'queued').unlink()
    assert launch('essential', code=1, SBATCH_FAILS='uai_golds')[0] == []  # and nothing after the rejected job

    # Resume: finished tasks are left out, a larger mode asks for the difference, and nothing is asked twice.
    finish(plan.seed_outputs(plan.SEEDS[0], 'essential', results) + plan.gold_outputs(0, results))
    (golds, seeds, _), _ = launch('essential')
    assert golds['--array'].startswith('1,2,') and seeds['--array'].startswith('1,2,')
    for index, seed in enumerate(plan.SEEDS):
        finish(plan.seed_outputs(seed, 'essential', results))
    for index in range(36):
        finish(plan.gold_outputs(index, results))
    (analysis,), _ = launch('essential')
    assert analysis['--job-name'] == 'uai_analysis' and '--dependency' not in analysis
    (seeds, analysis), _ = launch('full', ACCOUNT='', QOS='', PARTITION='gpu', ANALYSIS_PARTITION='', THROTTLE='3')
    assert seeds['--array'] == ','.join(map(str, range(12))) + '%3' and seeds['--time'] == '08:00:00'
    assert seeds['--partition'] == 'gpu' and not {'--account', '--qos'} & set(seeds) and '--partition' not in analysis
    assert '12/12' in launch('status')[1] and 'seed 3003' in launch('status', 'full')[1]
    (check,), _ = launch('smoke')
    assert check['--qos'] == 'boost_qos_dbg' and check['--time'] == '00:30:00' and '--array' not in check

    frozen = (results / 'plan.json').read_text()
    (results / 'plan.json').write_text(frozen.replace('"stability_rank": 80', '"stability_rank": 60'))
    jobs, text = launch('full', code=1)
    assert jobs == [] and 'must not change mid-campaign' in text
    (results / 'plan.json').write_text(frozen)

    # Workers, started exactly as Slurm would: the wrapped command with the exported variables.
    def work(job, code=0, **env):
        (stub / 'calls').unlink(missing_ok=True)
        exported = dict(x.split('=') for x in job['--export'].split(',')[1:])
        done = subprocess.run(['sh', '-c', job['--wrap']], cwd=project, capture_output=True, text=True, env={
            **clean, 'VENV_PATH': str(folder / 'worker'), 'SLURM_SUBMIT_DIR': str(project), 'SLURM_CPUS_PER_TASK': '8',
            **exported, **env})
        assert done.returncode == code, (done.returncode, done.stdout, done.stderr)
        return [line for line in (stub / 'calls').read_text().splitlines() if not line.endswith(' -')]

    prefix = 'results= -u -m experiments.uai2027.'
    assert work(seeds, SLURM_ARRAY_TASK_ID='7') == ['srun cpus=8', prefix + 'campaign seeds --task 7 --mode full']
    assert work(golds, SLURM_ARRAY_TASK_ID='47') == ['srun cpus=8', prefix + 'campaign golds --task 47 --mode essential']
    assert work(analysis) == [prefix + 'report']
    assert work(check) == ['srun cpus=8', prefix + 'campaign smoke', 'results=stat_tests/UAI2027_smoke -u -m experiments.uai2027.report']
    assert len(work(check, code=3, PYTHON_FAILS='campaign smoke')) == 2  # no analysis after a failed smoke run
    work(seeds, code=3, SLURM_ARRAY_TASK_ID='7', PYTHON_FAILS='campaign seeds')


PARTS = {'maths': maths, 'runner': runner, 'smoke': smoke, 'saved': saved, 'launcher': launcher}


def main():
    if sys.argv[1:2] == ['--interrupted']:  # killed by runner()
        cp.run_seed(synthetic_campaign(Path(sys.argv[2])), plan.SEEDS[2])
        return
    warnings.filterwarnings('ignore', message='Full backward hook|Using a non-full backward hook')
    for name in sys.argv[1:] or PARTS:
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix='uai2027-') as folder:
            PARTS[name](Path(folder).resolve())
        print(f'PASS {name} ({time.perf_counter() - started:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
