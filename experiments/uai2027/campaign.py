"""GPU side of the UAI 2027 campaign: one original and one basis per seed serve every experiment.

    python -m experiments.uai2027.campaign seeds --task 0 --mode full     # one Slurm array task
    python -m experiments.uai2027.campaign seeds --task 0 --only 05       # one experiment
    python -m experiments.uai2027.campaign golds --task 0                 # three golds
    python -m experiments.uai2027.campaign smoke                          # tiny settings, real data

Training, recovery, scoring and evaluation are the paper's own functions
(experiments/within_class.py). Every unit writes a JSON record last, with a key over all its
inputs: a matching record is skipped, a different one stops the job.
"""

import argparse
import copy
from functools import cached_property
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, TensorDataset

from experiments import within_class as wc
from experiments.configs import uai2027 as plan
from experiments.datasets import get_datasets
from experiments.models import create_resnet
from experiments.uai2027 import geometry as geo
from experiments.within_class_controls import _diagonal, _hash
from fisherunlearn.information.selection import (
    find_informative_params_matching, find_random_params_matching,
)
from fisherunlearn.information.spectral_wip import (
    core_score_from_subspace, make_ggn_matvec, score_agreement, theory_diagnostics,
)
from fisherunlearn.unlearning import UnlearnNet, reset_parameters

ROOT = Path(__file__).resolve().parents[2]
CODE = ('experiments/uai2027/campaign.py', 'experiments/uai2027/geometry.py',
        'experiments/configs/uai2027.py', 'experiments/within_class.py', 'experiments/datasets.py',
        'experiments/models.py', 'fisherunlearn/unlearning.py',
        'fisherunlearn/information/spectral_wip.py', 'fisherunlearn/information/selection.py')
TRAINING_KEYS = ('dataset_name', 'model_name', 'num_classes', 'train_epochs', 'batch_size',
                 'learning_rate', 'momentum', 'weight_decay', 'augment', 'drop_last')
ESTIMATOR_KEYS = ('spectral_num_power_iters', 'spectral_max_samples', 'spectral_target_max_samples',
                  'spectral_batch_size', 'spectral_curvature_backend', 'spectral_eigenvalue_min',
                  'spectral_eigenvalue_rtol', 'spectral_power_tolerance')


class StaleArtifact(RuntimeError):
    """A stored record was made from other inputs. Never mixed, never overwritten."""


def in_memory(dataset, rows=None):
    """Decode images once. Same tensors, labels and order as the lazy dataset, without PIL per epoch."""
    rows = range(len(dataset)) if rows is None else rows
    view = TensorDataset(torch.stack([dataset[i][0] for i in rows]),
                         torch.tensor([dataset.targets[i] for i in rows]))
    view.targets = [dataset.targets[i] for i in rows]
    view.fine_targets = [dataset.fine_targets[i] for i in rows]
    view.fine_to_coarse, view.fine_classes, view.classes = (
        dataset.fine_to_coarse, dataset.fine_classes, dataset.classes)
    return view


def save(value, path):
    """Atomic torch.save. The temporary keeps the stem because torch writes it into the archive,
    and byte-identical checkpoints are what the November SHA-256 manifest can confirm."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(value, path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)


def coordinates(bits, shapes):
    """Inverse of wc.mask_bits: boolean vector -> {parameter: selected indices}."""
    mask, offset = {}, 0
    for name, shape in shapes.items():
        size = math.prod(shape)
        mask[name] = torch.from_numpy(bits[offset:offset + size]).reshape(shape).nonzero()
        offset += size
    return mask


def recalibrate(model, dataset, config, device, seed):
    """Move only BatchNorm statistics: one training-mode pass, no gradients, recovery's own order."""
    wc._seed(seed)
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model.to(device).train()
    with torch.no_grad():
        for _ in range(config['recovery_epochs']):
            for inputs, _ in loader:
                model(inputs.to(device))
    return model.eval()


class Campaign:
    """Data, settings and output roots shared by all seeds."""

    def __init__(self, config, results, cache, saved, train, test, factory, device):
        wc._validate(config, device)
        self.config, self.device, self.factory = config, device, factory
        self.results, self.cache, self.saved = Path(results), Path(cache), saved
        self.train, self.test, self.fine = train, test, np.asarray(train.fine_targets)
        self.data_id = plan.fingerprint(train=self.fine.tolist(), test=list(test.fine_targets))
        self.code = hashlib.sha256(b''.join((ROOT / name).read_bytes() for name in CODE)).hexdigest()[:20]
        self.failed = []
        for request, spec in plan.REQUESTS.items():
            parent = train.fine_to_coarse[spec['target']]
            members = {k for k in range(100) if train.fine_to_coarse[k] == parent}
            if members != set(spec['members']) or spec['sibling'] not in members or spec['unrelated'] in members:
                raise ValueError(f'{request}: the plan does not match the superclasses of this dataset')
        plan.freeze(self.results, config)

    def rows(self, fine_class):
        return np.flatnonzero(self.fine == fine_class).tolist()

    def retained(self, request):
        return np.flatnonzero(self.fine != plan.REQUESTS[request]['target']).tolist()

    def record(self, path, key, compute, files=()):
        """Return the stored record if its key matches; otherwise compute it and write it last."""
        if path.is_file():
            stored = json.loads(path.read_text())
            if stored['key'] != key:
                raise StaleArtifact(f'{path} was made from other settings or another checkpoint. '
                                    f'Move {path.parent} away to recompute it.')
            if all(f.is_file() for f in files):
                return stored
        path.parent.mkdir(parents=True, exist_ok=True)
        log = self.results / 'logs' / path.relative_to(self.results).with_suffix('.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log)
        handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        logging.getLogger().addHandler(handler)
        cuda = torch.device(self.device).type == 'cuda'
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        logging.info('START %s', path.relative_to(self.results))
        try:
            result = compute()
            result.update(key=key, elapsed_seconds=time.perf_counter() - started, runtime={
                'torch': torch.__version__, 'numpy': np.__version__, 'cuda': torch.version.cuda,
                'gpu': torch.cuda.get_device_name() if cuda else None,
                'peak_gpu_gb': torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
                'slurm_job': os.environ.get('SLURM_JOB_ID'), 'code': self.code})
            wc._write_json(path, result)
            logging.info('DONE in %.1f s', result['elapsed_seconds'])
        except Exception:
            logging.exception('FAILED %s', path)
            raise
        finally:
            logging.getLogger().removeHandler(handler)
            handler.close()
        return json.loads(path.read_text())

    def attempt(self, name, function, *args):
        """Isolate failures: independent units still run, and the job exits nonzero at the end."""
        report = self.results / 'failures' / f'{name}.txt'
        try:
            value = function(*args)
        except StaleArtifact:
            raise
        except Exception:
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(traceback.format_exc())
            self.failed.append(name)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None
        report.unlink(missing_ok=True)
        return value


def run_golds(campaign, request, seed):
    """Three retrains without the requested class, with the paper's initialization and order seeds."""
    c, config = campaign, campaign.config
    spec, retained = plan.REQUESTS[request], c.retained(request)
    for index in range(config['num_gold_models']):
        directory = plan.gold_dir(c.results, request, seed)
        init = seed if index == 0 else plan.derived_seed(seed, 'gold_initialization', index)
        order = plan.derived_seed(seed, 'gold_training', index)

        def compute():
            wc._seed(init)  # index 0 shares the original's initialization
            model = c.factory().to(c.device)
            started = time.perf_counter()
            wc._train(model, Subset(c.train, retained), config['train_epochs'], config, c.device, order)
            seconds = time.perf_counter() - started
            # Predictions answer every planned question; weights allow later ones without retraining.
            save(wc._state(model), c.cache / 'golds' / request / f'seed_{seed}' / f'gold_{index}.pt')
            metrics = wc._metrics(model, c.train, c.test, c.rows(spec['target']),
                                  {**config, 'target_fine_class': spec['target']}, c.device,
                                  directory / f'gold_{index}.npz')
            return {'request': request, 'seed': seed, 'gold_index': index, 'initialization_seed': init,
                    'training_seed': order, 'training_seconds': seconds, 'metrics': metrics}

        key = plan.fingerprint(stage='gold', request=spec['target'], initialization=init, order=order,
                               recipe={k: config[k] for k in TRAINING_KEYS}, data=c.data_id)
        c.record(directory / f'gold_{index}.json', key, compute)


class SeedRun:
    """All units that share one original model."""

    def __init__(self, campaign, seed):
        self.c, self.seed = campaign, seed
        self.dir = plan.seed_dir(campaign.results, seed)
        self.cache = campaign.cache / f'seed_{seed}'

    # ------------------------------------------------------------ shared artifacts

    @cached_property
    def checkpoint(self):
        c, config = self.c, self.c.config
        files = self.cache / 'initial.pt', self.cache / 'original.pt'

        def compute():
            wc._seed(self.seed)
            model = c.factory().to(c.device)
            initial = wc._state(model)
            started = time.perf_counter()
            wc._train(model, c.train, config['train_epochs'], config, c.device, self.seed)
            seconds = time.perf_counter() - started
            save(initial, files[0])
            save(wc._state(model), files[1])
            return {'seed': self.seed, 'training_seconds': seconds,
                    'initial_sha256': _hash(files[0]), 'original_sha256': _hash(files[1])}

        key = plan.fingerprint(stage='original', seed=self.seed, data=c.data_id,
                               recipe={k: config[k] for k in TRAINING_KEYS})
        return c.record(self.dir / 'original.json', key, compute, files)

    @cached_property
    def original(self):
        self.checkpoint
        model = self.c.factory()
        model.load_state_dict(torch.load(self.cache / 'original.pt', map_location='cpu', weights_only=True))
        return model.to(self.c.device).eval()

    @cached_property
    def original_state(self):
        return wc._state(self.original)

    @cached_property
    def initial(self):
        self.checkpoint
        return torch.load(self.cache / 'initial.pt', map_location='cpu', weights_only=True)

    @cached_property
    def shapes(self):
        return {name: tuple(p.shape) for name, p in self.original.named_parameters()}

    def basis_record(self, tag, rank, samples=None):
        """Basis, Ritz values and projected matrices through the paper's own scoring function."""
        c, spec = self.c, plan.REQUESTS['apple']
        path = self.cache / f'basis_{tag}.pt'

        def compute():
            scores, info = wc._score(
                self.original, c.train, c.rows(spec['target']), c.rows(spec['sibling']),
                {**c.config, 'spectral_rank': rank}, plan.derived_seed(self.seed, 'curvature'), c.device,
                sample_indices=samples, cross_indices=c.rows(spec['unrelated']), return_basis=True)
            diagnostics = info['diagnostics']
            projected = {spec['target']: info['projected_target'],
                         spec['sibling']: diagnostics['control']['projected_target'],
                         spec['unrelated']: diagnostics['cross_control']['projected_target']}
            flat = {name: torch.cat([v.reshape(-1) for v in value.values()]) for name, value in scores.items()}
            save({'basis': info.pop('basis'), 'evals': info['evals_H'], 'projected': projected,
                  'samples': info['sample_indices'],
                  'scores': {spec['target']: flat['core'], spec['sibling']: flat['swap'],
                             spec['unrelated']: flat['cross'], 'leverage': flat['leverage']}}, path)
            return {'requested_rank': rank, 'projected': {str(k): v for k, v in projected.items()}, **info}

        key = plan.fingerprint(stage='basis', original=self.checkpoint['original_sha256'], rank=rank,
                               seed=plan.derived_seed(self.seed, 'curvature'), samples=samples,
                               estimator={k: c.config[k] for k in ESTIMATOR_KEYS})
        return c.record(self.dir / f'{tag}.json', key, compute, [path])

    def load_basis(self, tag):
        return torch.load(self.cache / f'basis_{tag}.pt', map_location='cpu', weights_only=True)

    @cached_property
    def basis_key(self):
        return self.basis_record('basis', self.c.config['spectral_rank'])['key']

    @cached_property
    def basis(self):
        self.basis_key
        return self.load_basis('basis')

    @cached_property
    def jacobian_key(self):
        c, path = self.c, self.cache / 'jacobian.npz'

        def compute():
            jacobian, logits, labels = geo.projected_jacobian(
                self.original, c.train, self.basis['basis'], c.device, c.config['jacobian_batch_size'])
            W, _ = geo.record_terms(jacobian, logits, labels)
            relative = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
            pool = geo.mean_curvature(W, self.basis['samples']['full'])
            errors = {'normalizer': relative(pool, np.diag(self.basis['evals'].double().numpy()))}
            errors.update({f'target_{k}': relative(geo.mean_curvature(W, c.rows(k)), v.double().numpy())
                           for k, v in self.basis['projected'].items()})
            # Same precision on both sides: a strict check of the Jacobians on the apple records.
            rows, U = c.rows(plan.REQUESTS['apple']['target']), self.basis['basis'].to(c.device)
            with geo.full_float32():
                product = make_ggn_matvec(self.original, DataLoader(
                    Subset(c.train, rows), batch_size=c.config['spectral_batch_size']),
                    torch.nn.CrossEntropyLoss(), c.device)[0](U)
                matched = relative(geo.mean_curvature(W, rows), (U.T @ product).double().cpu().numpy())
            # The stored scoring matrices were made with TF32 convolutions, hence the wider bound.
            if matched > 1e-3 or max(errors.values()) > 2e-2:
                raise RuntimeError(f'cached Jacobians do not reproduce the scoring matrices: {errors}; '
                                   f'at equal precision: {matched}')
            np.savez(path, jacobian=jacobian, logits=logits, labels=labels)
            return {'records': len(labels), 'relative_error_against_scoring': errors,
                    'relative_error_at_equal_precision': matched}

        key = plan.fingerprint(stage='jacobian', basis=self.basis_key)
        return c.record(self.dir / 'jacobian.json', key, compute, [path])['key']

    @cached_property
    def records(self):
        """(W, projected gradients) of every training record."""
        self.jacobian_key
        with np.load(self.cache / 'jacobian.npz') as z:
            return geo.record_terms(z['jacobian'], z['logits'], z['labels'])

    # ------------------------------------------------------------ scores and masks

    def named(self, flat):
        return wc._named_like(flat, self.original)

    def projected_target(self, fine_class):
        """U'H_cU. The paper's three classes come from its scoring call, the others from the Jacobians."""
        if fine_class in self.basis['projected']:
            return self.basis['projected'][fine_class]
        return torch.from_numpy(geo.mean_curvature(self.records[0], self.c.rows(fine_class))).float()

    def class_score(self, fine_class):
        if fine_class in self.basis['scores']:
            return self.basis['scores'][fine_class]
        return core_score_from_subspace(self.basis['basis'], self.basis['evals'],
                                        self.projected_target(fine_class))['diag_flat']

    @cached_property
    def _exact_diagonal(self):
        diagonal = geo.diagonal_operator(self.original, self.c.device, self.c.config['spectral_batch_size'])
        return diagonal, diagonal(Subset(self.c.train, self.basis['samples']['full']))

    def diagonal_score(self, fine_class):
        diagonal, pool = self._exact_diagonal
        return geo.diagonal_ratio(diagonal(Subset(self.c.train, self.c.rows(fine_class))), pool)

    def random_mask(self, core, seed):
        wc._seed(seed)
        return find_random_params_matching(self.named(self.basis['scores']['leverage']), core)

    def allocation(self, mask):
        counts = {}
        for name, selected in mask.items():
            module = name.rpartition('.')[0]
            counts[module] = counts.get(module, 0) + len(selected)
        return counts

    def masks_record(self, request):
        c, spec, budget = self.c, plan.REQUESTS[request], self.c.config['budget']
        number = list(plan.REQUESTS).index(request)
        directory, arms = self.dir / request, plan.request_arms(request)

        def compute():
            U, evals = self.basis['basis'], self.basis['evals']
            F = self.projected_target(spec['target'])
            score = {'core': self.class_score(spec['target']), 'sibling': self.class_score(spec['sibling']),
                     'unrelated': self.class_score(spec['unrelated']), 'leverage': self.basis['scores']['leverage'],
                     'diagonal': self.diagonal_score(spec['target']),
                     'ablation': core_score_from_subspace(U, evals, torch.diag(F.diagonal()))['diag_flat']}
            select = lambda name: wc.select_global_parameters(self.named(score[name]), budget)
            core = select('core')
            chosen = {'core': core, 'random': self.random_mask(
                core, plan.derived_seed(self.seed, 'random_selection', 10 * number + 1))}
            for name in ('sibling', 'unrelated', 'leverage', 'diagonal', 'ablation'):
                chosen[name] = find_informative_params_matching(self.named(score[name]), core)
            for name in ('sibling', 'unrelated', 'leverage') + (('diagonal',) if request == 'apple' else ()):
                chosen[f'{name}_global'] = select(name)
            if request == 'apple':  # the paper's control, estimator and seed unchanged
                chosen['diagonal_unmatched'] = wc.select_global_parameters(_diagonal(
                    self.original, c.train, {'config': c.config, 'retained_indices': c.retained(request),
                                             'target_indices': c.rows(spec['target']),
                                             'seeds': {'curvature': plan.derived_seed(self.seed, 'curvature')}},
                    c.device), budget)
            chosen = {name: chosen[name] for name in arms}
            directory.mkdir(parents=True, exist_ok=True)
            wc.save_masks(directory / 'masks.npz', chosen, self.shapes)
            bits = {name: wc.mask_bits(mask, self.shapes) for name, mask in chosen.items()}
            modules = {}
            for name, shape in self.shapes.items():
                module = name.rpartition('.')[0]
                modules[module] = modules.get(module, 0) + math.prod(shape)
            counts = {name: self.allocation(mask) for name, mask in chosen.items()}
            total = score['core'].double().sum()
            core_bits, described = bits['core'], {}
            for name, value in bits.items():
                chance = sum(counts['core'].get(m, 0) * counts[name].get(m, 0) / size for m, size in modules.items())
                described[name] = {
                    'selected': int(value.sum()), 'sha256': hashlib.sha256(np.packbits(value).tobytes()).hexdigest(),
                    'overlap_with_core': float((value & core_bits).sum() / core_bits.sum()),
                    'overlap_by_chance': float(chance / core_bits.sum()),
                    'own_score_mass': float(score['core'].double()[torch.from_numpy(value)].sum() / total),
                    'selected_per_module': counts[name]}
            whitened = F.double() / torch.outer(evals.double(), evals.double()).sqrt()
            return {
                'request': request, 'seed': self.seed, 'budget_percent': budget, 'arms': described,
                'module_sizes': modules,
                'agreement_with_core': {name: score_agreement(score['core'], score[name])
                                        for name in score if name != 'core'},
                'theory': theory_diagnostics(evals, F, whitened, len(c.rows(spec['target'])) / len(c.train),
                                             len(c.retained(request))),
                'offdiagonal_share_of_trace_B2': float(1 - whitened.diagonal().square().sum() / whitened.square().sum()),
                'diagonal_undefined_count': int((score['diagonal'] == 0).sum())}

        key = plan.fingerprint(stage='masks', basis=self.basis_key, jacobian=self.jacobian_key, request=spec,
                               budget=budget, arms=arms)
        return c.record(directory / 'masks.json', key, compute, [directory / 'masks.npz'])

    def bits(self, request, arm, file='masks.npz'):
        return wc.load_mask_bits(self.dir / request / file, arm)

    # ------------------------------------------------------------ interventions

    def evaluate(self, model, request, name):
        c, target = self.c, plan.REQUESTS[request]['target']
        (self.dir / request).mkdir(parents=True, exist_ok=True)
        return wc._metrics(model, c.train, c.test, c.rows(target), {**c.config, 'target_fine_class': target},
                           c.device, self.dir / request / f'{name}.npz')

    def model_record(self, request, name, build, **inputs):
        """Evaluate the model returned by build() and store it with everything that defines it."""
        def compute():
            model, extra = build()
            return {'request': request, 'seed': self.seed, 'arm': name, **extra,
                    'original_sha256': self.checkpoint['original_sha256'],
                    'metrics': self.evaluate(model, request, name)}

        key = plan.fingerprint(stage='model', name=name, request=plan.REQUESTS[request]['target'],
                               original=self.checkpoint['original_sha256'], data=self.c.data_id, **inputs)
        return self.c.record(self.dir / request / f'{name}.json', key, compute)

    def recover(self, request, name, bits, budget=None):
        """Reset, then one epoch on retained data over the selected weights: the paper's intervention."""
        c, config = self.c, self.c.config
        order = plan.derived_seed(self.seed, 'recovery')

        def build():
            started = time.perf_counter()
            net = UnlearnNet(self.original, coordinates(bits, self.shapes), reset_reference=self.initial).to(c.device)
            wc._train(net, Subset(c.train, c.retained(request)), config['recovery_epochs'], config, c.device, order)
            recovered = copy.deepcopy(self.original)
            recovered.load_state_dict(net.get_retrained_params())
            seconds = time.perf_counter() - started
            return recovered, {'recovery_seconds': seconds, 'budget_percent': budget or config['budget'],
                               'audit': wc._audit(wc._state(recovered), self.original_state, self.shapes, bits)}

        return self.model_record(request, name, build, order=order, epochs=config['recovery_epochs'],
                                 mask=hashlib.sha256(np.packbits(bits).tobytes()).hexdigest(),
                                 recipe={k: config[k] for k in TRAINING_KEYS})

    def stages(self, request):
        """Experiment 07: the same masks before any update, and with only BatchNorm statistics updated."""
        c, order = self.c, plan.derived_seed(self.seed, 'recovery')
        retained = Subset(c.train, c.retained(request))

        def reset(bits):
            model = copy.deepcopy(self.original)
            if bits is not None:
                model.load_state_dict(reset_parameters(self.original, coordinates(bits, self.shapes), self.initial))
            return model

        for arm in plan.STAGE_ARMS:
            bits = self.bits(request, arm)
            digest = hashlib.sha256(np.packbits(bits).tobytes()).hexdigest()
            self.model_record(request, f'{arm}_after_reset', lambda: (reset(bits), {}), mask=digest)
            self.model_record(request, f'{arm}_after_recalibration', lambda: (
                recalibrate(reset(bits), retained, c.config, c.device, order), {}), mask=digest, order=order)
        self.model_record(request, 'original_recalibrated', lambda: (
            recalibrate(reset(None), retained, c.config, c.device, order), {}), order=order)

    # ------------------------------------------------------------ diagnostics

    def replay(self, request):
        """Experiment 01: hold basis and mask fixed, and look at the rows that are kept."""
        c, config, spec = self.c, self.c.config, plan.REQUESTS[request]
        number = list(plan.REQUESTS).index(request)

        def compute():
            U, own = self.basis['basis'].to(c.device), self.class_score(spec['target']).double()
            observers = self.observers(request)
            alpha = len(c.rows(spec['target'])) / len(c.train)

            def describe(bits):
                record, right, singular = geo.kept_row_geometry(
                    U, torch.from_numpy(bits).to(c.device), config['rank_tolerances'])
                record['own_score_mass'] = float(own[torch.from_numpy(bits)].sum() / own.sum())
                # Eq. (59) is needed only where a latent direction is lost; otherwise nothing is.
                record['kept_information_fraction'] = {}
                for tolerance, rank in record['rank_at_tolerance'].items():
                    if rank < record['rank']:
                        V = right[:, singular > float(tolerance)]
                        record['kept_information_fraction'][tolerance] = {
                            name: (geo.surrogate_information(**o, alpha=alpha, V=V)['total']
                                   / geo.surrogate_information(**o, alpha=alpha)['total']) if rank else 0.
                            for name, o in observers.items()}
                return record

            core = coordinates(self.bits(request, 'core'), self.shapes)
            extra = [describe(wc.mask_bits(self.random_mask(core, plan.derived_seed(
                self.seed, 'replay_random', config['replay_random_masks'] * number + i)), self.shapes))
                for i in range(config['replay_random_masks'])]
            return {'request': request, 'seed': self.seed, 'random_draws': extra,
                    'arms': {arm: describe(self.bits(request, arm)) for arm in plan.request_arms(request)}}

        key = plan.fingerprint(stage='replay', masks=self.masks_record(request)['key'],
                               tolerances=config['rank_tolerances'], draws=config['replay_random_masks'])
        return c.record(self.dir / request / 'replay.json', key, compute)

    def observers(self, request):
        """Explicit (A, F, G, g, mu) choices for eq. (59): two beliefs about G, with and without gradients."""
        W, p = self.records
        target, retained = self.c.rows(plan.REQUESTS[request]['target']), self.c.retained(request)
        alpha = len(target) / len(W)
        F, retained_curvature = geo.mean_curvature(W, target), geo.mean_curvature(W, retained)
        A = (1 - alpha) * retained_curvature + alpha * F
        g = p[target].mean(0)
        mu = (1 - alpha) * p[retained].mean(0) + alpha * g
        centered = p[retained] - p[retained].mean(0)
        G = {'resampled_gradients': (1 - alpha) ** 2 * centered.T @ centered / len(retained) ** 2,
             'natural': (1 - alpha) ** 2 * retained_curvature / len(retained)}
        zero = np.zeros(len(A))
        return {f'{name}_{label}': {'A': A, 'F': F, 'G': value, 'g': g_, 'mu': mu_}
                for name, value in G.items()
                for label, g_, mu_ in (('covariance_only', zero, zero), ('with_gradient', g, zero),
                                       ('with_gradient_and_offset', g, mu))}

    def force(self, request):
        """Experiment 05: the covariance term dropped by (A4), at the fixed point and basis."""
        c, config = self.c, self.c.config
        number = list(plan.REQUESTS).index(request)

        def compute():
            W, p = self.records
            target, retained = c.rows(plan.REQUESTS[request]['target']), c.retained(request)
            evals = self.basis['evals'].double().numpy()
            alpha, pool = len(target) / len(W), Subset(c.train, self.basis['samples']['full'])
            drift = lambda a: {step / alpha: K for step, K in geo.curvature_drift(
                self.original, pool, self.basis['basis'], a, [alpha * h for h in config['drift_steps']],
                c.device, config['jacobian_batch_size']).items()}
            variants = {'primary': {'drift': drift}, 'offset': {'offset': True}, 'pool_normalizer': {'normalizer': evals},
                        'reduced_rank': {'rank': min(config['reduced_rank'], len(evals))},
                        'half_sample': {'scheme': 'half'}, 'stratified': {'scheme': 'stratified'}}
            return {'request': request, 'seed': self.seed, 'variants': {
                name: geo.force_diagnostic(
                    W, p, retained, target, c.fine, resamples=config['resamples'], blocks=config['resample_blocks'],
                    rng=np.random.default_rng(plan.derived_seed(self.seed, 'resampling', number)), **options)
                for name, options in variants.items()}}

        key = plan.fingerprint(stage='force', jacobian=self.jacobian_key, request=plan.REQUESTS[request],
                               resamples=config['resamples'], blocks=config['resample_blocks'],
                               reduced_rank=config['reduced_rank'], drift_steps=config['drift_steps'])
        return c.record(self.dir / request / 'force.json', key, compute)

    def label_draws(self):
        """Experiment 03: how many sampled labels per record a stable diagonal mask needs (apple)."""
        c, config, target = self.c, self.c.config, plan.REQUESTS['apple']['target']

        def compute():
            pool, records = (Subset(c.train, rows) for rows in (self.basis['samples']['full'], c.rows(target)))
            core = coordinates(self.bits('apple', 'core'), self.shapes)
            exact = self.bits('apple', 'diagonal')
            diagonal = geo.diagonal_operator(self.original, c.device, config['spectral_batch_size'], sampled=True)
            drawn = []
            for replicate in range(config['label_replicates']):
                wc._seed(plan.derived_seed(self.seed, 'label_draws', replicate))
                sums, snapshots = [0., 0.], {}
                for draw in range(1, max(config['label_draws']) + 1):
                    sums = [sums[0] + diagonal(pool), sums[1] + diagonal(records)]
                    if draw in config['label_draws']:
                        snapshots[draw] = wc.mask_bits(find_informative_params_matching(
                            self.named(geo.diagonal_ratio(sums[1], sums[0])), core), self.shapes)
                drawn.append(snapshots)
            share = lambda a, b: float((a & b).sum() / a.sum())
            return {'request': 'apple', 'seed': self.seed, 'draws': [
                {'labels_per_record': draw,
                 'overlap_with_exact': [share(snapshots[draw], exact) for snapshots in drawn],
                 'overlap_between_replicates': [share(drawn[i][draw], drawn[j][draw])
                                                for i in range(len(drawn)) for j in range(i)]}
                for draw in config['label_draws']]}

        key = plan.fingerprint(stage='label_draws', masks=self.masks_record('apple')['key'],
                               draws=config['label_draws'], replicates=config['label_replicates'])
        return c.record(self.dir / 'apple' / 'label_draws.json', key, compute)

    def reproduction(self):
        """Is the retrained original the November model? Checksums, logits and masks say so."""
        c, saved = self.c, plan.saved_run(self.seed, self.c.saved) if self.c.saved else None
        path = self.dir / 'reproduction.json'
        if path.is_file():  # the November folder may be copied, or removed, between two submissions
            stored = json.loads(path.read_text())
            if saved is None:
                return stored
            if stored['saved_run'] is None:
                path.unlink()

        def compute():
            if saved is None:
                return {'seed': self.seed, 'saved_run': None}
            manifest = {row['file']: row['sha256'] for row in
                        json.loads((saved / 'deleted_checkpoints.json').read_text())}
            with np.load(saved / 'predictions' / 'original.npz') as z:
                before = z['logits']
            with np.load(self.dir / 'apple' / 'original.npz') as z:
                after = z['logits']
            stems = {'core': 'core_10', 'sibling': 'swap_10', 'unrelated': 'cross_10',
                     'leverage': 'leverage_10', 'random': 'random_10', 'diagonal_unmatched': 'diagonal_10'}
            overlap = {}
            for arm, stem in stems.items():
                folder = saved if arm != 'diagonal_unmatched' else saved.parent / 'controls'
                if (folder / 'masks.npz').is_file():
                    old, new = wc.load_mask_bits(folder / 'masks.npz', stem), self.bits('apple', arm)
                    overlap[arm] = float((old & new).sum() / new.sum())
            return {'seed': self.seed, 'saved_run': str(saved),
                    'initial_identical': manifest['initial.pt'] == self.checkpoint['initial_sha256'],
                    'original_identical': manifest['original.pt'] == self.checkpoint['original_sha256'],
                    'max_logit_difference': float(np.abs(after - before).max()),
                    'prediction_agreement': float((after.argmax(1) == before.argmax(1)).mean()),
                    'mask_overlap_with_saved': overlap}

        key = plan.fingerprint(stage='reproduction', masks=self.masks_record('apple')['key'],
                               saved=saved.parent.name if saved else None)
        return c.record(path, key, compute)

    # ------------------------------------------------------------ Experiment 08

    def stability(self, tag, name, rank, samples):
        """Rescore apple in another basis, compare with the campaign basis, recover its core mask."""
        c, config, spec = self.c, self.c.config, plan.REQUESTS['apple']
        path, stored = self.dir / 'apple' / f'stability_{tag}.json', self.dir / 'apple' / f'masks_{tag}.npz'

        def compute():
            solved = self.basis_record(f'basis_{tag}', rank, samples)
            other, base = self.load_basis(f'basis_{tag}'), self.basis
            k = min(base['basis'].shape[1], other['basis'].shape[1])
            leading, evals = other['basis'][:, :k], other['evals'][:k]
            score = {key: core_score_from_subspace(leading, evals, other['projected'][spec[key]][:k, :k])['diag_flat']
                     for key in ('target', 'sibling', 'unrelated')}
            core = wc.select_global_parameters(self.named(score['target']), config['budget'])
            chosen = {'core': core, **{key: find_informative_params_matching(self.named(score[key]), core)
                                       for key in ('sibling', 'unrelated')}}
            wc.save_masks(stored, chosen, self.shapes)
            bits = {key: wc.mask_bits(mask, self.shapes) for key, mask in chosen.items()}
            share = lambda a, b: float((a & b).sum() / a.sum())
            cosines = torch.linalg.svdvals(sum(
                base['basis'][s:s + (1 << 20), :k].double().T @ leading[s:s + (1 << 20)].double()
                for s in range(0, len(leading), 1 << 20))).clamp(max=1)
            before = base['evals'][:k].double()
            result = {
                'request': 'apple', 'seed': self.seed, 'compared_rank': k, 'solved_rank': rank,
                'principal_angle_degrees': torch.rad2deg(torch.arccos(cosines)).tolist(),
                'ritz_relative_change': ((evals.double() - before) / before).tolist(),
                'max_relative_residual_leading': max(solved['diagnostics']['retained_eigenpair_relative_residuals'][:k]),
                'core_mask_overlap': share(bits['core'], self.bits('apple', 'core')),
                'score_agreement': score_agreement(self.class_score(spec['target']), score['target']),
                'core_sibling_overlap': share(bits['core'], bits['sibling']),
                'core_unrelated_overlap': share(bits['core'], bits['unrelated'])}
            if other['basis'].shape[1] > k:  # Experiment 01 again, at the rank that was solved
                full = core_score_from_subspace(other['basis'], other['evals'], other['projected'][spec['target']])
                top = wc.select_global_parameters(self.named(full['diag_flat']), config['budget'])
                mass = full['diag_flat'].double()
                drawn = self.random_mask(top, plan.derived_seed(self.seed, 'replay_random', 90))
                result['replay'] = {}
                for arm, mask in (('core', top), ('random', drawn)):
                    reset = torch.from_numpy(wc.mask_bits(mask, self.shapes))
                    record, _, _ = geo.kept_row_geometry(other['basis'], reset, config['rank_tolerances'])
                    result['replay'][arm] = {**record, 'own_score_mass': float(mass[reset].sum() / mass.sum())}
            return result

        key = plan.fingerprint(stage=f'stability_{tag}', basis=self.basis_key, rank=rank, samples=samples,
                               budget=config['budget'], masks=self.masks_record('apple')['key'])
        record = c.record(path, key, compute, [stored])
        (self.cache / f'basis_basis_{tag}.pt').unlink(missing_ok=True)  # 0.9-3.6 GB, no longer needed
        self.recover('apple', name, self.bits('apple', 'core', f'masks_{tag}.npz'))
        return record

    def redrawn_pool(self):
        """Another pool of the same size; target and control records and the solver start stay fixed."""
        generator = torch.Generator().manual_seed(plan.derived_seed(self.seed, 'pool_redraw'))
        size = len(self.basis['samples']['full'])
        return {**self.basis['samples'], 'full': torch.randperm(len(self.c.train), generator=generator)[:size].tolist()}

    def core_mask(self, budget):
        return wc.select_global_parameters(
            self.named(self.class_score(plan.REQUESTS['apple']['target'])), budget)

    def core_at(self, budget):
        return self.recover('apple', f'core_{budget:g}', wc.mask_bits(self.core_mask(budget), self.shapes), budget)

    def random_repeat(self, budget, draw):
        position = self.c.config['sweep_budgets'].index(budget)
        seed = (plan.derived_seed(self.seed, 'random_selection', position) if draw == 0
                else plan.derived_seed(self.seed, 'random_repeat', 10 * position + draw))
        return self.recover('apple', plan.repeat_name(budget, draw),
                            wc.mask_bits(self.random_mask(self.core_mask(budget), seed), self.shapes), budget)

    # ------------------------------------------------------------ optional

    def ssd(self, request):
        """Selective Synaptic Dampening as published: no reset, no recovery, its own importance."""
        from experiments.rescore_saved import ssd_dampen, ssd_importance

        c, config, target = self.c, self.c.config, plan.REQUESTS[request]['target']
        names = [f'ssd_{alpha:g}' for alpha in config['ssd_alphas']]
        if all((self.dir / request / f'{name}.json').is_file() for name in names):
            return
        started = time.perf_counter()
        forget, retained = Subset(c.train, c.rows(target)), Subset(c.train, c.retained(request))
        model = copy.deepcopy(self.original).cpu()
        importance = {name: ssd_importance(model, data, c.device, config['ssd_batch_size'])
                      for name, data in (('full', ConcatDataset([retained, forget])), ('forget', forget))}
        seconds = time.perf_counter() - started

        def build(alpha):
            dampened, chosen = ssd_dampen(model, importance['full'], importance['forget'], alpha, config['ssd_lambda'])
            return dampened, {'alpha': alpha, 'importance_seconds': seconds,
                              'selected_fraction': sum(map(len, chosen.values())) / sum(p.numel() for p in model.parameters())}

        for alpha, name in zip(config['ssd_alphas'], names):
            self.model_record(request, name, lambda: build(alpha), alpha=alpha, dampening=config['ssd_lambda'],
                              batch=config['ssd_batch_size'])


def run_seed(campaign, seed, mode='essential', only=None):
    """Shared artifacts first, then units in the review's order of importance."""
    run, config = SeedRun(campaign, seed), campaign.config
    unit = lambda name, function, *args: campaign.attempt(f'seed_{seed}_{name}', function, *args)
    wanted = set(only or [k for k, v in plan.EXPERIMENTS.items()
                          if plan.MODES.index(v[1]) <= plan.MODES.index(mode)])
    arms = {arm for experiment in wanted for arm in plan.EXPERIMENT_ARMS.get(experiment, ())}
    for request in plan.REQUESTS:
        run.model_record(request, 'original', lambda: (run.original, {}))
    run.basis_key, run.jacobian_key
    ready = [request for request in plan.REQUESTS if unit(f'{request}_masks', run.masks_record, request)]
    if 'apple' in ready:
        unit('reproduction', run.reproduction)
    for request in ready:
        if '01' in wanted:
            unit(f'{request}_replay', run.replay, request)
        for arm in plan.request_arms(request):
            if arm in arms:
                unit(f'{request}_{arm}', run.recover, request, arm, run.bits(request, arm))
        if '05' in wanted:
            unit(f'{request}_force', run.force, request)
    if '03' in wanted and 'apple' in ready:
        unit('label_draws', run.label_draws)
    if '07' in wanted:
        for request in ready:
            unit(f'{request}_stages', run.stages, request)
    if '08' in wanted and 'apple' in ready:
        for budget, draw in plan.random_repeats(config):
            unit(plan.repeat_name(budget, draw), run.random_repeat, budget, draw)
        unit('stability_rank', run.stability, 'rank', 'core_leading_rank',
             config['stability_rank'], run.basis['samples'])
        unit('stability_pool', run.stability, 'pool', 'core_redrawn_pool',
             config['spectral_rank'], run.redrawn_pool())
    if '09' in wanted:
        for request in plan.REQUESTS:
            unit(f'{request}_ssd', run.ssd, request)
        for budget in config['optional_core_budgets']:
            unit(f'core_{budget:g}', run.core_at, budget)
    return run


def real_campaign(device, config=plan.CONFIG, results=None, cache=None, saved=plan.SAVED, per_class=None):
    """CIFAR-100 with the paper's transforms, decoded once and checked against the lazy dataset."""
    config = dict(config)
    lazy = get_datasets(config)
    fine = np.asarray(lazy[0].fine_targets)
    rows = None if per_class is None else np.sort(np.concatenate(
        [np.flatnonzero(fine == value)[:per_class] for value in range(100)])).tolist()
    train, test = in_memory(lazy[0], rows), in_memory(lazy[1])
    for i in range(0, len(test), len(test) // 50):
        image, label = lazy[1][i]
        if not torch.equal(image, test[i][0]) or label != test[i][1]:
            raise RuntimeError('in-memory images differ from the lazy dataset')
    return Campaign(config, results or plan.RESULTS, cache or plan.CACHE, saved, train, test,
                    lambda: create_resnet(config), device), lazy


def smoke(device):
    """Every unit once, on real images and the real network, with tiny settings (one seed).

    Apple and one new request reach every code path and leave room in the 30-minute debug QoS.
    """
    for request in set(plan.REQUESTS) - {'apple', 'tiger'}:
        del plan.REQUESTS[request]
    results, cache = Path('stat_tests/UAI2027_smoke'), Path('cached/uai2027_smoke')
    for directory in (results, cache):
        shutil.rmtree(directory, ignore_errors=True)
    campaign, lazy = real_campaign(device, plan.SMOKE_CONFIG, results, cache, saved=None, per_class=50)
    seed = plan.SEEDS[0]
    for name, data in (('lazy', Subset(lazy[0], range(min(5000, len(lazy[0]))))), ('in memory', campaign.train)):
        started = time.perf_counter()
        for _ in DataLoader(data, batch_size=128, shuffle=True):
            pass
        print(f'loader, {name}: {50000 / len(data) * (time.perf_counter() - started):.1f} s per 50,000 images')
    for request in plan.REQUESTS:
        campaign.attempt(f'golds_{request}', run_golds, campaign, request, seed)
    run_seed(campaign, seed, 'optional')
    before = {f: f.stat().st_mtime_ns for f in results.rglob('*.json')}
    run_seed(campaign, seed, 'optional')  # resume must not touch a finished record
    assert before == {f: f.stat().st_mtime_ns for f in results.rglob('*.json')}, 'resume recomputed a unit'
    missing = [str(f) for f in plan.seed_outputs(seed, 'optional', results, campaign.config) if not f.is_file()]
    timing = [(json.loads(f.read_text()), f) for f in sorted((results / 'runs').rglob('*.json'))]
    for record, f in timing:
        print(f"{f.relative_to(results)}: {record['elapsed_seconds']:.1f} s, "
              f"peak {record['runtime']['peak_gpu_gb'] or 0:.1f} GB")
    if campaign.failed or missing:
        raise SystemExit(f'SMOKE FAILED: {campaign.failed}; missing {missing}')
    shutil.rmtree(cache)
    print(f'PASS: every campaign unit ran once and resumed cleanly on {device}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['golds', 'seeds', 'smoke'])
    parser.add_argument('--task', type=int, help='Slurm array index')
    parser.add_argument('--mode', choices=plan.MODES, default='essential')
    parser.add_argument('--only', nargs='+', choices=sorted(plan.EXPERIMENTS), help='experiments to run')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.stage == 'smoke':
        return smoke(args.device)
    if args.task is None:
        parser.error('--task is required')
    campaign, _ = real_campaign(args.device)
    if args.stage == 'golds':
        request, seed = plan.gold_task(args.task)
        campaign.attempt(f'golds_{request}_seed_{seed}', run_golds, campaign, request, seed)
    else:
        run_seed(campaign, plan.SEEDS[args.task], args.mode, args.only)
    if campaign.failed:
        raise SystemExit(f'failed units: {campaign.failed}; see {campaign.results}/failures')


if __name__ == '__main__':
    main()
