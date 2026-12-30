"""Math of Experiments 01, 03 and 05. Checked in validation/check_uai2027.py.

Notation follows the paper: U basis, A = U'HU, F = U'H_T U, g = U'grad L_T, G = Cov(zeta),
Sigma = A^-1 G A^-1, alpha = target share. Small matrices are NumPy float64.
"""

from contextlib import contextmanager
import copy

import numpy as np
import torch
from backpack import backpack, extend
from backpack.extensions import DiagGGNExact, DiagGGNMC
from torch import nn
from torch.utils.data import DataLoader

from fisherunlearn.information.spectral_wip import (
    flatten_params, get_param_info, get_trainable_params, set_params_from_flat, split_columns_to_param_blocks,
)


# ---------------------------------------------------------------- Experiment 01

def kept_row_geometry(basis, reset, tolerances, chunk=1 << 20):
    """What a fixed reset leaves of span(U). ``reset`` is a boolean vector over weights.

    Everything is accumulated in float64: I - U_R'U_R, the direct Gram U_K'U_K, and the
    singular values of U_K from a chunked QR, which stays accurate when the Gram is nearly
    singular. Returns (record, right singular vectors as columns, singular values).
    """
    rank = basis.shape[1]
    identity = torch.eye(rank, dtype=torch.float64, device=basis.device)
    reset_gram, kept_gram = torch.zeros_like(identity), torch.zeros_like(identity)
    triangle = identity[:0]
    for start in range(0, len(basis), chunk):
        rows, gone = basis[start:start + chunk].double(), reset[start:start + chunk]
        removed, kept = rows[gone], rows[~gone]
        reset_gram += removed.T @ removed
        kept_gram += kept.T @ kept
        triangle = torch.linalg.qr(torch.cat([triangle, kept]), mode='r').R
    _, singular, right = torch.linalg.svd(triangle, full_matrices=True)
    singular = torch.cat([singular, singular.new_zeros(rank - len(singular))])
    smallest = singular[-1].item()
    record = {
        'reset_count': int(reset.sum()), 'kept_count': int((~reset).sum()), 'rank': rank,
        'sigma_min': smallest, 'sigma_max': singular[0].item(),
        'condition_number': singular[0].item() / smallest if smallest > 0 else None,
        'min_eigenvalue_direct_gram': torch.linalg.eigvalsh(kept_gram)[0].item(),
        'min_eigenvalue_subtraction': torch.linalg.eigvalsh(identity - reset_gram)[0].item(),
        'orthonormality_error': torch.linalg.matrix_norm(reset_gram + kept_gram - identity, ord=2).item(),
        'reset_leverage_fraction': reset_gram.trace().item() / rank,
        'rank_at_tolerance': {f'{t:g}': int((singular > t).sum()) for t in tolerances},
        'singular_values': singular.tolist(),
    }
    return record, right.T.cpu().numpy(), singular.cpu().numpy()


def surrogate_information(A, F, G, g, alpha, mu=None, V=None):
    """Fisher information about inclusion in V'Z at t = 1 (paper eq. app_kept_info).

    V = None observes all of Z and returns Theorem 1. For a rank-deficient reset, V spans the
    orthogonal complement of ker U_K; the answer then depends on G, g and the offset mu.
    """
    inverse = np.linalg.inv(A)
    mu = np.zeros(len(A)) if mu is None else mu
    V = np.eye(len(A)) if V is None else V
    sigma = inverse @ G @ inverse
    slope = inverse @ F @ sigma
    mean_slope = alpha * V.T @ inverse @ (F @ inverse @ mu - g)
    covariance_slope = -alpha * V.T @ (slope + slope.T) @ V
    root = np.linalg.cholesky(V.T @ sigma @ V)
    a = np.linalg.solve(root, mean_slope)
    Q = np.linalg.solve(root, np.linalg.solve(root, covariance_slope).T)
    mean, covariance = float(a @ a), float(0.5 * (Q ** 2).sum())
    return {'mean': mean, 'covariance': covariance, 'total': mean + covariance}


# ---------------------------------------------------------------- Experiment 03

def diagonal_operator(model, device, batch_size, sampled=False):
    """Return f(dataset) = mean diagonal of the GGN, flattened in parameter order.

    For softmax cross-entropy this is the diagonal of the model Fisher. The default takes the
    exact expectation over predicted labels; ``sampled`` draws one label per record and call.
    """
    model = extend(copy.deepcopy(model).to(device).eval(), use_converter=True)
    loss_fn = extend(nn.CrossEntropyLoss())
    extension, attribute = ((DiagGGNMC(mc_samples=1), 'diag_ggn_mc') if sampled
                            else (DiagGGNExact(), 'diag_ggn_exact'))

    def diagonal(dataset):
        total = 0.
        for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            model.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device)), y.to(device))
            with backpack(extension):
                loss.backward()
            total = total + len(x) * torch.cat(
                [getattr(p, attribute).detach().reshape(-1) for p in model.parameters()])
        return (total / len(dataset)).cpu()

    return diagonal


def diagonal_ratio(target, pool):
    """([H_T]_ii / H_ii)^2, zero where either diagonal is not positive (the paper's convention)."""
    ratio = torch.zeros_like(pool)
    ok = (pool > 0) & (target > 0)
    ratio[ok] = (target[ok] / pool[ok]).square()
    return ratio


# ---------------------------------------------------------------- Experiment 05

@contextmanager
def full_float32():
    """No TF32 in convolutions. Ampere GPUs use it by default: 10 mantissa bits, so curvatures move by
    0.2-0.8%. Training and scoring keep the default, as in November."""
    before = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = before


@full_float32()
def projected_jacobian(model, dataset, basis, device, batch_size=256):
    """J_n U (N x outputs x r), logits and labels for every record, in evaluation mode.

    Reverse mode only, as in make_ggn_matvec: J v is the derivative of the pullback J'w in w.
    """
    params = get_trainable_params(model)
    shapes, numels, _ = get_param_info(params)
    directions = [block.to(device) for block in split_columns_to_param_blocks(basis, shapes, numels)]
    model.to(device).eval()
    jacobian, logits, labels = [], [], []
    for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        outputs = model(x.to(device))
        dual = torch.zeros_like(outputs, requires_grad=True)
        pullback = torch.autograd.grad(outputs, params, grad_outputs=dual,
                                       create_graph=True, allow_unused=True)
        active = [i for i, g in enumerate(pullback) if g is not None and g.requires_grad]
        columns = [torch.autograd.grad([pullback[i] for i in active], dual,
                                       grad_outputs=[directions[i][k] for i in active],
                                       retain_graph=True)[0] for k in range(basis.shape[1])]
        jacobian.append(torch.stack(columns, -1).cpu())
        logits.append(outputs.detach().cpu())
        labels.append(y)
    return torch.cat(jacobian).numpy(), torch.cat(logits).numpy(), torch.cat(labels).numpy()


def record_terms(jacobian, logits, labels):
    """Per record: W with W'W = (J U)' C (J U), and the projected gradient (J U)'(pi - e_y)."""
    J, z = jacobian.astype(np.float64), logits.astype(np.float64)
    pi = np.exp(z - z.max(1, keepdims=True))
    pi /= pi.sum(1, keepdims=True)
    W = np.sqrt(pi)[..., None] * (J - np.einsum('nc,ncr->nr', pi, J)[:, None])
    residual = pi.copy()
    residual[np.arange(len(labels)), labels] -= 1
    return W, np.einsum('nc,ncr->nr', residual, J)


def mean_curvature(W, rows):
    selected = W[rows].reshape(-1, W.shape[2])
    return selected.T @ selected / len(rows)


def force_terms(A, F, G, C):
    """The two parts of -dSigma/dt / alpha at t = 1, and Sigma, in the coordinates of Z.

    static = A^-1 F Sigma + Sigma F A^-1 is what Theorem 1 keeps. cross, with C = Cov(x, zeta)
    and x = dA A^-1 g, is what (A4) drops.
    """
    inverse = np.linalg.inv(A)
    sigma = inverse @ G @ inverse
    static = inverse @ F @ sigma
    return static + static.T, inverse @ (C + C.T) @ inverse, sigma


def curvature_drift(model, dataset, basis, direction, steps, device, batch_size=256):
    """{step: K}, K = d/de U'H(theta + e U direction)U at e = 0, by central differences.

    (A0) freezes the curvature at the fixed point. As t moves, the weights move along -A^-1 g and the
    curvature with them, which replaces F by F - K in dSigma/dt: the same order as (A4)'s term and
    invisible to it. H is the Gauss-Newton matrix on ``dataset``, as everywhere in the paper.
    """
    theta = flatten_params(get_trainable_params(model))
    shift = (basis @ torch.as_tensor(direction, dtype=basis.dtype)).to(theta)

    def curvature(step):
        moved = copy.deepcopy(model)
        set_params_from_flat(get_trainable_params(moved), theta + step * shift)
        W, _ = record_terms(*projected_jacobian(moved, dataset, basis, device, batch_size))
        return mean_curvature(W, np.arange(len(W)))

    return {step: (curvature(step) - curvature(-step)) / (2 * step) for step in steps}


def compare_terms(A, F, G, C, v, alpha, K=None):
    """Norms of the terms, plain and whitened by Sigma, and what they do to the information."""
    static, cross, sigma = force_terms(A, F, G, C)
    root = np.linalg.cholesky(sigma)
    whiten = lambda M: np.linalg.solve(root, np.linalg.solve(root, M).T)
    norm = np.linalg.norm
    white_static, white_cross = whiten(static), whiten(cross)
    terms = {
        'static_norm': norm(static), 'cross_norm': norm(cross), 'ratio': norm(cross) / norm(static),
        'cosine': float((static * cross).sum() / (norm(static) * norm(cross))) if norm(cross) else 0.,
        'whitened_static_norm': norm(white_static), 'whitened_cross_norm': norm(white_cross),
        'whitened_ratio': norm(white_cross) / norm(white_static),
        'information_core': 2 * alpha ** 2 * np.trace(np.linalg.matrix_power(np.linalg.solve(A, F), 2)),
        'information_covariance_static': 0.5 * alpha ** 2 * norm(white_static) ** 2,
        'information_covariance_with_cross': 0.5 * alpha ** 2 * norm(white_static + white_cross) ** 2,
        'information_mean': alpha ** 2 * float(v @ np.linalg.solve(G, v)),
    }
    if K is not None:
        drift = force_terms(A, -K, G, C)[0]
        terms.update(
            drift_norm=norm(drift), drift_ratio=norm(drift) / norm(static),
            information_covariance_with_cross_and_drift=0.5 * alpha ** 2 * norm(whiten(static + cross + drift)) ** 2)
    return terms


def resample_means(values, draws, rng, half=False):
    """Means of records redrawn at fixed size: n with replacement, or n // 2 without."""
    n, out = len(values), np.empty((draws, values.shape[1]))
    for b in range(draws):
        if half:
            out[b] = values[rng.permutation(n)[:n // 2]].mean(0)
        else:
            out[b] = np.bincount(rng.integers(n, size=n), minlength=n) @ values / n
    return out


def _covariances(samples, rank):
    """(Cov(zeta), Cov(x, zeta)) from rows [zeta, x]."""
    centered = samples - samples.mean(0)
    joint = centered.T @ centered / (len(samples) - 1)
    return joint[:rank, :rank], joint[rank:, :rank]


def force_diagnostic(W, gradients, retained, target, groups, *, rng, resamples, blocks,
                     normalizer=None, offset=False, rank=None, scheme='bootstrap', drift=None):
    """Compare the covariance derivative kept by Theorem 1 with the term dropped by (A4).

    Reference point and basis are fixed; only the retained records are redrawn at fixed size.
    A record contributes zeta_n = a_R (p_n - H_n A^-1 mu) and x_n = -a_R H_n A^-1 v, with
    v = F A^-1 mu - g. For mu = 0 this is the review's x = dA A^-1 g. ``exact`` uses the closed
    form of the resampling covariance (no Monte Carlo error); ``monte_carlo`` redraws records
    and reports delete-one-block jackknife errors. ``scheme`` is 'bootstrap', 'half' (n/2
    without replacement) or 'stratified' (class counts held fixed; closed form only).
    ``drift`` maps A^-1 g to {step: K} (see curvature_drift) and adds the term frozen by (A0).
    """
    rank = rank or W.shape[2]
    W, gradients = W[..., :rank], gradients[:, :rank]
    alpha = len(target) / (len(target) + len(retained))
    F, g = mean_curvature(W, target), gradients[target].mean(0)
    A = (1 - alpha) * mean_curvature(W, retained) + alpha * F
    if normalizer is not None:
        A = np.diag(np.asarray(normalizer, float)[:rank])
    smallest = float(np.linalg.eigvalsh(A)[0])
    result = {'scheme': scheme, 'offset': offset, 'rank': rank, 'alpha': alpha,
              'normalizer': 'all records' if normalizer is None else 'scoring pool',
              'A_min_eigenvalue': smallest, 'A_condition': float(np.linalg.cond(A)),
              'target_gradient_norm': float(np.linalg.norm(g))}
    if not smallest > 0:
        return {**result, 'status': 'failed', 'reason': 'projected curvature A is not positive definite'}
    residual = (1 - alpha) * gradients[retained].mean(0) + alpha * g
    result['full_gradient_norm'] = float(np.linalg.norm(residual))
    mu = residual if offset else np.zeros(rank)
    v = F @ np.linalg.solve(A, mu) - g
    action = lambda q: np.einsum('ncr,nc->nr', W[retained], W[retained] @ np.linalg.solve(A, q))
    values = (1 - alpha) * np.hstack([gradients[retained] - action(mu), -action(v)])
    if scheme == 'stratified':  # between-class differences no longer fluctuate
        values = values.copy()
        for label in np.unique(groups[retained]):
            rows = groups[retained] == label
            values[rows] -= values[rows].mean(0)
    centered = values - values.mean(0)
    # n/2 records without replacement: (2/n)(1 - 1/2) n/(n - 1), i.e. the bootstrap scale 1/n.
    joint = centered.T @ centered / len(values) / (len(values) - 1 if scheme == 'half' else len(values))
    try:
        result['exact'] = compare_terms(A, F, joint[:rank, :rank], joint[rank:, :rank], v, alpha)
    except np.linalg.LinAlgError as error:
        return {**result, 'status': 'failed', 'reason': f'force covariance G is singular: {error}'}
    if drift is not None:
        result['drift'] = {f'{step:g}': compare_terms(A, F, joint[:rank, :rank], joint[rank:, :rank], v, alpha, K)
                           for step, K in drift(np.linalg.solve(A, g)).items()}
    if scheme != 'stratified':
        samples = resample_means(values, resamples, rng, half=scheme == 'half')
        keys = ('static_norm', 'cross_norm', 'ratio', 'whitened_ratio')
        estimate = compare_terms(A, F, *_covariances(samples, rank), v, alpha)
        parts = np.array_split(np.arange(resamples), blocks)
        leave_out = [compare_terms(A, F, *_covariances(np.delete(samples, part, 0), rank), v, alpha)
                     for part in parts]
        monte_carlo = {'resamples': resamples, 'blocks': blocks}
        for key in keys:
            spread = np.array([entry[key] for entry in leave_out])
            error = float(np.sqrt((blocks - 1) / blocks * ((spread - spread.mean()) ** 2).sum()))
            monte_carlo[key], monte_carlo[f'{key}_se'] = float(estimate[key]), error
        if monte_carlo['static_norm'] < 10 * monte_carlo['static_norm_se']:
            monte_carlo['ratio'] = None  # denominator not resolved
        result['monte_carlo'] = monte_carlo
    return {**result, 'status': 'ok'}
