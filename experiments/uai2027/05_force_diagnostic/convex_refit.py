"""Experiment 05b: check Eq. (43) against actual refits of a small convex model.

    python -m experiments.uai2027.05_force_diagnostic.convex_refit

Logistic regression predicts the parity of scikit-learn's bundled digits; one digit is deleted while
four others keep its label. Retained records are redrawn at fixed size and the model is refitted at
t = 1 - h and 1 + h with the same draws. All ten digits are reported, so none can be picked. CPU, seconds.

To first order in the fluctuations, with x = dA A^-1 g and K = L'''[A^-1 g] at the fixed point,
    dSigma/dt = -a [A^-1 (F - K) Sigma + Sigma (F - K) A^-1] - a A^-1 [Cov(x, zeta) + Cov(zeta, x)] A^-1.
Eq. (43) keeps F only: (A4) drops the last bracket, (A0) drops K.
"""

import numpy as np
from sklearn.datasets import load_digits

from experiments.uai2027 import geometry as geo
from experiments.uai2027 import report as r

COMPONENTS, DRAWS, BLOCKS, STEPS, SIZES, SEED = 8, 4000, 20, (.1, .5), (1, 16), 2027
FORMULAS = {'static': (0, 0), 'static_and_cross': (1, 0), 'static_cross_and_drift': (1, 1)}


def refit(X, y, weights, start):
    """Batched Newton for weighted logistic losses; returns (parameters, converged)."""
    theta, products = np.repeat(start[None], len(weights), 0), np.einsum('nd,ne->nde', X, X).reshape(len(X), -1)
    for _ in range(50):
        pi = 1 / (1 + np.exp(-theta @ X.T))
        curvature = ((weights * pi * (1 - pi)) @ products).reshape(len(weights), X.shape[1], -1)
        step = np.linalg.solve(curvature, ((weights * (pi - y)) @ X)[..., None])[..., 0]
        theta -= step
        if np.abs(step).max() < 1e-10:
            return theta, True
    return theta, False


def one_request(X, y, digits, target_digit, rng):
    """Compare moment derivatives of the refits with the formulas for one deleted digit."""
    target, retained = np.flatnonzero(digits == target_digit), np.flatnonzero(digits != target_digit)
    N, alpha = len(X), len(target) / len(X)
    fixed, ok = refit(X, y, np.full((1, N), 1 / N), np.zeros(X.shape[1]))
    pi = 1 / (1 + np.exp(-X @ fixed[0]))
    curvature, gradient = pi * (1 - pi), (pi - y)[:, None] * X
    mean = lambda values, rows: (X[rows] * values[rows, None]).T @ X[rows] / len(rows)
    F, g = mean(curvature, target), gradient[target].mean(0)
    A = (1 - alpha) * mean(curvature, retained) + alpha * F
    direction = X @ np.linalg.solve(A, g)
    K = mean(curvature * (1 - 2 * pi) * direction, np.arange(N))
    values = (1 - alpha) * np.hstack([gradient[retained], (curvature * direction)[retained, None] * X[retained]])
    rows = []
    for size in SIZES:
        count = size * len(retained)
        draws = rng.multinomial(count, np.full(len(retained), 1 / len(retained)), size=DRAWS)
        fluctuations = draws @ values / count
        weights, solutions = np.empty((DRAWS, N)), {}
        weights[:, retained] = (1 - alpha) * draws / count
        for t in (1 + sign * h for h in STEPS for sign in (-1, 1)):
            weights[:, target] = t * alpha / len(target)
            solutions[t], converged = refit(X, y, weights, fixed[0])
            ok &= converged
        for h in STEPS:
            low, high = solutions[1 - h] - fixed[0], solutions[1 + h] - fixed[0]

            def compare(keep):
                """Relative errors on a subset of the draws (all of them, or one block left out)."""
                covariance = lambda Z: np.cov(Z[keep], rowvar=False)
                measured = (covariance(high) - covariance(low)) / (2 * h)
                G, C = geo._covariances(fluctuations[keep], X.shape[1])
                static, cross, sigma = geo.force_terms(A, F, G, C)
                drift = geo.force_terms(A, -K, G, C)[0]
                norm = np.linalg.norm
                out = {'refit_norm': norm(measured), 'static_norm': alpha * norm(static)}
                out.update(cross_over_static=norm(cross) / norm(static), drift_over_static=norm(drift) / norm(static))
                for name, (use_cross, use_drift) in FORMULAS.items():
                    predicted = -alpha * (static + use_cross * cross + use_drift * drift)
                    out[f'error_{name}'] = norm(measured - predicted) / norm(measured)
                slope = ((high - low)[keep].mean(0)) / (2 * h)
                out['error_mean'] = norm(slope + alpha * np.linalg.solve(A, g)) / norm(slope)
                information = lambda S: .5 * np.trace(np.linalg.matrix_power(np.linalg.solve(sigma, S), 2))
                out['covariance_information_static_over_refit'] = information(-alpha * static) / information(measured)
                return out

            parts = np.array_split(np.arange(DRAWS), BLOCKS)
            estimate = compare(np.arange(DRAWS))
            left_out = [compare(np.setdiff1d(np.arange(DRAWS), part)) for part in parts]
            error = {f'{k}_se': float(np.sqrt((BLOCKS - 1) * np.var([e[k] for e in left_out]))) for k in estimate}
            rows.append({'deleted_digit': target_digit, 'target_records': len(target), 'alpha_T': alpha,
                         'resample_size_factor': size, 'h': h, 'converged': bool(ok), **estimate, **error})
    return rows


def problem():
    """Leading principal components plus an intercept, the parity label, and the digit itself."""
    data = load_digits()
    centered = (data.data - data.data.mean(0)) / 16
    components = np.linalg.svd(centered, full_matrices=False)[2][:COMPONENTS]
    return np.hstack([centered @ components.T, np.ones((len(centered), 1))]), (data.target % 2 == 0).astype(float), data.target


def main():
    (X, y, digits), rng = problem(), np.random.default_rng(SEED)
    rows = [row for digit in range(10) for row in one_request(X, y, digits, digit, rng)]
    out = r.folder('05')
    r.write_csv(out / 'convex_refit.csv', rows)
    shown = [row for row in rows if row['h'] == STEPS[0] and row['resample_size_factor'] == 1]
    r.write_table(out / 'convex_refit.tex', ['Deleted digit', 'Cross / static', 'Drift / static', 'Error of (43)', '+ cross', '+ cross + drift', 'Error of mean'],
                  [[row['deleted_digit'], *(f"{r.number(row[k], 2)} ({r.number(row[f'{k}_se'], 2)})" for k in (
                      'cross_over_static', 'drift_over_static', 'error_static', 'error_static_and_cross',
                      'error_static_cross_and_drift', 'error_mean'))] for row in shown],
                  f'Relative Frobenius errors against refits at t = 1 +/- {STEPS[0]}, {DRAWS} draws of the retained records at their '
                  'original number (jackknife standard errors). Every digit is shown.')
    if r.plt:
        fig, (left, right) = r.plt.subplots(1, 2, figsize=(6.75, 2.6), layout='constrained')
        series = [('error_static', 'static, Eq. (43)', r.COLORS['random'], 's'), ('error_static_and_cross', '+ (A4) term', r.GRAY, 'D'),
                  ('error_static_cross_and_drift', '+ (A0) drift', r.COLORS['core'], 'o')]
        for ax, picks in ((left, series), (right, [('cross_over_static', 'cross-covariance, (A4)', r.GRAY, 'D'),
                                                   ('drift_over_static', 'curvature drift, (A0)', r.COLORS['core'], 'o')])):
            for key, name, color, marker in picks:
                ax.errorbar([row[key] for row in shown], [-i for i in range(len(shown))], xerr=[row[f'{key}_se'] for row in shown],
                            linestyle='none', marker=marker, markersize=4.5, color=color, elinewidth=1, label=name)
            r.rows_axis(ax, [f"digit {row['deleted_digit']}" for row in shown], header=False)
            ax.set_xlim(left=0)
            ax.legend(loc='lower left', bbox_to_anchor=(-.02, 1.08), ncols=len(picks), handletextpad=.2, columnspacing=1)
        left.set(xlabel='Relative error against refits', title='(a) Predicted covariance derivative')
        right.set(xlabel='Size relative to the term kept by (43)', title='(b) Omitted terms')
        r.save_figure(out / 'convex_refit', fig)
    return rows


if __name__ == '__main__':
    main()
