import json, sys, itertools, numpy as np
from collections import defaultdict
from pathlib import Path
ARMS = {'core': 'apple', 'swap': 'orange', 'cross': 'truck', 'leverage': 'leverage'}
out, nuc = defaultdict(lambda: defaultdict(list)), lambda M: np.abs(np.linalg.eigvalsh((M + M.T) / 2)).sum()
seeds = []
for exp in sorted(Path(sys.argv[1]).glob('seed_*/experiment')):
    seed = json.loads((exp / 'protocol.json').read_text())['seed']
    if not 3003 <= seed <= 3014:
        continue
    seeds.append(seed)
    f = json.loads((exp / 'score_diagnostics.json').read_text()); g = f['diagnostics']
    lam = np.array(f['evals_H'], float)
    B = {'core': np.array(f['projected_target'], float) / np.sqrt(np.outer(lam, lam)),
         'swap': np.array(g['control']['whitened_target'], float),
         'cross': np.array(g['cross_control']['whitened_target'], float), 'leverage': np.eye(len(lam))}
    agree = {frozenset((a['first'], a['second'])): a
             for a in json.loads((exp / 'score_summary.json').read_text())['agreement']}
    with np.load(exp / 'masks.npz') as z:
        names, n = [str(v) for v in z['parameter_names']], z['parameter_numels'].astype(int)
        mask = {a: np.unpackbits(z[f'{a}_10'], count=n.sum()).astype(bool) for a in ARMS}
    module = np.repeat(np.unique([v.rpartition('.')[0] for v in names], return_inverse=True)[1], n)
    size = np.bincount(module)
    full = np.load(exp / 'scores.npz') if (exp / 'scores.npz').exists() else None
    for a in ARMS:
        out['one', a]['alpha_T * lambda_max(B)'].append(0.01 * np.linalg.eigvalsh(B[a])[-1])
        out['one', a]['tr(B^2)'].append((B[a] ** 2).sum())
    for a, b in itertools.combinations(ARMS, 2):
        r, P, Q = out[a, b], B[a] @ B[a], B[b] @ B[b]
        r['log-score Pearson'].append(agree[frozenset((a, b))]['log_score_correlation'])
        r['||B-B\'||_*'].append(nuc(B[a] - B[b]))
        r['||B-B\'||_* / ||B||_*'].append(nuc(B[a] - B[b]) / nuc(B[a]))
        r['score L1, lower bound'].append(abs(np.trace(P) - np.trace(Q)))
        r['score L1, upper bound'].append(nuc(P - Q))
        r['score L1, Prop. 5 bound'].append(np.linalg.norm(B[a] + B[b], 2) * nuc(B[a] - B[b]))
        if full is not None:
            r['score L1, exact'].append(np.abs(full[a].astype(float) - full[b]).sum())
        elif {a, b} == {'core', 'swap'} and 'score_l1_distance' in g['control']:
            r['score L1, exact'].append(g['control']['score_l1_distance'])
        share = (mask[a] & mask[b]).sum() / mask[a].sum()
        ca, cb = (np.bincount(module, mask[k]) for k in (a, b))
        r['mask overlap'].append(share)
        r['mask Jaccard'].append((mask[a] & mask[b]).sum() / (mask[a] | mask[b]).sum())
        r['mask overlap by chance'].append((ca * cb / size).sum() / mask[a].sum())
        r['global top-10% overlap'].append(agree[frozenset((a, b))]['top_set_overlap'])
print(len(seeds), 'seeds', seeds)
for (a, b), rows in out.items():
    print('\n' + (ARMS[b] if a == 'one' else f'{ARMS[a]} vs {ARMS[b]}'))
    for k, v in rows.items():
        print(f'  {k:26s} {np.mean(v):8.3f}  ({min(v):.3f} to {max(v):.3f})  n={len(v)}')