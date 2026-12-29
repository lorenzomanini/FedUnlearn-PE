import sys, numpy as np, pandas as pd
from scipy import stats
d = pd.read_csv(sys.argv[1])
X, Y = 'retained_accuracy_percent', 'target_accuracy_closure'
diffs, budgets, multi, nonadj, nonmono = {}, {}, 0, 0, 0
for seed in range(3003, 3015):
    s = d[d.seed == seed]
    core = s[(s.arm == 'core') & (s.budget_percent == 10)].iloc[0]
    r = s[s.arm == 'random'].sort_values('budget_percent')
    b, x, y = (r[c].to_numpy(float) for c in ('budget_percent', X, Y))
    assert list(b) == [8, 10, 15, 20, 30, 40], (seed, b)
    nonmono += bool((np.diff(x) > 0).any())
    o = np.argsort(x, kind='stable'); k = int(np.clip(np.searchsorted(x[o], core[X]), 1, 5))
    nonadj += abs(o[k] - o[k - 1]) != 1
    cr = []                                    # crossings along adjacent budgets
    for i in range(5):
        lo, hi = sorted(x[i:i + 2])
        if lo <= core[X] <= hi and hi > lo:
            w = (core[X] - x[i]) / (x[i + 1] - x[i])
            cr.append((b[i] + w * (b[i + 1] - b[i]), y[i] + w * (y[i + 1] - y[i])))
    multi += len(cr) > 1
    cr = np.array(cr)
    rules = {'sorted (primary)': (np.interp(core[X], x[o], b[o]), np.interp(core[X], x[o], y[o])),
             'adjacent, lowest budget': cr[0], 'adjacent, highest budget': cr[-1],
             'adjacent, mean of crossings': cr.mean(0)}
    for n, (bb, yy) in rules.items():
        diffs.setdefault(n, []).append(core[Y] - yy); budgets.setdefault(n, []).append(bb)
print(f'nonmonotone seeds {nonmono}; primary rule used nonadjacent budgets in {nonadj}; several crossings in {multi}')
for n, v in diffs.items():
    m, h = np.mean(v), stats.t.ppf(.975, len(v) - 1) * stats.sem(v)
    q = budgets[n]
    print(f'{n:28s} diff {m:+.3f} [{m-h:+.3f}, {m+h:+.3f}]  matched budget {np.mean(q):.1f}% ({min(q):.1f}-{max(q):.1f}%)')