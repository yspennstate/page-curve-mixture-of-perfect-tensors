"""Sampled check of the average entropy with a conserved charge (charged_haar.entropy)."""
from itertools import combinations

import numpy as np

from charged_haar import entropy

rng = np.random.default_rng(1)


def sampled(V, N, v, samples):
    states = list(combinations(range(V), N))
    inside = [tuple(i for i in c if i < v) for c in states]
    outside = [tuple(i for i in c if i >= v) for c in states]
    rows = {x: k for k, x in enumerate(sorted(set(inside)))}
    cols = {x: k for k, x in enumerate(sorted(set(outside)))}
    r = np.array([rows[x] for x in inside])
    c = np.array([cols[x] for x in outside])
    out = np.empty(samples)
    for t in range(samples):
        psi = rng.standard_normal(len(states)) + 1j * rng.standard_normal(len(states))
        psi /= np.linalg.norm(psi)
        m = np.zeros((len(rows), len(cols)), complex)
        m[r, c] = psi
        p = np.linalg.svd(m, compute_uv=False) ** 2
        p = p[p > 1e-15]
        out[t] = -(p * np.log(p)).sum()
    return out.mean(), out.std() / np.sqrt(samples)


if __name__ == '__main__':
    for V, N, v in ((6, 2, 2), (6, 2, 3), (7, 3, 3), (8, 2, 4), (8, 4, 3), (9, 3, 2)):
        mean, err = sampled(V, N, v, 4000)
        exact = float(entropy(V, N, v))
        print('V=%d N=%d v=%d  exact %.5f  sampled %.5f +- %.5f  (%.1f errors)' % (
            V, N, v, exact, mean, err, abs(exact - mean) / err))
