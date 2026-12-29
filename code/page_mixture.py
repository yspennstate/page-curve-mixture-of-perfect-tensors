"""Is Page's exact average, at every finite size, a non-negative mixture of random perfect tensors?

V qudits of dimension q, v of them in the region (v <= V/2, m = q^v, n = q^(V-v)):
  <S> = sum_{k=n+1}^{mn} 1/k - (m-1)/(2n),   and S(V-v) = S(v).
Exact rationals; the harmonic numbers go up to q^V."""
import sys
from fractions import Fraction
from math import comb

from gaussian_mixture import h


def harmonic_table(N):
    H, total = {0: Fraction(0)}, Fraction(0)
    for k in range(1, N + 1):
        total += Fraction(1, k)
        H[k] = total
    return H


def weights(V, q, H):
    half = V // 2
    s = [H[q ** V] - H[q ** (V - v)] - Fraction(q ** v - 1, 2 * q ** (V - v)) for v in range(half + 1)]
    A = [[h(V, k, v) for k in range(1, half + 1)] + [s[v]] for v in range(1, half + 1)]
    for c in range(half):
        p = next(r for r in range(c, half) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        inv = 1 / A[c][c]
        A[c] = [x * inv for x in A[c]]
        for r in range(half):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [A[i][half] for i in range(half)]


if __name__ == '__main__':
    for q, top in ((2, 14), (3, 8), (5, 6), (16, 3)):
        H = harmonic_table(q ** top)
        for V in range(2, top + 1):
            w = weights(V, q, H)
            print('q=%2d V=%2d: least weight %.4e (k=%d) -> %s' % (q, V, float(min(w)), w.index(min(w)) + 1,
                                                            'all >= 0' if min(w) >= 0 else 'NEGATIVE'), flush=True)
