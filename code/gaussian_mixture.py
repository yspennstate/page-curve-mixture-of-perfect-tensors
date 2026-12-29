"""Is s(v) a non-negative mixture of random perfect tensors, at finite V and for every v?

h_k(v) = E min(M, 2k-M) with M the number of the v chosen modes among 2k modes drawn without replacement
from V.  A star with unit edges on those 2k modes (no purifier edge) has this average, so
s = sum_k w_k h_k with w_k >= 0 puts the average entropies of EVERY division of the modes into the cone.
Exact arithmetic."""
from fractions import Fraction
from math import comb

from gaussian_haar import S


def h(V, k, v):
    return Fraction(sum(comb(v, m) * comb(V - v, 2 * k - m) * min(m, 2 * k - m) for m in range(2 * k + 1)),
                    comb(V, 2 * k))


def solve(V):
    half = V // 2
    A = [[h(V, k, v) for k in range(1, half + 1)] + [S(v, V)] for v in range(1, half + 1)]
    n = half
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        inv = 1 / A[c][c]
        A[c] = [x * inv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [A[i][n] for i in range(n)]


if __name__ == '__main__':
    for V in list(range(2, 31)) + [36, 40, 41, 48, 56]:
        w = solve(V)
        print('V=%2d: least weight %.4e (k=%d) -> %s; first weights %s'
              % (V, float(min(w)), w.index(min(w)) + 1, 'all >= 0' if min(w) >= 0 else 'NEGATIVE',
                 ' '.join('%.4f' % float(x) for x in w[:4])), flush=True)
