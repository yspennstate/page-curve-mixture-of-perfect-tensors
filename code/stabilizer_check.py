"""(1) Fixed particle number: is monogamy itself violated on average?
(2) Stabilizer states: the exact expansion of the increments in powers p^{-l d}, checked against counting."""
from fractions import Fraction as Fr

from other_ensembles import number_conserving, stabilizer
from page_proof_check import L, F, c_from_newton


def full(s, V):
    return lambda v: s[v] if v <= V // 2 else s[V - v]


def monogamy(V, s):
    """least -I3 over all triples of disjoint region sizes"""
    f = full(s, V)
    worst = None
    for a in range(1, V):
        for b in range(a, V - a):
            for c in range(b, V - a - b + 1):
                val = f(a + b) + f(a + c) + f(b + c) - f(a) - f(b) - f(c) - f(a + b + c)
                if worst is None or val < worst[0]:
                    worst = (val, a, b, c)
    return worst


def gauss_binom(j, l, q):
    out = Fr(1)
    for i in range(l):
        out *= (1 - q ** (j - i)) / (1 - q ** (i + 1))
    return out


def beta(V, p, l):
    q = Fr(1, p * p)
    half = V // 2
    tot = Fr(0)
    for j in range(l, half + 1):
        den = p ** j - 1
        for i in range(j):
            den *= p ** (V - i) + 1
        tot += gauss_binom(j, l, q) / den
    return q ** (l * (l - 1) // 2) * tot * Fr(p) ** (l * (V - 1)) * (p ** (2 * l) - 1)


if __name__ == '__main__':
    for V, N in ((4, 1), (6, 1), (6, 2), (8, 2), (8, 3), (10, 4), (12, 5), (20, 9), (30, 14), (8, 4), (30, 15)):
        val, a, b, c = monogamy(V, number_conserving(V, N))
        print('(1) V=%2d N=%2d: least -I3 = %+.5f at sizes (%d,%d,%d)' % (V, N, float(val), a, b, c))
    for p in (2, 3, 5):
        for V in range(2, 25):
            half, M = V // 2, V - 1
            s = stabilizer(V, p)
            betas = [beta(V, p, l) for l in range(1, half + 1)]
            for v in range(half):
                d = M - 2 * v
                g = 1 - sum((-1) ** (l - 1) * b * Fr(1, p ** (l * d)) for l, b in enumerate(betas, 1))
                assert s[v + 1] - s[v] == g, (p, V, v)
        print('(2) p=%d, V<25: s(v+1)-s(v) = 1 - sum_l (-1)^(l-1) beta_l p^(-l d), exactly' % p)
        lim = [(1 + Fr(1, p ** l)) / p ** (l * (l - 1) // 2) for l in range(1, 4)]
        print('    beta_l at V=24:', [round(float(beta(24, p, l)), 6) for l in (1, 2, 3)], ' limits', [float(x) for x in lim])
    # (3) the alternating terms decrease, and the last coefficient stays positive
    for p in (2, 3, 5):
        worst, last = Fr(0), None
        for V in range(4, 41):
            half, M = V // 2, V - 1
            betas = [beta(V, p, l) for l in range(1, half + 1)]
            for m in range(half - 1):
                d = M - 2 * m
                D = []
                for l, b in enumerate(betas, 1):
                    x = Fr(1, p ** (2 * l))
                    base = (1 - x) if m == 0 else (1 - x) ** 2 * F(m - 1, d, M - m, x)
                    D.append(b * L(M, m + 1, m + 1) * Fr(1, p ** (l * (d - 2))) * base)
                for one, two in zip(D, D[1:]):
                    worst = max(worst, two / one)
            m = half - 1
            d = M - 2 * m
            c = 1 - sum((-1) ** (l - 1) * b * L(M, m, m) * Fr(1, p ** (l * d)) * F(m, d, M - m + 1, Fr(1, p ** (2 * l)))
                        for l, b in enumerate(betas, 1))
            last = c if last is None else min(last, c)
        print('(3) p=%d, V<=40: largest ratio of successive terms %.3f, least c_h/V %.4f' % (p, float(worst), float(last)))
