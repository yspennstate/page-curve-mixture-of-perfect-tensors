"""The general theorem: s(v+1)-s(v) = g(V-1-2v), g(d) = g_inf - sum_j nu_j exp(-t_j d), nu_j >= 0 and
g_inf >= sum_j nu_j sech(t_j)  ==>  all weights of random perfect tensors are non-negative.
80-digit decimal arithmetic, so the signs are safe."""
from decimal import Decimal, getcontext
from math import comb

import numpy as np

getcontext().prec = 80


def h(V, k, v):
    return Decimal(sum(comb(v, m) * comb(V - v, 2 * k - m) * min(m, 2 * k - m) for m in range(2 * k + 1))) / comb(V, 2 * k)


def weights(V, s):
    half = V // 2
    A = [[h(V, k, v) for k in range(1, half + 1)] + [s[v]] for v in range(1, half + 1)]
    for c in range(half):
        p = max(range(c, half), key=lambda r: abs(A[r][c]))
        A[c], A[p] = A[p], A[c]
        inv = 1 / A[c][c]
        A[c] = [x * inv for x in A[c]]
        for r in range(half):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [A[i][half] for i in range(half)]


def curve(V, g):
    s = [Decimal(0)]
    for v in range(V // 2):
        s.append(s[-1] + g(V - 1 - 2 * v))
    return s


def mixture(nu, t, g_inf):
    return lambda d: g_inf - sum(n * (-x * d).exp() for n, x in zip(nu, t))


if __name__ == '__main__':
    rng = np.random.default_rng(6)
    worst = Decimal(1)
    for trial in range(400):
        V = int(rng.integers(4, 31))
        J = int(rng.integers(1, 4))
        t = [Decimal(float(x)) for x in np.exp(rng.uniform(-3, 2, J))]
        nu = [Decimal(float(x)) for x in rng.exponential(1, J)]
        sech = [2 / (x.exp() + (-x).exp()) for x in t]
        g_inf = sum(n * c for n, c in zip(nu, sech))          # the smallest value the theorem allows
        w = weights(V, curve(V, mixture(nu, t, g_inf)))
        worst = min(worst, min(w) / g_inf)
    print('1. 400 random g at the threshold g_inf = sum nu sech t: least weight / g_inf = %.3e' % worst)

    for q in (2, 3, 5, 16):
        low = None
        for V in range(2, 41):
            Q = Decimal(q)
            lnq = Q.ln()
            A = (Q * Q - 1) / (2 * Q)
            w = weights(V, curve(V, mixture([A], [lnq], lnq)))
            m = min(w)
            low = m if low is None else min(low, m)
        print('2. Page two-term formula, q=%2d, V<=40: least weight %.3e' % (q, low))

    # 3. how sharp is the constant: with one exponential, lower g_inf below sech t
    for V in (10, 11, 40, 41):
        t = Decimal(1)
        sech = 2 / (t.exp() + (-t).exp())
        for factor in ('1', '0.99', '0.9', '0.5'):
            w = weights(V, curve(V, mixture([Decimal(1)], [t], sech * Decimal(factor))))
            print('3. V=%2d g_inf = %4s sech t: least weight %+.3e' % (V, factor, min(w)))
