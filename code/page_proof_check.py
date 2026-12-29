"""Every link of the proof that Page's exact average is a non-negative mixture of random perfect tensors.
All in exact rationals (x = e^{-2t}, r = e^{-t} = 1/q)."""
from fractions import Fraction as Fr
from math import comb

from gaussian_mixture import h as star


def rising(a, j):
    out = 1
    for i in range(j):
        out *= a + i
    return out


def F(n, b, c, x):
    """2F1(-n, b; c; x), a polynomial."""
    return sum(Fr((-1) ** j * comb(n, j) * rising(b, j), rising(c, j)) * x ** j for j in range(n + 1))


def L(M, m, i):
    """|coefficient| of g(d_i) in c_{m+1}/V."""
    lead = Fr(comb(M, m), comb(2 * m, m))
    j = m - i
    d = M - 2 * m
    return lead * comb(m, j) * Fr(rising(d, j), rising(M - m + 1, j))


def divided(zs, vals):
    a = list(vals)
    for k in range(1, len(zs)):
        a = [(a[i + 1] - a[i]) / (zs[i + k] - zs[i]) for i in range(len(a) - 1)]
    return a[0]


def kappa(M, m):
    fall = 1
    for i in range(2 * m):
        fall *= M - i
    return Fr((M - 2 * m) * 4 ** m * fall, comb(2 * m, m))


def c_from_newton(V, g):
    """c_1..c_h for steps s(v+1)-s(v) = g(d), d = V-1-2v."""
    M, half = V - 1, V // 2
    out = []
    for m in range(half):
        ds = [M - 2 * i for i in range(m + 1)]
        out.append(V * kappa(M, m) * (-1) ** m * divided([d * d for d in ds], [g(d) / d for d in ds]))
    return out


def lagrange_check(top=26):
    for M in range(2, top):
        for m in range((M + 1) // 2):
            ds = [M - 2 * i for i in range(m + 1)]
            for i in range(m + 1):
                unit = [Fr(1 if j == i else 0, ds[j]) for j in range(m + 1)]
                got = kappa(M, m) * (-1) ** m * divided([d * d for d in ds], unit)
                assert got == (-1) ** (m - i) * L(M, m, i), (M, m, i)
    print('1. Lagrange weights of c_{m+1} equal the closed form L_i, M < %d' % top)


def identity_check(top=60):
    count = 0
    for M in range(2, top):
        for m in range(M):
            if M - 2 * m - 2 < 0:
                break
            d = M - 2 * m
            for x in (Fr(1, 4), Fr(1, 9), Fr(2, 7), Fr(5, 6)):
                lhs = L(M, m + 1, m + 1) * F(m + 1, d - 2, M - m, x) - L(M, m, m) * x * F(m, d, M - m + 1, x)
                rhs = L(M, m + 1, m + 1) * ((1 - x) if m == 0 else (1 - x) ** 2 * F(m - 1, d, M - m, x))
                assert lhs == rhs, (M, m, x)
                assert rhs >= L(M, m + 1, m + 1) * (1 - x) ** (m + 1)
                count += 1
    print('2. difference identity and its lower bound: %d exact cases, M < %d' % (count, top))


def last_bound_check():
    for q in (2, 3, 7, 50):
        x, r = Fr(1, q * q), Fr(1, q)
        sech = 2 * r / (1 + x)
        for V in range(2, 60):
            half, M = V // 2, V - 1
            m = half - 1
            d = M - 2 * m
            phi = L(M, m, m) * r ** d * F(m, d, M - m + 1, x)
            assert 0 < phi <= (sech if V % 2 == 0 else sech ** 2), (q, V)
    print('3. phi_{h-1} <= sech t (V even), sech^2 t (V odd): q in {2,3,7,50}, V < 60')


def harmonic(N):
    H, t = {0: Fr(0)}, Fr(0)
    for k in range(1, N + 1):
        t += Fr(1, k)
        H[k] = t
    return H


def page_check(q, top):
    H = harmonic(q ** top)
    x, r = Fr(1, q * q), Fr(1, q)
    A = Fr(q * q - 1, 2 * q)
    worst = 0.0
    for V in range(2, top + 1):
        half, M = V // 2, V - 1
        s = [H[q ** V] - H[q ** (V - v)] - Fr(q ** v - 1, 2 * q ** (V - v)) for v in range(half + 1)]

        def R(d):
            a = q ** ((V + d - 1) // 2)
            return H[q * a] - H[a] + Fr(1, 2 * a) - Fr(1, 2 * q * a)          # R + ln q

        for v in range(half):
            d = M - 2 * v
            assert s[v + 1] - s[v] == R(d) - A * r ** d, (q, V, v)
        # the split: c = c[R + ln q] - A phi
        cR = c_from_newton(V, R)
        cphi = c_from_newton(V, lambda d: r ** d)
        c = [u - A * p for u, p in zip(cR, cphi)]
        # rebuild s from the weights
        w = [(c[k - 1] - (c[k] if k < half else 0)) / (2 * k) for k in range(1, half + 1)]
        for v in range(half + 1):
            assert sum(w[k - 1] * star(V, k, v) for k in range(1, half + 1)) == s[v], (q, V, v)
        assert min(w) > 0, (q, V, min(w))
        # how much of the room the remainder uses (ln q cancels in c_m - c_{m+1})
        for m in range(half - 1):
            main = A * (cphi[m + 1] - cphi[m]) / V
            rest = abs((cR[m] - cR[m + 1]) / V)
            worst = max(worst, float(rest / main))
    print('4. q=%d, V<=%d: s rebuilt exactly, all weights > 0, remainder/main term at most %.3f' % (q, top, worst))


if __name__ == '__main__':
    lagrange_check()
    identity_check()
    last_bound_check()
    for q, top in ((2, 14), (3, 8), (4, 7), (5, 6), (16, 3)):
        page_check(q, top)
    # the remainder of Page's formula: 0 <= R(a) <= 1/(12 a^2)
    from math import log
    for q in (2, 3, 16):
        for a in (1, 2, 3, 8, 64, 1000):
            R = sum(1.0 / k for k in range(a + 1, q * a + 1)) - log(q) + 1 / (2 * a) - 1 / (2 * q * a)
            assert -1e-12 <= R <= 1 / (12 * a * a) + 1e-12, (q, a, R)
    print('5. 0 <= R(a) <= 1/(12 a^2) on samples')
