"""Test every identity used to show that the Renyi-2 curve of random states is a mixture of perfect tensors.

a = ln q. s(v) = ln cosh(aV/2) - ln cosh(a(v - V/2)).
  (1) w_{m+1} = V L_{m+1,m+1}/(2(m+1)) * sum_j (-1)^(j+1)/j (2cosh ja)^-e tanh^3 ja F(sech^2 ja),
      e = V-4-2m, F = 2F1((e+3)/2, (e+4)/2; m+e+3; .), 0 <= m <= K-2
  (2) w_K = V/(2K) * (a - 2 sum_j (-1)^(j+1)/j tanh ja sech^(b-1) ja G(sech^2 ja)/G(1)),
      b = V+1-2K, G = 2F1(b/2, (b+1)/2; K+b; .)
  (3) sigma_n = -sum_k phihat((2k+1) pi/a), phihat(w) = 1/(n(n+1)(n+2)) int_w^oo t S_n(t) (3n+2-t^2) dt
  (4) tau_n = a/2 - sum_k Phi_n((2k+1) pi/a), Phi_n(w) = (1/n) int_w^oo t S_n(t) dt
The left sides of (1), (2) come from renyi2_weights_check (400 digits, inversion formula).
"""
from decimal import Decimal
from math import comb, cosh, gamma, pi, tanh

import numpy as np

from renyi2_weights_check import weights


def hyp(a, b, c, z, terms=4000):
    total, term = 0.0, 1.0
    for k in range(terms):
        total += term
        term *= (a + k) * (b + k) / ((c + k) * (k + 1)) * z
        if abs(term) < 1e-18 * abs(total):
            break
    return total


def alt(f, limit=0.0, terms=4000):
    """sum (-1)^(j+1) f(j)/j where f(j) -> limit fast."""
    total = limit * np.log(2.0)
    for j in range(1, terms):
        d = f(j) - limit
        total += (-1)**(j + 1) * d / j
        if j > 20 and abs(d) < 1e-17:
            break
    return total


def sech(x):
    return 1.0 / cosh(x) if x < 700 else 0.0


def L_diag(V, m):
    return comb(V - 1, m) / comb(2 * m, m)


def formula(V, a, k):
    """weight w_k, 1 <= k <= K"""
    K = V // 2
    if k < K:
        m = k - 1
        e = V - 4 - 2 * m

        def f(j):
            s = sech(j * a)
            return (s / 2)**e * tanh(j * a)**3 * hyp((e + 3) / 2, (e + 4) / 2, m + e + 3, s * s)

        return V * L_diag(V, m + 1) / (2 * (m + 1)) * alt(f, limit=1.0 if e == 0 else 0.0)
    b = V + 1 - 2 * K
    at_one = hyp(b / 2, (b + 1) / 2, K + b, 1.0, terms=2000000)

    def f(j):
        s = sech(j * a)
        return tanh(j * a) * s**(b - 1) * hyp(b / 2, (b + 1) / 2, K + b, s * s) / at_one

    g_at_zero = 1.0 / at_one
    return V / (2 * K) * (a - 2 * alt(f, limit=g_at_zero if b == 1 else 0.0))


def S(n, t):
    """Fourier transform of sech^n at t"""
    from math import lgamma, log, exp
    # |Gamma((n+it)/2)|^2 by the Lanczos-free product Gamma(x+iy) = Gamma(x+N+iy) / prod
    x, y, N = n / 2, t / 2, 40
    z = complex(x + N, y)
    lg = (z - 0.5) * np.log(z) - z + 0.5 * log(2 * pi) + 1 / (12 * z) - 1 / (360 * z**3)
    for i in range(N):
        lg -= np.log(complex(x + i, y))
    return exp((n - 1) * log(2) + 2 * lg.real - lgamma(n))


def integral(f, lo, hi=80.0, steps=20000):
    x = np.linspace(lo, hi, steps + 1)
    v = np.array([f(t) for t in x])
    h = (hi - lo) / steps
    return h / 3 * (v[0] + v[-1] + 4 * v[1:-1:2].sum() + 2 * v[2:-1:2].sum())


if __name__ == '__main__':
    worst = 0.0
    for q in (1.3, 2.0, 3.0, 7.0):
        a = float(np.log(q))
        for V in (4, 5, 8, 9, 14, 21):
            _, w = weights(V, Decimal(str(q)))
            for k in range(1, V // 2 + 1):
                got = formula(V, a, k)
                worst = max(worst, abs(got - float(w[k - 1])) / abs(float(w[k - 1])))
    print('identities (1), (2): largest relative difference', worst)

    worst3 = worst4 = 0.0
    for n, a in ((1, 0.7), (1, 1.2), (2, 0.9), (3, 0.8), (5, 0.7), (8, 1.0)):
        A = alt(lambda j: tanh(j * a)**3 * sech(j * a)**n)
        B = alt(lambda j: tanh(j * a) * sech(j * a)**n)
        phi = Phi = 0.0
        for k in range(6):
            om = (2 * k + 1) * pi / a
            phi += integral(lambda t: t * S(n, t) * (3 * n + 2 - t * t), om) / (n * (n + 1) * (n + 2))
            Phi += integral(lambda t: t * S(n, t), om) / n
        worst3 = max(worst3, abs(A + phi))
        worst4 = max(worst4, abs(B - (a / 2 - Phi)))
    print('identity (3): largest difference', worst3, ' identity (4):', worst4)

    low = min(alt(lambda j: tanh(j * a)**3 * sech(j * a)**n, limit=1.0 if n == 0 else 0.0, terms=200000) / tanh(a)**3 * cosh(a)**n
              for n in range(0, 12) for a in (0.4, 0.69, 0.9, 1.317, 2.0, 4.0))
    print('sigma_n over its first term, smallest value found:', low)
