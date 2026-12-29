"""Coefficients of s(v) = sum_n b_n x_n(v), x_n(v) = (v)_n (V-v)_n / (V)_{2n}, and c_n = b_n / Catalan(n-1)."""
from fractions import Fraction
from math import comb

from gaussian_haar import S


def falling(a, n):
    out = 1
    for i in range(n):
        out *= a - i
    return out


def x(V, n, v):
    return Fraction(falling(v, n) * falling(V - v, n), falling(V, 2 * n))


def c(V):
    b = []
    for v in range(1, V // 2 + 1):
        b.append((S(v, V) - sum(b[n - 1] * x(V, n, v) for n in range(1, v))) / x(V, v, v))
    return [bn / Fraction(comb(2 * n, n), n + 1) for n, bn in enumerate(b)]


if __name__ == '__main__':
    for V in (2, 3, 4, 5, 6, 7, 8, 10):
        row = c(V)
        print('V=%2d  c_n: %s' % (V, '  '.join(str(t) for t in row)))
        print('      steps c_n - c_{n+1}: %s' % '  '.join(str(a - b) for a, b in zip(row, row[1:] + [0])))
