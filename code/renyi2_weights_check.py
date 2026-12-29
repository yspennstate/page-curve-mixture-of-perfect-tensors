"""Are all perfect-tensor weights of s(v) = ln((q^V+1)/(q^v+q^(V-v))) non-negative?

Weights: w_k = (c_k - c_{k+1}) / 2k with c_{m+1} = V sum_i (-1)^(m-i) L_{m,i} g(M-2i), M = V-1.
Computed in 400 digit arithmetic; for small V the curve is rebuilt from the weights as a check.

usage: python renyi2_weights_check.py <largest V>
"""
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from math import comb, perm

getcontext().prec = 400


def rising(a, j):
    out = 1
    for i in range(j):
        out *= a + i
    return out


def dec(x):
    return Decimal(x.numerator) / Decimal(x.denominator)


def weights(V, q):
    M, K = V - 1, V // 2
    s = [((q**V + 1) / (q**v + q**(V - v))).ln() for v in range(V + 1)]
    g = {M - 2 * v: s[v + 1] - s[v] for v in range(K)}
    c = []
    for m in range(K):
        total = Decimal(0)
        for i in range(m + 1):
            j = m - i
            L = Fraction(comb(M, m), comb(2 * m, m)) * comb(m, j) * Fraction(rising(M - 2 * m, j), rising(M - m + 1, j))
            total += (-1)**(m - i) * dec(L) * g[M - 2 * i]
        c.append(V * total)
    w = [(c[k - 1] - (c[k] if k < K else 0)) / (2 * k) for k in range(1, K + 1)]
    return s, w


def rebuild(V, w, v):
    K = V // 2
    total = Decimal(0)
    for k in range(1, K + 1):
        h = sum(Fraction(comb(2 * i, i), i + 1) * Fraction(perm(v, i + 1) * perm(V - v, i + 1), perm(V, 2 * i + 2))
                for i in range(k))
        total += w[k - 1] * 2 * k * dec(h)
    return total


if __name__ == '__main__':
    top = int(sys.argv[1])
    for text in ('1.05', '1.3', '2', '3', '10'):
        q = Decimal(text)
        bad = []
        for V in range(2, top + 1):
            s, w = weights(V, q)
            if V <= 12:
                assert max(abs(rebuild(V, w, v) - s[v]) for v in range(V + 1)) < Decimal(10)**-300
            low = min(range(len(w)), key=lambda k: w[k])
            if w[low] < 0:
                bad.append((V, low + 1, float(w[low])))
        print('q =', text, 'V <=', top, 'negative weights at (V, k):', bad[:3], 'count of V:', len(bad), flush=True)
