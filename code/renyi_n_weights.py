"""Are the curves -ln E Tr rho_A^n / (n-1) of Haar random states mixtures of perfect tensors?

E Tr rho_A^n = sum over permutations p of a^cycles(p) b^cycles(c p) / (D (D+1) ... (D+n-1)),
a = q^v, b = q^(V-v), D = q^V, c the n-cycle.  Weights as in renyi2_weights_check, 400 digits.

usage: python renyi_n_weights.py <largest V> <orders, comma separated>
"""
import sys
from collections import Counter
from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import permutations
from math import comb

getcontext().prec = 400


def cycles(p):
    seen, out = set(), 0
    for i in range(len(p)):
        if i not in seen:
            out += 1
            while i not in seen:
                seen.add(i)
                i = p[i]
    return out


def table(n):
    return Counter((cycles(p), cycles(tuple((x + 1) % n for x in p))) for p in permutations(range(n)))


def curve(V, q, n, tab):
    def moment(v):
        return sum(c * q**(v * i + (V - v) * j) for (i, j), c in tab.items())
    zero = Decimal(moment(0)).ln()
    return [-(Decimal(moment(v)).ln() - zero) / (n - 1) for v in range(V + 1)]


def weights(s):
    V = len(s) - 1
    M, K = V - 1, V // 2
    g = [s[v + 1] - s[v] for v in range(K)]
    c = []
    for m in range(K):
        total = Decimal(0)
        for i in range(m + 1):
            j = m - i
            top = comb(M, m) * comb(m, j)
            bottom = comb(2 * m, m)
            for l in range(j):
                top *= M - 2 * m + l
                bottom *= M - m + 1 + l
            total += (-1)**j * Decimal(top) / Decimal(bottom) * g[i]
        c.append(V * total)
    return [(c[k - 1] - (c[k] if k < K else 0)) / (2 * k) for k in range(1, K + 1)]


if __name__ == '__main__':
    top = int(sys.argv[1])
    for n in map(int, sys.argv[2].split(',')):
        tab = table(n)
        for q in (2, 3, 5, 16):
            bad = []
            for V in range(2, top + 1):
                w = weights(curve(V, q, n, tab))
                neg = [k + 1 for k, x in enumerate(w) if x < 0]
                if neg:
                    bad.append((V, neg[:3], float(min(w))))
            print('order', n, 'q', q, 'V <=', top, 'sizes with a negative weight:', len(bad), bad[:2], flush=True)
