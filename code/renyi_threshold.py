"""Where does the Renyi curve of order n stop being a mixture?  Negative weights at large V, by exact inversion.

usage: python renyi_threshold.py n:q,q,... [n:q,...]   (400-digit arithmetic)
"""
import sys
from decimal import getcontext

from renyi_n_weights import curve, table, weights


def largest_narayana_root(n):
    from math import comb
    coeff = [comb(n, k) * comb(n, k - 1) // n for k in range(1, n + 1)]

    def value(y):
        return sum(c * y**i for i, c in enumerate(coeff))

    y = -1000.0
    sign = value(y) > 0
    while (value(y * 0.999) > 0) == sign:
        y *= 0.999
    lo, hi = y, y * 0.999
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (value(mid) > 0) == sign else (lo, mid)
    return -lo


if __name__ == '__main__':
    getcontext().prec = 400
    for spec in sys.argv[1:]:
        n, qs = spec.split(':')
        n = int(n)
        tab = table(n)
        print('order', n, 'largest root', round(largest_narayana_root(n), 4), flush=True)
        for q in map(int, qs.split(',')):
            first = None
            for V in list(range(4, 60, 2)) + [70, 90, 110, 130, 150]:
                w = weights(curve(V, q, n, tab))
                bad = [(k + 1, float(x)) for k, x in enumerate(w) if x < 0]
                if bad:
                    first = (V, bad[0])
                    break
            print('  q', q, 'first negative weight:', first, flush=True)
