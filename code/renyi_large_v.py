"""The weights of the Renyi curve of order n as V grows, for every order: signs from convergent logarithm sums.

As V -> infinity, w_{K-j} tends to a positive multiple of the mean over the Narayana roots -u of
    sigma_e = sum_k c_k ln(1 + u q^(-e-2k)),   sum_k c_k z^k = 2^e (1-z)^3 (1+z)^(-e-3),
with e = (V mod 2) + 2j - 2 >= 0, and w_K to a positive multiple of ln(q)/2 - tau_e, e = V mod 2, where tau has
(1-z)(1+z)^(-e-1).  So a negative sigma_e or tau_e > ln(q)/2 gives negative weights at all large V.

usage: python renyi_large_v.py <largest order>
"""
import sys
from decimal import Decimal, getcontext
from math import comb

getcontext().prec = 80


def narayana_roots(n):
    """The u > 0 with sum_k N(n,k) (-u)^(k-1) = 0."""
    coeff = [comb(n, k) * comb(n, k - 1) // n for k in range(1, n + 1)]

    def value(u):
        out = Decimal(0)
        for a in reversed(coeff):
            out = out * -u + a
        return out

    found, u, step = [], Decimal('0.0005317'), Decimal('1.03')
    while u < 3000:
        v = u * step
        if (value(u) < 0) != (value(v) < 0):
            lo, hi = u, v
            for _ in range(260):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if (value(mid) < 0) == (value(lo) < 0) else (lo, mid)
            found.append(lo)
        u = v
    assert len(found) == n - 1, (n, len(found))
    return found


def series(q, us, e, p):
    """mean over the roots of sum_k c_k ln(1 + u q^(-e-2k)) with (1-z)^p (1+z)^(-e-p)."""
    total, k, small = Decimal(0), 0, 0
    x = Decimal(1) / q**e
    while True:
        c = sum((-1)**i * comb(p, i) * (-1)**(k - i) * comb(e + p - 1 + k - i, k - i) for i in range(min(p, k) + 1))
        term = c * sum((1 + u * x).ln() for u in us) / len(us)
        total += term
        small = small + 1 if abs(term) < Decimal('1e-40') else 0
        if small >= 3:
            return total * 2**e
        x /= q * q
        k += 1


def fails(q, us, top_e=24):
    half = Decimal(q).ln() / 2
    for e in (0, 1):
        if series(q, us, e, 1) > half:
            return 'tau_%d' % e
    for e in range(top_e + 1):
        if series(q, us, e, 3) <= 0:
            return 'sigma_%d' % e
    return None


if __name__ == '__main__':
    for n in range(2, int(sys.argv[1]) + 1):
        us = narayana_roots(n)
        bad = [(q, fails(q, us)) for q in range(2, 3 * n + 3)]
        bad = [(q, why) for q, why in bad if why]
        print('order', n, 'largest root %.2f' % max(us), 'dimensions failing at large V:', bad, flush=True)
