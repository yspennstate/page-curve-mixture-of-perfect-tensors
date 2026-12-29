"""Every order n: the representation of the weights against exact inversion.

E Tr rho_v^n has numerator sum a^i b^j = D^((n+1)/2) y^(-(n-1)/2) P(y), y = a/b, and P is palindromic of
degree n-1.  Write its roots as -u_i.  The weights of -ln E Tr rho_v^n / (n-1) are those of the second Renyi
curve with the mean of u_i^j inside the two series.

usage: python renyi_n_proof_check.py
"""
from decimal import Decimal, getcontext
from math import comb

from renyi_n_weights import curve, table, weights

PREC = 120


def roots(tab, n, D):
    """The u_i > 0 with P(-u_i) = 0, by sign changes on a fine geometric grid and bisection."""
    coeff = [Decimal(0)] * n
    for (i, j), count in tab.items():
        coeff[(i - j + n - 1) // 2] += count * D**((i + j - n - 1) // 2)

    def value(u):
        out = Decimal(0)
        for a in reversed(coeff):
            out = out * -u + a
        return out

    found, step = [], Decimal('1.05')
    u = Decimal('0.001') + Decimal('0.0000317')
    while u < 1000:
        v = u * step
        if (value(u) < 0) != (value(v) < 0):
            lo, hi = u, v
            for _ in range(420):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if (value(mid) < 0) == (value(lo) < 0) else (lo, mid)
            found.append(lo)
        u = v
    assert len(found) == n - 1, (n, D, found)
    return found


def series(q, us, m, p, eps):
    """sum (-1)^(j+1) P_j tanh^p(jt) sech^m(jt) / j; for m = 0 its analytic continuation."""
    x = Decimal(1) / q
    total = sum((1 + u).ln() for u in us) / len(us) if m == 0 else Decimal(0)
    xj, j, powers = Decimal(1), 0, [Decimal(1)] * len(us)
    while True:
        j += 1
        xj *= x
        y = xj * xj
        th = (1 - y) / (1 + y)
        powers = [a * u for a, u in zip(powers, us)]
        P = sum(powers) / len(us)
        if m == 0:
            d = P * (1 - th**p) / j
            total += -d if j % 2 else d
        else:
            d = P * (2 * xj / (1 + y))**m * th**p / j
            total += d if j % 2 else -d
        if d < eps:
            return total


def weight(q, V, k, us):
    eps = Decimal(10)**-60
    K, r = V // 2, V % 2
    if k == K:
        first, p, low = r, 1, Decimal(K + r + 1)
    else:
        first, p = V - 2 - 2 * k, 3
        low = Decimal(first + 2 + k)
    a = first + (3 if p == 3 else 1)
    total, g, l = Decimal(0), Decimal(1), 0
    while True:
        term = g * series(q, us, first + 2 * l, p, eps)
        total += term
        if l > 0 and abs(term) < eps:
            break
        g *= (Decimal(a) / 2 + l) * (Decimal(a + 1) / 2 + l) / ((low + l) * (l + 1))
        l += 1
    if k == K:
        return Decimal(V) / (2 * K) * (q.ln() - 2 * total * Decimal(2 * K - 1) / Decimal(2 * (K + r)))
    return Decimal(V) * comb(V - 1, k) / comb(2 * k, k) / (2 * k) / Decimal(2)**first * total


if __name__ == '__main__':
    for n, q in ((2, 2), (3, 3), (4, 11), (5, 23)):
        tab = table(n)
        worst, count, smallest = Decimal(0), 0, None
        for V in range(2, 12):
            getcontext().prec = 400
            w = weights(curve(V, q, n, tab))
            getcontext().prec = PREC
            us = roots(tab, n, Decimal(q)**V)
            for k in range(1, V // 2 + 1):
                got = weight(Decimal(q), V, k, us)
                getcontext().prec = 400
                worst = max(worst, abs(got - w[k - 1]))
                getcontext().prec = PREC
                count += 1
                smallest = w[k - 1] if smallest is None else min(smallest, w[k - 1])
        print('order', n, 'q', q, ':', count, 'weights, largest difference %.2e, smallest weight %.2e, largest u %.3f'
              % (worst, smallest, max(us)), flush=True)
