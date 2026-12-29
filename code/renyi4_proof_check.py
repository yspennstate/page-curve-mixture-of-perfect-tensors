"""Order four, q >= 4: the representation against exact inversion, and the constants of the proof.

E Tr rho^4 = (a^3 + 6a^2 b + 6 a b^2 + b^3 + 5a + 5b) / ((ab+1)(ab+2)(ab+3)), so the roots are -1, -u, -1/u with
u + 1/u = 5 + 5 q^-V = 2 beta and P_j = (1 + 2 T_j(beta)) / 3.  The series with m = 1 diverge when u > q and are
taken as 2 mean ln(1+u_i/q) minus the convergent series of (2 q^-j - tanh^p sech).

usage: python renyi4_proof_check.py
"""
from decimal import Decimal, getcontext
from math import comb

from renyi_n_weights import curve, table, weights

PREC = 120


def roots(q, V):
    beta = (5 + 5 * Decimal(q)**-V) / 2
    u = beta + (beta * beta - 1).sqrt()
    return [Decimal(1), u, 1 / u]


def series(q, us, m, p, eps):
    x = 1 / Decimal(q)
    if m == 0:
        total = sum((1 + u).ln() for u in us) / 3
    elif m == 1:
        total = 2 * sum((1 + u * x).ln() for u in us) / 3
    else:
        total = Decimal(0)
    xj, j, powers = Decimal(1), 0, [Decimal(1)] * 3
    while True:
        j += 1
        xj *= x
        y = xj * xj
        th, sech = (1 - y) / (1 + y), 2 * xj / (1 + y)
        powers = [a * u for a, u in zip(powers, us)]
        P = sum(powers) / 3
        if m == 0:
            d, sign = P * (1 - th**p) / j, -1
        elif m == 1:
            d, sign = P * (2 * xj - th**p * sech) / j, -1
        else:
            d, sign = P * th**p * sech**m / j, 1
        total += sign * d if j % 2 else -sign * d
        if d < eps:
            return total


def weight(q, V, k):
    eps = Decimal(10)**-60
    us = roots(q, V)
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
        return Decimal(V) / (2 * K) * (Decimal(q).ln() - 2 * total * Decimal(2 * K - 1) / Decimal(2 * (K + r)))
    return Decimal(V) * comb(V - 1, k) / comb(2 * k, k) / (2 * k) / Decimal(2)**first * total


if __name__ == '__main__':
    tab = table(4)
    worst, count = Decimal(0), 0
    for q in (4, 5):
        for V in range(2, 15):
            getcontext().prec = 400
            w = weights(curve(V, q, 4, tab))
            for k in range(1, V // 2 + 1):
                getcontext().prec = PREC
                got = weight(q, V, k)
                getcontext().prec = 400
                worst = max(worst, abs(got - w[k - 1]))
                count += 1
    print('representation:', count, 'weights, largest difference %.2e' % worst)

    getcontext().prec = 40
    q, eps = 4, Decimal(10)**-30
    low0 = low1 = 10
    high0 = high1 = 0
    for V in (4, 5, 6, 7, 40):
        us = roots(q, V)
        low0 = min(low0, series(q, us, 0, 3, eps))
        low1 = min(low1, series(q, us, 1, 3, eps))
        if V % 2 == 0:
            high0 = max(high0, series(q, us, 0, 1, eps))
        else:
            high1 = max(high1, series(q, us, 1, 1, eps))
    print('smallest sigma_0 %.4f, sigma_1 %.4f; largest tau_0 %.4f, tau_1 %.4f; t/2 %.4f'
          % (low0, low1, high0, high1, Decimal(q).ln() / 2))
    # the bounds written in the proof
    for V in (4, 5):
        us = roots(q, V)
        x = Decimal(1) / q
        t1, t2 = (1 - x**2) / (1 + x**2), (1 - x**4) / (1 + x**4)
        s1, s2 = 2 * x / (1 + x**2), 2 * x**2 / (1 + x**4)
        P1, P2 = sum(us) / 3, sum(u * u for u in us) / 3
        l0 = sum((1 + u).ln() for u in us) / 3
        l1 = sum((1 + u * x).ln() for u in us) / 3
        print('V', V, 'u %.4f P1 %.4f P2 %.4f' % (us[1], P1, P2),
              'sigma_0 >= %.4f' % (l0 - P1 * (1 - t1**3)), 'sigma_1 >= %.4f' % (2 * l1 - P1 * (2 * x - t1**3 * s1)),
              'tau_0 <= %.4f' % (l0 - P1 * (1 - t1) + P2 * (1 - t2) / 2),
              'tau_1 <= %.4f' % (2 * l1 - P1 * (2 * x - t1 * s1) + P2 * (2 * x**2 - t2 * s2) / 2),
              'tau_2 <= %.4f' % (P1 * t1 * s1**2))
