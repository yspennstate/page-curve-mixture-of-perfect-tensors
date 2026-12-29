"""Order three, q >= 3: the representation of the weights against exact inversion, and the inequalities used.

With t = ln q, c = (3 + q^-V)/2 = cosh 2a and T_j = cosh 2ja (Chebyshev polynomials in c), the weights of
-(1/2) ln E Tr rho_v^3 are those of the second Renyi curve with T_j inside the two series.

usage: python renyi3_proof_check.py
"""
from decimal import Decimal, getcontext
from fractions import Fraction
from math import comb

from renyi_n_weights import curve, table, weights

PREC = 120


def series(q, c, m, p, eps):
    """sum (-1)^(j+1) T_j tanh^p(jt) sech^m(jt) / j; for m = 0 its analytic continuation."""
    x = Decimal(1) / q
    total = (2 * c + 2).ln() / 2 if m == 0 else Decimal(0)
    xj, j, before, now = Decimal(1), 0, Decimal(1), c
    while True:
        j += 1
        xj *= x
        y = xj * xj
        th = (1 - y) / (1 + y)
        if m == 0:
            d = now * (1 - th**p) / j
            total += -d if j % 2 else d
        else:
            d = now * (2 * xj / (1 + y))**m * th**p / j
            total += d if j % 2 else -d
        if d < eps:
            return total
        before, now = now, 2 * c * now - before


def weight(q, V, n):
    getcontext().prec = PREC
    eps = Decimal(10)**-70
    K, r = V // 2, V % 2
    q = Decimal(q)
    c = (3 + q**-V) / 2
    if n == K:
        first, p, low = r, 1, Decimal(K + r + 1)
    else:
        first, p = V - 2 - 2 * n, 3
        low = Decimal(first + 2 + n)
    a = first + (3 if p == 3 else 1)
    total, g, l = Decimal(0), Decimal(1), 0
    while True:
        term = g * series(q, c, first + 2 * l, p, eps)
        total += term
        if l > 0 and abs(term) < eps:
            break
        g *= (Decimal(a) / 2 + l) * (Decimal(a + 1) / 2 + l) / ((low + l) * (l + 1))
        l += 1
    if n == K:
        return Decimal(V) / (2 * K) * (q.ln() - 2 * total * Decimal(2 * K - 1) / Decimal(2 * (K + r)))
    return Decimal(V) * comb(V - 1, n) / comb(2 * n, n) / (2 * n) / Decimal(2)**first * total


def check_representation():
    tab = table(3)
    worst, count = Decimal(0), 0
    for q in (3, 4, 7):
        for V in range(2, 17):
            getcontext().prec = 400
            w = weights(curve(V, q, 3, tab))
            for n in range(1, V // 2 + 1):
                got = weight(q, V, n)
                getcontext().prec = 400
                worst = max(worst, abs(got - w[n - 1]))
                count += 1
    print('representation:', count, 'weights, largest difference', float(worst))


def chebyshev(c, j):
    before, now = 1, c
    for _ in range(j - 1):
        before, now = now, 2 * c * now - before
    return now


def tanh(q, j):
    return Fraction(q**(2 * j) - 1, q**(2 * j) + 1)


def sech(q, j):
    return Fraction(2 * q**j, q**(2 * j) + 1)


def check_inequalities():
    getcontext().prec = 60

    def dec(x):
        return Decimal(x.numerator) / Decimal(x.denominator)

    low = []
    for q in (3, 4, 5, 6):
        t = Decimal(q).ln()
        # sigma_0 > 0:  (1/2) ln(2c+2) - c (1 - tanh^3 t)
        for V in (2, 4, 6):
            c = Fraction(3, 2) + Fraction(1, 2 * q**V)
            low.append(dec(2 * c + 2).ln() / 2 - dec(c * (1 - tanh(q, 1)**3)))
    print('lower bound for sigma_0, smallest', float(min(low)))
    gap = []
    for q in (3, 4, 5, 6):
        t = Decimal(q).ln()
        for V in range(4, 12, 2):                    # tau_0 <= (1/2) ln(2c+2) - d_1 + d_2
            c = Fraction(3, 2) + Fraction(1, 2 * q**V)
            d = [chebyshev(c, j) * (1 - tanh(q, j)) / j for j in (1, 2)]
            gap.append((t / 2 - (dec(2 * c + 2).ln() / 2 - dec(d[0] - d[1])), 'tau_0', q, V))
        for V in range(5, 13, 2):                    # tau_1 <= b_1 - b_2 + b_3 - b_4 + b_5
            c = Fraction(3, 2) + Fraction(1, 2 * q**V)
            last = 5 if q == 3 else 1
            s = sum((-1)**(j + 1) * chebyshev(c, j) * tanh(q, j) * sech(q, j) / j for j in range(1, last + 1))
            gap.append((t / 2 - dec(s), 'tau_1', q, V))
    worst = min(gap)
    print('t/2 minus the upper bound, smallest', float(worst[0]), 'at', worst[1:])
    ratio = []
    for q in (3, 4, 5):
        for V in (2, 3, 6):
            c = Fraction(3, 2) + Fraction(1, 2 * q**V)
            for m in (1, 2, 5):
                for p in (1, 3):
                    b = [chebyshev(c, j) * tanh(q, j)**p * sech(q, j)**m / j for j in range(1, 40)]
                    ratio.append(max(b[i + 1] / b[i] for i in range(38)))
    print('largest ratio of consecutive terms', float(max(ratio)))


if __name__ == '__main__':
    check_representation()
    check_inequalities()


def constants_as_in_the_proof():
    """q = 3: odd terms at the smallest or largest c that is unfavourable, each separately."""
    getcontext().prec = 40
    low = Fraction(3, 2)

    def dec(x):
        return Decimal(x.numerator) / Decimal(x.denominator)

    high = low + Fraction(1, 486)                                             # V >= 5
    tau1 = sum((chebyshev(high, j) if j % 2 else -chebyshev(low, j)) * tanh(3, j) * sech(3, j) / j
               for j in range(1, 6))
    high = low + Fraction(1, 162)                                             # V >= 4
    tail = sum((chebyshev(low, j) if j % 2 else -chebyshev(high, j)) * (1 - tanh(3, j)) / j for j in range(1, 5))
    tau0 = dec(2 * high + 2).ln() / 2 - dec(tail)
    print('tau_1 bound', float(dec(tau1)), ' tau_0 bound', float(tau0), ' t/2', float(Decimal(3).ln() / 2))
    for q in (4, 5):
        high = low + Fraction(1, 2 * q**4)
        tail = (1 - tanh(q, 1)) * low - (1 - tanh(q, 2)) * chebyshev(high, 2) / 2
        print('q', q, 'tau_0 bound', float(dec(2 * high + 2).ln() / 2 - dec(tail)), ' t/2', float(Decimal(q).ln() / 2))


if __name__ == '__main__':
    constants_as_in_the_proof()
