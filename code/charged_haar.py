"""Random states of V qubits with N of them up (a conserved charge): are the averages holographic?

Average entropy of v sites (Bianchi and Dona, 2019): the state splits into sectors with n charges inside,
dimensions a = C(v,n), b = C(V-v,N-n), d = C(V,N), and
    s(v) = sum_n (a b / d) [ psi(d+1) - psi(a b + 1) + page(a, b) ],
    page(a, b) = psi(m M + 1) - psi(M + 1) - (m - 1) / (2 M),  m = min(a, b), M = max(a, b)."""
from math import comb

import mixture as mx
from decimal import Decimal as D, getcontext

getcontext().prec = 60
TOL = D('1e-24')
GAMMA = D('0.57721566490153286060651209008240243104215933593992')
SMALL = [D(0)]


def harm(x):
    """harmonic number H_x; for large x the Euler-Maclaurin series, error below 1e-33"""
    if x < 4000:
        while len(SMALL) <= x:
            SMALL.append(SMALL[-1] + D(1) / len(SMALL))
        return SMALL[x]
    y = D(x)
    return y.ln() + GAMMA + 1 / (2 * y) - 1 / (12 * y ** 2) + 1 / (120 * y ** 4) - 1 / (252 * y ** 6) + 1 / (240 * y ** 8)


def entropy(V, N, v):
    d = comb(V, N)
    total = D(0)
    for n in range(max(0, N - (V - v)), min(v, N) + 1):
        a, b = comb(v, n), comb(V - v, N - n)
        m, M = min(a, b), max(a, b)
        total += D(a * b) / D(d) * (harm(d) - harm(M) - D(m - 1) / (2 * M))
    return total


def curve(V, N):
    s = [entropy(V, N, v) for v in range(V // 2 + 1)]
    return [s[v] if v <= V // 2 else s[V - v] for v in range(V + 1)]


def failing_orders(V, s):
    K = V // 2
    u = [None] + [s[v] / v for v in range(1, K + 2)]
    bad = [p for p in range(2, K + 1) if 2 * u[p] - u[p - 1] - u[p + 1] < -TOL]
    if V >= 3 and u[1] - u[2] < -TOL:
        bad.insert(0, 1)
    return bad


if __name__ == '__main__':
    # one charge is the one-particle Gaussian case
    assert abs(entropy(4, 1, 1) - D(11) / 24) < TOL and abs(entropy(4, 1, 2) - D(7) / 12) < TOL
    for V in range(4, 57):
        row, mixture_row, orders = '', '', set()
        for N in range(1, V // 2 + 1):
            s = curve(V, N)
            bad = failing_orders(V, s)
            row += 'x' if bad else '.'
            orders.update(bad)
            if V <= 40:
                w = mx.weights(V, lambda d: s[(V - 1 - d) // 2 + 1] - s[(V - 1 - d) // 2])
                mixture_row += 'm' if min(w) > -D('1e-18') else '-'
        print('V=%2d holographic by N: %-28s %s%s' % (V, row, ('mixture: ' + mixture_row) if V <= 40 else '',
                                                    ('  failing orders %s' % sorted(orders)) if orders else ''), flush=True)
