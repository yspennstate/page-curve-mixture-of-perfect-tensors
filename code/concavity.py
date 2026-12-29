"""The exact test for size-only entropies (Czech-Shuai conjecture, proved by Czech-Shuai-Wang-Zhang):
s is holographic iff u(v) = s(v)/v has u(1) >= u(2) and is concave on 1 .. V//2 + 1.
Compare it with the stronger property of being a mixture of random perfect tensors."""
from decimal import Decimal as D
from fractions import Fraction as Fr

import mixture as mx

TOL = D('1e-50')


def holographic(V, s):
    K = V // 2
    u = [None] + [s[v] / v for v in range(1, K + 2)]
    if K >= 1 and V >= 3 and u[1] - u[2] < -TOL:
        return False
    return all(2 * u[p] - u[p - 1] - u[p + 1] >= -TOL for p in range(2, K + 1))


def increments_of(V, s):
    return lambda d: s[(V - 1 - d) // 2 + 1] - s[(V - 1 - d) // 2]


def status(V, s):
    """2 = mixture of perfect tensors, 1 = holographic but not such a mixture, 0 = not holographic"""
    mix = min(mx.weights(V, increments_of(V, s))) > -TOL
    hol = holographic(V, s)
    assert hol or not mix, V
    return 2 if mix else 1 if hol else 0


def renyi2(V, q):
    Q = D(q)
    return [((Q ** V + 1) / (Q ** v + Q ** (V - v))).ln() for v in range(V + 1)]


def extreme_ray(V, l):
    """symmetrised flower graph: s(v) = (2v/V)(V - max(v, l)) for v <= V/2"""
    s = [D(2 * v * (V - max(v, l))) / V if v <= V // 2 else None for v in range(V + 1)]
    return [s[v] if v <= V // 2 else s[V - v] for v in range(V + 1)]


if __name__ == '__main__':
    for name, make in (('Haar q=2', lambda V: mx.curve(V, mx.page(V, 2))), ('Haar q=5', lambda V: mx.curve(V, mx.page(V, 5))),
                       ('Gaussian', lambda V: mx.curve(V, mx.gaussian(V))),
                       ('stabilizer p=2', lambda V: mx.curve(V, mx.stabilizer(V, 2))),
                       ('Renyi-2 q=2', lambda V: renyi2(V, 2))):
        got = {status(V, make(V)) for V in range(4, 41)}
        print('%-16s V=4..40: statuses %s' % (name, sorted(got)))
    print('flower rays, V=6 :', [status(6, extreme_ray(6, l)) for l in (1, 2, 3)])
    print('flower rays, V=10:', [status(10, extreme_ray(10, l)) for l in range(1, 6)])
    # fixed particle number
    table = {}
    for V in range(4, 41):
        for N in range(1, V // 2 + 1):
            table[V, N] = status(V, mx.fixed_number(V, N))
    for V in (8, 16, 24, 32, 40):
        print('fixed number V=%2d: by N=1..%d' % (V, V // 2), ''.join(str(table[V, N]) for N in range(1, V // 2 + 1)))
    print('counts (not holographic, holographic only, mixture):',
          [sum(1 for x in table.values() if x == k) for k in (0, 1, 2)])
