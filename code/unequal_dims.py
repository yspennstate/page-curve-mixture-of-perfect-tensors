"""Haar random states of parties with unequal dimensions: do Page's averages obey the holographic inequalities?

Average entropy of a region of dimension a in a random state of total dimension D (Page):
    S = H_D - H_M - (m - 1) / (2 M),   m = min(a, D/a),  M = max(a, D/a).

usage: python unequal_dims.py n5_facets.json"""
import itertools
import json
import random
import sys
from decimal import Decimal as D
from functools import lru_cache
from math import prod

from charged_haar import harm

TOL = D('1e-30')


@lru_cache(maxsize=None)
def entropy(a, total):
    b = total // a
    m, M = min(a, b), max(a, b)
    return harm(total) - harm(M) - D(m - 1) / (2 * M)


def vector(dims, keys):
    total = prod(dims)
    return [entropy(prod(dims[i] for i in K), total) for K in keys]


def mmi(dims):
    """smallest -I3 over all choices of three of the four parties"""
    total = prod(dims)

    def S(*ix):
        return entropy(prod(dims[i] for i in ix), total)
    return min(S(a, b) + S(a, c) + S(b, c) - S(a) - S(b) - S(c) - S(a, b, c)
               for a, b, c in itertools.combinations(range(4), 3))


def draw(rng, n):
    kind = rng.randrange(4)
    if kind == 0:
        return [rng.randint(2, 6) for _ in range(n)]
    if kind == 1:
        return [rng.randint(2, 60) for _ in range(n)]
    if kind == 2:
        return [rng.choice((2, 2, 2, 3, 50, 1000)) for _ in range(n)]
    return [max(2, int(10 ** rng.uniform(0.2, 4))) for _ in range(n)]


if __name__ == '__main__':
    rows = json.load(open(sys.argv[1]))
    keys = [c for r in range(1, 6) for c in itertools.combinations(range(5), r)]
    rng = random.Random(7)

    worst, bad = None, 0
    for dims in itertools.combinations_with_replacement(range(2, 26), 4):
        v = mmi(dims)
        bad += v < -TOL
        worst = (v, dims) if worst is None or v < worst[0] else worst
    print('MMI, all four dimensions from 2..25: violations %d, smallest %.3e at %s' % (bad, float(worst[0]), worst[1]))

    bad, worst = 0, None
    for _ in range(20000):
        dims = draw(rng, 4)
        v = mmi(dims)
        bad += v < -TOL
        worst = (v, dims) if worst is None or v < worst[0] else worst
    print('MMI, 20000 random choices: violations %d, smallest %.3e at %s' % (bad, float(worst[0]), worst[1]))

    sparse = [[(c, i) for i, c in enumerate(row) if c] for row in rows]
    bad, checked, worst = 0, 0, None
    for trial in range(400):
        dims = draw(rng, 6)
        total = prod(dims)
        cache = {}
        for perm in itertools.permutations(range(6)):
            values = []
            for K in keys:
                a = prod(dims[perm[i]] for i in K)
                if a not in cache:
                    cache[a] = entropy(a, total)
                values.append(cache[a])
            for j, terms in enumerate(sparse):
                val = sum(c * values[i] for c, i in terms)
                checked += 1
                if val < -TOL:
                    bad += 1
                    if worst is None or val < worst[0]:
                        worst = (val, dims, perm, j)
            if perm[0] > 1:
                break
        if trial % 100 == 99:
            print('five regions, %d dimension choices: %d values, %d violations %s' % (
                trial + 1, checked, bad, '' if worst is None else (float(worst[0]), worst[1], worst[3])), flush=True)
