"""Coefficient of the 2k-party perfect tensor in the entropy vector of a star graph.

The perfect tensors on even subsets of the 2k parties are a basis of the entropy space.  A star with
2k-1 legs of weight 1 and one leg of weight w has S(X) = min(|X|, 2k-1-|X|+w), X not containing the
heavy party."""
import itertools
from fractions import Fraction


def solve(A, b):
    n = len(b)
    M = [[Fraction(x) for x in row] + [Fraction(y)] for row, y in zip(A, b)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c])
        M[c], M[p] = M[p], M[c]
        M[c] = [x / M[c][c] for x in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[r][n] for r in range(n)]


def top_coefficient(k, w):
    parties = 2 * k
    subsets = [X for r in range(1, parties) for X in itertools.combinations(range(parties - 1), r)]
    even = [set(U) for r in range(2, parties + 1, 2) for U in itertools.combinations(range(parties), r)]
    assert len(even) == len(subsets)
    A = [[min(len(U & set(X)), len(U - set(X))) for U in even] for X in subsets]
    S = [min(len(X), parties - 1 - len(X) + w) for X in subsets]
    return solve(A, S)[-1]


if __name__ == '__main__':
    for k in (2, 3, 4, 5):
        print('parties', 2 * k, ' weight:coefficient ',
              '  '.join('%d:%s' % (w, top_coefficient(k, w)) for w in range(0, 2 * k + 1)), flush=True)
