"""Which other exact size-only averages are mixtures of random perfect tensors?  (Exact rationals; Renyi-2 in
60-digit decimals.)

(a) fermionic Gaussian states with N particles in V modes, Bianchi-Hackl-Kieburg-Rigol-Vidmar eq. (113);
(b) random stabilizer states of V qudits of prime dimension p (counted, not sampled);
(c) minus the logarithm of the average purity of a Haar random state."""
from decimal import Decimal, getcontext
from fractions import Fraction as Fr

from gaussian_mixture import h as star

getcontext().prec = 60


def weights(V, s, zero=0):
    half = V // 2
    one = Decimal(1) if isinstance(zero, Decimal) else Fr(1)
    conv = (lambda f: Decimal(f.numerator) / Decimal(f.denominator)) if one == Decimal(1) and isinstance(zero, Decimal) else (lambda f: f)
    A = [[conv(star(V, k, v)) for k in range(1, half + 1)] + [s[v]] for v in range(1, half + 1)]
    for c in range(half):
        p = max(range(c, half), key=lambda r: abs(A[r][c]))
        A[c], A[p] = A[p], A[c]
        inv = one / A[c][c]
        A[c] = [x * inv for x in A[c]]
        for r in range(half):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [A[i][half] for i in range(half)]


H = {0: Fr(0)}
for k in range(1, 400):
    H[k] = H[k - 1] + Fr(1, k)


def psi(n):
    return H[n - 1]          # digamma without -gamma; gamma cancels in (113)


def number_conserving(V, N):
    out = []
    for v in range(V // 2 + 1):
        a, b = min(v, N), max(v, N)
        if a == 0:
            out.append(Fr(0))
            continue
        out.append(1 - Fr(a, V) * (1 + V) - Fr(a * b, V) * psi(b) + V * psi(V)
                   + Fr(a * (b - V), V) * psi(V - b) + (a - V) * psi(V - a + 1))
    return out


def isotropic(n, a, p):
    """number of isotropic subspaces of dimension a in the symplectic space F_p^{2n}"""
    num, den = 1, 1
    for i in range(a):
        num *= p ** (2 * (n - i)) - 1
        den *= p ** (a - i) - 1
    return Fr(num, den)


def sp_order(S, p):
    out = p ** (S * S)
    for i in range(1, S + 1):
        out *= p ** (2 * i) - 1
    return out


def stabilizer_distribution(V, v, p):
    """P(S_A = S), S in units of log p"""
    total = 1
    for i in range(1, V + 1):
        total *= p ** i + 1
    out = []
    for S in range(min(v, V - v) + 1):
        out.append(isotropic(v, v - S, p) * isotropic(V - v, V - v - S, p) * sp_order(S, p) / total)
    return out


def stabilizer(V, p):
    out = []
    for v in range(V // 2 + 1):
        dist = stabilizer_distribution(V, v, p)
        assert sum(dist) == 1, (V, v, p, sum(dist))
        out.append(sum(S * q for S, q in enumerate(dist)))
    return out


def renyi2(V, q):
    Q = Decimal(q)
    return [((Q ** V + 1) / (Q ** v + Q ** (V - v))).ln() for v in range(V // 2 + 1)]


def report(name, rows):
    bad = [(tag, float(min(w)), w.index(min(w)) + 1) for tag, w in rows if min(w) < 0]
    print('%-44s %4d cases, negative in %d%s' % (name, len(rows), len(bad), (': first %s' % (bad[:3],)) if bad else ''), flush=True)


if __name__ == '__main__':
    report('(a) Gaussian, fixed particle number, V<=30', [((V, N), weights(V, number_conserving(V, N)))
                                                        for V in range(2, 31) for N in range(1, V // 2 + 1)])
    for p in (2, 3, 5):
        report('(b) stabilizer states, p=%d, V<=24' % p, [(V, weights(V, stabilizer(V, p))) for V in range(2, 25)])
    for q in (2, 3, 5):
        report('(c) Renyi-2 of the average purity, q=%d, V<=24' % q,
               [(V, weights(V, renyi2(V, q), Decimal(0))) for V in range(2, 25)])
