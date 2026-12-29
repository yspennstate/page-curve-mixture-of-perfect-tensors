"""Fast weights of the perfect-tensor mixture, from the inversion formula, for any size-only average.

s(v+1) - s(v) = g(V-1-2v)  for v < V//2;   s = sum_k w_k h_{2k},  w_k = (c_k - c_{k+1}) / 2k,
c_{m+1} = V sum_{i<=m} (-1)^(m-i) L_{m,i} g(V-1-2i).
Decimal arithmetic with 90 digits, enough for V below about 150."""
from decimal import Decimal, getcontext
from fractions import Fraction
from functools import lru_cache
from math import comb

getcontext().prec = 90
D = Decimal
CUT = 2000


def dec(f):
    return D(f.numerator) / D(f.denominator)


@lru_cache(maxsize=None)
def _harmonic_table():
    out, t = [D(0)], D(0)
    for k in range(1, CUT + 1):
        t += D(1) / k
        out.append(t)
    return out


BERNOULLI = [Fraction(1, 6), Fraction(-1, 30), Fraction(1, 42), Fraction(-1, 30), Fraction(5, 66),
             Fraction(-691, 2730), Fraction(7, 6), Fraction(-3617, 510), Fraction(43867, 798),
             Fraction(-174611, 330)]


@lru_cache(maxsize=None)
def harmonic(N):
    """H_N, exactly summed up to 2000 and continued by Euler-Maclaurin beyond."""
    table = _harmonic_table()
    if N <= CUT:
        return table[N]
    a, b = D(N), D(CUT)
    out = table[CUT] + (a / b).ln() + (1 / a - 1 / b) / 2
    for k, B in enumerate(BERNOULLI, 1):
        out -= dec(B) / (2 * k) * (a ** (-2 * k) - b ** (-2 * k))
    return out


def L(M, m, i):
    j = m - i
    d = M - 2 * m
    num, den = 1, 1
    for r in range(j):
        num *= d + r
        den *= M - m + 1 + r
    return Fraction(comb(M, m) * comb(m, j) * num, comb(2 * m, m) * den)


@lru_cache(maxsize=None)
def L_dec(M, m, i):
    return dec(L(M, m, i))


def coefficients(V, g):
    M = V - 1
    vals = [g(M - 2 * i) for i in range(V // 2)]
    return [V * sum((-1) ** (m - i) * L_dec(M, m, i) * vals[i] for i in range(m + 1)) for m in range(V // 2)]


def weights(V, g):
    c = coefficients(V, g) + [D(0)]
    return [(c[k - 1] - c[k]) / (2 * k) for k in range(1, V // 2 + 1)]


def curve(V, g):
    """s(0..V) from its increments, with s(V-v) = s(v)."""
    s = [D(0)]
    for v in range(V // 2):
        s.append(s[-1] + g(V - 1 - 2 * v))
    return [s[v] if v <= V // 2 else s[V - v] for v in range(V + 1)]


def page(V, q):
    """Haar random states, Page's exact formula."""
    def s(v):
        return harmonic(q ** V) - harmonic(q ** (V - v)) - (D(q) ** v - 1) / (2 * D(q) ** (V - v))

    def g(d):
        v = (V - 1 - d) // 2
        return s(v + 1) - s(v)
    return g


def gaussian(V):
    """Fermionic Gaussian states (Bianchi-Hackl-Kieburg)."""
    return lambda d: harmonic(V - 1 + d) - harmonic(V - 1)


def stabilizer(V, p):
    """Random stabilizer states of prime dimension p, entropy in units of log p."""
    q = Fraction(1, p * p)
    half = V // 2
    dens, den = [], 1
    for j in range(1, half + 1):
        den *= p ** (V - j + 1) + 1
        dens.append(den)

    def binom(j, l):
        out = Fraction(1)
        for i in range(l):
            out *= (1 - q ** (j - i)) / (1 - q ** (i + 1))
        return out

    betas = []
    for l in range(1, half + 1):
        tot = sum(binom(j, l) / ((p ** j - 1) * dens[j - 1]) for j in range(l, half + 1))
        betas.append(q ** (l * (l - 1) // 2) * tot * Fraction(p) ** (l * (V - 1)) * (p ** (2 * l) - 1))
    db = [dec(b) for b in betas]

    def g(d):
        return 1 - sum((-1) ** l * b * D(p) ** (-(l + 1) * d) for l, b in enumerate(db))
    g.betas = betas
    return g


def fixed_number(V, N):
    """Fermionic Gaussian states with N particles (Bianchi et al., eq. (113)); returns s(0..V)."""
    def psi(n):
        return harmonic(n - 1)
    s = []
    for v in range(V // 2 + 1):
        a, b = min(v, N), max(v, N)
        if a == 0:
            s.append(D(0))
            continue
        s.append(1 - D(a) * (1 + V) / V - D(a * b) / V * psi(b) + V * psi(V)
                 + D(a * (b - V)) / V * psi(V - b) + (a - V) * psi(V - a + 1))
    return [s[v] if v <= V // 2 else s[V - v] for v in range(V + 1)]


def h(V, k, v):
    """cut function of a perfect tensor on 2k random sites out of V, v of them in the region"""
    return Fraction(sum(comb(v, m) * comb(V - v, 2 * k - m) * min(m, 2 * k - m) for m in range(2 * k + 1)),
                    comb(V, 2 * k))


def self_test():
    for V in (7, 12, 19):
        for name, g in (('page q=2', page(V, 2)), ('page q=3', page(V, 3)), ('gaussian', gaussian(V)),
                        ('stabilizer p=2', stabilizer(V, 2))):
            w, s = weights(V, g), curve(V, g)
            err = max(abs(sum(w[k - 1] * dec(h(V, k, v)) for k in range(1, V // 2 + 1)) - s[v]) for v in range(V + 1))
            assert min(w) > 0 and err < D('1e-55'), (name, V, err, min(w))
    # the asymptotic branch of the harmonic numbers against the direct sum
    direct = sum(D(1) / k for k in range(1, 5001))
    assert abs(direct - harmonic(5000)) < D('1e-60')
    print('mixture.py: rebuilds Page, Gaussian and stabilizer curves; all weights positive')


if __name__ == '__main__':
    self_test()
