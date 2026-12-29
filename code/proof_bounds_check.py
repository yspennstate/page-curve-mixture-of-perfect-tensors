"""Every inequality and number quoted in the proofs of the Page and stabilizer theorems, against exact values."""
from fractions import Fraction as Fr

from other_ensembles import stabilizer
from page_proof_check import L, F, c_from_newton
from stabilizer_check import beta


def phi(V, m, r):
    M = V - 1
    return L(M, m, m) * r ** (M - 2 * m) * F(m, M - 2 * m, M - m + 1, r * r)


def phi_bounds():
    for r in (Fr(1, 2), Fr(1, 4), Fr(1, 8), Fr(1, 3), Fr(9, 10), Fr(1, 50)):
        sech = 2 * r / (1 + r * r)
        for V in range(2, 45):
            K = V // 2
            top = phi(V, K - 1, r)
            assert top <= (sech if V % 2 == 0 else sech ** 2), (V, r)
            if V % 2 == 0:
                assert top >= sech * (1 - Fr(1, V)), (V, r)
    print('phi_{K-1}: upper and lower bounds hold, V < 45, six values of r')


def stabilizer_bounds():
    for p in (2, 3, 5, 7):
        y = Fr(1, p * p)
        worst_e, worst_b, worst_D = Fr(0), Fr(0), Fr(0)
        for V in range(4, 33):
            K, M = V // 2, V - 1
            betas = [beta(V, p, l) for l in range(1, K + 1)]
            alphas = []
            for l, b in enumerate(betas, 1):
                alpha = (1 + Fr(1, p ** l)) / p ** (l * (l - 1) // 2)
                for i in range(l):
                    alpha /= 1 + Fr(1, p ** (V - i))
                alphas.append(alpha)
                e = b / alpha - 1
                assert 0 <= e <= Fr(1, 11), (p, V, l, e)
                if l == 1:
                    assert e <= Fr(16, 11) / p ** V, (p, V)
                worst_e = max(worst_e, e)
            for a, b in zip(alphas, alphas[1:]):
                assert b / a <= Fr(5, 12)
            for a, b in zip(betas, betas[1:]):
                assert b / a <= Fr(5, 11)
                worst_b = max(worst_b, b / a)
            for m in range(1, K - 1):
                d = M - 2 * m
                D = [Fr(1, p ** (l * (d - 2))) * (1 - y ** l) ** 2 * F(m - 1, d, M - m, y ** l) for l in range(1, K + 1)]
                for a, b in zip(D, D[1:]):
                    assert b / a < Fr(5, 3), (p, V, m, b / a)
                    worst_D = max(worst_D, b / a)
            last = 1 - sum((-1) ** (l - 1) * b * phi(V, K - 1, Fr(1, p ** l)) for l, b in enumerate(betas, 1))
            assert last > 0, (p, V)
        print('p=%d, 4<=V<=32: e_l <= %.4f (1/11), beta ratio <= %.4f (5/11), D ratio <= %.4f (5/3), c_K > 0'
              % (p, float(worst_e), float(worst_b), float(worst_D)))
    # the two numerical estimates for p = 2
    e_odd, e_even = Fr(16, 11) / 2 ** 7, Fr(16, 11) / 2 ** 8
    b3 = Fr(1, 8) * Fr(9, 8) * Fr(12, 11)
    sech2, sech3 = Fr(8, 17), 2 * Fr(1, 8) / (1 + Fr(1, 64))
    assert Fr(24, 25) * (1 + e_odd) + Fr(1, 100) < 1
    b5 = Fr(1, 2 ** 10) * Fr(33, 32) * Fr(12, 11)
    sech5 = 2 * Fr(1, 32) / (1 + Fr(1, 1024))
    assert b3 * sech3 ** 2 + 2 * b5 * sech5 ** 2 < Fr(1, 100)          # terms l = 3, 5, ... for odd V
    assert b3 * sech3 + Fr(1, 10000) < Fr(38, 1000)
    assert Fr(625, 1000) / ((1 + Fr(1, 2 ** 8)) * (1 + Fr(1, 2 ** 7))) >= Fr(61, 100)
    assert 1 - Fr(6, 5) * (1 + e_even) + Fr(61, 100) * sech2 * Fr(7, 8) - Fr(38, 1000) > 0
    for V, want in ((4, Fr(3, 17)), (5, Fr(78, 187)), (6, Fr(1509, 12155))):
        s = stabilizer(V, 2)
        c = c_from_newton(V, lambda d: s[(V - 1 - d) // 2 + 1] - s[(V - 1 - d) // 2])
        assert c[-1] / V == want, (V, c[-1] / V)
    print('p=2: both estimates of c_K and the three exact small cases hold')


def page_bounds():
    H = [Fr(0)]
    for k in range(1, 2 ** 14 + 1):
        H.append(H[-1] + Fr(1, k))
    for q, top in ((2, 14), (3, 8), (5, 6)):
        r, y = Fr(1, q), Fr(1, q * q)
        A = Fr(q * q - 1, 2 * q)
        for V in range(2, top + 1):
            K, M = V // 2, V - 1
            R = {}
            for v in range(K):
                d, a = M - 2 * v, q ** (V - v - 1)
                step = H[q * a] - H[a] - Fr(q ** (v + 1) - 1, 2 * q ** (V - v - 1)) + Fr(q ** v - 1, 2 * q ** (V - v))
                R[d] = H[q * a] - H[a] + Fr(1, 2 * a) - Fr(1, 2 * q * a)           # ln q + R_d
                assert step == R[d] - A * r ** d
                assert a * a == q ** (V + d - 1)
            from math import log
            for d, val in R.items():
                rest = float(val) - log(q)
                assert -1e-13 <= rest <= float(Fr(1, q ** (V - 1)) * r ** d / 12) + 1e-13, (q, V, d, rest)
            for m in range(K):
                total = sum(L(M, m, i) * r ** (M - 2 * i) for i in range(m + 1))
                assert total <= L(M, m, m) * r ** (M - 2 * m) * (1 + y) ** m, (q, V, m)
    print('Page: increments, remainder bound and the bound on rho_m hold on q=2,3,5')


if __name__ == '__main__':
    phi_bounds()
    stabilizer_bounds()
    page_bounds()
