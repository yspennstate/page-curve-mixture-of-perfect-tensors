"""Haar-random fermionic Gaussian states: average entropy of v of V sites (Bianchi, Hackl, Kieburg 2021),

  <S(v)> = (V-1/2) psi(2V) + (1/4-v) psi(V) + (1/2+v-V) psi(2V-2v) - (1/4) psi(V-v) - v .

Every argument of psi is an integer, psi(n) = H(n-1) - gamma, and gamma cancels, so S is computed exactly.
Checks  (1) the formula against random states at small V,
        (2) the signs of all finite differences of order >= 2, which decide the holographic property,
        (3) the last first difference."""
from fractions import Fraction

import numpy as np

H = [Fraction(0)]
for k in range(1, 801):
    H.append(H[-1] + Fraction(1, k))


def S(v, V):
    half = Fraction(1, 2)
    return ((V - half) * H[2 * V - 1] + (Fraction(1, 4) - v) * H[V - 1]
            + (half + v - V) * H[2 * V - 2 * v - 1] - H[V - v - 1] / 4 - v)


def monte_carlo(V, samples, rng):
    total = np.zeros(V // 2 + 1)
    for _ in range(samples):
        q, r = np.linalg.qr(rng.standard_normal((2 * V, 2 * V)))
        q = q * np.sign(np.diag(r))
        J = np.kron(np.eye(V), np.array([[0.0, 1.0], [-1.0, 0.0]]))
        G = q @ J @ q.T                                    # covariance of a random pure Gaussian state
        for v in range(1, V // 2 + 1):
            nu = np.linalg.eigvalsh(1j * G[:2 * v, :2 * v])[v:]
            p = np.clip((1 + nu) / 2, 1e-15, 1 - 1e-15)
            total[v] += -(p * np.log(p) + (1 - p) * np.log(1 - p)).sum()
    return total / samples


if __name__ == '__main__':
    rng = np.random.default_rng(2)
    V = 8
    mc = monte_carlo(V, 20000, rng)
    print('V=%d  v: formula / 20000 random states' % V)
    for v in range(1, V // 2 + 1):
        print('   %d: %.4f / %.4f' % (v, float(S(v, V)), mc[v]))
    for V in (4, 8, 16, 40, 100, 200, 400):
        half = V // 2
        row = [S(v, V) for v in range(half + 1)]
        bad = []
        for k in range(1, half + 1):
            row = [b - a for a, b in zip(row, row[1:])]
            if k == 1:
                last_step = row[-1]
                continue
            if max(row) > 0:
                bad.append((k, float(max(row))))
        print('V=%3d: orders 2..%d of the finite differences on [0,V/2]: %s; last step S(V/2)-S(V/2-1) = %.4f'
              % (V, half, 'all <= 0' if not bad else 'POSITIVE at %s' % bad[:4], float(last_step)), flush=True)
