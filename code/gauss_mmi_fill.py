"""-I3 of three blocks of V/4 for random number-conserving Gaussian states with N particles, sampled."""
import numpy as np

rng = np.random.default_rng(3)


def entropy(c, idx):
    e = np.clip(np.linalg.eigvalsh(c[np.ix_(idx, idx)]), 1e-14, 1 - 1e-14)
    return float(-(e * np.log(e) + (1 - e) * np.log(1 - e)).sum())


for V, samples in ((40, 400), (80, 100), (160, 30)):
    for N in (V // 10, V // 5):
        total = 0.0
        for _ in range(samples):
            q, _r = np.linalg.qr(rng.standard_normal((V, N)) + 1j * rng.standard_normal((V, N)))
            c = q @ q.conj().T
            a, b, d = (np.arange(k * V // 4, (k + 1) * V // 4) for k in range(3))
            u = np.concatenate
            i3 = (entropy(c, a) + entropy(c, b) + entropy(c, d) - entropy(c, u([a, b])) - entropy(c, u([a, d]))
                  - entropy(c, u([b, d])) + entropy(c, u([a, b, d])))
            total -= i3
        print('V=%3d N=%2d  -I3/V = %.5f' % (V, N, total / samples / V))
