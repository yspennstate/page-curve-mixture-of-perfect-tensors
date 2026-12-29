"""Check every step of the proof that Page averages are holographic for arbitrary party dimensions.

For D > 1 and x = ln a: F(x) = H_D - H_{D/a} - a (a - 1) / (2 D), H_z = psi(z+1) + gamma.
Claims: (1) (t g'(t))' <= t/3 where g = (t/2) coth(t/2);
        (2) G(z) = z psi'(z+1) + 3 z^2 psi''(z+1) + z^3 psi'''(z+1) <= -1/(2z) + 2/(3 z^2);
        (3) F''' < 0 and F'' < 0 on (0, ln D / 2 + 0.1], F'(ln D / 2) > 0."""
import numpy as np
from scipy.special import polygamma


def step1():
    t = np.linspace(1e-2, 60, 200001)
    y = t / 2
    k = y / np.tanh(y) - (y / np.sinh(y)) ** 2
    lhs = np.gradient(k, t)[1:-1]
    return float(np.max(lhs - t[1:-1] / 3))


def G(z):
    return (z * polygamma(1, z + 1) + 3 * z ** 2 * polygamma(2, z + 1) + z ** 3 * polygamma(3, z + 1))


def derivatives(D, x):
    a = np.exp(x)
    z = D / a
    f1 = z * polygamma(1, z + 1) - a * a / D + a / (2 * D)
    f2 = -z * polygamma(1, z + 1) - z ** 2 * polygamma(2, z + 1) - 2 * a * a / D + a / (2 * D)
    f3 = G(z) - 4 * a * a / D + a / (2 * D)
    return f1, f2, f3


if __name__ == '__main__':
    print('step 1, largest (t g\')\' - t/3 on [0.01, 60]:', step1())
    z = np.concatenate([np.linspace(0.5, 5, 4000), np.linspace(5, 200, 4000)])
    print('step 2, largest G(z) - (-1/(2z) + 2/(3z^2)):', float(np.max(G(z) - (-1 / (2 * z) + 2 / (3 * z * z)))))
    worst3 = worst2 = -np.inf
    least1 = np.inf
    for D in (4, 6, 8, 12, 30, 100, 1000, 10000):
        x = np.linspace(1e-6, np.log(D) / 2 + 0.1, 2000)
        f1, f2, f3 = derivatives(D, x)
        a = np.exp(x)
        # relative to the size a^2/D of the leading term
        worst3 = max(worst3, float(np.max(f3 / (a * a / D))))
        worst2 = max(worst2, float(np.max(f2 / (a * a / D))))
        least1 = min(least1, float(derivatives(D, np.log(D) / 2)[0]))
    print('step 3, largest F\'\'\' D/a^2: %.4f   largest F\'\' D/a^2: %.4f   smallest F\'(middle): %.3e' % (worst3, worst2, least1))
    # derivatives against finite differences of F
    from scipy.special import digamma
    D, x, h = 30.0, 1.1, 1e-3

    def F(y):
        a = np.exp(y)
        return digamma(D + 1) - digamma(D / a + 1) - a * (a - 1) / (2 * D)
    fd3 = (F(x + 2 * h) - 2 * F(x + h) + 2 * F(x - h) - F(x - 2 * h)) / (2 * h ** 3)
    print('finite difference of F\'\'\' %.6f, formula %.6f' % (fd3, derivatives(D, x)[2]))
