"""The figures of 'The Page curve is a mixture of perfect tensors'.  python page_figs.py [name ...]"""
import itertools
import json
import os
import sys
from decimal import Decimal as D
from math import comb, cos, pi, sin

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import mixture as mx

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'fig')
os.makedirs(OUT, exist_ok=True)
PREVIEW = os.environ.get('PREVIEW', OUT)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'lines.linewidth': 1.0})
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = '#1f5fa8', '#d9822b', '#2e8b57', '#b33a3a', '#6f4a9e', '#999999'
CYCLE = [BLUE, ORANGE, GREEN, RED, PURPLE, GREY]
FIGS = {}


def figure(fn):
    FIGS[fn.__name__] = fn
    return fn


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(PREVIEW, 'p3_' + name + '.png'), dpi=80, bbox_inches='tight')
    plt.close(fig)


def fl(xs):
    return [float(x) for x in xs]


def qs(V, q):
    """Page curve in units of ln q"""
    return [x / D(q).ln() for x in mx.curve(V, mx.page(V, q))]


def cut(V, a, b, c):
    """-I3 for disjoint regions of sizes a, b, c, from the curve s"""
    def f(s):
        return s[a + b] + s[a + c] + s[b + c] - s[a] - s[b] - s[c] - s[a + b + c]
    return f


@figure
def page():
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for a, V in zip(ax, (8, 20)):
        v = np.arange(V + 1)
        a.plot(v, np.minimum(v, V - v), '--', color=GREY, label=r'$\min(v,V-v)$')
        a.plot(v, fl(qs(V, 2)), 'o-', ms=3, color=BLUE, label="Page's average")
        a.set_title('$V=%d$ qubits' % V, fontsize=9)
        a.set_xlabel('size $v$ of the region')
    ax[0].set_ylabel(r'entropy / $\ln 2$')
    ax[0].legend()
    save(fig, 'page')


@figure
def deficit():
    fig, a = plt.subplots(figsize=(5, 2.7))
    for V, col in ((10, ORANGE), (20, GREEN), (30, BLUE)):
        s = qs(V, 2)
        v = np.arange(1, V // 2 + 1)
        a.semilogy(v - V / 2, [float(int(k) - s[k]) for k in v], 'o-', ms=3, color=col, label='$V=%d$' % V)
    a.set_xlabel('$v-V/2$')
    a.set_ylabel(r'$v-s(v)/\ln 2$')
    a.legend()
    save(fig, 'deficit')


@figure
def perfect():
    V = 12
    fig, a = plt.subplots(figsize=(5, 2.8))
    for k, col in zip(range(1, 7), CYCLE):
        a.plot(range(V + 1), [float(mx.h(V, k, v)) for v in range(V + 1)], 'o-', ms=3, color=col, label='$k=%d$' % k)
    a.set_xlabel('size $v$ of the region')
    a.set_ylabel('$h_{2k}(v)$')
    a.legend(ncol=2)
    save(fig, 'perfect')


@figure
def star():
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.0))
    colors = [BLUE] * 3 + [ORANGE] * 3 + [GREEN] * 2
    for a, chosen, title in ((ax[0], (), 'a perfect tensor on 8 sites'),
                             (ax[1], (0, 1, 2), 'cut of the blue region: 3 legs')):
        for i, col in enumerate(colors):
            t = 2 * pi * i / 8 + pi / 8
            a.plot([0, cos(t)], [0, sin(t)], color=col, lw=2.2)
            a.plot(cos(t), sin(t), 'o', ms=8, color=col)
            if i in chosen:
                m = 0.55
                a.plot([m * cos(t) - 0.08 * sin(t), m * cos(t) + 0.08 * sin(t)],
                       [m * sin(t) + 0.08 * cos(t), m * sin(t) - 0.08 * cos(t)], color=RED, lw=2.5)
        a.plot(0, 0, 'o', ms=10, color='black')
        a.set_title(title, fontsize=9)
        a.set_aspect('equal')
        a.axis('off')
    save(fig, 'star')


@figure
def stack():
    V = 10
    w = mx.weights(V, mx.page(V, 2))
    v = np.arange(V + 1)
    parts = [[float(w[k - 1] * mx.dec(mx.h(V, k, int(x))) / D(2).ln()) for x in v] for k in range(1, V // 2 + 1)]
    fig, a = plt.subplots(figsize=(5, 2.9))
    a.stackplot(v, parts, colors=CYCLE, alpha=0.8, labels=['$2k=%d$' % (2 * k) for k in range(1, V // 2 + 1)])
    a.plot(v, fl(qs(V, 2)), 'ko', ms=3, label="Page's average")
    a.set_xlabel('size $v$ of the region ($V=10$ qubits)')
    a.set_ylabel(r'entropy / $\ln 2$')
    a.legend(loc='upper left')
    save(fig, 'stack')


@figure
def weights_page():
    fig, a = plt.subplots(figsize=(5, 2.8))
    for V, col in ((10, ORANGE), (20, GREEN), (40, BLUE), (80, RED)):
        w = mx.weights(V, mx.page(V, 2))
        assert min(w) > 0
        a.semilogy(range(1, len(w) + 1), fl(w), '.-', color=col, label='$V=%d$' % V)
    a.set_xlabel('$k$')
    a.set_ylabel('weight $w_k$ (nats)')
    a.legend()
    save(fig, 'weights_page')


@figure
def weights_q():
    V = 24
    fig, a = plt.subplots(figsize=(5, 2.8))
    for q, col in ((2, BLUE), (3, ORANGE), (5, GREEN), (16, RED)):
        w = mx.weights(V, mx.page(V, q))
        assert min(w) > 0
        a.semilogy(range(1, len(w) + 1), fl([x / D(q).ln() for x in w]), 'o-', ms=3, color=col, label='$q=%d$' % q)
    a.set_xlabel('$k$')
    a.set_ylabel(r'$w_k/\ln q$')
    a.legend()
    save(fig, 'weights_q')


@figure
def heat():
    top = 60
    Z = np.full((top // 2, top + 1), np.nan)
    for V in range(2, top + 1):
        w = mx.weights(V, mx.page(V, 2))
        assert min(w) > 0
        Z[:len(w), V] = np.log10(fl(w))
    fig, a = plt.subplots(figsize=(5.4, 3.0))
    im = a.imshow(Z, origin='lower', aspect='auto', extent=(-0.5, top + 0.5, 0.5, top // 2 + 0.5), cmap='viridis')
    a.set_xlim(1.5, top + 0.5)
    a.set_xlabel('number of qubits $V$')
    a.set_ylabel('$k$')
    fig.colorbar(im, label=r'$\log_{10}w_k$')
    save(fig, 'heat')


@figure
def matching():
    word = '((.()..)(.)).('
    bits = [1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0]
    n = len(bits)
    pairs, stack_ = [], []
    for i in range(2 * n):
        j = i % n
        if bits[j]:
            stack_.append((i, j))
        elif stack_:
            i0, j0 = stack_.pop()
            if i - i0 < n and not any(j0 == p or j == r for p, r in pairs):
                pairs.append((j0, j))
    m = sum(bits)
    assert len(pairs) == min(m, n - m), (pairs, m)
    pos = [(cos(pi / 2 - 2 * pi * i / n), sin(pi / 2 - 2 * pi * i / n)) for i in range(n)]
    fig, a = plt.subplots(figsize=(3.4, 3.4))
    for i, r in pairs:
        (x0, y0), (x1, y1) = pos[i], pos[r]
        t = np.linspace(0, 1, 60)
        length = ((r - i) % n) / n
        cx, cy = (x0 + x1) / 2 * (1 - 1.3 * length), (y0 + y1) / 2 * (1 - 1.3 * length)
        a.plot((1 - t) ** 2 * x0 + 2 * t * (1 - t) * cx + t ** 2 * x1,
               (1 - t) ** 2 * y0 + 2 * t * (1 - t) * cy + t ** 2 * y1, color=GREY)
    for (x, y), b in zip(pos, bits):
        a.plot(x, y, 'o', ms=9, color=BLUE if b else 'white', mec=BLUE)
    a.set_aspect('equal')
    a.axis('off')
    a.set_title('14 sites, %d in the region: %d arcs' % (m, len(pairs)), fontsize=9)
    save(fig, 'matching')


def phi(M, m, t):
    return sum((-1) ** (m - i) * float(mx.L(M, m, i)) * np.exp(-t * (M - 2 * i)) for i in range(m + 1))


@figure
def phi_curves():
    M = 11
    t = np.linspace(0, 3, 200)
    fig, a = plt.subplots(figsize=(5, 2.8))
    for m, col in zip(range(6), CYCLE):
        a.plot(t, phi(M, m, t), color=col, label=r'$\varphi_%d$' % m)
    a.plot(t, 1 / np.cosh(t), 'k--', label=r'$\mathrm{sech}\,t$')
    a.set_xlabel('$t$')
    a.set_ylabel(r'$\varphi_m(t)$, $M=11$')
    a.legend(ncol=2)
    save(fig, 'phi_curves')


@figure
def phi_limits():
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for a, V, power, name in ((ax[0], 30, 1, r'\mathrm{sech}\,t'), (ax[1], 31, 2, r'\mathrm{sech}^2 t')):
        M = V - 1
        for t, col in ((np.log(2), BLUE), (np.log(3), ORANGE), (np.log(5), GREEN)):
            vals = [float(sum((-1) ** (m - i) * mx.L_dec(M, m, i) * (-D(t) * (M - 2 * i)).exp()
                              for i in range(m + 1))) for m in range(V // 2)]
            a.semilogy(vals, 'o', ms=3, color=col, label=r'$t=\ln %d$' % round(np.exp(t)))
            a.axhline((1 / np.cosh(t)) ** power, color=col, ls='--', lw=0.8)
        a.set_title('$V=%d$, dashed: $%s$' % (V, name), fontsize=9)
        a.set_xlabel('$m$')
    ax[0].set_ylabel(r'$\varphi_m(t)$')
    ax[0].legend()
    save(fig, 'phi_limits')


@figure
def differences():
    V = 40
    M = V - 1
    ts = np.linspace(0.1, 3, 90)
    Z = np.zeros((V // 2 - 1, len(ts)))
    for j, t in enumerate(ts):
        vals = [sum((-1) ** (m - i) * mx.L_dec(M, m, i) * (-D(float(t)) * (M - 2 * i)).exp() for i in range(m + 1))
                for m in range(V // 2)]
        diff = [vals[m + 1] - vals[m] for m in range(V // 2 - 1)]
        assert min(diff) > 0
        Z[:, j] = [float(x.log10()) for x in diff]
    fig, a = plt.subplots(figsize=(5.4, 2.8))
    im = a.imshow(Z, origin='lower', aspect='auto', extent=(0.1, 3, -0.5, V // 2 - 1.5), cmap='magma')
    a.set_xlabel('$t$')
    a.set_ylabel('$m$')
    fig.colorbar(im, label=r'$\log_{10}(\varphi_{m+1}-\varphi_m)$')
    save(fig, 'differences')


@figure
def increments():
    V = 24
    d = list(range(1, V, 2))
    g1 = [mx.page(V, 2)(x) / D(2).ln() for x in d]
    g2 = [mx.gaussian(V)(x) / D(2).ln() for x in d]
    g3 = [mx.stabilizer(V, 2)(x) for x in d]
    fig, a = plt.subplots(figsize=(5, 2.8))
    a.plot(d, fl(g1), 'o-', ms=3, color=BLUE, label='Haar random, $q=2$')
    a.plot(d, fl(g3), 's-', ms=3, color=GREEN, label='stabilizer, $p=2$')
    a.plot(d, fl(g2), '^-', ms=3, color=ORANGE, label='fermionic Gaussian')
    a.set_xlabel('$d=V-1-2v$')
    a.set_ylabel(r'$g(d)/\ln 2$, $V=24$')
    a.legend()
    save(fig, 'increments')


@figure
def cones():
    from concavity import extreme_ray, renyi2
    V = 6

    def pt(s):
        return float(s[2] / s[1]), float(s[3] / s[1])

    def ray(k):
        return pt([mx.dec(mx.h(V, k, v)) for v in range(V + 1)])

    fig, a = plt.subplots(figsize=(5.6, 3.6))
    big = [pt(extreme_ray(V, l)) for l in (1, 2, 3)]
    small = [ray(k) for k in (1, 2, 3)]
    a.fill(*zip(*big), color=GREY, alpha=0.3, label='holographic')
    a.fill(*zip(*small), color=BLUE, alpha=0.3, label='mixtures of perfect tensors')
    for k, (x, y) in enumerate(small, 1):
        a.plot(x, y, 'ko', ms=4)
        a.annotate('$h_%d$' % (2 * k), (x, y), textcoords='offset points', xytext=(-15, -9) if k == 1 else (5, -3))
    x, y = big[1]
    a.plot(x, y, 'k^', ms=4)
    a.annotate('flower ray', (x, y), textcoords='offset points', xytext=(5, -8))
    for name, curve, col, marker in (('Haar $q=2$', mx.curve(V, mx.page(V, 2)), RED, 'o'),
                                     ('Haar $q=5$', mx.curve(V, mx.page(V, 5)), PURPLE, 'o'),
                                     ('stabilizer', mx.curve(V, mx.stabilizer(V, 2)), GREEN, 's'),
                                     ('Gaussian', mx.curve(V, mx.gaussian(V)), ORANGE, 'D'),
                                     ('Rényi-2', renyi2(V, 2), BLUE, 'v'),
                                     ('1 particle', mx.fixed_number(V, 1), 'black', 'x'),
                                     ('2 particles', mx.fixed_number(V, 2), 'black', '+')):
        x, y = pt(curve)
        a.plot(x, y, marker, ms=6, color=col, label=name, ls='none')
    a.set_xlabel('$s(2)/s(1)$')
    a.set_ylabel('$s(3)/s(1)$')
    a.legend(loc='upper left', fontsize=7)
    save(fig, 'cones')


@figure
def margin():
    fig, a = plt.subplots(figsize=(5, 2.8))
    for q, col in ((2, BLUE), (3, ORANGE), (5, GREEN)):
        x = D(1) / (q * q)
        A = D(q * q - 1) / (2 * q)
        Vs, ratio = list(range(4, 41)), []
        for V in Vs:
            M = V - 1
            full = mx.coefficients(V, mx.page(V, q))
            main = mx.coefficients(V, lambda d: D(q).ln() - A * D(q) ** (-d))
            r = 0
            for m in range(V // 2 - 1):
                rest = abs((full[m] - main[m]) - (full[m + 1] - main[m + 1]))
                r = max(r, rest / abs(main[m] - main[m + 1]))
            ratio.append(float(r))
        a.semilogy(Vs, ratio, '.-', color=col, label='$q=%d$' % q)
    a.set_xlabel('$V$')
    a.set_ylabel('remainder / main term')
    a.legend()
    save(fig, 'margin')


@figure
def gauss_curve():
    fig, a = plt.subplots(figsize=(5, 2.8))
    f = np.linspace(0, 1, 201)
    m = np.minimum(f, 1 - f)
    a.plot(f, (np.log(2) - 1) * m + (m - 1) * np.log1p(-m), 'k', label='limit')
    for V, col in ((8, ORANGE), (40, BLUE)):
        a.plot(np.arange(V + 1) / V, [float(x) / V for x in mx.curve(V, mx.gaussian(V))], 'o', ms=3, color=col,
               label='$V=%d$' % V)
    a.set_xlabel('$v/V$')
    a.set_ylabel('average entropy per mode (nats)')
    a.legend()
    save(fig, 'gauss_curve')


@figure
def gauss_weights():
    fig, a = plt.subplots(figsize=(5, 2.8))
    for V, col in ((10, ORANGE), (20, GREEN), (40, BLUE), (80, RED)):
        w = mx.weights(V, mx.gaussian(V))
        assert min(w) > 0
        a.semilogy(range(1, len(w) + 1), fl(w), '.-', color=col, label='$V=%d$' % V)
    a.set_xlabel('$k$')
    a.set_ylabel('weight $w_k$')
    a.legend()
    save(fig, 'gauss_weights')


@figure
def stab_dist():
    from other_ensembles import stabilizer_distribution
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.5))
    for a, v_of, title in ((ax[0], lambda V: V // 2, 'region of half size'),
                           (ax[1], lambda V: V // 2 - 2, 'two sites fewer')):
        for V, col, off in ((8, ORANGE, -0.27), (14, GREEN, 0), (24, BLUE, 0.27)):
            v = v_of(V)
            dist = stabilizer_distribution(V, v, 2)
            xs = list(range(5))
            ys = [float(dist[v - j]) if 0 <= v - j < len(dist) else 0.0 for j in xs]
            a.bar([x + off for x in xs], ys, 0.27, color=col, label='$V=%d$' % V)
        a.set_title(title, fontsize=9)
        a.set_xlabel('deficit $v-S_A/\\ln 2$')
    ax[0].set_ylabel('probability')
    ax[0].legend()
    save(fig, 'stab_dist')


@figure
def stab_beta():
    fig, a = plt.subplots(figsize=(5, 2.8))
    Vs = list(range(2, 29))
    for l, col in ((1, BLUE), (2, ORANGE), (3, GREEN), (4, RED)):
        lim = (1 + 2.0 ** -l) * 2.0 ** (-l * (l - 1) / 2)
        xs = [V for V in Vs if V // 2 >= l]
        a.semilogy(xs, [float(mx.stabilizer(V, 2).betas[l - 1]) for V in xs], '.-', color=col,
                   label=r'$\beta_%d$' % l)
        a.axhline(lim, color=col, ls='--', lw=0.7)
    a.set_xlabel('$V$ ($p=2$)')
    a.set_ylabel(r'$\beta_l$')
    a.legend(ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    save(fig, 'stab_beta')


@figure
def stab_weights():
    fig, a = plt.subplots(figsize=(5, 2.8))
    for p, col in ((2, BLUE), (3, ORANGE), (5, GREEN)):
        w = mx.weights(30, mx.stabilizer(30, p))
        assert min(w) > 0
        a.semilogy(range(1, len(w) + 1), fl(w), 'o-', ms=3, color=col, label='$p=%d$' % p)
    a.set_xlabel('$k$ ($V=30$)')
    a.set_ylabel(r'$w_k$ (units of $\ln p$)')
    a.legend()
    save(fig, 'stab_weights')


def increments_of(V, s):
    return lambda d: s[(V - 1 - d) // 2 + 1] - s[(V - 1 - d) // 2]


@figure
def fixed_weights():
    from concavity import status
    top = 40
    Z = np.full((top // 2, top + 1), np.nan)
    for V in range(4, top + 1):
        for N in range(1, V // 2 + 1):
            Z[N - 1, V] = status(V, mx.fixed_number(V, N))
    fig, a = plt.subplots(figsize=(5.2, 3.0))
    a.imshow(Z, origin='lower', aspect='auto', extent=(-0.5, top + 0.5, 0.5, top // 2 + 0.5),
             cmap=matplotlib.colors.ListedColormap([RED, ORANGE, GREEN]), vmin=0, vmax=2)
    a.set_xlim(3.5, top + 0.5)
    a.plot([4, top], [0.339596 * 4, 0.339596 * top], color='black', lw=1.2)
    a.set_xlabel('modes $V$')
    a.set_ylabel('particles $N$')
    a.set_title('red: not holographic, orange: holographic, green: also a mixture', fontsize=9)
    save(fig, 'fixed_weights')


@figure
def fixed_mmi():
    fig, a = plt.subplots(figsize=(5, 2.8))
    for V, col in ((8, ORANGE), (12, GREEN), (20, BLUE)):
        vals = []
        for N in range(1, V // 2 + 1):
            s = mx.fixed_number(V, N)
            vals.append(float(min(cut(V, x, y, z)(s) for x in range(1, V) for y in range(x, V - x)
                                  for z in range(y, V - x - y) if x + y + z < V - 0)))
        a.plot([N / V for N in range(1, V // 2 + 1)], vals, 'o-', ms=3, color=col, label='$V=%d$' % V)
    a.axhline(0, color='black', lw=0.6)
    a.set_xlabel('filling $N/V$')
    a.set_ylabel('smallest $-I_3$')
    a.legend()
    save(fig, 'fixed_mmi')


@figure
def mmi_sizes():
    fig, a = plt.subplots(figsize=(5, 2.8))
    Vs = list(range(8, 49, 4))
    for name, g, col, marker in (('Haar, $q=2$', lambda V: mx.page(V, 2), BLUE, 'o'),
                                 ('stabilizer, $p=2$', lambda V: mx.stabilizer(V, 2), GREEN, 's'),
                                 ('fermionic Gaussian', mx.gaussian, ORANGE, '^')):
        Ws = Vs if 'stabil' not in name else [V for V in Vs if V <= 40]
        vals = []
        for V in Ws:
            s = mx.curve(V, g(V))
            unit = D(2).ln() if 'stabil' not in name else D(1)
            vals.append(float(cut(V, V // 4, V // 4, V // 4)(s) / unit))
        assert min(vals) > 0
        a.plot(Ws, vals, marker + '-', ms=3, color=col, label=name)
    a.set_xlabel('$V$; three regions of $V/4$ sites each')
    a.set_ylabel(r'$-I_3/\ln 2$')
    a.legend()
    save(fig, 'mmi_sizes')


def haar_entropies(V, rng, samples, regions):
    """sampled entropies (in units of ln 2) of the listed regions of V qubits"""
    out = np.zeros((samples, len(regions)))
    for t in range(samples):
        psi = rng.standard_normal(2 ** V) + 1j * rng.standard_normal(2 ** V)
        psi = (psi / np.linalg.norm(psi)).reshape([2] * V)
        for r, A in enumerate(regions):
            rest = [i for i in range(V) if i not in A]
            mat = psi.transpose(list(A) + rest).reshape(2 ** len(A), -1)
            sv = np.linalg.svd(mat, compute_uv=False) ** 2
            sv = sv[sv > 1e-15]
            out[t, r] = -np.sum(sv * np.log2(sv))
    return out


@figure
def samples():
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for a, V, k, n in ((ax[0], 4, 1, 40000), (ax[1], 8, 2, 4000)):
        blocks = [tuple(range(i * k, (i + 1) * k)) for i in range(3)]
        regions = blocks + [blocks[0] + blocks[1], blocks[0] + blocks[2], blocks[1] + blocks[2],
                            blocks[0] + blocks[1] + blocks[2]]
        E = haar_entropies(V, rng, n, regions)
        x = E[:, 3] + E[:, 4] + E[:, 5] - E[:, 0] - E[:, 1] - E[:, 2] - E[:, 6]
        exact = float(cut(V, k, k, k)(qs(V, 2)))
        a.hist(x, 60, color=BLUE, alpha=0.7)
        a.axvline(0, color='black', lw=0.8)
        a.axvline(exact, color=RED, label='exact average')
        a.axvline(x.mean(), color=ORANGE, ls=':', label='sample mean')
        a.set_title('$V=%d$, blocks of %d: %.1f%% below zero' % (V, k, 100 * np.mean(x < 0)), fontsize=9)
        a.set_xlabel(r'$-I_3/\ln 2$ of one state')
        print('samples V=%d: mean %.4f exact %.4f negative %.4f' % (V, x.mean(), exact, np.mean(x < 0)))
    ax[0].legend()
    save(fig, 'samples')


def permuted_margins(row, sizes, s):
    """smallest value of one facet over all relabellings of the five regions and the purifier"""
    keys = [frozenset(c) for r in range(1, 6) for c in itertools.combinations(range(5), r)]
    terms = [(c, keys[i]) for i, c in enumerate(row) if c]
    best = None
    for perm in itertools.permutations(range(6)):
        val = D(0)
        for c, K in terms:
            total = sum(sizes[perm[i]] for i in K)
            val += c * s[total]
        best = val if best is None or val < best else best
    return best


@figure
def facets():
    path = os.environ.get('HEC_N5', os.path.join(HERE, '..', 'data', 'n5_facets.json'))
    rows = json.load(open(path))
    fig, a = plt.subplots(figsize=(6.6, 2.8))
    for (sizes, col, label, marker) in (((2, 2, 2, 2, 2, 2), BLUE, 'six parties of 2 qubits', 'o'),
                                        ((1, 1, 2, 2, 3, 3), ORANGE, 'sizes 1,1,2,2,3,3', '^')):
        V = sum(sizes)
        s = qs(V, 2)
        vals = [float(permuted_margins(row, sizes, s)) for row in rows]
        assert min(vals) > -1e-40, min(vals)
        a.semilogy(range(1, len(rows) + 1), vals, marker, ms=4, color=col, label=label)
    a.set_xlabel('class of five-region facet')
    a.set_ylabel(r'smallest value$/\ln 2$')
    a.legend()
    save(fig, 'facets')


if __name__ == '__main__':
    for name in sys.argv[1:] or list(FIGS):
        FIGS[name]()
        print('figure', name, flush=True)
    print(len(FIGS), 'figures defined')
