"""Single-file version of the reproduction package (for Google Colab or any Python 3.9+).

Paper: "Iterated Tikhonov regularization for a sideways time-fractional transport problem in a
two-layer medium with certified bands, depth-dependent saturation and the memory exponent"
by D. T. Truong, N. M. Tam, T. N. V. Ke, C. Le Quoc and T. N. Luan.

Usage in Colab (see notebooks/colab.ipynb):
    !git clone https://github.com/trannhatluanphuyen/iterated-tikhonov-two-layer-sideways
    %cd iterated-tikhonov-two-layer-sideways
    !python notebooks/colab_single_file.py --mode quick      # or --mode full

This file contains the code of src/p7num.py, src/make_bands.py, src/make_figs.py and
src/make_tables.py; it reads data/*.json of the repository and writes figures/ and results/.
"""
import argparse, json, sys, time
from pathlib import Path
_ap = argparse.ArgumentParser()
_ap.add_argument('--mode', choices=('quick', 'full'), default='quick')
_ap.add_argument('--repo', default=str(Path(__file__).resolve().parent.parent))
_ARGS, _ = _ap.parse_known_args()
REPO = _ARGS.repo

# ============================================================== src/p7num.py
"""Numerical kernel for the figures of the paper (relative paths only).

Model: two-layer time-fractional advection-dispersion column, Laplace variable s, w = s^nu.
zeta2 = (sqrt(U2^2+4K2 w)-U2)/(2K2), vs = sqrt(U1^2+4K1 w)/(2K1),
Y = (U1/(2K1)+phi*zeta2)/vs, r = (1-Y)/(1+Y).
Phi(x,s): record -> depth x; Psi = Phi(x,s)/Phi(0,s): inlet -> depth x.
All moduli are kept in logarithmic form.
"""
import numpy as np
from math import gamma

PARAMS = {
    'B': dict(K1=0.6, U1=0.9, K2=0.25, U2=1.4, H=0.45, L=1.0, phi=0.55),   # main set
    'A': dict(K1=0.6, U1=1.4, K2=1.0, U2=0.8, H=0.7, L=1.5, phi=1.8),     # second set
}


class Column:
    def __init__(self, nu, K1, U1, K2, U2, H, L, phi):
        self.nu, self.K1, self.U1, self.K2, self.U2 = nu, K1, U1, K2, U2
        self.H, self.L, self.phi = H, L, phi
        self.c = np.cos(nu*np.pi/4)
        self.Sigma = H/np.sqrt(K1) + (L-H)/np.sqrt(K2)
        self.S0 = self.c*self.Sigma
        z = U1*H/K1
        self.tau = H/U1 + (L-H)/U2 + (phi*U1/U2-1.0)*(K1/U1**2)*(1-np.exp(-z))
        self.tstar = (L/U2)**(1.0/nu)

    def Sig(self, x):
        return max(self.H-x, 0.0)/np.sqrt(self.K1) + (self.L-max(x, self.H))/np.sqrt(self.K2)

    def vartheta(self, x):
        return 1.0-self.Sig(x)/self.Sigma

    def parts(self, s):
        s = np.asarray(s, dtype=complex)
        w = np.exp(self.nu*np.log(s))
        q2 = np.sqrt(self.U2**2+4*self.K2*w)
        zeta2 = 2*w/(q2+self.U2)
        vs = np.sqrt(self.U1**2+4*self.K1*w)/(2*self.K1)
        Y = (self.U1/(2*self.K1)+self.phi*zeta2)/vs
        return w, zeta2, vs, Y, (1-Y)/(1+Y)

    def logPhi(self, x, s):
        w, zeta2, vs, Y, r = self.parts(s)
        if x >= self.H:
            return (self.L-x)*zeta2
        d = self.H-x
        return (self.U1*(x-self.H)/(2*self.K1)+(self.L-self.H)*zeta2+vs*d
                + np.log((1+Y)/2)+np.log(1+r*np.exp(-2*vs*d)))

    def dlog(self, x, s, left=False):
        """d_x Phi/Phi; at x = H the one-sided value from layer 1 if left=True"""
        w, zeta2, vs, Y, r = self.parts(s)
        if left and abs(x-self.H) < 1e-14:
            return -self.phi*zeta2
        if x >= self.H:
            return -zeta2
        e = r*np.exp(-2*vs*(self.H-x))
        return self.U1/(2*self.K1)-vs*(1-e)/(1+e)

    def Ahat(self, s):
        return np.exp(-self.logPhi(0.0, s))


def ray_inverse(Fhat, t, psi, n=4000):
    """f(t) = (1/pi) Im int_0^inf exp(rho e^{i psi} t) Fhat(rho e^{i psi}) e^{i psi} d rho
    (two rays arg s = +-psi, psi in (pi/2, pi); real f); quadrature in log(rho)."""
    e = np.exp(1j*psi)
    out = np.empty(len(t))
    for i, ti in enumerate(t):
        lr = np.linspace(np.log(1e-12/ti), np.log(80.0/(ti*abs(np.cos(psi)))), n)
        rho = np.exp(lr)
        s = rho*e
        g = np.exp(s*ti)*Fhat(s)*e*rho
        out[i] = np.trapezoid(g.imag, lr)/np.pi
    return out


# ---------------------------------------------------------------- filters, log form
def l1mq_order(llam, la, m):
    return -m*np.logaddexp(0.0, llam-la)


def l1mq_exp(llam, lat):
    return -np.exp(llam-lat)


def l1mq_cut(llam, la):
    return np.where(llam >= la, -np.inf, 0.0)


def _lse(a):
    mx = np.max(a)
    if not np.isfinite(mx):
        return -np.inf
    return mx+np.log(np.sum(np.exp(a-mx)))


class Band:
    """data-free band (2 pi)^(-1/2)[eta ||q Phi(x)|| + M ||(1-q) Psi(x)/w||] on s = iy,
    quadrature in u = |y|^(nu/2); prior ('sob', a) or ('gev', b, beta)."""
    def __init__(self, col, x, prior, flux=False, left=False, umax=200.0, n=20001):
        u = np.linspace(0.0, umax, n)[1:]
        y = u**(2/col.nu)
        s = 1j*y
        l0 = col.logPhi(0.0, s)
        lx = col.logPhi(x, s)
        self.llam = -2*l0.real
        self.lPhi = lx.real
        self.lPsi = (lx-l0).real
        if flux:
            ld = np.log(np.abs(col.dlog(x, s, left)))
            self.lPhi = self.lPhi+ld
            self.lPsi = self.lPsi+ld
        if prior[0] == 'sob':
            self.lw = 0.5*prior[1]*np.log1p(y**2)
        else:
            self.lw = prior[1]*y**prior[2]
        du = np.gradient(u)
        self.lwt = np.log(2*(2/col.nu)*u**(2/col.nu-1)*du)

    def parts(self, l1mq, eta, M):
        with np.errstate(divide='ignore', invalid='ignore'):
            lq = np.log(-np.expm1(l1mq))
            tiny = l1mq > -1e-8
            lq = np.where(tiny, np.log(np.maximum(-l1mq, 1e-320)), lq)
        c = -0.5*np.log(2*np.pi)
        ln_ = c+np.log(eta)+0.5*_lse(2*lq+2*self.lPhi+self.lwt)
        lb_ = c+np.log(M)+0.5*_lse(2*l1mq+2*self.lPsi-2*self.lw+self.lwt)
        return np.exp(ln_), np.exp(lb_)

    def B(self, l1mq, eta, M):
        a, b = self.parts(l1mq, eta, M)
        return a+b

    def best_order(self, m, eta, M, lo=-60.0, hi=5.0):
        return golden(lambda la: self.B(l1mq_order(self.llam, la, m), eta, M), lo, hi)


def golden(f, a, b, ngrid=120, iters=70):
    xs = np.linspace(a, b, ngrid)
    v = np.array([f(t) for t in xs])
    i = int(np.argmin(v))
    lo, hi = xs[max(i-1, 0)], xs[min(i+1, ngrid-1)]
    g = (np.sqrt(5)-1)/2
    c, d = hi-g*(hi-lo), lo+g*(hi-lo)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi-g*(hi-lo)
            fc = f(c)
        else:
            lo, c, fc = c, d, fd
            d = lo+g*(hi-lo)
            fd = f(d)
    t = 0.5*(lo+hi)
    return f(t), t


# ---------------------------------------------------------------- explicit noisy record
REC = {0.4: dict(c1=0.8, t0=0.6, t1=1.5, c2=0.5, t2=1.2),
       0.8: dict(c1=0.8, t0=0.5, t1=1.2, c2=0.5, t2=1.0)}


def record_hat(s, nu):
    P = REC[nu]
    s = np.asarray(s, complex)
    return (P['c1']*(1+P['t0']*s)**(-3)/(1+np.exp(nu*np.log(P['t1']*s+0j)))
            + P['c2']*(1+P['t2']*s)**(-4))


def _Ls(s, w, ph, c):
    return (w*np.cos(ph)+(s+c)*np.sin(ph))/((s+c)**2+w**2)


def noise_hat(s):
    c = 1/25
    return _Ls(s, 3.1, 0, c)+0.5*_Ls(s, 7.7, 0.4, c)+0.3*_Ls(s, 13.9, 0, c)


def tail_coef(nu):
    P = REC[nu]
    return P['c1']*P['t1']**nu*nu/gamma(1-nu)


class DFT:
    """grid t_n = n dt (wrapped), y_k = 2 pi k/(N dt)"""
    def __init__(self, N, dt):
        self.N, self.dt = N, dt
        self.y = 2*np.pi*np.arange(N//2+1)/(N*dt)
        self.y[0] = 1e-14
        self.dy = 2*np.pi/(N*dt)
        n = np.arange(N)
        self.t = np.where(n < N//2, n, n-N)*dt
        self.wk = np.full(N//2+1, 2.0)
        self.wk[0] = 1.0
        self.wk[-1] = 1.0

    def inv(self, X):
        return np.fft.irfft(X, n=self.N)/self.dt

    def norm(self, X):
        return np.sqrt(self.dy/(2*np.pi)*np.sum(self.wk*np.abs(X)**2))


# ============================================================== src/make_figs.py
"""All figures of the paper (Figs. 1-11).

Usage (from any directory):
    python src/make_figs.py                  # all figures
    python src/make_figs.py tails bands      # selected figures
    python src/make_figs.py --bands data     # use data/bands_ex.json even if results/bands_ex.json exists

Inputs : data/*.json (numerical results used in the paper) and, for Figs. 5-6, results/bands_ex.json
         when it has been regenerated by src/make_bands.py (otherwise data/bands_ex.json).
Outputs: figures/<name>.pdf (vector, TrueType fonts embedded), figures/<name>.png (600 dpi),
         figures/<name>.eps (vector; translucent fills and the 3D panels of Fig. 6 rasterised at 300 dpi), and the derived
         tables results/tails_ray.json (Table 2) and results/family_normalised.json.

Only the graphical style differs from the figures of the submitted manuscript: colour-blind-safe
Okabe-Ito colours, marker and line-style coding that survives greyscale printing, black text, STIX
fonts embedded as TrueType (no Type 3 fonts).  All numbers, grids and frame sizes are unchanged.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, LightSource
from matplotlib.ticker import NullFormatter
import matplotlib.patheffects as pe
from scipy.optimize import brentq


ROOT = Path(REPO)
DATA = ROOT / 'data'
RES = ROOT / 'results'
FIG = ROOT / 'figures'
BANDS_SRC = None  # 'data' or 'results'; None = results if present, else data

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': True,
    'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 6.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.6, 'lines.linewidth': 1.1,
    'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.4, 'grid.color': '#808080',
    'text.color': 'black', 'axes.labelcolor': 'black', 'axes.edgecolor': 'black',
    'xtick.color': 'black', 'ytick.color': 'black', 'legend.labelcolor': 'black',
    'savefig.dpi': 600, 'pdf.compression': 9,
})

# Okabe-Ito palette (Okabe & Ito, 2008)
OI = dict(black='#000000', orange='#E69F00', sky='#56B4E9', green='#009E73',
          yellow='#F0E442', blue='#0072B2', verm='#D55E00', purple='#CC79A7')
NUS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# memory exponent -> (colour, marker); the pair nu = 0.4 / 0.8 used in Figs. 5, 7, 11 is
# dark blue / orange, i.e. well separated also in greyscale.
NU_COL = {0.2: OI['black'], 0.3: OI['verm'], 0.4: OI['blue'], 0.5: OI['green'],
          0.6: OI['purple'], 0.7: OI['sky'], 0.8: OI['orange'], 0.9: OI['yellow']}
NU_MK = {0.2: 'o', 0.3: 's', 0.4: '^', 0.5: 'D', 0.6: 'v', 0.7: '<', 0.8: '>', 0.9: 'p'}
W = 5.0


def col_nu(nu):
    return NU_COL[round(float(nu), 1)]


def mk_nu(nu):
    return NU_MK[round(float(nu), 1)]


def mkw(nu, ms=2.6):
    """marker keywords for a nu-coded curve (thin black marker edge keeps yellow visible)"""
    return dict(marker=mk_nu(nu), ms=ms, mec='k', mew=0.3, mfc=col_nu(nu))


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / ('%s.pdf' % name), bbox_inches='tight')
    fig.savefig(FIG / ('%s.png' % name), bbox_inches='tight', dpi=600)
    # PostScript has no transparency: rasterise translucent artists for the EPS copy only
    for a in fig.findobj():
        try:
            al = a.get_alpha()
        except Exception:
            continue
        if al is not None and al < 1 and hasattr(a, 'set_rasterized'):
            a.set_rasterized(True)
    for ax in fig.axes:  # 3D axes: rasterise the whole panel (surfaces are translucent)
        if getattr(ax, 'name', '') == '3d':
            ax.set_rasterized(True)
    # 300 dpi for the rasterised parts keeps the uncompressed EPS files small
    fig.savefig(FIG / ('%s.eps' % name), bbox_inches='tight', dpi=300)
    plt.close(fig)


def load(n):
    if n == 'bands_ex':
        src = BANDS_SRC or ('results' if (RES / 'bands_ex.json').exists() else 'data')
        p = (RES if src == 'results' else DATA) / 'bands_ex.json'
        print('  bands_ex from', p.relative_to(ROOT), flush=True)
        return json.load(open(p))
    return json.load(open(DATA / ('%s.json' % n)))


def dump(obj, n):
    RES.mkdir(exist_ok=True)
    json.dump(obj, open(RES / ('%s.json' % n), 'w'), indent=1)


# ------------------------------------------------------------------ 1. scheme
def fig_scheme():
    P = PARAMS['B']
    fig, ax = plt.subplots(figsize=(W, 1.7))
    ax.set_xlim(-0.12, 1.32)
    ax.set_ylim(-0.42, 0.62)
    ax.axis('off')
    ax.add_patch(plt.Rectangle((0, 0), P['H'], 0.4, facecolor=OI['sky'], alpha=0.35, lw=0))
    ax.add_patch(plt.Rectangle((P['H'], 0), 1.25-P['H'], 0.4, facecolor=OI['orange'], alpha=0.30, lw=0,
                               hatch='////', edgecolor=(0.9, 0.62, 0.0, 0.45)))
    ax.plot([P['H'], P['H']], [-0.05, 0.45], 'k', lw=1.2)
    ax.plot([P['L'], P['L']], [0, 0.4], color=OI['verm'], lw=2.5)
    ax.annotate('', xy=(0.0, 0.2), xytext=(-0.11, 0.2), arrowprops=dict(arrowstyle='->', lw=1))
    ax.text(0.225, 0.29, 'layer 1: $K_1,U_1,\\phi_1$', ha='center', fontsize=7)
    ax.text(0.73, 0.29, 'layer 2: $K_2,U_2,\\phi_2$', ha='center', fontsize=7)
    ax.text(0.225, 0.08, '$\\partial_t^\\nu C+U_1\\partial_xC=K_1\\partial_x^2C$', ha='center', fontsize=6.5)
    ax.text(0.75, 0.08, '$\\partial_t^\\nu C+U_2\\partial_xC=K_2\\partial_x^2C$', ha='center', fontsize=6.5)
    ax.text(0.0, 0.5, 'unknown: $F(t)=C(0,t)$, $\\partial_xC(0,t)$', fontsize=7)
    ax.text(P['L']-0.02, 0.5, 'sensor $x=L$: $G^\\eta(t)$', fontsize=7)
    ax.text(P['H'], -0.17, '$x=H$: $C$ continuous, $\\phi_1\\partial_xC(H^-)=\\phi_2\\partial_xC(H^+)$', ha='center', fontsize=6.5)
    ax.text(1.27, 0.2, '$x\\to\\infty$', fontsize=7, va='center')
    ax.text(0.0, -0.36, 'zero initial state; $C$ bounded as $x\\to\\infty$', fontsize=6.5)
    save(fig, 'fig_scheme')


# ------------------------------------------------------------------ 2. tails (ray contour) + Table 2
def fig_tails():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True)
    tab = {}
    for ax, name in zip(axs, ('B', 'A')):
        tab[name] = {}
        for nu in NUS:
            c = Column(nu, **PARAMS[name])
            psi = 0.5*(np.pi/2+min(np.pi, np.pi/(2*nu)))
            ts = c.tstar*np.logspace(-1, 8, 70)
            h = ray_inverse(c.Ahat, ts, psi)
            asy = c.tau*nu*ts**(-1-nu)/gamma(1-nu)
            ax.loglog(ts/c.tstar, c.tstar*np.abs(h), color=col_nu(nu), label=r'$\nu=%.1f$' % nu,
                      markevery=(NUS.index(nu), 9), **mkw(nu))
            ax.loglog(ts/c.tstar, c.tstar*asy, '--', color=col_nu(nu), lw=0.6)
            tt = c.tstar*np.array([1e2, 1e4, 1e6, 1e8])
            hh = ray_inverse(c.Ahat, tt, psi, n=8000)
            aa = c.tau*nu*tt**(-1-nu)/gamma(1-nu)
            tab[name][str(nu)] = dict(ratio=(hh/aa).tolist(), scaled_rem=((hh-aa)*tt**(1+2*nu)).tolist())
        ax.set_ylim(1e-14, 10)
        ax.set_xlabel('$t/t_*$')
        ax.set_title('main set' if name == 'B' else 'second set', fontsize=7.5)
    axs[0].set_ylabel('$t_*\\,|h(t)|$')
    axs[1].legend(ncol=2, frameon=False, fontsize=5.8, loc='upper right')
    fig.tight_layout(pad=0.3)
    save(fig, 'fig_tails')
    dump(tab, 'tails_ray')


# ------------------------------------------------------------------ 3. two regimes
def fig_regimes():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.2))
    for nu in NUS:
        c = Column(nu, **PARAMS['B'])
        y = np.logspace(-6, 8, 2500)
        A = np.abs(c.Ahat(1j*y))
        me = (60*NUS.index(nu), 480)
        axs[0].loglog(y, A, color=col_nu(nu), label=r'$\nu=%.1f$' % nu, markevery=me, **mkw(nu))
        m = y < 1e-1
        axs[0].loglog(y[m], np.abs(1-c.tau*(1j*y[m])**nu), ':', color='k', lw=0.8, zorder=5)
        axs[1].semilogx(y, np.abs(c.parts(1j*y)[4]), color=col_nu(nu), markevery=me, **mkw(nu))
    axs[0].set_ylim(1e-14, 3)
    axs[0].set_xlabel('$|y|$')
    axs[0].set_ylabel('$|\\mathcal{A}(iy)|$')
    axs[0].legend(ncol=2, frameon=False, fontsize=5.5, loc='lower left')
    axs[1].set_xlabel('$|y|$')
    axs[1].set_ylabel('$|r(iy)|$')
    axs[1].set_ylim(0, 0.25)
    fig.tight_layout(pad=0.3)
    save(fig, 'fig_regimes')


# ------------------------------------------------------------------ 4. resolution
def fig_resolution():
    d = load('resolution')
    a = 1.25
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.2))
    for k, v in d.items():
        nu = float(k)
        e = np.array(v['ell'])
        t = np.array(v['t_eta'])
        axs[0].loglog(e, t/v['tstar'], ls='none', label=r'$\nu=%.1f$' % nu, **mkw(nu, 2.4))
        axs[0].loglog(e, np.array(v['pred_logcorrected'])/v['tstar'], '-', lw=0.6, color=col_nu(nu))
        ue = np.array([brentq(lambda u: v['S0']*u+(2*a/nu)*np.log(u)-l, 1e-3, 1e4) for l in e])
        axs[1].plot(-2*np.log(ue), nu*np.log(t), ls='none', **mkw(nu, 2.4))
    z = np.linspace(-8.5, 0, 10)
    axs[1].plot(z, z, 'k--', lw=0.7)
    axs[0].set_xlabel('$\\ell=\\ln(M/\\eta)$')
    axs[0].set_ylabel('$t_\\eta/t_*$')
    axs[0].legend(ncol=2, frameon=False, fontsize=5.5)
    axs[0].xaxis.set_minor_formatter(NullFormatter())
    axs[0].set_xticks([10, 20, 50, 90])
    axs[0].set_xticklabels(['10', '20', '50', '90'])
    axs[1].set_xlabel('$-2\\ln u_\\eta$')
    axs[1].set_ylabel('$\\nu\\ln t_\\eta$')
    fig.tight_layout(pad=0.3)
    save(fig, 'fig_resolution')


# ------------------------------------------------------------------ 5. bands (2D) and 6. bands (3D)
def fig_bands():
    d = load('bands_ex')
    deps = ['0.0', '0.2', '0.45', '0.7']
    labs = ['$x=0$', '$x=0.2$', '$x=H^-$', '$x=0.7$']
    LS = {'0.4': '-', '0.8': '--'}
    fig, axs = plt.subplots(2, 4, figsize=(W, 3.0), sharex=True)
    for nu in ('0.4', '0.8'):
        r = d[nu]
        t = np.array(r['t'])
        cl = col_nu(nu)
        for j, (x, lb) in enumerate(zip(deps, labs)):
            for i, q in enumerate(('conc', 'flux')):
                e = r['depth'][x][q]
                C = np.array(e['C'])
                ax = axs[i, j]
                ax.plot(t, C, color=cl, lw=0.9, ls=LS[nu], label=r'$\nu=%s$' % nu)
                ax.fill_between(t, C-e['band'], C+e['band'], color=cl, alpha=0.22, lw=0)
                ax.plot(t, C-e['band'], color=cl, lw=0.35, ls=LS[nu])
                ax.plot(t, C+e['band'], color=cl, lw=0.35, ls=LS[nu])
                ax.set_xlim(0, 12)
                if i == 0:
                    ax.set_title(lb, fontsize=7)
    axs[0, 0].set_ylabel('concentration')
    axs[1, 0].set_ylabel('flux')
    for ax in axs[1]:
        ax.set_xlabel('$t$')
    axs[0, 3].legend(frameon=False, fontsize=5.8)
    fig.tight_layout(pad=0.3)
    save(fig, 'fig_bands')


def fig_bands3d():
    d = load('bands_ex')['0.4']
    t = np.array(d['t'])
    sel = t <= 10
    t = t[sel][::4]
    xs = sorted(d['depth'].keys(), key=float)
    X, T = np.meshgrid([float(x) for x in xs], t, indexing='ij')
    fig = plt.figure(figsize=(W, 2.6))
    ls = LightSource(azdeg=315, altdeg=45)
    cmap = LinearSegmentedColormap.from_list('oi_blue', ['#FFFFFF', OI['sky'], OI['blue']])
    for k, q in enumerate(('conc', 'flux')):
        C = np.array([np.array(d['depth'][x][q]['C'])[sel][::4] for x in xs])
        B = np.array([d['depth'][x][q]['band'] for x in xs])[:, None]*np.ones_like(C)
        ax = fig.add_subplot(1, 2, k+1, projection='3d')
        ax.plot_surface(X, T, C, cmap=cmap, linewidth=0, antialiased=True, alpha=0.95,
                        vmin=C.min()-0.35*(C.max()-C.min()), vmax=C.max())
        ax.plot_surface(X, T, C+B, color='#9E9E9E', alpha=0.18, linewidth=0)
        ax.plot_surface(X, T, C-B, color='#9E9E9E', alpha=0.18, linewidth=0)
        ax.set_xlabel('$x$', labelpad=-6)
        ax.set_ylabel('$t$', labelpad=-6)
        ax.tick_params(pad=-3, labelsize=5.5)
        ax.set_title('concentration' if q == 'conc' else 'flux', fontsize=7)
        ax.view_init(24, -60)
    fig.tight_layout(pad=0.2)
    save(fig, 'fig_bands3d')


# ------------------------------------------------------------------ 7. saturation
def fig_saturation():
    d = load('saturation')
    ells = np.array([40, 60, 90, 135, 200, 300, 450, 650])
    lm = np.sqrt(ells[1:]*ells[:-1])
    mk = {'1': 'o', '2': 's', '3': '^'}
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.95))
    for ip, x in enumerate(('0.0', '0.5')):
        ax = axs[ip]
        for nu in ('0.4', '0.8'):
            for m in ('1', '2', '3'):
                lb = np.log(d[nu][x]['m'][m]['B'])
                sl = -np.diff(lb)/np.diff(ells)
                ax.semilogx(lm, sl, marker=mk[m], ms=2.4, color=col_nu(nu), mec='k', mew=0.3,
                            mfc=col_nu(nu) if nu == '0.4' else 'white', lw=0.7,
                            ls='-' if nu == '0.4' else '--', label='$m=%s$' % m if nu == '0.4' else None)
        th = d['0.4'][x]['theta']
        mu = 1.75
        ax.axhline((2*mu+th)/(2*mu+1), color='k', lw=0.9, ls=(0, (1, 1.2)))
        ax.axhline(2/(3-th), color='#555555', lw=0.9, ls=(0, (1, 2.5)))
        ax.set_xlabel('$\\ell$')
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([50, 100, 200, 400])
        ax.set_xticklabels(['50', '100', '200', '400'])
        ax.set_title('$x=%s$' % x, fontsize=7)
    axs[0].set_ylabel('local $\\eta$-exponent')
    h = [Line2D([], [], color='k', ls='none', marker=mk[m], ms=2.4, mfc='#BBBBBB', mec='k', mew=0.3,
                label='$m=%s$' % m) for m in ('1', '2', '3')]
    axs[0].legend(handles=h, frameon=False, fontsize=5.5, loc='center right')
    c = Column(0.5, **PARAMS['B'])
    xx = np.linspace(0, 0.999, 600)
    for mu, ls, off in zip((0.25, 0.75, 1.75), ('-', '--', '-.'), (0, 0.03, -0.03)):
        ms = np.array([np.floor(mu+c.vartheta(x)/2)+1 for x in xx])+off
        axs[2].step(xx, ms, ls, where='post', color='k', lw=0.8, label='$\\mu=%.2f$' % mu)
    axs[2].axvline(PARAMS['B']['H'], color='#666666', lw=0.5, ls=':')
    axs[2].set_xlabel('$x$')
    axs[2].set_ylabel('$m^*(x)$')
    axs[2].set_yticks([1, 2, 3])
    axs[2].set_ylim(0.5, 3.6)
    axs[2].legend(frameon=False, fontsize=5.5, loc='upper left')
    fig.tight_layout(pad=0.3)
    save(fig, 'fig_saturation')


# ------------------------------------------------------------------ 8. phase diagram
def fig_phase():
    d = load('phase')
    nus = np.array(d['nus'])
    bet = np.array(d['betas'])
    # sequential map built from Okabe-Ito colours; luminance decreases monotonically (greyscale-safe)
    cmap = LinearSegmentedColormap.from_list('oi_seq', ['#FFFFFF', OI['yellow'], OI['orange'], OI['verm']])
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True)
    G1 = np.array(d['log10_B1_over_Binf'])
    halo = [pe.withStroke(linewidth=1.6, foreground='white')]
    for ax, key, tl in zip(axs, ('log10_B1_over_Binf', 'log10_B3_over_Binf'), ('$m=1$', '$m=3$')):
        G = np.array(d[key])
        pc = ax.pcolormesh(nus, bet, G, cmap=cmap, shading='nearest', vmin=0, vmax=G1.max())
        ax.plot(nus, nus/2, 'k--', lw=1, path_effects=halo)
        cs = ax.contour(nus, bet, G, levels=[np.log10(1.1), np.log10(2), 1], colors='k', linewidths=0.5)
        lab = ax.clabel(cs, fmt={np.log10(1.1): '1.1', np.log10(2): '2', 1: '10'}, fontsize=5.5)
        for tx in lab:
            tx.set_path_effects(halo)
        ax.set_xlabel('$\\nu$')
        ax.set_title(tl, fontsize=7.5)
        ax.grid(False)
    axs[0].set_ylabel('$\\beta$')
    fig.colorbar(pc, ax=axs, shrink=0.9, pad=0.02)
    save(fig, 'fig_phase')


# ------------------------------------------------------------------ 9. effective order and filter comparison
def fig_meff():
    d = load('meff')
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.3))
    ax = axs[0]
    for k, v in d['meff'].items():
        nu = float(k)
        e = np.array(v['ell'])
        m = np.array(v['m_eps'])
        ax.loglog(e, m, '-', color=col_nu(nu), label=r'$\nu=%.1f$' % nu, **mkw(nu, 2.6))
        if nu < 0.8:
            ax.loglog(e[2:], m[-1]*(e[2:]/e[-1])**(1-nu), ':', color=col_nu(nu), lw=0.7)
    ax.set_xlabel('$\\ell$')
    ax.set_ylabel('$m_{0.1}$')
    ax.legend(frameon=False, fontsize=5.8, loc='upper left')
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([5, 20, 80, 320])
    ax.set_xticklabels(['5', '20', '80', '320'])
    ax = axs[1]
    for k, v in d['filters'].items():
        c = col_nu(float(k))
        e = v['ell']
        ax.semilogx(e, v['cut'], '-.x', color=c, ms=2.8, mew=0.8)
        ax.semilogx(e, v['geo0.5'], '-v', color=c, ms=2.8, mec='k', mew=0.3)
        ax.semilogx(e, v['geo0.95'], ':D', color=c, ms=2.2, mec='k', mew=0.3)
        ax.semilogx(e, v['meps'], '-o', color=c, lw=0.5, ms=2.0, mec='k', mew=0.3)
    ax.set_yscale('log')
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.25, 0.5, 1, 2, 4])
    ax.set_yticklabels(['0.25', '0.5', '1', '2', '4'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([5, 10, 20, 40, 80])
    ax.set_xticklabels(['5', '10', '20', '40', '80'])
    h = [Line2D([], [], color='#555555', ls='-.', marker='x', ms=2.8, label='cut-off'),
         Line2D([], [], color='#555555', ls='-', marker='v', ms=2.8, label='geom. $\\kappa=0.5$'),
         Line2D([], [], color='#555555', ls=':', marker='D', ms=2.2, label='geom. $\\kappa=0.95$'),
         Line2D([], [], color='#555555', ls='-', marker='o', lw=0.5, ms=2.0, label='order $m_{0.1}$')]
    h += [Line2D([], [], color=col_nu(n), lw=1.5, label='$\\nu=%.1f$' % n) for n in (0.3, 0.5, 0.7)]
    ax.legend(handles=h, frameon=False, fontsize=5.2, ncol=2, loc='upper left')
    ax.set_xlabel('$\\ell$')
    ax.set_ylabel('$B^*/B^*_\\infty$')
    fig.tight_layout(pad=0.3)
    save(fig, 'fig_meff')


# ------------------------------------------------------------------ 10. iterated-Tikhonov family versus cut-off
def fig_family():
    d = load('f5b_scan')
    P = PARAMS['B']
    beta, b, x = 0.5, 1.0, 0.3
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.1))
    out = {}
    for k, v in d.items():
        nu = float(k)
        c = Column(nu, **P)
        th = c.vartheta(x)
        rr = 2*beta/nu
        rows = [r for r in v['rows'] if r[0] <= 320]
        e = np.array([r[0] for r in rows], float)
        ratio = np.array([r[3] for r in rows])
        U = np.array([brentq(lambda u: c.S0*u+b*u**rr-l, 1e-9, 1e3) for l in e])
        Z = b*rr*U**(rr-1)/(2*c.S0)
        norm = ratio/Z**((1-th)/2)
        out[k] = dict(ell=e.tolist(), ratio=ratio.tolist(), normalised=norm.tolist(),
                      gamma=(1-th)*(1-nu/(2*beta))/2)
        axs[0].loglog(e, ratio, '-', color=col_nu(nu), label=r'$\nu=%.1f$' % nu, **mkw(nu, 2.6))
        axs[1].semilogx(e, norm, '-', color=col_nu(nu), **mkw(nu, 2.6))
    for ax in axs:
        ax.set_xlabel('$\\ell$')
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([10, 40, 160])
        ax.set_xticklabels(['10', '40', '160'])
    axs[0].set_ylabel('$B^*_\\infty/B^*_{\\rm cut}$')
    axs[0].yaxis.set_minor_formatter(NullFormatter())
    axs[0].set_yticks([1, 2, 4])
    axs[0].set_yticklabels(['1', '2', '4'])
    axs[1].set_ylabel('$(B^*_\\infty/B^*_{\\rm cut})\\,Z(U_\\eta)^{-(1-\\vartheta)/2}$')
    axs[1].set_ylim(0, 2)
    axs[0].legend(frameon=False, fontsize=5.8)
    fig.tight_layout(pad=0.3)
    save(fig, 'fig_family')
    dump(out, 'family_normalised')


# ------------------------------------------------------------------ 11. balancing
def fig_balancing():
    d = load('balancing')
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.0))
    for ip, ex in enumerate((1, 2)):
        ax = axs[ip]
        for nu in (0.4, 0.8):
            rr = [r for r in d['eta_scan'] if r['ex'] == ex and r['nu'] == nu]
            e = [r['eta'] for r in rr]
            c = col_nu(nu)
            ax.loglog(e, [r['band_lep'] for r in rr], '-', color=c, lw=1.4)
            ax.loglog(e, [r['err_lep'] for r in rr], 'o-', color=c, ms=2.4, lw=0.8, mec='k', mew=0.3)
            ax.loglog(e, [r['err_dp'] for r in rr], 's--', color=c, ms=2.2, lw=0.6, mfc='white', mec=c, mew=0.6)
            ax.loglog(e, [r['err_oracle'] for r in rr], ':', color=c, lw=0.9)
        ax.set_xlabel('$\\eta$')
        ax.set_title('Example %d, $x=0.2$' % ex, fontsize=7)
    axs[0].set_ylabel('sup-norm error / band')
    h = [Line2D([], [], color='#555555', lw=1.4, label='band'),
         Line2D([], [], color='#555555', marker='o', ms=2.4, lw=0.8, label='balancing'),
         Line2D([], [], color='#555555', ls='--', marker='s', mfc='white', ms=2.2, lw=0.6, label='discrepancy'),
         Line2D([], [], color='#555555', ls=':', lw=0.9, label='realised minimum')]
    axs[1].legend(handles=h, frameon=False, fontsize=5.2, loc='lower right')
    ax = axs[2]
    for nu in (0.4, 0.8):
        rr = [r for r in d['depth'] if r['nu'] == nu]
        ax.semilogy([r['x'] for r in rr], [r['alpha_lep'] for r in rr], 'd-', ms=2.6, color=col_nu(nu),
                    mec='k', mew=0.3, label=r'$\nu=%.1f$' % nu)
    ax.axvline(PARAMS['B']['H'], color='#666666', lw=0.5, ls=':')
    ax.set_xlabel('$x$')
    ax.set_ylabel('selected $\\alpha$')
    ax.set_title('Example 2, $\\eta=10^{-4}$', fontsize=7)
    ax.legend(frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.3)
    save(fig, 'fig_balancing')



# ============================================================== src/make_tables.py
"""Tables 1-4 of the paper, printed in the rounding used in the manuscript.

Usage:  python src/make_tables.py [--bands data|results]
Inputs : data/constants.json (Table 1), results/tails_ray.json or data/tails_ray.json (Table 2),
         results/bands_ex.json or data/bands_ex.json (Table 3), data/meff.json (Table 4).
Output : results/tables.txt (also printed).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(REPO)
DATA, RES = ROOT / 'data', ROOT / 'results'


def pick(name, src=None):
    if src is None:
        src = 'results' if (RES / name).exists() else 'data'
    p = (RES if src == 'results' else DATA) / name
    return json.load(open(p)), p.relative_to(ROOT)


def sci(v):
    """manuscript style: 3 significant digits below 1000, else a.b x 10^k"""
    if v < 1000:
        return '%.3g' % v
    k = int(np.floor(np.log10(v)))
    m = v/10**k
    if round(m, 1) >= 10:
        m, k = m/10, k+1
    return '%.1f e%d' % (m, k)


def table1():
    d = json.load(open(DATA / 'constants.json'))['B']['nu']
    L = ['Table 1 (data/constants.json): nu, S0, r*, t*, y_eta(1e-2), y_eta(1e-4), y_eta(1e-8)']
    for nu in sorted((k for k in d if float(k) <= 0.9), key=float):  # rows of the paper
        v = d[nu]
        y = v['y_eta']
        L.append('%s  %.4f  %.4f  %.4f  %s  %s  %s' % (nu, v['S0'], v['rstar'], v['tstar'],
                                                       sci(y['0.01']), sci(y['0.0001']), sci(y['1e-08'])))
    return L


def table2(src=None):
    d, p = pick('tails_ray.json', src)
    L = ['Table 2 (%s): set, nu, h/h_as at t/t*=1e2,1e4,1e6,1e8, rem. 1e4, rem. 1e6' % p]
    for name, lab in (('B', 'main'), ('A', 'second')):
        for nu in ('0.3', '0.5', '0.8'):
            r = d[name][nu]
            L.append('%-6s %s  %s  %.3f  %.3f' % (lab, nu, '  '.join('%.4f' % x for x in r['ratio']),
                                                 r['scaled_rem'][1], r['scaled_rem'][2]))
    return L


def table3(src=None):
    d, p = pick('bands_ex.json', src)
    L = ['Table 3 (%s): x, then for nu=0.4 and nu=0.8: B sel, B opt, B\' sel, B\' opt' % p]
    L.append('M: nu=0.4 -> %.1f, nu=0.8 -> %.1f' % (d['0.4']['M'], d['0.8']['M']))
    for x in ('0.0', '0.2', '0.45', '0.6', '0.9'):
        row = []
        for nu in ('0.4', '0.8'):
            e = d[nu]['depth'][x]
            row += [e['conc']['band'], e['conc']['band_opt'], e['flux']['band'], e['flux']['band_opt']]
        L.append('%-5s ' % x + '  '.join('%.3f' % v for v in row))
    return L


def table4():
    d = json.load(open(DATA / 'meff.json'))['meff']
    L = ['Table 4 (data/meff.json): nu, m_0.1 for ell=5,...,320, fitted exponent (last four ell)']
    for nu in sorted(d, key=float):
        e = np.array(d[nu]['ell'], float)
        m = np.array(d[nu]['m_eps'], float)
        s = np.polyfit(np.log(e[-4:]), np.log(m[-4:]), 1)[0]
        L.append('%s  %s  %s' % (nu, ' '.join('%d' % v for v in m), '%.3f' % s if float(nu) < 0.8 else '--'))
    return L



# ============================================================== src/make_bands.py
def make_bands():
    OUT = Path(REPO) / 'results'
    OUT.mkdir(exist_ok=True)

    a, eta, kap, m = 1.25, 1e-3, 0.5, 3
    GRIDS = {0.4: (2**20, 1.2e-4), 0.8: (2**20, 2e-3)}
    TWIN = 40.0
    t0 = time.time()
    out = {}
    for nu in (0.4, 0.8):
        col = Column(nu, **PARAMS['B'])
        G = DFT(*GRIDS[nu])
        s = 1j*G.y
        l0 = col.logPhi(0.0, s)
        llam = -2*l0.real
        nh = noise_hat(s)
        nh = nh*0.8*eta/G.norm(nh)
        Ghn = record_hat(s, nu)+nh
        # smallest prior norm compatible with the data (Lagrange multiplier search)
        wv = (1+G.y**2)**(a/2)
        A = np.exp(-l0)
        lam = np.abs(A)**2

        def resid(lg):
            g = np.exp(lg)
            return G.norm(g*wv**2*Ghn/(lam+g*wv**2))
        lo, hi = -200.0, 50.0
        for _ in range(200):
            mid = 0.5*(lo+hi)
            if resid(mid) > eta:
                hi = mid
            else:
                lo = mid
        g = np.exp(lo)
        Mmin = G.norm(wv*np.conj(A)*Ghn/(lam+g*wv**2))
        M = float(np.ceil(1.5*Mmin*10)/10)
        win = (G.t >= 0) & (G.t <= TWIN)
        tw = G.t[win]
        order = np.argsort(tw)
        keep = order[::max(1, len(order)//700)]
        amin = max(20*m*np.exp(llam[-1]), 1e-4*eta**2)
        J = int(np.log(1/amin)/np.log(1/kap))+1
        las = np.log(amin)+np.log(1/kap)*np.arange(J)      # index 0 = noisiest
        rec = dict(M_min=float(Mmin), M=M, eta=eta, t=tw[keep].tolist(), tail=tail_coef(nu), depth={})
        depths = [round(v, 2) for v in np.linspace(0, 0.95, 20)]
        for x in depths:
            left = abs(x-col.H) < 1e-12
            lx = col.logPhi(x, s)
            Phx = np.exp(lx)
            D = col.dlog(x, s, left=left)
            dd = {}
            for qty, mult, flux in (('conc', Phx, False), ('flux', Phx*D, True)):
                Cs, N = [], []
                for la in las:
                    q = -np.expm1(l1mq_order(llam, la, m))
                    Cs.append(G.inv(q*mult*Ghn)[win].astype(np.float32))
                    N.append(eta*G.norm(q*mult))
                jbar = 0
                for j in range(J):
                    if all(np.max(np.abs(Cs[i]-Cs[j])) <= 4*N[i] for i in range(j)):
                        jbar = j
                    else:
                        break
                bd = Band(col, x, ('sob', a), flux=flux, left=left)
                Bsel = bd.B(l1mq_order(bd.llam, las[jbar], m), eta, M)
                Bopt = bd.best_order(m, eta, M)[0]
                dd[qty] = dict(alpha=float(np.exp(las[jbar])), band=float(Bsel), band_opt=float(Bopt),
                               D=float(np.max(np.array(N[1:])/np.array(N[:-1]))),
                               C=np.asarray(Cs[jbar])[order][::max(1, len(order)//700)].tolist())
            rec['depth'][str(x)] = dd
            print(nu, x, {k: (round(v['alpha'], 4), round(v['band'], 4), round(v['band_opt'], 4)) for k, v in dd.items()},
                  round(time.time()-t0), flush=True)
        out[str(nu)] = rec
        json.dump(out, open(OUT / 'bands_ex.json', 'w'))
    print('done', round(time.time()-t0))


if __name__ == '__main__':
    t0 = time.time()
    if _ARGS.mode == 'full':
        make_bands()
        BANDS_SRC = 'results'
    else:
        BANDS_SRC = 'data'
    for n in ['scheme', 'tails', 'regimes', 'resolution', 'bands', 'bands3d', 'saturation',
              'phase', 'meff', 'family', 'balancing']:
        globals()['fig_' + n]()
        print('done', n, flush=True)
    out = table1() + [''] + table2(None) + [''] + table3(BANDS_SRC) + [''] + table4()
    (Path(REPO) / 'results').mkdir(exist_ok=True)
    (Path(REPO) / 'results' / 'tables.txt').write_text('\n'.join(out) + '\n')
    print('\n'.join(out))
    print('total %.0f s' % (time.time() - t0))
