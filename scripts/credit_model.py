"""Credit portfolio loss model and Fourier inversions (COS / FFT).

This is the reference implementation behind every number printed in the paper:
run ``python3 scripts/gen_tables.py`` to regenerate Tables 1-8 (see
``tests/test_credit_model.py`` for the unit tests).

Model (paper section 2)
----------------------
State process (CIR / Cox-Ingersoll-Ross)::

    dZ_t = alpha (1 - Z_t) dt + sigma sqrt(Z_t) dW_t,  Z_0 = z0
    Y_t  = int_0^t Z_s ds

Default times are Cox times with state-dependent intensity ``p_j Z_t``
(paper Assumption A2)::

    P(tau_j > t | F_inf) = exp(-p_j Y_t)

so the conditional probability that a name alive at ``t`` defaults in ``(t, T]``
is exactly ``1 - exp(-p_j (Y_T - Y_t))`` (paper eq. (7)).

Loss (paper eq. (5), cumulative convention ``X_0 = 0``)::

    X_t = sum_j l_j 1{tau_j <= t}

Poissonised characteristic function of the incremental loss over ``(t, T]``
(paper eq. (17))::

    phi(u, t) = eta(Z_t, t; v(u))
    v(u)      = sum_j p_j (phi_{l_j}(u) - 1)
    eta(z,t;v)= (exp(alpha (T-t)/2) / beta)^(2 alpha / sigma^2)
                * exp( z v sinh(gamma (T-t)/2) / (gamma beta) )
    beta      = cosh(gamma (T-t)/2) + (alpha / gamma) sinh(gamma (T-t)/2)
    gamma     = sqrt(alpha^2 - 2 v sigma^2)

Inversions
----------
``cos_invert``  cosine-series (COS) inversion on ``[0, b]``: ``m`` characteristic
                function calls, ``h`` output nodes, and the two meshes are
                independent.
``fft_invert``  FFT inversion of the truncated Fourier integral with the
                DFT-consistent mesh ``dx * du = 2 pi / m``.
``fft_invert_aliased``
                FFT inversion whose ``x`` mesh is tied to a fixed truncation
                ``b``, so that the u-range never grows.  Used as a diagnostic to
                show that the flat FFT columns of Tables 1-4 are aliasing, not
                instability (paper section 4.2).

Requires only ``numpy``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Portfolio",
    "gamma_cf",
    "v_of_u",
    "eta",
    "characteristic_function",
    "liquidity_shift",
    "liquidity_prob",
    "lq_term",
    "mean_Y",
    "var_Y",
    "analytic_moments",
    "truncation",
    "cos_invert",
    "fft_invert",
    "fft_invert_aliased",
    "moments_of_density",
    "cdf_of_density",
    "quantile_of_density",
    "simulate",
]


# --------------------------------------------------------------------------
# portfolio
# --------------------------------------------------------------------------
@dataclass
class Portfolio:
    """Portfolio with PD scale ``p`` and i.i.d. ``Gamma(shape, scale)`` exposures.

    ``E[l] = shape * scale``.  Because the exposures are i.i.d. and independent
    of ``F_T`` (hypothesis (H) of the paper), everything depends on the names
    only through ``n * p`` and the exposure distribution, so
    ``v(u) = n p (phi_l(u) - 1)`` is exact (no aggregation approximation).
    """

    n: int = 10_000
    p: float = 0.03
    shape: float = 10.0
    scale: float = 1000.0
    alpha: float = 0.3
    sigma: float = 0.5
    z0: float = 1.1
    T: float = 1.0
    t: float = 0.0
    seed: int = 7
    heterogeneous: bool = False
    """When true, ``p_j`` and the Gamma parameters get a mean preserving
    spread, so ``v(u)`` has to be summed name by name: that is the regime in
    which one characteristic function call costs ``O(n)`` and the timing
    experiment of tables 5-6 is meaningful."""


    # ---- per-name parameters (only used when ``heterogeneous``)
    def names(self):
        """Arrays ``(p_j, shape_j, scale_j)`` with a mean preserving spread.

        ``shape_j = shape * w_j``, ``scale_j = scale / w_j`` keeps
        ``E[l_j] = shape * scale`` for every name, while
        ``E[l_j^2] = shape_j (shape_j + 1) scale_j^2`` varies across names.
        """
        if not self.heterogeneous:
            return None
        if getattr(self, "_names", None) is None:
            rng = np.random.default_rng(self.seed + 17)
            w = rng.gamma(2.0, 0.5, size=self.n)          # mean one
            p = self.p * rng.gamma(2.0, 0.5, size=self.n)  # mean p
            self._names = (p, self.shape * w, self.scale / w)
        return self._names

    # ---- aggregates used by the moment formulae (appendix A)
    @property
    def sp(self) -> float:
        """``sum_j p_j``."""
        names = self.names()
        return float(names[0].sum()) if names else self.n * self.p

    @property
    def sp_mu(self) -> float:
        """``sum_j p_j E[l_j]``."""
        names = self.names()
        if names:
            p, k, th = names
            return float(np.sum(p * k * th))
        return self.sp * self.shape * self.scale

    @property
    def sp_m2(self) -> float:
        """``sum_j p_j E[l_j^2] = -sum_j p_j phi''_{l_j}(0)``."""
        names = self.names()
        if names:
            p, k, th = names
            return float(np.sum(p * k * (k + 1.0) * th * th))
        return self.sp * self.shape * (self.shape + 1) * self.scale**2

    @property
    def total_exposure(self) -> float:
        """Naive upper bound ``x_max = n E[l]`` used in the published tables."""
        return self.n * self.shape * self.scale


def gamma_cf(u, shape: float, scale: float):
    """Characteristic function of ``Gamma(shape, scale)`` at (complex) ``u``."""
    return (1.0 - 1j * scale * u) ** (-shape)


def v_of_u(u, port: Portfolio, chunk: int = 200_000):
    """``v(u) = sum_j p_j (phi_{l_j}(u) - 1)``.

    Homogeneous portfolios collapse the sum, ``v(u) = n p (phi_l(u) - 1)``.
    Heterogeneous ones are summed name by name in chunks of ``chunk`` names, so
    the cost of one characteristic function call is ``O(n)`` as in the complexity
    analysis of the paper.
    """
    u = np.asarray(u, dtype=complex)
    names = port.names()
    if names is None:
        return port.sp * (gamma_cf(u, port.shape, port.scale) - 1.0)
    p, kk, th = names
    if u.ndim == 0:
        u = u.reshape(1)
    out = np.zeros(u.shape, dtype=complex)
    for i0 in range(0, port.n, chunk):
        sl = slice(i0, min(i0 + chunk, port.n))
        out += np.sum(p[sl][None, :] * (gamma_cf(u[:, None], kk[sl][None, :],
                                                 th[sl][None, :]) - 1.0), axis=1)
    return out


def eta(z, t: float, v, alpha: float, sigma: float, T: float):
    """MGF of ``int_t^T Z_s ds`` (Dufresne 2001; paper eq. (1))."""
    v = np.asarray(v, dtype=complex)
    tau = T - t
    gamma = np.sqrt(alpha * alpha - 2.0 * v * sigma * sigma + 0j)
    gamma = np.where(np.real(gamma) < 0.0, -gamma, gamma)  # need Re gamma >= 0
    half = 0.5 * gamma * tau
    sinh = np.sinh(half)
    beta = np.cosh(half) + (alpha / gamma) * sinh
    return ((np.exp(0.5 * alpha * tau) / beta) ** (2.0 * alpha / sigma**2)
            * np.exp(2.0 * z * v * sinh / (gamma * beta)))


def liquidity_shift(u, q: float, lam: float):
    """The complex argument map ``u -> u - i q (e^{i u Lambda} - 1)`` (paper eq. (25))."""
    u = np.asarray(u, dtype=complex)
    if not q:
        return u
    return u - 1j * q * (np.exp(1j * u * lam) - 1.0)


def liquidity_prob(x, q: float):
    """Bounded probability version of the liquidity adjustment.

    The published model charges ``C = q Lambda X_T``, i.e. it uses the
    probability ``q X_T``, which exceeds one once ``X_T > 1/q``.  The bounded
    replacement used throughout the revision is

    ``pi(x) = q x / (1 + q x)``,

    which agrees with ``q x`` to first order and stays below one.
    """
    x = np.asarray(x, dtype=float)
    return q * x / (1.0 + q * x)


def lq_term(x, q: float, lam: float):
    """Currency amount of the liquidity adjustment, ``Lambda * pi(x)``."""
    return lam * liquidity_prob(x, q)


def characteristic_function(u, port: Portfolio, q: float = 0.0, lam: float = 0.0):
    """Characteristic function of the (liquidity-adjusted) incremental loss.

    With ``q`` and ``Lambda`` non-zero the shift makes the argument complex, so
    the characteristic function has to be evaluated off the real axis; the
    ``Re(phi)`` remark of appendix B is not enough on its own.
    """
    return eta(port.z0, port.t, v_of_u(liquidity_shift(u, q, lam), port),
               port.alpha, port.sigma, port.T)


# --------------------------------------------------------------------------
# analytic moments (appendix A)
# --------------------------------------------------------------------------
def mean_Y(z0: float, alpha: float, T: float) -> float:
    """``E[Y_T]`` (appendix eq. (33))."""
    return (z0 - 1.0) / alpha * (1.0 - math.exp(-alpha * T)) + T


def var_Y(z0: float, alpha: float, sigma: float, T: float) -> float:
    """``V[Y_T]`` -- compact equivalent of appendix eq. (29) (Dufresne 2001).

    ``V[Y_t] = sigma^2 / alpha^3 * [ (2 alpha t (1 - Z0) + 2) e^{-alpha t}
           + alpha t + (Z0 - 5/2) + (1/2 - Z0) e^{-2 alpha t} ]``
    """
    a, e1, e2 = alpha, math.exp(-alpha * T), math.exp(-2 * alpha * T)
    inner = ((2 * a * T * (1.0 - z0) + 2.0) * e1 + a * T + (z0 - 2.5)
             + (0.5 - z0) * e2)
    return sigma**2 / a**3 * inner


def analytic_moments(port: Portfolio, q: float = 0.0, lam: float = 0.0):
    """First two raw moments of ``X_T`` (and of ``X_L = X_T + C``), appendix A."""
    mu_Y, var_Y_ = (mean_Y(port.z0, port.alpha, port.T),
                    var_Y(port.z0, port.alpha, port.sigma, port.T))
    m1 = mu_Y * port.sp_mu
    m2 = m1 * m1 + var_Y_ * port.sp_mu**2 + mu_Y * port.sp_m2
    out = {"mu_Y": mu_Y, "var_Y": var_Y_, "E[X]": m1, "E[X^2]": m2,
           "V[X]": m2 - m1 * m1}
    if q:
        out["E[X_L]"] = m1 * (1 + q * lam)
        # first order in q (appendix A.6, eq. (49)) ...
        out["V[X_L]"] = out["V[X]"] * (1 + q * lam) ** 2 + m1 * q * lam**2
        # ... the exact Bernoulli calculation also subtracts q^2 lam^2 E[X^2]
        out["V[X_L]_bernoulli"] = (out["V[X_L]"] - q**2 * lam**2 * m2)
    return out


# --------------------------------------------------------------------------
# truncation of the inversion range
# --------------------------------------------------------------------------
def truncation(port: Portfolio, q: float = 0.0, lam: float = 0.0, n_sd: float = 10.0):
    """Truncation point ``b`` for the inversion range ``[0, b]``.

    The published ``x_max`` (total exposure) is a legal but *very* poor choice
    for a Gamma-exposure portfolio: it sits tens of standard deviations above
    the mean, so every mesh node but a handful is wasted.  We use
    ``b = E[X] + n_sd sqrt(V[X])``, extended by ``Lambda`` when liquidity risk
    is on (``X + C`` reaches ``b + Lambda``, not ``b``).
    """
    m = analytic_moments(port, q=q, lam=lam)
    mean = m["E[X_L]"] if q else m["E[X]"]
    var = m["V[X_L]"] if q else m["V[X]"]
    b = mean + n_sd * math.sqrt(var)
    return float(b + (lam if q else 0.0))


# --------------------------------------------------------------------------
# inversions
# --------------------------------------------------------------------------
def cos_invert(port: Portfolio, b: float, m: int, h: int, q: float = 0.0,
               lam: float = 0.0):
    """COS inversion of the loss density on ``[0, b]``.

    ``m`` characteristic function calls, ``h`` output nodes (independent meshes).
    Returns ``(x, density)`` with ``x = linspace(0, b, h)``.
    """
    if m > h:
        raise ValueError("COS needs at least as many output nodes as terms")
    u = math.pi / b * np.arange(m)
    c = (2.0 / b) * np.real(characteristic_function(u, port, q, lam))
    x = np.linspace(0.0, b, h)
    # S_j = sum_k'' c_k cos(pi k j /(h-1)); done with a DCT-I of length 2(h-1)
    N = h - 1
    g = np.zeros(2 * N)
    g[0] = 0.5 * c[0]
    if m > 1:
        g[1:m] = 0.5 * c[1:m]
        g[2 * N - 1:2 * N - m:-1] = 0.5 * c[1:m]
    dens = np.real(np.fft.rfft(g)[: N + 1])
    return x, dens


def fft_invert(port: Portfolio, b: float, m: int, q: float = 0.0, lam: float = 0.0):
    """Corrected FFT inversion of the loss density.

    The u mesh is centred on zero with ``du = pi / b``; the DFT then fixes the
    ``x`` spacing at ``dx = 2 pi /(m du)``, so ``m`` controls both meshes at once
    (this is the coupling COS removes).  Returns ``(x, density)`` for ``x <= b``.
    """
    du = math.pi / b
    k = np.arange(m)
    u = du * (k - m // 2)
    phi = characteristic_function(u, port, q, lam)
    dx = 2.0 * math.pi / (m * du)
    dens = np.real(np.fft.fft(phi)) * (du / (2.0 * math.pi))
    dens = dens * np.where(k % 2 == 0, 1.0, -1.0)
    x = dx * np.arange(m)
    keep = x <= b
    return x[keep], dens[keep]


def fft_invert_aliased(port: Portfolio, b: float, m: int, q: float = 0.0,
                       lam: float = 0.0):
    """FFT inversion with ``dx = b / (m - 1)`` held to a fixed truncation ``b``.

    ``du`` is then tied to ``m`` through ``du = 2 pi / (m dx)``, so the u-range
    ``m du / 2 = pi b /(b/(m-1)) /2 ...`` stays put and the u-truncation error
    does not fall when ``m`` doubles: the error *plateaus*.  This is the
    diagnostic behind section 4.2 -- a plateau under mesh refinement is aliasing
    (or normalisation), not the "instability" the published tables attribute to
    the FFT.
    """
    x = np.linspace(0.0, b, m)
    dx = b / (m - 1)
    du = 2.0 * math.pi / (m * dx)
    k = np.arange(m)
    u = du * (k - m // 2)
    phi = characteristic_function(u, port, q, lam)
    dens = np.real(np.fft.fft(phi)) * (du / (2.0 * math.pi))
    dens = dens * np.where(k % 2 == 0, 1.0, -1.0)
    return x, dens


# --------------------------------------------------------------------------
# post-processing
# --------------------------------------------------------------------------
def moments_of_density(x, dens, order=2):
    """Raw moments ``1..order`` of a (possibly unnormalised) density, trapezoid."""
    return [float(np.trapezoid(x**r * dens, x)) for r in range(1, order + 1)]


def cdf_of_density(x, dens):
    """Distribution function obtained from a density by trapezoidal integration."""
    cdf = np.zeros_like(x)
    dx = np.diff(x)
    cdf[1:] = np.cumsum(0.5 * dx * (dens[1:] + dens[:-1]))
    return cdf


def quantile_of_density(x, dens, level=0.999):
    """Level-quantile of the loss (loss VaR) from the interpolated CDF."""
    cdf = cdf_of_density(x, dens)
    return float(np.interp(level, cdf / cdf[-1], x))


# --------------------------------------------------------------------------
# Monte Carlo reference
# --------------------------------------------------------------------------
def simulate(port: Portfolio, paths: int = 200_000, steps: int = 400, seed: int = 1,
             mode: str = "poisson", chunk: int = 200_000):
    """Monte Carlo sample of the terminal loss ``X_T``.

    The CIR transition is drawn exactly (Gamma-Poisson mixture), and for a
    homogeneous ``p`` and i.i.d. Gamma exposures the compound sum collapses:

    ``mode='poisson'``: ``N_j ~ Poisson(p Y_T)`` damage counts (the model whose
    characteristic function is inverted), so the total number of damages is
    ``M ~ Poisson(n p Y_T)`` and the loss is ``Gamma(M shape, scale)``.

    ``mode='bernoulli'``: the exact Cox default probability
    ``1 - exp(-p Y_T)``, i.e. ``M ~ Binomial(n, 1 - exp(-p Y_T))``; differs from
    the Poissonised model at order ``p^2``.
    """
    rng = np.random.default_rng(seed)
    a, s2, z0, T = port.alpha, port.sigma**2, port.z0, port.T
    dt = T / steps
    dim = 4.0 * a / s2
    c = 2.0 * a / (s2 * (1.0 - math.exp(-a * dt)))
    decay = math.exp(-a * dt)
    out = np.empty(paths)
    done = 0
    shape_, scale = port.shape, port.scale
    while done < paths:
        np_ = min(chunk, paths - done)
        z = np.full(np_, z0)
        accum = 0.5 * dt * z  # trapezoid, left end point
        for i in range(1, steps + 1):
            z = rng.gamma(dim / 2.0 + rng.poisson(c * z * decay), 1.0) / c
            accum += 0.5 * dt * z if i == steps else dt * z
        if mode == "poisson":
            m = rng.poisson(port.p * port.n * accum)
        else:
            m = rng.binomial(port.n, -np.expm1(-port.p * accum))
        loss = np.where(m > 0, rng.gamma(np.maximum(m, 1) * shape_, scale), 0.0)
        out[done:done + np_] = loss
        done += np_
    return out
