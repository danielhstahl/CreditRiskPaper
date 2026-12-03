"""Unit tests for :mod:`credit_model`.

Run with either::

    python3 -m unittest discover -s tests -v
    python3 -m pytest tests -q

The suite is meant to run in a couple of minutes on one core.  Every test is
tied to a statement that the referee asked to be justified: the Cox default
construction, the bounded liquidity factor, the CIR moment formulae of the
appendix, the Poisson limit, and the two inversion routines.
"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "scripts"))
import credit_model as cm  # noqa: E402


def cir_var_rate(t, z0, sigma, alpha):
    """V[Z_t] for dZ = alpha (1 - Z) dt + sigma sqrt(Z) dW, Z_0 = z0."""
    e1, e2 = math.exp(-alpha * t), math.exp(-2 * alpha * t)
    return sigma ** 2 * ((1 - e2) / (2 * alpha)
                         + (z0 - 1) * (e1 - e2) / alpha)


class TestDefaultTiming(unittest.TestCase):
    """Items 1-4: the Cox construction has to be internally consistent."""

    def test_conditional_probability_is_bounded(self):
        # The published linear rule P = p_j Y_T exceeds one as soon as
        # Y_T > 1/p_j; the Cox rule 1 - exp(-p_j Y_T) cannot.
        rng = np.random.default_rng(0)
        Y = rng.gamma(4.0, 4.0, size=10_000)          # mean 16 > 1/p = 10
        p = 0.1
        self.assertGreater(np.max(p * Y), 1.0)        # the old rule fails
        prob = 1.0 - np.exp(-p * Y)
        self.assertLessEqual(prob.max(), 1.0)
        self.assertGreaterEqual(prob.min(), 0.0)

    def test_first_order_expansion(self):
        port = cm.Portfolio(n=5_000, p=0.001, sigma=0.5)
        mu_Y = cm.mean_Y(port.z0, port.alpha, port.T)
        exact = 1.0 - math.exp(-port.p * mu_Y)
        first = port.p * mu_Y
        self.assertLess(first - exact, 0.5 * first ** 2 * 1.001)

    def test_mean_is_exactly_mu_Y_times_the_first_moment(self):
        # with the Poissonised intensity, E[X_T] = E[Y_T] sum_j p_j E[l_j]
        port = cm.Portfolio(n=1000, p=0.01, sigma=0.8, z0=1.3)
        an = cm.analytic_moments(port)
        self.assertAlmostEqual(an["E[X]"], an["mu_Y"] * port.sp_mu, places=9)
        self.assertGreater(an["mu_Y"], port.T)   # Z0 > 1 makes Y_T longer than T



class TestLiquidity(unittest.TestCase):
    def test_probability_stays_in_unit_interval(self):
        x = np.array([0.0, 1.0, 1e3, 1e6, 1e9])
        prob = cm.liquidity_prob(x, 0.05)
        self.assertTrue(np.all((prob >= 0) & (prob < 1.0)))
        self.assertAlmostEqual(prob[0], 0.0)
        # the published linear rule is not a probability any more
        self.assertGreater(np.max(0.05 * x), 1.0)

    def test_lq_term_is_the_bounded_amount(self):
        x, q, lam = np.array([1e4, 1e6, 1e7]), 0.03, 1e5
        np.testing.assert_allclose(cm.lq_term(x, q, lam),
                                   lam * q * x / (1.0 + q * x), rtol=1e-14)

    def test_bounded_version_is_smaller_and_first_order_agrees(self):
        x, lam = 3.0e6, 1e5
        self.assertLess(cm.lq_term(x, 0.2, lam), 0.2 * x * lam)
        q = 1e-12
        self.assertAlmostEqual(cm.lq_term(x, q, lam), q * x * lam,
                               delta=1e-4 * q * x * lam)


class TestCharacteristicFunction(unittest.TestCase):
    def test_normalisation_and_contraction(self):
        port = cm.Portfolio(n=1000)
        self.assertAlmostEqual(complex(cm.characteristic_function(0.0, port)).real,
                               1.0, delta=1e-13)
        u = np.linspace(1e-8, 5.0, 300)
        self.assertLessEqual(np.max(np.abs(cm.characteristic_function(u, port))),
                             1.0 + 1e-12)

    def test_shift_off_the_real_axis(self):
        u = np.array([0.5, 2.0])
        shifted = cm.liquidity_shift(u, 0.1, 1.0)
        # the shift moves u off the real axis, which is what makes the
        # liquidity-adjusted inversion possible at all
        self.assertTrue(np.all(shifted.imag >= 0.0))
        self.assertTrue(np.any(shifted.imag > 0.0))
        np.testing.assert_allclose(cm.liquidity_shift(u, 0.0, 1.0).imag, 0.0)

    def test_poisson_limit_compound_poisson(self):
        # sigma -> 0 makes Y_T deterministic (= Z0 T), so the portfolio is an
        # exact compound Poisson sum with mean n (1 - e^{-p Z0 T}) E[l].
        n, p = 200_000, 1e-4
        port = cm.Portfolio(n=n, p=p, sigma=1e-9, z0=1.0, shape=2.0, scale=0.5)
        an = cm.analytic_moments(port)
        mu_Y = an["mu_Y"]
        mu_l = port.shape * port.scale
        m2_l = port.shape * (port.shape + 1) * port.scale ** 2
        # the implementation Poissonises the intensity, N_j ~ Poisson(p_j Y_T),
        # so E[X] = n p E[Y_T] E[l] exactly; the exact Cox count replaces
        # p_j E[Y_T] by 1 - exp(-p_j E[Y_T]), a relative change of p/2.
        self.assertAlmostEqual(an["E[X]"], n * p * mu_Y * mu_l,
                               delta=1e-9 * an["E[X]"])
        self.assertAlmostEqual(an["V[X]"], n * p * mu_Y * m2_l,
                               delta=1e-9 * an["V[X]"])
        self.assertAlmostEqual(1.0 - math.exp(-p), p, delta=0.5 * p * p * 1.01)

    def test_heterogeneous_aggregates(self):
        port = cm.Portfolio(n=5_000, heterogeneous=True)
        pj, k, th = port.names()
        self.assertAlmostEqual(port.sp, float(pj.sum()))
        self.assertAlmostEqual(port.sp_mu, float(np.sum(pj * k * th)))
        self.assertAlmostEqual(port.sp_m2,
                               float(np.sum(pj * k * (k + 1) * th ** 2)))
        # the spread is mean preserving, so E[l_j] does not vary
        np.testing.assert_allclose(k * th,
                                   np.full(len(k), port.shape * port.scale),
                                   rtol=1e-12)


class TestAppendixMoments(unittest.TestCase):
    """Independent checks of the CIR moment formulae used in appendix A."""

    def test_cir_mean_and_variance_against_exact_sampler(self):
        # exact one step transition of dZ = alpha (1 - Z) dt + sigma sqrt(Z) dW:
        # Z_t = Gamma(nu/2 + Poisson(lam), 1) / c  (the scheme used by simulate)
        z0, sig, al, t = 1.3, 0.4, 0.7, 1.7
        nu = 4 * al / sig ** 2
        c = 2 * al / (sig ** 2 * (1 - math.exp(-al * t)))
        lam = c * z0 * math.exp(-al * t)
        rng = np.random.default_rng(3)
        Z = rng.gamma(nu / 2 + rng.poisson(lam, 400_000), 1.0) / c
        want_m = 1 + (z0 - 1) * math.exp(-al * t)
        want_v = cir_var_rate(t, z0, sig, al)
        self.assertAlmostEqual(Z.mean(), want_m,
                               delta=5 * Z.std() / math.sqrt(len(Z)))
        self.assertAlmostEqual(Z.var(), want_v, delta=0.03 * want_v)

    def test_var_Y_matches_the_double_integral(self):
        z0, sig, al, t = 1.1, 0.3, 0.5, 3.0
        n = 400_001
        s = np.linspace(0.0, t, n)
        vs = np.array([cir_var_rate(x, z0, sig, al) for x in s])
        h = np.exp(al * s) * vs
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (h[1:] + h[:-1]) * (s[1] - s[0]))])
        g = np.exp(-al * s) * cum
        self.assertAlmostEqual(2 * float(np.trapezoid(g, s)),
                               cm.var_Y(z0, al, sig, t), places=5)

    def test_var_Y_positive(self):
        for z0 in (0.2, 1.0, 2.5):
            for t in (0.05, 1.0, 5.0):
                self.assertGreater(cm.var_Y(z0, 0.3, 0.5, t), 0.0)

    def test_second_moment_is_variance_plus_mean_squared(self):
        port = cm.Portfolio(n=3000, p=0.01, sigma=0.5)
        an = cm.analytic_moments(port)
        self.assertAlmostEqual(an["E[X^2]"], an["V[X]"] + an["E[X]"] ** 2,
                               delta=1e-6 * an["E[X^2]"])


class TestMonteCarlo(unittest.TestCase):
    """The characteristic function must describe the simulated model."""

    @classmethod
    def setUpClass(cls):
        cls.port = cm.Portfolio(n=10_000, p=0.03, sigma=0.5)
        cls.an = cm.analytic_moments(cls.port)
        cls.samples = cm.simulate(cls.port, paths=200_000, steps=400, seed=4,
                                  mode="poisson")
        cls.se = cls.samples.std(ddof=1) / math.sqrt(len(cls.samples))

    def test_mean(self):
        self.assertLess(abs(self.samples.mean() - self.an["E[X]"]),
                        5 * self.se)

    def test_variance(self):
        se_v = self.samples.std(ddof=1) ** 2 * math.sqrt(2.0 / len(self.samples))
        self.assertLess(abs(self.samples.var(ddof=1) - self.an["V[X]"]),
                        5 * se_v)

    def test_bernoulli_version_differs_at_order_p_squared(self):
        bern = cm.simulate(self.port, paths=50_000, steps=300, seed=9,
                           mode="bernoulli")
        pois = cm.simulate(self.port, paths=50_000, steps=300, seed=9,
                           mode="poisson")
        # Bernoulli (exact Cox) has strictly fewer multiple defaults per name
        self.assertLess(bern.mean(), pois.mean())
        self.assertLess(abs(bern.mean() - pois.mean()) / pois.mean(), 0.02)


class TestInversions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = cm.Portfolio(n=10_000, p=0.03, sigma=0.5)
        cls.an = cm.analytic_moments(cls.port)
        cls.b = cm.truncation(cls.port)

    def test_truncation_below_total_exposure(self):
        self.assertLess(self.b, self.port.total_exposure)
        self.assertGreater(self.b,
                           self.an["E[X]"] + 9 * math.sqrt(self.an["V[X]"]))

    def test_cos_mass_and_moments(self):
        x, f = cm.cos_invert(self.port, self.b, 64, 1025)
        self.assertAlmostEqual(float(np.trapezoid(f, x)), 1.0, delta=1e-9)
        M = cm.moments_of_density(x, f, 2)
        self.assertAlmostEqual(M[0], self.an["E[X]"], delta=1e-6 * self.an["E[X]"])
        self.assertAlmostEqual(M[1], self.an["E[X^2]"],
                               delta=1e-4 * self.an["E[X^2]"])

    def test_fft_agrees_with_cos(self):
        x1, f1 = cm.cos_invert(self.port, self.b, 128, 1025)
        x2, f2 = cm.fft_invert(self.port, self.b, 128, 1025)
        M1 = cm.moments_of_density(x1, f1, 2)
        M2 = cm.moments_of_density(x2, f2, 2)
        self.assertAlmostEqual(M1[0], M2[0], delta=1e-5 * M1[0])
        self.assertAlmostEqual(M1[1], M2[1], delta=1e-3 * M1[1])

    def test_density_not_negative(self):
        # small negative values of order 1e-5 of the peak are normal truncation
        # ringing; what matters is that the negative mass is negligible
        x, f = cm.cos_invert(self.port, self.b, 32, 1025)
        self.assertGreater(np.min(f), -1e-4 * np.max(f))
        self.assertLess(abs(float(np.trapezoid(np.clip(f, None, 0.0), x))), 1e-4)

    def test_cdf_and_quantile(self):
        x, f = cm.cos_invert(self.port, self.b, 64, 1025)
        cdf = cm.cdf_of_density(x, np.maximum(f, 0.0))
        self.assertAlmostEqual(cdf[-1], 1.0, delta=1e-9)
        self.assertTrue(np.all(np.diff(cdf) >= 0))
        self.assertLess(cm.quantile_of_density(x, f, 0.5),
                        cm.quantile_of_density(x, f, 0.99))

    def test_tail_error_is_visible_only_in_the_tail(self):
        """Table 9: two moments cannot see a 50% VaR error at m = 8."""
        x, f = cm.cos_invert(self.port, self.b, 8, 1025)
        xr, fr = cm.cos_invert(self.port, self.b, 1024, 4097)
        mean_err = abs(math.log(cm.moments_of_density(x, f)[0] / self.an["E[X]"]))
        var_ref = cm.quantile_of_density(xr, fr, 0.999)
        var_err = abs(cm.quantile_of_density(x, f, 0.999) - var_ref) / var_ref
        self.assertLess(mean_err, 1e-2)
        self.assertGreater(var_err, 0.2)

    def test_cos_converges_in_m(self):
        e = []
        for m in (8, 32, 128):
            x, f = cm.cos_invert(self.port, self.b, m, 1025)
            e.append(abs(math.log(cm.moments_of_density(x, f)[0]
                                  / self.an["E[X]"])))
        self.assertLess(e[1], e[0])
        self.assertLess(e[2], e[1])

    def test_aliased_mesh_does_not_converge(self):
        # the published mesh ties dx to x_max / m, so the u range shrinks as m
        # grows and the error stops improving (a plateau, not convergence)
        # for the published low-PD parameter set the published mesh ties
        # dx to x_max / m, so the u range shrinks as m grows and the error
        # grows instead of shrinking (the plateau of the published tables)
        port = cm.Portfolio(n=10_000, p=0.0005, sigma=0.5)
        an = cm.analytic_moments(port)
        errs = []
        for m in (16, 64, 256, 1024):
            x, f = cm.fft_invert_aliased(port, port.total_exposure, m)
            errs.append(abs(cm.moments_of_density(x, f)[0] / an["E[X]"] - 1.0))
        self.assertGreater(errs[-1], 0.5)
        self.assertGreater(errs[-1], 10 * min(errs))

    def test_pinned_range_gives_flat_error(self):
        def err(m, c=6.0):
            u_max = c * math.pi / self.b
            du = 2 * u_max / m
            k = np.arange(m)
            u = du * (k - m // 2)
            phi = cm.characteristic_function(u, self.port)
            dens = np.real(np.fft.fft(phi)) * (du / (2 * math.pi)) \
                * np.where(k % 2 == 0, 1.0, -1.0)
            xd = (math.pi / u_max) * np.arange(m)
            x = np.linspace(0.0, self.b, 1025)
            return abs(math.log(cm.moments_of_density(x, np.interp(x, xd, dens))[0]
                                / self.an["E[X]"]))
        self.assertLess(abs(err(64) - err(512)), 0.2)


class TestLiquidityInversion(unittest.TestCase):
    def test_cos_with_complex_shift(self):
        q = 0.001
        port = cm.Portfolio(n=2_000, p=0.0005, sigma=0.5, seed=2)
        lam = port.total_exposure
        an = cm.analytic_moments(port, q=q, lam=lam)
        self.assertLess(an["V[X_L]_bernoulli"], an["V[X_L]"])
        b = cm.truncation(port, q=q, lam=lam)
        x, f = cm.cos_invert(port, b, 128, 1025, q=q, lam=lam)
        M = cm.moments_of_density(x, f, 1)
        self.assertLess(abs(M[0] - an["E[X_L]"]) / an["E[X_L]"], 1e-2)


class TestHeterogeneousInversion(unittest.TestCase):
    def test_cos_works_name_by_name(self):
        port = cm.Portfolio(n=2_000, p=0.03, sigma=0.5, heterogeneous=True)
        an = cm.analytic_moments(port)
        b = cm.truncation(port)
        x, f = cm.cos_invert(port, b, 64, 1025)
        self.assertAlmostEqual(float(np.trapezoid(f, x)), 1.0, delta=1e-8)
        M = cm.moments_of_density(x, f, 1)
        self.assertAlmostEqual(M[0], an["E[X]"], delta=1e-5 * an["E[X]"])

    def test_cost_grows_linearly_in_n(self):
        import time
        t = {}
        for n in (5_000, 40_000):
            port = cm.Portfolio(n=n, heterogeneous=True)
            u = np.linspace(1e-6, 1e-3, 8)
            cm.characteristic_function(u, port)
            t0 = time.perf_counter()
            for _ in range(3):
                cm.characteristic_function(u, port)
            t[n] = time.perf_counter() - t0
        self.assertGreater(t[40_000], 4.0 * t[5_000] * 0.6)


if __name__ == "__main__":
    unittest.main()
