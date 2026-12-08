"""Arithmetic certificate gates and independent analytic/integral comparisons."""

from fractions import Fraction as F

import mpmath as mp
import numpy as np
import pytest
import sympy as sp

from src.coefficient_bounds import _hermite_bounds, coefficient_bounds, sqrt_pi_bounds
from src.spectral_objects import coefficient


def _mp(q):
    return mp.mpf(q.numerator)/q.denominator


def _check_interval(bounds):
    lo, hi = bounds
    assert isinstance(bounds, tuple)
    assert type(lo) is F and type(hi) is F and 0 < lo < hi
    return lo, hi


def test_sqrt_pi_decimal_certificate_and_exact_unscreened_kinetic_identity():
    # Independently check the two square inequalities using Machin's identity
    # at different truncation indices, including the sign of each remainder.
    def atan_sums(q, n):
        even = sum(F((-1)**j, (2*j+1)*q**(2*j+1)) for j in range(n))
        return even, even + F(1, (2*n+1)*q**(2*n+1))

    a, b = atan_sums(5, 46)
    c, d = atan_sums(239, 16)
    lo, hi = _check_interval(sqrt_pi_bounds())
    assert lo*lo < 16*a-4*d < 16*b-4*c < hi*hi
    assert hi-lo == F(1, 10**50)
    assert coefficient_bounds(0) == (lo/2, hi/2)


@pytest.mark.parametrize("tau", [F(1, 10), F(1)])
def test_kinetic_width_and_independent_positive_integral(tau):
    lo, hi = _check_interval(coefficient_bounds(tau))
    assert (hi-lo)/lo < F(1, 50)
    with mp.workdps(50):
        # The Laplace transform of T exp(-sT) for T=v² gives
        # R(iy)=1/2 int_0^inf exp(-s y²)/(1+s)^(3/2) ds = U(1,1/2,y²)/2.
        def screened(y):
            r = mp.hyperu(1, mp.mpf(".5"), y*y)/2
            return r/(1+_mp(tau)*r)

        direct = mp.quad(screened, [0, 1, mp.inf])
        assert _mp(lo) < direct < _mp(hi)


def test_64_node_unscreened_one_percent_gate_uses_only_rationals():
    lo, hi = _check_interval(coefficient_bounds(0, "pade", order=64))
    kin_lo, kin_hi = coefficient_bounds(0)
    assert lo > kin_hi
    assert F(11, 10)*(hi/kin_lo - 1) < F(1, 100)
    assert lo < F(coefficient(0, "pade", order=64)) < hi


@pytest.mark.parametrize("a,tau", [(F(1), F(0)), (F(1), F(1, 10)), (F(3), F(2, 3)),
                                    (F(1, 10**120), F(0)), (F(1), F(10**120))])
def test_fluid_analytic_value(a, tau):
    lo, hi = _check_interval(coefficient_bounds(tau, "fluid", a=a))
    with mp.workdps(85):
        exact = mp.pi/(2*mp.sqrt(2*(_mp(a)+_mp(tau))))
        assert _mp(lo) < exact < _mp(hi)
    assert (hi-lo)/lo < F(1, 10**49)


@pytest.mark.parametrize("tau", [F(0), F(1, 10), F(1), F(7, 3)])
def test_landau_analytic_value(tau):
    lo, hi = _check_interval(coefficient_bounds(tau, "landau", panels=256))
    with mp.workdps(55):
        b = mp.sqrt(8*(1+_mp(tau))-mp.pi)
        exact = 2*mp.atan(b/mp.sqrt(mp.pi))/b
        assert _mp(lo) < exact < _mp(hi)


@pytest.mark.parametrize("n", [2, 4, 8, 32, 64])
def test_finite_hermite_against_screened_matrix_spectrum(n):
    tau = F(3, 4)
    lo, hi = _check_interval(coefficient_bounds(tau, "pade", order=n, panels=256))
    assert lo < F(coefficient(float(tau), "pade", order=n)) < hi
    if n == 2:
        # R_2(iy)=1/(1+2y²) is exactly isothermal at every y.
        flo, fhi = coefficient_bounds(tau, "fluid")
        assert lo < flo < fhi < hi


def test_continuants_match_symbolic_hermite_matrix_and_bracket_kinetic():
    y = sp.symbols("y", positive=True)
    jacobi = sp.zeros(4)
    for j in range(1, 4):
        jacobi[j-1, j] = jacobi[j, j-1] = sp.sqrt(sp.Rational(j, 2))
    resolvent = (y*sp.eye(4) + sp.I*jacobi).inv()
    r4 = sp.cancel(1 - y*resolvent[0, 0])
    assert sp.cancel(r4 - (2*y*y+3)/(4*y**4+12*y*y+3)) == 0
    with mp.workdps(65):
        for p, q in [(1, 2048), (2, 3), (1, 1), (3, 2), (128, 1)]:
            exact4 = F(r4.subs(y, sp.Rational(p, q)))
            assert _hermite_bounds(p, q, 4, False) == (exact4, exact4)
            u = mp.mpf(p)/q
            kinetic = 1-mp.sqrt(mp.pi)*u*mp.exp(u*u)*mp.erfc(u)
            for depth in [2, 3, 4]:
                lo, hi = _hermite_bounds(p, q, depth, True)
                assert _mp(lo) < kinetic < _mp(hi)


@pytest.mark.parametrize("kind", ["kinetic", "pade", "landau"])
def test_nested_panels_and_positive_coarse_tail(kind):
    tau = F(7, 20)
    coarse = coefficient_bounds(tau, kind, panels=16, depth=16)
    fine = coefficient_bounds(tau, kind, panels=32, depth=32)
    assert coarse[0] < fine[0] < fine[1] < coarse[1]
    _check_interval(coefficient_bounds(10**100, kind, panels=1, depth=2))


def test_exact_input_conventions():
    assert coefficient_bounds("0.1", "fluid") == coefficient_bounds(F(1, 10), "fluid")
    assert coefficient_bounds(.1, "fluid") == coefficient_bounds(F.from_float(.1), "fluid")


def test_fixed_width_fraction_components_match_python_integers():
    tau = F(np.int64(4))
    a = F(np.int64(7), np.int64(3))
    assert coefficient_bounds(tau, "fluid") == coefficient_bounds(4, "fluid")
    assert coefficient_bounds(4, "fluid", a=a) == coefficient_bounds(4, "fluid", a=F(7, 3))


@pytest.mark.parametrize("tau,kind,options", [
    (-1, "kinetic", {}), (float("nan"), "kinetic", {}), (float("inf"), "fluid", {}),
    (0, "fluid", {"a": 0}), (1, "other", {}), (1, "kinetic", {"panels": 0}),
    (1, "kinetic", {"depth": 1}), (1, "pade", {"order": 3}), (1, "pade", {"order": 4.5}),
])
def test_invalid_certificate_input(tau, kind, options):
    with pytest.raises(ValueError):
        coefficient_bounds(tau, kind, **options)
