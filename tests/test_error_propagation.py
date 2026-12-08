import math
from fractions import Fraction

import pytest
import sympy as sp

from src.error_propagation import (band_count_on_cell, pade_growth_bound, ray_error, root_enclosure,
                                   root_linearization_remainder)
from src.spectral_objects import coefficient


def test_lower_mills_residual_and_reciprocal_remainder():
    y, p, C, e = sp.symbols("y p C e", positive=True)
    den = 1+p*y+2*y*y
    residual = sp.diff(1/den, y)-(1/y+2*y)/den+1/y
    assert sp.factor(residual*den**2 - y*(p*p+2*p*y-4)) == 0
    assert sp.factor(1/(C+e)-1/C+e/C**2-e**2/(C**2*(C+e))) == 0
    zprime = sp.diff(1-sp.sqrt(sp.pi)*y*sp.exp(y*y)*sp.erfc(y), y)
    kinetic = 1-sp.sqrt(sp.pi)*y*sp.exp(y*y)*sp.erfc(y)
    assert sp.simplify(zprime-(1/y+2*y)*kinetic+1/y) == 0


@pytest.mark.parametrize("tau", [0, .1, 1., 20.])
def test_ordering_and_unscreened_order_bound(tau):
    ck = coefficient(tau)
    values = [coefficient(tau, "pade", order=n) for n in (2, 4, 8, 16, 32, 64)]
    assert ck > coefficient(tau, "landau") > 0
    assert all(x > y for x, y in zip(values, values[1:]+[ck]))
    for n, c in zip((2, 4, 8, 16, 32, 64), values):
        assert 0 < 1-ck/c <= pade_growth_bound(coefficient(0, "pade", order=n),
                                                math.sqrt(math.pi)/2, tau)


def test_weighted_error_on_complex_path_and_real_axis():
    for kind in ("fluid", "landau", "pade"):
        gap = abs(coefficient(.25, kind)-coefficient(.25))
        for angle in [0, .65]:
            weighted, err = ray_error(angle, .25, kind)
            assert weighted+3e-13 >= gap and err < 1e-9
            if angle == 0:
                assert abs(weighted-gap) < 2e-13


def test_simple_root_enclosure_retains_quadratic_remainder():
    q = Fraction
    delta, h, c, e = q(3, 5), q(4), q(6, 7), q(1, 20)
    lo, hi = root_enclosure(delta, h, c, e)
    remainder = root_linearization_remainder(delta, h, c, e)
    for u in [-e, q(0), e]:
        root = delta/(h*(c+u))
        assert lo <= root <= hi
        assert 0 <= root-delta/(h*c)*(1-u/c) <= remainder


def test_parameter_cells_exclude_uncertain_boundary_and_marginality():
    q = Fraction
    band = (q(3, 10), q(9, 20))
    assert band_count_on_cell(q(3,4), q(3,4), q(84,100), q(86,100), band) == 1
    assert band_count_on_cell(q(3,4), q(3,4), q(104,100), q(108,100), band) == 0
    assert band_count_on_cell(q(3,4), q(3,4), q(7,10), q(11,10), band) is None
    assert band_count_on_cell(q(99,100), q(101,100), q(7,10), q(11,10), band) == 0
