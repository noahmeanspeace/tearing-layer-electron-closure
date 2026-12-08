from fractions import Fraction as F

import mpmath as mp
import numpy as np
import pytest
import sympy as sp

from src.root_cert import numeric_winding, rectangle_count
from src.spectral_objects import determinant


BOX = (F(1), F(3), F(-2, 3), F(3, 2))


@pytest.mark.parametrize("delta, expected", [
    (-1, 0), (0, 0), (F(9, 10), 0), (F(61, 10), 0),
    (1, None), (F(3, 2), None), (2, None), (F(5, 2), 1),
    (3, None), (4, None), (6, None),
])
def test_slope_interval_on_full_contour(delta, expected):
    assert rectangle_count((F(1), F(2)), delta, BOX) == expected


@pytest.mark.parametrize("bottom, top, expected", [
    (-2, -1, 0), (1, 2, 0), (-2, 0, None), (0, 2, None),
    (-2, 2, 1),
])
def test_horizontal_edges_and_displaced_boxes(bottom, top, expected):
    box = (1, 3, bottom, top)
    assert rectangle_count((1, 1), 2, box) == expected
    assert rectangle_count((1, 1), 4, box) == 0


def test_corners_full_uncertainty_and_exact_real_loads():
    for edge in (1, 3):
        for box in ((1, 3, 0, 2), (1, 3, -2, 0)):
            assert rectangle_count((1, 1), edge, box) is None
            with pytest.raises(ValueError, match="contour"):
                numeric_winding(1, edge, box)
    # Both endpoint slopes have exterior roots, but the homotopy crosses
    # both sides of the rectangle and contains an interior root at alpha=2.
    assert rectangle_count((1, 5), 4, BOX) is None
    assert rectangle_count((1, 1), sp.sqrt(2), BOX) == 1
    assert rectangle_count((1, 1), sp.pi, BOX) == 0


@pytest.mark.parametrize("bounds, box", [
    ((0, 1), BOX), ((2, 1), BOX), ((1, 2), (0, 2, -1, 1)),
    ((1, 2), (2, 2, -1, 1)), ((1, 2), (1, 2, 0, 0)),
])
def test_invalid_geometry_or_slope(bounds, box):
    with pytest.raises(ValueError):
        rectangle_count(bounds, 1, box)


def test_reject_inexact_certificate_inputs():
    for bounds, delta, box in [((0.5, 1), 1, BOX), ((1, 2), 1., BOX),
                               ((1, 2), 1, (1, 3, -0.1, 1))]:
        with pytest.raises(TypeError, match="exact"):
            rectangle_count(bounds, delta, box)


@pytest.mark.parametrize("alpha, delta, box, expected", [
    (F(7, 3), 5, BOX, 1), (2., -3., BOX, 0), (1, 4, BOX, 0),
    (1, 2, (1, 3, F(1, 10**25), 1), 0),
    (1, 2, (1, 3, -1, F(1, 10**25)), 1),
    (1, 2, (3, 4, 0, 1), 0),
])
def test_unrounded_four_edge_winding(alpha, delta, box, expected):
    winding = numeric_winding(alpha, delta, box)
    assert isinstance(winding, complex)
    assert abs(winding-expected) < 1e-8


def test_close_vertical_edge_beyond_binary64_resolution():
    left = F(10**40)
    gap = F(1, 10**24)
    box = (left, left+1, -1, 2)
    for delta, expected in ((left-gap, 0), (left+gap, 1)):
        assert rectangle_count((1, 1), delta, box) == expected
        assert abs(numeric_winding(1, delta, box)-expected) < 1e-8
    assert rectangle_count((1, 1), left, box) is None
    with pytest.raises(ValueError, match="contour"):
        numeric_winding(1, left, box)


def test_fraction_inputs_with_fixed_width_numerators():
    slope = F(np.int64(2**40))
    box = (F(np.int64(2**40)), F(np.int64(2**40+2)), -1, 1)
    delta = 2**40*(2**40+1)
    assert rectangle_count((slope, slope), delta, box) == 1
    assert abs(numeric_winding(slope, delta, box)-1) < 1e-8


def test_interval_for_continuous_maxwellian_determinant():
    # tau=0, C=sqrt(pi)/2, b=2 and de=1 give alpha=sqrt(pi).
    # The exact enclosure follows by squaring and using 3 < pi < 22/7.
    bounds = (F(17, 10), F(9, 5))
    box = (F(11, 10), F(6, 5), F(-3, 7), F(5, 7))
    assert rectangle_count(bounds, 2, box) == 1
    with mp.workdps(55):
        slope = mp.sqrt(mp.pi)
        s = 1.16+0.38j
        assert abs(determinant(s, 2, 2, 1, 0) - (slope*s-2)) < 1e-12
        assert abs(numeric_winding(float(slope), 2, box)-1) < 1e-8


@pytest.mark.parametrize("zero, pole, expected_winding", [
    (2, F(3, 2), -1), (4, F(3, 2), -2), (2, 4, 1),
])
def test_known_double_pole_in_argument_principle(zero, pole, expected_winding):
    # F(s)=(s-zero)/(s-pole)^2 in reduced form. Independently integrate
    # its quotient-rule derivative, then recover the zero count as W+P.
    zeros = rectangle_count((1, 1), zero, BOX)
    poles = 2*rectangle_count((1, 1), pole, BOX)
    assert zeros-poles == expected_winding

    with mp.workdps(45):
        p = mp.mpf(pole.numerator)/pole.denominator
        left, right, bottom, top = [mp.mpf(v.numerator)/v.denominator for v in BOX]
        vertices = [mp.mpc(left, bottom), mp.mpc(right, bottom),
                    mp.mpc(right, top), mp.mpc(left, top), mp.mpc(left, bottom)]

        def log_derivative(s):
            value = (s-zero)/(s-p)**2
            derivative = ((s-p)-2*(s-zero))/(s-p)**3
            return derivative/value

        winding = mp.quad(log_derivative, vertices)/(2j*mp.pi)
        assert abs(winding-expected_winding) < mp.mpf("1e-30")
        assert abs(winding+poles-zeros) < mp.mpf("1e-30")
        measured = numeric_winding(1, zero, BOX)-2*numeric_winding(1, pole, BOX)
        assert abs(measured-winding) < 1e-8
