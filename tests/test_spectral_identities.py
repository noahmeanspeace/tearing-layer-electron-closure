import mpmath as mp
import pytest
import sympy as sp

from src.spectral_objects import coefficient, delta_inner, determinant, growing_root, outer_jump


def test_spectral_limits_and_absence_in_open_growth_domain():
    assert abs(coefficient(0) - float(mp.sqrt(mp.pi)/2)) < 1e-14
    # Chen et al., PoP 23, 056101, Eq. (1): double-sided jump, v_t=sqrt(2Te/me).
    delta, b, de = 1.3, 2.1, 0.04
    assert abs(growing_root(delta, b, de, 0)/(b*de**2*delta)-0.28209479177387814) < 1e-14
    for kind in ("kinetic", "landau", "pade", "fluid"):
        assert growing_root(0, 1, 0.1, 0.1, kind) is None
        assert growing_root(-1, 1, 0.1, 0.1, kind) is None
        s = growing_root(outer_jump(0.75), 1.2, 0.1, 0.1, kind)
        assert abs(determinant(s, outer_jump(0.75), 1.2, 0.1, 0.1, kind)) < 1e-14
    with pytest.raises(ValueError):
        determinant(-1, 1, 1, 1, 0)


def test_screened_rational_integrals_from_antiderivatives():
    y, p, c = sp.symbols("y p c", positive=True)
    B = sp.sqrt(8*c-p*p)
    primitive = 2*sp.atan((4*y+p)/B)/B
    assert sp.simplify(primitive.diff(y) - 1/(2*y*y+p*y+c)) == 0
    with mp.workdps(58):
        T = mp.mpf("0.375")
        denominator = lambda y: 1+T+mp.sqrt(mp.pi)*y+2*y*y
        ref = mp.quad(lambda y: 1/denominator(y), [0, 1, mp.inf])
        assert abs(ref - coefficient(float(T), "landau")) < mp.mpf("3e-16")
        # Four Hermite nodes give R4(iy)=(2y²+3)/(4y^4+12y²+3).
        r4 = lambda y: (2*y*y+3)/(4*y**4+12*y*y+3)
        c4 = mp.quad(lambda y: r4(y)/(1+T*r4(y)), [0, 1, mp.inf])
        assert abs(c4 - coefficient(float(T), "pade", order=4)) < mp.mpf("7e-16")


def test_landau_complex_jump_in_physical_space_at_55_digits():
    with mp.workdps(55):
        s = mp.mpc("0.018", "-0.031")
        T, b, de = mp.mpf("0.1"), mp.mpf("1.3"), mp.mpf("0.07")
        # Multiply the curvature fraction by x² before integrating through x=0.
        slope = mp.quad(
            lambda x: 2*s*s/(de**2*((1+T)*(b*x)**2+mp.sqrt(mp.pi)*s*b*x+2*s*s)),
            [0, abs(s)/b, 1, mp.inf])
        target = delta_inner(complex(s), float(b), float(de), float(T), "landau")
        assert abs(2*slope-target) < mp.mpf("1e-14")
