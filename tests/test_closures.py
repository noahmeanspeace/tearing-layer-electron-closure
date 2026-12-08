"""Checks of the Maxwellian normalization, causal sheet and closure moments."""

import mpmath as mp
import numpy as np
import pytest
import sympy as sp

from src.closures import response, response_mp, scaled_response, velocity_integral


def test_double_against_mp_across_quadrants_and_algorithm_boundaries():
    angles = np.array([0, 1e-12, .12, .53, 1.2, np.pi/2])
    radii = np.array([.01, 1, 2.499999, 2.5, 3.65, 6.8, 9.999999, 10, 12, 37, 1e5])
    first_quadrant = radii[:, None]*np.exp(1j*angles)
    upper = np.stack([first_quadrant, -first_quadrant.conj()])
    got = response(upper)
    ref = np.array([complex(response_mp(z)) for z in upper.flat]).reshape(upper.shape)
    assert got.shape == ref.shape and got.dtype == np.complex128
    assert np.max(abs(got-ref)/abs(ref)) < 8e-14
    assert np.max(abs(got-ref)) < 2e-14
    np.testing.assert_allclose(got[1], got[0].conj(), atol=0, rtol=2e-14)
    assert response(0) == 1
    for z in [-.4-.3j, 2.4-.7j, -4-.1j, 11-1j, 3-10j, -1e-10j]:
        expected = complex(response_mp(z))
        assert abs(response(z)-expected) < 5e-14*abs(expected)


def test_real_axis_absorption_and_pure_imaginary_axis():
    for x in [-26., -10., -5., 0., 4., 10., 26.]:
        expected = np.sqrt(np.pi)*x*np.exp(-x*x)
        np.testing.assert_allclose(response(x).imag, expected, rtol=8e-14, atol=0)
    assert np.all(response(1j*np.array([0, .4, 2.5, 8., 100., 1e100])).imag == 0)


@pytest.mark.parametrize("omega", [.625+.375j, -.75-.25j, .75, .5+1e-22j, .5-1e-22j])
def test_signed_velocity_integral_residue_and_precision(omega):
    # The signed raw real-velocity integral is on opposite sides of its pole
    # at +/-k. This independently tests the half- and full-residue signs.
    with mp.workdps(65):
        k, vth = mp.mpf(".625"), mp.mpf("1.25")
        exact = response_mp(mp.mpc(omega)/(k*vth))
        for ks in [k, -k]:
            integral = velocity_integral(omega, ks, vth=vth)
            assert abs(integral-exact) < mp.mpf("3e-49")*abs(exact)
            scaled = scaled_response(omega, float(ks), vth=float(vth))
            assert abs(complex(integral/k**2)-scaled) < 7e-15


def test_mp_large_arguments_against_direct_velocity_moments():
    with mp.workdps(70):
        for z in [mp.mpc("-4", "7"), mp.mpc("1e-22", "48"), mp.mpc("1e18", "2e18")]:
            reference = velocity_integral(z, 1, dps=55)
            assert abs(response_mp(z)/reference-1) < mp.mpf("2e-50")
        # On the real axis the boundary residue remains accessible at z=50.
        z = mp.mpf(50)
        assert abs(response_mp(z).imag / (mp.sqrt(mp.pi)*z*mp.exp(-z*z))-1) < mp.mpf("2e-50")


def test_lower_sheet_near_k_zero_and_large_phase():
    for k in [1e-20, -1e-220, 1e-310]:
        value = scaled_response(-1j, k)
        assert np.isposinf(value.real) and value.imag == 0
        np.testing.assert_allclose(scaled_response(2-.4j, k), -.5/(2-.4j)**2, rtol=2e-15)
    assert scaled_response(-1j, 0) == .5
    with mp.workdps(115):
        k = .13
        om = (1-1j)*1e12
        z = mp.mpc(om)/mp.mpf(k)
        exact = response_mp(z, dps=90)/mp.mpf(k)**2
        assert abs(scaled_response(om, k)/complex(exact)-1) < 2e-15


@pytest.mark.parametrize("kind", ["kinetic", "fluid", "landau", "pade"])
def test_scaled_response_on_both_sides_of_the_resonant_surface(kind):
    omega = np.array([.4+.3j, 1j])[:, None]
    k = np.array([-1e-220, 0., 1e-220, -.37, .37])
    vth = 1.25
    got = scaled_response(omega, k, kind, vth=vth)
    limit = -0.5*(vth/omega)**2
    np.testing.assert_allclose(got[:, :3], np.broadcast_to(limit, (2, 3)), atol=0, rtol=4e-15)
    np.testing.assert_allclose(got[:, 3:], response(omega/(vth*abs(k[3:])), kind)/k[3:]**2,
                               atol=0, rtol=5e-15)
    assert np.all(got[:, 3] == got[:, 4])
    with pytest.raises(ValueError, match="omega=k=0"):
        scaled_response(0, 0, kind)
    for z in [10-.4j, 1-12j, -13., 1j]:
        ref = complex(response_mp(z, kind)) / .25
        np.testing.assert_allclose(scaled_response(.5*z, -.5, kind), ref, atol=0, rtol=8e-14)


def test_kinetic_infinity_expansion_derivative_and_fluid_limits():
    z = sp.symbols("z")
    Z = sp.I*sp.sqrt(sp.pi)*sp.exp(-z**2)*sp.erfc(-sp.I*z)
    assert sp.simplify(sp.diff(Z, z) + 2*(1+z*Z)) == 0
    t = sp.symbols("t", real=True)
    moments = [sp.integrate(t**(2*j)*sp.exp(-t*t), (t, -sp.oo, sp.oo))/sp.sqrt(sp.pi)
               for j in range(1, 5)]
    assert moments == [sp.Rational(1, 2), sp.Rational(3, 4), sp.Rational(15, 8),
                       sp.Rational(105, 16)]
    with mp.workdps(65):
        z = mp.mpc(70, 120)
        expansion = -sum(mp.mpf(int(c.p))/int(c.q)/z**(2*j) for j, c in enumerate(moments, 1))
        # The normalized residual tends to the fifth Maxwellian even moment.
        residual = -(response_mp(z)-expansion)*z**10
        assert abs(residual / (mp.mpf(945)/32)-1) < mp.mpf(".0003")
    assert response(0, "fluid") == 1
    for a in [1, 3]:
        for z in [-.8j, .7+.2j, 1e12+1e12j]:
            np.testing.assert_allclose(response(z, "fluid", a=a), 1/(a-2*z*z), atol=0, rtol=2e-15)
            assert abs(complex(response_mp(z, "fluid", a=a))/response(z, "fluid", a=a)-1) < 2e-15


def test_hunana_r20_against_published_z20():
    # Hunana et al. (2019), doi:10.1017/S0022377819000850.
    # Reconstruct Eq. (3.110) from the independently tabulated Z in (3.117).
    z = sp.symbols("z")
    b = sp.I*sp.sqrt(sp.pi)
    Z20 = (b+2*z)/(1-b*z-2*z*z)
    R20 = sp.cancel(1+z*Z20)
    assert sp.simplify(R20-1/(1-b*z-2*z*z)) == 0
    assert R20.subs(z, 0) == 1 and R20.diff(z).subs(z, 0) == b
    assert sp.limit(z*z*R20, z, sp.oo) == -sp.Rational(1, 2)
    for point in [1, sp.I, (-3+sp.I)/4, (2-3*sp.I)/5]:
        exact = complex((1+z*Z20).subs(z, point).evalf(60))
        assert abs(response(complex(point), "landau")-exact) < 2e-15
        assert abs(complex(response_mp(complex(point), "landau"))-exact) < 2e-15


@pytest.mark.parametrize("order", [2, 4, 8])
def test_hermite_pade_against_symbolic_jacobi_fraction(order):
    # Jacobi continued fraction from the monic Hermite recurrence. Its
    # moment of degree 2n is the first one missed by n-node quadrature.
    z, q = sp.symbols("z q")
    denom = z
    for j in range(order-1, 0, -1):
        denom = z - sp.Rational(j, 2)/denom
    rational = sp.cancel(1-z/denom)
    polynomial = rational.subs(z, 1/q).series(q, 0, 2*order+1).removeO()
    moments = [-sp.factorial2(2*j-1)/2**j for j in range(1, order+1)]
    assert all(polynomial.coeff(q, 2*j) == moments[j-1] for j in range(1, order))
    assert polynomial.coeff(q, 2*order) != moments[-1]
    for point in [0, (1+2*sp.I)/3, -sp.I/5, 9+sp.I, 10**150*(1+sp.I)]:
        ref = complex(rational.subs(z, point).evalf(65))
        got = response(complex(point), "pade", order=order)
        assert abs(got/ref-1) < 3e-14
        with mp.workdps(60):
            zr, zi = point.as_real_imag() if point else (sp.Integer(0),)*2
            zm = mp.mpc(str(zr.evalf(65)), str(zi.evalf(65)))
            rr, ri = rational.subs(z, point).as_real_imag()
            rm = mp.mpc(str(rr.evalf(65)), str(ri.evalf(65)))
            assert abs(response_mp(zm, "pade", order=order)/rm-1) < mp.mpf("3e-50")


def test_invalid_order_and_request():
    for invalid in [-2, 0, 1, 3, 2.5]:
        with pytest.raises(ValueError, match="positive even"):
            response(1j, "pade", order=invalid)
    with pytest.raises(ValueError, match="kind"):
        response(1j, "unknown")
    with pytest.raises(ValueError, match="nonzero k"):
        velocity_integral(1j, 0)
