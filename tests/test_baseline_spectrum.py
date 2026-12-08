"""M2 comparisons of numerical Harris shooting and physical-space current matching."""

import mpmath as mp
import pytest
import sympy as sp

from src import independent_bvp as bvp
from src import spectral_objects as spectral


def test_shooting_variable_satisfies_harris_equation_and_tail_robin():
    x, K = sp.symbols("x K", positive=True)
    t = sp.tanh(x)
    g = sp.Function("g")(x)
    q = -t + (1-K)/(t+K*g)
    dg = t**2-1 + K*g*(2*t+(1+K)*g)
    residual = q.diff(x).subs(g.diff(x), dg) + q**2 - K**2 + 2*(1-t**2)
    assert sp.factor(residual) == 0
    robin = -K + (1-t**2)/(K+t)
    assert sp.factor(q.subs(g, (1-t)/(1+K))-robin) == 0


@pytest.mark.parametrize("K", [1e-10, .037, .55, 1-1e-11, 1+1e-11, 2.])
def test_outer_jump_convergence_and_endpoint_independence(K):
    expected = spectral.outer_jump(K)
    coarse = bvp.outer_jump_bvp(K, rtol=1e-4)
    fine = bvp.outer_jump_bvp(K, rtol=2e-11)
    assert abs(fine/expected-1) < 6e-11
    assert abs(fine-expected) < .001*abs(coarse-expected)
    # The exact tail Robin also works inside the varying Harris potential.
    short = bvp.outer_jump_bvp(K, xmax=1.25, rtol=2e-11)
    assert abs(short/fine-1) < 6e-11


@pytest.mark.parametrize(("kind", "options"), [
    ("kinetic", {}), ("fluid", {"a": 2.7}), ("landau", {}),
    ("pade", {"order": 2}), ("pade", {"order": 8}),
])
@pytest.mark.parametrize(("K", "b", "de", "tau"), [
    (.42, 1.7, .08, 0.), (.87, .61, .14, 2.5),
])
def test_direct_positive_roots_and_two_sided_residual(K, b, de, tau, kind, options):
    delta = spectral.outer_jump(K)
    expected = spectral.growing_root(delta, b, de, tau, kind, **options)
    root = bvp.growing_root_bvp(K, b, de, tau, kind, **options)
    assert root > 0
    assert abs(root/expected-1) < 7e-11
    # Re-integrate on a different physical grid and check the matched slopes.
    inner = bvp.delta_inner_bvp(root, b, de, tau, kind, scale=3*root/b, **options)
    assert abs(inner-delta) < 7e-11*delta


@pytest.mark.parametrize("K", [1., 1.000001, 1.4])
def test_nonpositive_load_has_no_growing_root(K):
    assert bvp.outer_jump_bvp(K) <= 0
    assert bvp.growing_root_bvp(K, 1.3, .1, .4) is None


@pytest.mark.parametrize(("kind", "options"), [
    ("kinetic", {}), ("fluid", {"a": .7}), ("landau", {}), ("pade", {"order": 6}),
])
def test_complex_jump_and_conjugate_symmetry(kind, options):
    b, de, tau = 1.4, .09, 1.3
    for s in [.031+.045j, .0007-.028j]:
        expected = spectral.delta_inner(s, b, de, tau, kind, **options)
        jump = bvp.delta_inner_bvp(s, b, de, tau, kind, **options)
        reflected = bvp.delta_inner_bvp(s.conjugate(), b, de, tau, kind, **options)
        assert abs(jump/expected-1) < 3e-11
        assert abs(reflected-jump.conjugate()) < 3e-12*abs(jump)


def test_maxwellian_velocity_refinement_at_fixed_spatial_tolerance():
    s, b, de = .08+.12j, 2., .19
    # Without screening the Maxwellian first absolute velocity moment gives
    # C(0)=sqrt(pi)/2. Evaluate the complex reference at 60 decimal digits.
    with mp.workdps(60):
        expected = complex(2*mp.sqrt(mp.pi)*mp.mpc(s)/(mp.mpf(b)*mp.mpf(de)**2))
    errors = [abs(bvp.delta_inner_bvp(s, b, de, 0., velocity_order=n)/expected-1)
              for n in (8, 16, 32)]
    assert errors[1] < .01*errors[0]
    assert errors[2] < .01*errors[1]
    assert errors[2] < 2e-12


def test_spatial_refinement_for_nearly_resonant_pade_current():
    s, b, de, tau = .00031+.08j, 2.1, .07, .7
    expected = spectral.delta_inner(s, b, de, tau, "pade")
    coarse = bvp.delta_inner_bvp(s, b, de, tau, "pade", scale=.6, rtol=.1)
    fine = bvp.delta_inner_bvp(s, b, de, tau, "pade", scale=.6, rtol=2e-10)
    assert abs(fine/expected-1) < 2e-11
    assert abs(fine-expected) < .01*abs(coarse-expected)


def test_local_screened_kinetic_current_core_and_tail():
    # Independently pair opposite velocities in the original real-line
    # integral. Compare the compactified slope density before x integration.
    phase, width_ratio, tau = .6+.8j, 1.25, .75
    density = bvp._slope_density(phase, width_ratio, tau, "kinetic", 4, 1., 32)
    assert density(0.) == 1.
    end = 2*phase**2/((1+tau)*width_ratio**2)
    assert abs(density(1.)/end-1) < 2e-15
    with mp.workdps(50):
        for u in [1e-7, .37, 1-1e-7]:
            w = mp.mpc(phase)*(1-u)/(width_ratio*u)

            def integrand(v):
                return 2/mp.sqrt(mp.pi)*mp.exp(-v*v)*v*v/(v*v+w*w)

            breaks = [0, abs(w), 1, mp.inf] if abs(w) < 1 else [0, 1, mp.inf]
            R = mp.quad(integrand, breaks)
            expected = 2*w*w*R / ((1+tau*R)*(1-u)**2)
            assert abs(density(u)/complex(expected)-1) < 3e-12


@pytest.mark.parametrize("s", [0., 1j, -.01+.1j])
def test_inner_rejects_points_outside_open_growth_sheet(s):
    with pytest.raises(ValueError, match="Re"):
        bvp.delta_inner_bvp(s, 1., .1, .5)
