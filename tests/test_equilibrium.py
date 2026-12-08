import sympy as sp
import mpmath as mp


def test_force_free_current_and_outer_equation():
    x, k, guide, amplitude = sp.symbols("x k guide amplitude", positive=True)
    by = amplitude * sp.tanh(x)
    bz = sp.sqrt(guide**2 - by**2)
    assert sp.simplify(by * by.diff(x) + bz * bz.diff(x)) == 0
    current = sp.Matrix([0, -bz.diff(x), by.diff(x)])
    field = sp.Matrix([0, by, bz])
    assert sp.simplify(current.cross(field)) == sp.zeros(3, 1)
    psi = sp.exp(-k*x) * (k+sp.tanh(x)) / k
    assert sp.simplify(psi.diff(x, 2) - (k**2 - 2/sp.cosh(x)**2)*psi) == 0
    assert sp.simplify(2*psi.diff(x).subs(x, 0) - 2*(1/k-k)) == 0


def test_quasineutrality_continuity_and_ampere_units():
    k, w, A, tau, R, v, phi = sp.symbols("k w A tau R v phi", nonzero=True)
    dens = R*(phi-w*A/k)  # in units en0/Te
    potential = sp.solve(dens + phi/tau, phi)[0]
    dens = sp.factor(dens.subs(phi, potential))
    flux = w*dens/k
    assert sp.simplify(k*flux-w*dens) == 0
    assert sp.simplify(2*flux/(v**2*A) + 2*(w/(k*v))**2*R/(1+tau*R)) == 0


def test_signed_kinetic_density_and_current_from_vlasov():
    with mp.workdps(55):
        w = mp.mpc("0.23", "0.78")
        phi, A = mp.mpf("0.2"), mp.mpf("0.7")
        for k in [mp.mpf("1.7"), mp.mpf("-1.7")]:
            z = w/abs(k)
            expected = (phi-w*A/k)*(1+1j*mp.sqrt(mp.pi)*z*mp.exp(-z*z)*mp.erfc(-1j*z))

            def perturbation(v):
                return mp.exp(-v*v)/mp.sqrt(mp.pi) * v*(k*phi-w*A)/(k*v-w)

            n = mp.quad(perturbation, [-mp.inf, 0, mp.inf])
            flux = mp.quad(lambda v: v*perturbation(v), [-mp.inf, 0, mp.inf])
            assert abs(n-expected) < mp.mpf("1e-50")
            assert abs(k*flux-w*n) < mp.mpf("1e-50")
