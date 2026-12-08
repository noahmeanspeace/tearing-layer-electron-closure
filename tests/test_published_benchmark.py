"""A uniform-plasma test of the causal dielectric at the inputs of Bao et al."""

import mpmath as mp
import numpy as np
from scipy.optimize import root

from src.closures import response


def test_mallet_appendix_b_electron_layer_kernel():
    with mp.workdps(55):
        Z = lambda z: 1j * mp.sqrt(mp.pi)*mp.exp(-z*z)*mp.erfc(-1j*z)
        for xi in map(mp.mpf, ["0.05", "0.3", "1", "4", "50"]):
            z = 1j/xi
            G = -2*(1/xi**2 + 1/mp.diff(Z, z))  # B9
            for tau in [mp.mpf("0.1"), mp.mpf("2")]:
                published = 1/(1+xi**2*(G+tau)/2)  # B28 integrand
                r = response(complex(z))
                assert abs(2*r/(xi**2*(1+tau*r))-published) < 2e-14


def test_bao_equation_39_figure_2_parameter_point():
    # q = k_perp rho_s, beta_e = 2 mu0 n T_e / B^2, h = omega/(k_par V_A).
    q, beta, mass_ratio = 0.48, 0.009, 1 / 1837

    def residual(pair):
        h = complex(*pair)
        z = h * np.sqrt(mass_ratio / beta)
        f = (h**2 - 1) * response(z) - q**2
        return [f.real, f.imag]

    sol = root(residual, [1.1, -0.05], tol=1e-12)
    assert sol.success and max(map(abs, residual(sol.x))) < 1e-13
    with mp.workdps(55):
        scale = mp.sqrt(1 / (1837 * mp.mpf('0.009')))

        def dispersion(h):
            z = h * scale
            # Real-velocity integral on the lower side plus Landau residue.
            raw = mp.quad(lambda u: mp.exp(-u*u) / (u-z), [-mp.inf, 0, z.real, mp.inf])
            causal_z = raw / mp.sqrt(mp.pi) + 2j * mp.sqrt(mp.pi) * mp.exp(-z*z)
            return (h*h-1) * (1+z*causal_z) - mp.mpf('0.48')**2

        reference = mp.findroot(dispersion, (1.09-0.055j, 1.11-0.045j))
    assert abs(complex(*sol.x) - complex(reference)) < 2e-14
    omega_ci = complex(*sol.x) * 0.01*q*np.sqrt(2/beta)
    assert abs(omega_ci - (0.07867066080292523-0.00350026678204346j)) < 2e-14
