"""Independent numerical crosschecks and physical-path error budgets for T05."""

import csv
import json
from pathlib import Path
import sys

import mpmath as mp
import numpy as np
import scipy
import sympy

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.closures import response, response_mp
from src.error_propagation import ray_error
from src.independent_bvp import delta_inner_bvp, growing_root_bvp, outer_jump_bvp
from src.spectral_objects import coefficient, delta_inner, growing_root, outer_jump


def save_audit(directory):
    K, tau, b, de = 0.75, 0.1, 1., 0.05
    load = outer_jump(K)
    angles = [0., 0.4, 0.9, 1.25]
    frequencies = np.array([0.01, 0.2, 1., 2.49, 2.51, 5., 9.99, 10.01, 30.])
    z = np.concatenate([1j*np.exp(1j*t)*frequencies for t in angles])
    fine = np.array([complex(response_mp(w)) for w in z])
    ck = coefficient(tau)
    kinetic_root = growing_root(load, b, de, tau)
    rows, roots = [], {}
    for kind in ["kinetic", "fluid", "landau", "pade"]:
        c = coefficient(tau, kind, order=8)
        sd = growing_root_bvp(K, b, de, tau, kind, order=8)
        sm = growing_root(load, b, de, tau, kind, order=8)
        roots[kind] = {"matching": float(sm), "physical_space": sd,
                       "cross_route_relative_error": float(abs(sd/sm-1)),
                       "relative_bias_to_kinetic": float(sm/kinetic_root-1)}
        if kind == "kinetic":
            continue
        for theta in angles:
            s = kinetic_root*np.exp(1j*theta)
            path_norm, quad_err = ray_error(theta, tau, kind, order=8)
            exact_jump_gap = 4*abs(s)*abs(ck-c)/(b*de**2)
            direct_gap = abs(delta_inner_bvp(s,b,de,tau) -
                             delta_inner_bvp(s,b,de,tau,kind,order=8))
            rows.append([kind, 8 if kind == "pade" else "", theta, s.real, s.imag,
                         path_norm, quad_err, 4*abs(s)*path_norm/(b*de**2),
                         exact_jump_gap, direct_gap])
    with (directory/"complex_path_errors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["closure", "order", "arg_s_rad", "s_real", "s_imag", "weighted_response_L1",
                         "estimated_L1_quadrature_error", "jump_triangle_bound_numerical",
                         "jump_gap_matching", "jump_gap_physical_space"])
        writer.writerows(rows)

    s_probe = kinetic_root*(1+1.5j)
    target = delta_inner(s_probe, b, de, tau)
    refined = {}
    for n in [8, 16, 32]:
        jump = delta_inner_bvp(s_probe, b, de, tau, velocity_order=n)
        refined[str(n)] = abs(jump/target-1)
    with mp.workdps(55):
        t = mp.mpf("0.1")

        def independent_screened(y):
            r = mp.hyperu(1, mp.mpf("0.5"), y*y)/2
            return r/(1+t*r)

        ch = mp.quad(independent_screened, [0, 1, mp.inf])
        high_precision = mp.nstr(ch, 50)
        discrepancy = float(abs(ch-ck))
    audit = {
        "parameters": {"K": K, "tau": tau, "b": b, "de": de, "L": 1},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "scipy": scipy.__version__, "mpmath": mp.__version__, "sympy": sympy.__version__},
        "model_reduction": {"rigorous_finite_width_error": None,
                            "scope": "constant flux, linear inner shear, prescribed ideal outer load"},
        "closure_and_root_crosscheck": roots,
        "space": {"inner": "compactified full half-line",
                  "outer": "exact tail Robin data at X, independent Riccati shooting",
                  "relative_jump_error_by_X": {str(x): abs(outer_jump_bvp(K, xmax=x)/load-1)
                                               for x in [1.25, 4., 8.]}},
        "discretization": {"velocity_order_vs_complex_jump_relative_error": refined,
                           "outer_relative_jump_error_by_rtol":
                               {str(t): abs(outer_jump_bvp(K, rtol=t)/load-1)
                                for t in [1e-5, 1e-8, 2e-11]}},
        "special_functions_and_integration": {"sample_count": int(z.size),
                                               "double_vs_50_digit_max_absolute": float(max(abs(response(z)-fine))),
                                               "double_vs_50_digit_max_relative": float(max(abs(response(z)/fine-1))),
                                               "kinetic_C_independent_hyperu_50digits": high_precision,
                                               "double_absolute_discrepancy": discrepancy},
        "interpretation": "Floating comparisons are diagnostics. See certificate.json for rational enclosures."
    }
    (directory/"error_budget.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n",
                                               encoding="utf-8")
    return audit


if __name__ == "__main__":
    save_audit(Path(__file__).resolve().parents[1]/"results")
