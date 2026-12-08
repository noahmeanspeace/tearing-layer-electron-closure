"""Replay the continuous-operator certificates using exact rational endpoints."""

from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.coefficient_bounds import coefficient_bounds
from src.error_propagation import pade_growth_bound
from src.independent_bvp import delta_inner_bvp
from src.root_cert import numeric_winding, rectangle_count


def build_certificate():
    q = Fraction
    tau, K = q(1, 10), q(3, 4)
    load = 2*(1/K-K)
    boxes = {
        "shared": (q(1, 5), q(1, 2), -q(1, 10), q(1, 10)),
        "missed_by_fluid": (q(3, 10), q(1, 2), -q(1, 10), q(1, 10)),
        "extra_by_landau": (q(9, 25), q(1, 2), -q(1, 10), q(1, 10)),
    }
    cases = {}
    max_residual = 0
    for kind in ("kinetic", "fluid", "landau"):
        c = coefficient_bounds(tau, kind)
        alpha = (4*c[0], 4*c[1])
        measured_slope = delta_inner_bvp(1.0, 1.0, 1.0, float(tau), kind)
        diagnostic_tolerance = 3e-12*measured_slope
        if not (float(alpha[0])-diagnostic_tolerance <= measured_slope
                <= float(alpha[1])+diagnostic_tolerance):
            raise ArithmeticError("physical-space slope exceeds its comparison tolerance")
        counts = {}
        for name, box in boxes.items():
            count = rectangle_count(alpha, load, box)
            if count is None:
                raise ArithmeticError(f"unresolved rectangle {name} for {kind}")
            winding = numeric_winding(measured_slope, load, box)
            residual = abs(winding-count)
            max_residual = max(max_residual, residual)
            counts[name] = {"count": count, "winding_at_independent_slope": [winding.real, winding.imag],
                            "winding_abs_error": float(residual)}
        cases[kind] = {"C": list(map(str, c)), "independent_slope": measured_slope,
                       "growth": list(map(str, (load/alpha[1], load/alpha[0]))),
                       "rectangles": counts}
    expected = {"shared": (1, 1, 1), "missed_by_fluid": (1, 0, 1), "extra_by_landau": (0, 0, 1)}
    for name, want in expected.items():
        got = tuple(item["rectangles"][name]["count"] for item in cases.values())
        if got != want:
            raise ArithmeticError(f"count mismatch in {name}, {got}")
    if max_residual >= 1e-8:
        raise ArithmeticError("numerical winding diagnostic failed")
    cn = coefficient_bounds(q(0), "pade", order=64)
    ck = coefficient_bounds(q(0), "kinetic")
    bound = pade_growth_bound(cn[1], ck[0], tau)
    if bound >= q(1, 100):
        raise ArithmeticError("the 64-pole one-percent certificate did not close")
    return {
        "model": "two-sided constant-flux matching pencil in g=sL/(b de^2)",
        "K": str(K), "delta_prime_times_L": str(load), "tau": str(tau),
        "boxes_left_right_bottom_top": {name: list(map(str, box)) for name, box in boxes.items()},
        "cases": cases, "max_winding_abs_error": float(max_residual),
        "order_certificate": {"N": 64, "tau_min": "0", "tau_max": str(tau),
                              "C64_at_zero": list(map(str, cn)), "Ckin_at_zero": list(map(str, ck)),
                              "max_relative_growth_error_bound": str(bound),
                              "upper_bound_decimal_approximation": float(bound)},
    }


def save_certificate(directory):
    certificate = build_certificate()
    (directory/"certificate.json").write_text(json.dumps(certificate, indent=2, allow_nan=False)+"\n",
                                             encoding="utf-8")
    return certificate


if __name__ == "__main__":
    save_certificate(Path(__file__).resolve().parents[1]/"results")
