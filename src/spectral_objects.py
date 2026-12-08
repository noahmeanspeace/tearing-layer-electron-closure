"""Matching determinant in the growth coordinate s=-i*omega (SI or consistent units)."""

import math

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.special import roots_hermite

from .closures import response


def outer_jump(K, L=1.0):
    """Two-sided jump for the normalized Harris outer solution, K=k_y*L."""
    if not (math.isfinite(K) and K > 0 and math.isfinite(L) and L > 0):
        raise ValueError("K and L must be positive finite numbers")
    return 2*(1-K)*(1+K)/(L*K)


def coefficient(tau, kind="kinetic", *, order=4, a=1.0):
    """Integral of the screened susceptibility on the positive imaginary axis."""
    if not (math.isfinite(tau) and tau >= 0 and math.isfinite(a) and a > 0):
        raise ValueError("require finite tau >= 0 and a > 0")
    if kind == "fluid":
        return math.pi/(2*math.sqrt(2*(a+tau)))
    if kind == "landau":
        discriminant = math.sqrt(8*(1+tau)-math.pi)
        return 2*math.atan(discriminant/math.sqrt(math.pi))/discriminant
    if kind == "pade":
        if not isinstance(order, (int, np.integer)) or order < 2 or order % 2:
            raise ValueError("Hermite order must be even and positive")
        nodes, weights = roots_hermite(order)
        nodes = nodes[order//2:]
        weights = weights[order//2:]*(2/math.sqrt(math.pi))
        vector = nodes*np.sqrt(weights)
        matrix = np.diag(nodes*nodes) + tau*np.outer(vector, vector)
        eig, basis = eigh(matrix)
        return (math.pi/2) * np.sum((basis.T @ vector)**2 / np.sqrt(eig))
    if kind != "kinetic":
        raise ValueError("unknown closure")

    def integrand(y):
        r = response(1j*y).real
        return r/(1+tau*r)

    return quad(integrand, 0, np.inf, epsabs=2e-13, epsrel=2e-13)[0]


def _jump_scale(b, de):
    if not (math.isfinite(b) and b > 0 and math.isfinite(de) and de > 0):
        raise ValueError("b and de must be positive finite numbers")
    return 4/(b*de**2)


def delta_inner(s, b, de, tau, kind="kinetic", *, order=4, a=1.0):
    """Slope jump from the retarded integral, restricted to Re(s)>0."""
    if not (np.isfinite(s) and np.real(s) > 0):
        raise ValueError("the physical resolvent requires Re(s)>0")
    return s*_jump_scale(b, de)*coefficient(tau, kind, order=order, a=a)


def determinant(s, delta, b, de, tau, kind="kinetic", *, order=4, a=1.0):
    """Physical zeros occur at D=0. The normalization has no factors of s."""
    if not math.isfinite(delta):
        raise ValueError("the outer jump must be finite and real")
    return delta_inner(s, b, de, tau, kind, order=order, a=a)-delta


def growing_root(delta, b, de, tau, kind="kinetic", *, order=4, a=1.0):
    """Positive real root or None if the open growth half-plane is empty."""
    if not math.isfinite(delta):
        raise ValueError("the outer jump must be finite and real")
    slope = _jump_scale(b, de)*coefficient(tau, kind, order=order, a=a)
    return delta/slope if delta > 0 else None
