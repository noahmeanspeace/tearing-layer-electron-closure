"""Response-to-root estimates for the continuous constant-flux matching pencil."""

import math
from fractions import Fraction
from numbers import Rational

import numpy as np
from scipy.integrate import quad

from .closures import response


def pade_growth_bound(upper_unscreened, lower_kinetic, tau_max):
    """Uniform upper bound on 1-gamma_N/gamma_kin for 0<=tau<=tau_max.

    Fraction inputs preserve all arithmetic for use with coefficient_bounds.
    """
    if not (upper_unscreened >= lower_kinetic > 0 and tau_max >= 0):
        raise ValueError("invalid unscreened coefficient bounds or screening range")
    return (1+tau_max)*(upper_unscreened/lower_kinetic-1)


def root_enclosure(delta, jump_scale, reference, absolute_error):
    """Enclose delta/(jump_scale*C) given |C-reference|<=absolute_error."""
    if not (delta > 0 and jump_scale > 0 and reference > absolute_error >= 0):
        raise ValueError("require a positive load, scale and lower coefficient bound")
    return (delta/(jump_scale*(reference+absolute_error)),
            delta/(jump_scale*(reference-absolute_error)))


def root_linearization_remainder(delta, jump_scale, reference, absolute_error):
    """Bound the second-order remainder in the root change around reference."""
    if not (delta > 0 and jump_scale > 0 and reference > absolute_error >= 0):
        raise ValueError("coefficient error must leave a positive lower bound")
    return delta*absolute_error**2/(jump_scale*reference**2*(reference-absolute_error))


def band_count_on_cell(K_low, K_high, c_low, c_high, band):
    """Count roots in left<Re(g)<right, |Im(g)|<height for any height>0.

    Exact inputs give a certificate over the entire parameter cell.
    g=s*L/(b*de²). The bounds on C must contain all temperatures in the cell.
    """
    inputs = (K_low, K_high, c_low, c_high, *band)
    if not all(isinstance(x, Rational) and not isinstance(x, bool) for x in inputs):
        raise TypeError("parameter-cell certification requires rational endpoints")
    K_low, K_high, c_low, c_high, left, right = (
        Fraction(int(x.numerator), int(x.denominator)) for x in inputs
    )
    if not (0 < K_low <= K_high and 0 < c_low <= c_high and 0 < left < right):
        raise ValueError("require positive ordered wavenumber, coefficient and band")
    load_min = 2*(1/K_high-K_high)
    load_max = 2*(1/K_low-K_low)
    if load_max < 4*c_low*left or load_min > 4*c_high*right:
        return 0
    if load_min > 4*c_high*left and load_max < 4*c_low*right:
        return 1
    return None


def ray_error(theta, tau, kind, *, order=4, a=1.0):
    """Numerical L1 norm of the screened response difference on the physical ray.

    Multiply by 4|s|/(b de²) for an estimate of the triangle-inequality bound.
    quad supplies a numerical quadrature error estimate.
    """
    if not (math.isfinite(theta) and abs(theta) < math.pi/2 and tau >= 0 and a > 0):
        raise ValueError("require |arg s|<pi/2, tau>=0 and a>0")
    direction = 1j*np.exp(1j*theta)

    def integrand(y):
        r = response(direction*y)
        q = response(direction*y, kind, order=order, a=a)
        return abs((r-q)/((1+tau*r)*(1+tau*q)))

    return quad(integrand, 0, np.inf, epsabs=3e-12, epsrel=3e-10, limit=300)
