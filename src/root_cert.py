"""Whole-contour certificates and numerical winding for the M2 matching pencil.

In Re(s)>0 the continuous determinant is D(s)=alpha*s-delta throughout
the domain, with alpha=4*C/(b*de**2). Its normalization has no poles.
The caller supplies an enclosure of that same constant slope.
"""

from decimal import Decimal
from fractions import Fraction
from math import fsum, pi
from numbers import Rational

import numpy as np


def _fraction(value):
    if isinstance(value, Rational):
        # Fraction(np.int64(...)) can retain fixed-width arithmetic.
        return Fraction(int(value.numerator), int(value.denominator))
    return Fraction(value)


def _exact_fraction(value):
    if isinstance(value, bool) or not isinstance(value, (Rational, Decimal)):
        raise TypeError("use exact rational bounds (Fraction, integer or Decimal)")
    return _fraction(value)


def _rectangle(box, convert):
    left, right, bottom, top = map(convert, box)
    if not (0 < left < right and bottom < top):
        raise ValueError("require 0 < left < right and bottom < top")
    return left, right, bottom, top


def rectangle_count(slope_bounds, delta, box):
    """Certify 0 or 1 interior zeros, or return None for a possible boundary zero.

    Bounds and box coordinates are exact rationals. The real load delta can
    also be an exact SymPy real constant with decidable rational comparisons.
    Unknown comparisons give None. Approximate floating inputs cannot certify.

    For alpha in [lo, hi], Im D = alpha*Im s. Thus every edge point off
    the real axis is safe. On the real segment the image is the real interval
    [alpha*left-delta, alpha*right-delta]. The strict comparisons below
    prove exclusion or enclosure for *every* alpha and every boundary point.
    Linearly deforming alpha to lo therefore preserves the whole winding.
    At lo the image is a positively oriented rectangle, with winding one
    exactly when it encloses zero. The argument principle gives the count.
    """
    lo, hi = map(_exact_fraction, slope_bounds)
    if not (0 < lo <= hi):
        raise ValueError("require 0 < lower slope <= upper slope")
    left, right, bottom, top = _rectangle(box, _exact_fraction)
    if isinstance(delta, (Rational, Decimal)):
        delta = _exact_fraction(delta)
    else:
        from sympy import Expr, Float

        if not (isinstance(delta, Expr) and delta.is_number and
                delta.is_real is True and delta.is_finite is True and not delta.has(Float)):
            raise TypeError("delta must be an exact finite real number")

    if top < 0 or bottom > 0:
        return 0
    try:
        if delta < lo*left or delta > hi*right:
            return 0
        if bottom < 0 < top and hi*left < delta < lo*right:
            return 1
    except TypeError:
        # An unevaluated symbolic inequality has no truth value.
        return None
    return None


def _edge_integral(start, end, height, nodes, weights):
    """Integrate dD/D along D=u+i*height, from start to end in u."""
    if height == 0 and min(start, end) <= 0 <= max(start, end):
        raise ValueError("determinant vanishes on the contour")

    panels = [(start, end)]
    integrals = []
    while panels:
        first, last = panels.pop()
        step = last-first
        scale = max(abs(first), abs(height))
        if 2*abs(step) > scale:
            mid = (first+last)/2
            panels.extend(((mid, last), (first, mid)))
            continue

        # All panel decisions and distances to the zero are rational. Scale
        # before conversion so close edges and large translations survive.
        value = complex(first/scale, height/scale)
        derivative = float(step/scale)
        integrals.append(np.dot(weights, derivative/(value + nodes*derivative)))

    return complex(fsum(v.real for v in integrals), fsum(v.imag for v in integrals))


def numeric_winding(alpha, delta, box):
    """Unrounded complex integral of D'(s)/D(s) ds/(2*pi*i), counterclockwise.

    Accept finite rational coordinates, including the represented values of
    binary floats. A boundary zero makes the integral undefined (ValueError).
    This quadrature is independent of the exact counting decision.
    """
    alpha, delta = _fraction(alpha), _fraction(delta)
    if alpha <= 0:
        raise ValueError("require positive slope")
    left, right, bottom, top = _rectangle(box, _fraction)
    left, right = alpha*left-delta, alpha*right-delta
    bottom, top = alpha*bottom, alpha*top
    nodes, weights = np.polynomial.legendre.leggauss(20)
    nodes, weights = (1+nodes)/2, weights/2

    # dD=alpha*ds. On vertical edges rotate D and dD by -i, preserving
    # their quotient and allowing the same line integral on all four edges.
    edges = ((left, right, bottom), (bottom, top, -right),
             (right, left, top), (top, bottom, -left))
    values = [_edge_integral(a, b, h, nodes, weights) for a, b, h in edges]
    integral = complex(fsum(v.real for v in values), fsum(v.imag for v in values))
    return integral/(2j*pi)
