"""Physical-space shooting and current integration for the constant-psi match, L=1.

outer_jump_bvp and delta_inner_bvp return two-sided jumps for unit central
flux. growing_root_bvp takes the Harris wavenumber K and returns s or None.
All three routines are scalar. The inner integral is on the open growth sheet.
"""

import math
from operator import index

import numpy as np
from scipy.integrate import quad_vec, solve_ivp
from scipy.optimize import brentq
from scipy.special import roots_legendre


def _positive(value, name):
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be positive and finite")


def _integer(value, name):
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def outer_jump_bvp(K, *, xmax=8., rtol=2e-11):
    """Shoot the decaying Harris logarithmic derivative from xmax to zero.

    For q=A'/A the Harris ODE gives q'=K²-2 sech²(x)-q². Substituting
    q=-tanh(x)+(1-K)/(tanh(x)+K*g) factors out the neutral jump at K=1
    and the pole of the log derivative at K=0. Shooting g keeps the
    central value well conditioned even for small positive K.
    The decaying tail imposes q(X)=-K+sech²(X)/(K+tanh(X)). Only its
    boundary value is used. Normalization is implicit in the log derivative.
    """
    _positive(K, "K")
    _positive(xmax, "xmax")
    _positive(rtol, "rtol")
    tail_exp = math.exp(-2*xmax)
    tail = 2*tail_exp / ((1+tail_exp)*(1+K))

    def derivative(x, g):
        e = math.exp(-2*x)
        sech_squared = 4*e/(1+e)**2
        return -sech_squared + K*g*(2*math.tanh(x) + (1+K)*g)

    method = "Radau" if K > 100 else "DOP853"
    sol = solve_ivp(derivative, (xmax, 0.), [tail], method=method,
                    rtol=rtol, atol=rtol*0.01/(1+K))
    if not sol.success:
        raise RuntimeError(f"Harris shooting failed at x={sol.t[-1]}: {sol.message}")
    return float(2*(1-K)/(K*sol.y[0, -1]))


def _velocity_rule(n):
    # R(iw) = integral t exp(-t²/4-wt) dt / 2 after Fourier
    # transformation of the Maxwellian velocity integral. Rotate towards
    # -arg(w) by at most pi/6, then scale by max(1,|w|). In the resulting
    # variable l the modulus decays at least as exp(-l/2) or exp(-l²/8).
    # Beyond l=128 the omitted first moment is less than 5e-26.
    nodes, weights = roots_legendre(n)
    edges = np.array([0., 4., 16., 48., 128.])
    half_widths = np.diff(edges)[:, None]/2
    lengths = (edges[:-1, None] + half_widths*(1+nodes)).ravel()
    return lengths, (half_widths*weights).ravel()*lengths/2


def _slope_density(phase, width_ratio, tau, kind, order, a, velocity_order):
    """d(A'/A0)/du in units scale/de², with x=scale*u/(1-u)."""
    numerator = 2*phase**2
    if kind == "kinetic":
        lengths, weights = _velocity_rule(velocity_order)
        angle = np.clip(np.angle(phase), -np.pi/6, np.pi/6)
        direction = np.exp(-1j*angle)

    def density(u):
        v = width_ratio*u
        p = phase*(1-u)  # s/(bx) = p/v
        if u == 0:
            return 1.  # central acceleration times dx/du
        if u == 1:
            static = a if kind == "fluid" else 1.
            return numerator/((static+tau)*v*v)
        if kind == "fluid":
            return numerator / (2*p*p + (a+tau)*v*v)
        if kind == "landau":
            return numerator / (2*p*p + math.sqrt(math.pi)*p*v + (1+tau)*v*v)
        if kind == "pade":
            # Eliminate Hermite moments from the last one back to the flux.
            # The j/2 links follow from the Maxwellian Hermite recurrence.
            tail = p
            for j in range(order-1, 1, -1):
                tail = p + (j/2)*v*v/tail
            return numerator / (2*p*tail + (1+tau)*v*v)

        # Integrate R/v² with the factor max(v,|p|)^(-2) kept outside.
        # Both scaled arguments stay bounded even in the resonant core.
        size = max(v, abs(p))
        ray = direction*lengths
        exponent = -(0.5*(v/size)*ray)**2 - (p/size)*ray
        moment = direction**2 * np.dot(weights, np.exp(exponent))
        return numerator*moment / (size**2 + tau*v*v*moment)

    return density


def _check_inner(b, de, tau, kind, order, a, rtol, velocity_order):
    for value, name in ((b, "b"), (de, "de"), (a, "a"), (rtol, "rtol")):
        _positive(value, name)
    if not (math.isfinite(tau) and tau >= 0):
        raise ValueError("tau must be nonnegative and finite")
    if kind not in ("kinetic", "fluid", "landau", "pade"):
        raise ValueError("unknown closure kind")
    if kind == "pade" and (_integer(order, "order") < 2 or order % 2):
        raise ValueError("Padé order must be a positive even integer")
    if kind == "kinetic" and _integer(velocity_order, "velocity_order") < 2:
        raise ValueError("velocity_order must be at least two")


def delta_inner_bvp(s, b, de, tau, kind="kinetic", *, order=4, a=1.,
                    scale=None, rtol=2e-10, velocity_order=32):
    """Integrate A'' from A'(0)=0 to infinity on the real spatial half-line.

    scale sets the length in x=scale*u/(1-u). rtol controls adaptive spatial
    quadrature and velocity_order sets the Legendre order per Laplace panel.
    For kinetic electrons the Maxwellian moment is integrated at each x.
    """
    _check_inner(b, de, tau, kind, order, a, rtol, velocity_order)
    s = complex(s)
    if not (np.isfinite(s) and s.real > 0):
        raise ValueError("the growth sheet requires finite Re(s)>0")
    width = abs(s)/b
    static = a if kind == "fluid" else 1.
    layer = width/math.sqrt(static+tau)
    if scale is None:
        scale = layer
    _positive(scale, "scale")
    density = _slope_density(s/abs(s), scale/width, tau, kind, order, a, velocity_order)
    # Place a subdivision at the layer when the user fixes the spatial map.
    center = layer/(scale+layer)
    slope, _, info = quad_vec(density, 0., 1., points=[center], epsabs=0.,
                              epsrel=rtol, full_output=True)
    if not info.success:
        raise RuntimeError(f"inner spatial quadrature failed: {info.message}")
    jump = 2*(scale/de)*(slope/de)
    return float(jump.real) if s.imag == 0 else complex(jump)


def growing_root_bvp(K, b, de, tau, kind="kinetic", *, order=4, a=1.,
                     scale=None, xmax=8., outer_rtol=2e-11, rtol=2e-10,
                     velocity_order=32):
    """Match numerical inner and outer slopes with Brent iteration for real s>0.

    The physical map stays fixed across root evaluations. A nonpositive
    load gives None because the real growing-mode current is positive.
    """
    _check_inner(b, de, tau, kind, order, a, rtol, velocity_order)
    if scale is not None:
        _positive(scale, "scale")
    load = outer_jump_bvp(K, xmax=xmax, rtol=outer_rtol)
    if load <= 0:
        return None
    load_width = (load*de)*de/2
    if scale is None:
        scale = load_width
    frequency = b*load_width

    def mismatch(ratio):
        if ratio == 0:
            return -1.  # limit of the inner jump as s -> 0+
        jump = delta_inner_bvp(frequency*ratio, b, de, tau, kind, order=order, a=a,
                               scale=scale, rtol=rtol, velocity_order=velocity_order)
        return jump/load-1

    upper = 1.
    while mismatch(upper) < 0:
        upper *= 2
    root = brentq(mismatch, 0., upper, xtol=np.finfo(float).tiny, rtol=2e-14)
    return frequency*root
