"""Electron density responses for exp(-i omega t), with vth = sqrt(2 T/m).

The scalar response uses z = omega/(abs(k) vth). Changing the integration
variable v to -v for negative k gives this absolute value before continuation
in omega. velocity_integral keeps the original signed pole as an independent
check. The Hermite Padé has real poles and matches moments at infinity.
"""

import operator

import mpmath as mp
import numpy as np
from scipy.special import roots_hermite, wofz


def _check(kind, order):
    if kind not in ("kinetic", "fluid", "landau", "pade"):
        raise ValueError("kind must be kinetic, fluid, landau or pade")
    if kind == "pade":
        try:
            order = operator.index(order)
        except TypeError as exc:
            raise ValueError("order must be a positive even integer") from exc
        if order < 2 or order % 2:
            raise ValueError("order must be a positive even integer")


def _hermite_response(argument, order, *, reciprocal):
    nodes, weights = roots_hermite(order)
    result = np.zeros_like(argument)
    for t, w in zip(nodes[order // 2:], weights[order // 2:]):
        if reciprocal:  # argument = 1/z, result = z² R
            pair = -t**2 / ((1 - t*argument) * (1 + t*argument))
        else:
            pair = (t / (t - argument)) * (t / (t + argument))
        result += w * pair
    return result * (2 / np.sqrt(np.pi))


def _far_factor(q, kind, order, a):
    """Algebraic part of z² R for q = 1/z, |q| <= 0.1, including q = 0."""
    if kind == "pade":
        return _hermite_response(q, order, reciprocal=True)
    if kind == "fluid":
        return 1 / (a*q*q - 2)
    if kind == "landau":
        return 1 / (q*q - 1j*np.sqrt(np.pi)*q - 2)
    # Gaussian moments mu_(2m+2) = (m+1/2) mu_(2m). At |z|=10
    # the first omitted term in z² R is below 2e-22.
    q2 = q*q
    term = np.full_like(q, -0.5)
    total = term.copy()
    for m in range(1, 21):
        term *= (m + 0.5)*q2
        total += term
    return total


def _landau_jump(omega, k=1., vth=1.):
    """Full lower-sheet or half real-axis residue, already scaled by k^-2."""
    k = np.broadcast_to(abs(k), omega.shape)
    count = np.where(omega.imag < 0, 2, 1)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        x = omega.real/(k*vth)
        y = omega.imag/(k*vth)
        # In this cone the Gaussian decays faster than any possible k^-2
        # amplification in binary64, even when x itself overflows.
        negligible = (abs(x) > 80) & (0.5*abs(omega.real) > abs(omega.imag))
        direct = ((np.hypot(x, y) < 12) | ((y == 0) & (abs(x) <= 26)))
        direct &= (k > 1e-140) & (k < 1e140)
        result = np.zeros_like(omega)
        z = x[direct] + 1j*y[direct]
        result[direct] = (1j*np.sqrt(np.pi)*count[direct]*z*np.exp(-z*z)
                          / k[direct] / k[direct])
    # Far down the continued sheet, exp(-z²) can overflow or its phase
    # can exceed the exact integer range of a double. Round each Cartesian
    # component only after evaluating the scaled residue.
    for i in np.flatnonzero(~(direct | negligible)):
        ctx = mp.mp.clone()
        ctx.prec = 160
        om, wave, speed = ctx.mpc(omega[i]), ctx.mpf(k[i]), ctx.mpf(vth)
        ctx.prec = 160 + 2*max(0, ctx.mag(om/(wave*speed)))
        z = om/(wave*speed)
        result[i] = complex(int(count[i])*ctx.j*ctx.sqrt(ctx.pi)*z*ctx.exp(-z*z)/wave**2)
    return result


def _kinetic_inner(z):
    """Causal R for |z| < 10."""
    lower = z.imag < 0
    u = np.where(lower, -z, z)
    direct = abs(u) < 2.5
    result = np.empty_like(z)
    v = u[direct]
    result[direct] = 1 + 1j*np.sqrt(np.pi)*v*wofz(v)

    # In this annulus 1+zZ can lose three digits. Integrate t/(t-z)
    # directly on Im(t)=-1, below every upper-half-plane pole. The Gaussian
    # tails at |Re(t)|=8 and trapezoid aliasing at step 1/8 are negligible.
    nodes = np.arange(-64, 65)/8 - 1j
    weights = nodes*np.exp(-nodes**2)/(8*np.sqrt(np.pi))
    indices = np.flatnonzero(~direct)
    for start in range(0, indices.size, 1024):
        block = indices[start:start + 1024]
        result[block] = np.sum(weights / (nodes - u[block, None]), axis=1)
    result[lower] += _landau_jump(z[lower])
    result.imag[z.real == 0] = 0
    real = z.imag == 0
    result.imag[real] = np.sqrt(np.pi)*z.real[real]*np.exp(-z.real[real]**2)
    return result


def _inner(z, kind, order, a):
    if kind == "kinetic":
        return _kinetic_inner(z)
    if kind == "fluid":
        return 1 / (a - 2*z*z)
    if kind == "landau":
        # Hunana et al., J. Plasma Phys. 85 (2019), Eq. (3.110),
        # https://doi.org/10.1017/S0022377819000850
        return 1 / (1 - 1j*np.sqrt(np.pi)*z - 2*z*z)
    return _hermite_response(z, order, reciprocal=False)


def response(z, kind="kinetic", *, order=4, a=1.0):
    """Vectorized complex128 R(z). 'fluid' uses a=1 for isothermal electrons.

    'landau' is Hunana's two-pole R_(2,0). For 'pade', order counts both
    signs of the Gauss-Hermite nodes and must be a positive even integer.
    """
    _check(kind, order)
    z = np.asarray(z, dtype=np.complex128)
    far = abs(z) >= 10
    result = np.empty_like(z)
    if np.any(~far):
        result[~far] = _inner(z[~far], kind, order, a)
    if np.any(far):
        q = 1 / z[far]
        result[far] = (_far_factor(q, kind, order, a)*q)*q
        if kind == "kinetic":
            cut = far & (z.imag <= 0)
            result[cut] += _landau_jump(z[cut])
    return result[()]


def scaled_response(omega, k, kind="kinetic", *, vth=1.0, order=4, a=1.0):
    """R(omega/(|k| vth))/k² with broadcasting and a regular growing-mode limit.

    At k=0 this returns -vth²/(2 omega²), continued from Im(omega)>0.
    The kinetic lower-half-plane residue can grow as k approaches zero, so
    continuation of the homogeneous value need not equal that spatial limit.
    The joint origin has no finite, path-independent value.
    """
    _check(kind, order)
    if np.iscomplexobj(k) or not np.isfinite(vth) or vth <= 0:
        raise ValueError("k must be real and vth finite and positive")
    omega, k = np.broadcast_arrays(np.asarray(omega, np.complex128),
                                    np.asarray(k, np.float64))
    if np.any((omega == 0) & (k == 0)):
        raise ValueError("scaled response is undefined at omega=k=0")
    kv = abs(k)*vth
    homogeneous = k == 0
    far = (kv <= abs(omega)*0.1) & ~homogeneous
    inner = ~(far | homogeneous)
    result = np.empty_like(omega)
    if np.any(homogeneous):
        scale = vth / omega[homogeneous]
        result[homogeneous] = (-0.5*scale)*scale
    if np.any(inner):
        result[inner] = _inner(omega[inner]/kv[inner], kind, order, a)/k[inner]/k[inner]
    if np.any(far):
        q = kv[far] / omega[far]
        factor = _far_factor(q, kind, order, a)
        scale = vth / omega[far]
        result[far] = (factor*scale)*scale
        if kind == "kinetic":
            cut = far & (omega.imag <= 0)
            result[cut] += _landau_jump(omega[cut], k[cut], vth)
    return result[()]


def response_mp(z, kind="kinetic", *, order=4, a=1.0, dps=50):
    """Scalar arbitrary-precision reference. Each call owns its precision context."""
    _check(kind, order)
    ctx = mp.mp.clone()
    ctx.dps = dps + 15
    z = ctx.mpc(z)
    if kind == "fluid":
        value = 1 / (ctx.mpf(a) - 2*z*z)
    elif kind == "landau":
        value = 1 / (1 - ctx.j*ctx.sqrt(ctx.pi)*z - 2*z*z)
    elif kind == "pade":
        nodes, weights = ctx.gauss_quadrature(order, "hermite")
        value = 2/ctx.sqrt(ctx.pi)*ctx.fsum(
            weights[i]*nodes[i]**2 / ((nodes[i]-z)*(nodes[i]+z))
            for i in range(order//2, order)
        )
    else:
        u = -z if z.imag < 0 else z
        if abs(u)**2 > 4*ctx.dps*ctx.log(10):
            term = -1/(2*u*u)
            value = term
            for m in range(1, 2*ctx.dps + 1):
                term *= (m + ctx.mpf("0.5"))/(u*u)
                value += term
                if abs(term) <= ctx.eps*abs(value):
                    break
            if not z.imag:
                value += ctx.j*ctx.sqrt(ctx.pi)*z*ctx.exp(-z*z)
        else:
            value = 1 + ctx.j*ctx.sqrt(ctx.pi)*u*ctx.exp(-u*u)*ctx.erfc(-ctx.j*u)
        if z.imag < 0:
            value += 2*ctx.j*ctx.sqrt(ctx.pi)*z*ctx.exp(-z*z)
    ctx.dps = dps
    return +value


def velocity_integral(omega, k, *, vth=1.0, dps=50):
    """Independent scalar real-velocity integral for R, retaining signed k.

    Integrates u exp(-u²)/(u-z_s)/sqrt(pi), z_s=omega/(k vth).
    At real omega use the principal value plus the signed half-residue.
    Below the real omega axis add the signed full residue. k must be nonzero.
    """
    ctx = mp.mp.clone()
    ctx.dps = dps + 15
    omega, k, vth = ctx.mpc(omega), ctx.mpf(k), ctx.mpf(vth)
    if k == 0 or vth <= 0:
        raise ValueError("velocity_integral needs nonzero k and positive vth")
    z = omega/(k*vth)
    x, y = z.real, z.imag
    cutoff = ctx.sqrt((ctx.dps + 10)*ctx.log(10))
    if abs(z) >= 2*cutoff:
        # Pair opposite velocities and scale out z^-2 for relative quadrature
        # accuracy. Beyond cutoff the Gaussian is below 10^(-dps-25).
        def paired(t):
            return -2*t*t*ctx.exp(-t*t)/((1-t/z)*(1+t/z))
        value = ctx.quad(paired, [0, 1, cutoff])/(z*z)
    elif abs(y) >= 1:
        value = ctx.quad(lambda t: t*ctx.exp(-t*t)/(t-z), [-ctx.inf, 0, ctx.inf])
    else:
        # On [x-1,x+1] subtract the numerator at the pole analytically.
        # expm1 retains the derivative when t and z nearly coincide.
        def regular(t):
            delta = (t-z)*(t+z)
            ratio = ctx.expm1(delta)/delta if delta else 1
            return ctx.exp(-t*t)*(1 - z*(t+z)*ratio)

        def raw(t):
            return t*ctx.exp(-t*t)/(t-z)

        lo, hi = x-1, x+1
        left = [-ctx.inf] + ([0] if lo > 0 else []) + [lo]
        right = [hi] + ([0] if hi < 0 else []) + [ctx.inf]
        value = ctx.quad(raw, left) + ctx.quad(regular, [lo, x, hi]) + ctx.quad(raw, right)
        if y:
            value += 2*ctx.j*ctx.atan(1/y)*z*ctx.exp(-z*z)
    if omega.imag <= 0:
        count = 2 if omega.imag < 0 else 1
        value += count*ctx.j*ctx.pi*ctx.sign(k)*z*ctx.exp(-z*z)
    value /= ctx.sqrt(ctx.pi)
    ctx.dps = dps
    return +value
