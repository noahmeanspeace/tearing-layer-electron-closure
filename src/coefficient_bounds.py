"""Rational certificates for C = integral_0^infty R(iy)/(1+tau R(iy)) dy.

Proof of the response bounds
----------------------------
Take T=v² with v distributed as exp(-v²)/sqrt(pi), or with its normalized
n-node Gauss-Hermite measure. In both cases R(iy)=E[T/(y²+T)] and E[T]=1/2
for n >= 2. Write I_j = integral_0^infty t^j exp(-yt-t²/4) dt.
The Gaussian Fourier transform gives I_0 = E[y/(y²+T)] for y>0.
Integration by parts gives 1=y I_0+I_1/2 and
j I_(j-1)=y I_j+I_(j+1)/2. Thus r_j=I_j/(2 I_(j-1)) is positive,
r_j=(j/2)/(y+r_(j+1)), and R=r_1/(y+r_1).

Cutting this fraction at r_n=0 gives exactly the Hermite response R_n.
Indeed the n-by-n Jacobi matrix J for exp(-v²) has zero diagonal and
off-diagonal sqrt(j/2) by the orthonormal Hermite recurrence. Its spectral
measure at the first coordinate is the normalized Gauss rule (Golub and
Welsch, https://doi.org/10.1090/S0025-5718-69-99647-1). Successive Schur
complements of yI+iJ give [(yI+iJ)^(-1)]_11=1/(y+r_1); multiply by -y
and add 1. Each backward fraction step reverses order. Setting the positive
tail r_n to zero therefore gives an upper bound for even n and a lower
bound for odd n. This proof requires no convergence estimate.

Proof of integration and rounding
---------------------------------
H_tau is increasing when tau >= 0. On [0,1], H_tau(R(iy)) decreases.
For the integral from 1 to infinity put u=1/y. Its transformed integrand
is G(u)=A(u)/(1+tau*u²*A(u)), A(u)=E[T/(1+u²*T)]. Here A decreases and
u²*A increases. Hence G decreases and G(0)=E[T]=1/2 by dominated
convergence. For Landau the two integrands are the reciprocals of
1+tau+sqrt(pi)*y+2y² and 2+sqrt(pi)*u+(1+tau)*u² respectively.
In particular the entire tail y >= N is between G(1/N)/N and 1/(2N).
Sum right-endpoint lower and left-endpoint upper values on each compact
interval. The endpoint at 1 is shared. Endpoint values are rounded out to
a common rational mesh before addition, to bound the denominator size.
This rounding increases the total interval width by at most 4 mesh units.
The shared right endpoint gives a strictly positive lower sum. At y=1,
the order-three convergent gives R_3=1/5. All even convergents and every
odd convergent of order at least three are >= R_3 (insert a nonnegative
tail in the order-three fraction). Also sqrt(pi)<2 gives the same lower
bound for the unscreened Landau response there.

At tau=0, Tonelli gives C_kin=(pi/2) E|v|=sqrt(pi)/2. For the fluid
model, integrating 1/(a+tau+2y²) gives pi/(2 sqrt(2(a+tau))).
All certificate calculations use only integer and Fraction arithmetic.
"""

from fractions import Fraction
from math import gcd, isqrt
from operator import index


def _atan_inverse(q):
    """Consecutive partial sums bracket atan(1/q) by the alternating test."""
    total = sum((Fraction((-1)**j, (2*j+1)*q**(2*j+1)) for j in range(40)),
                Fraction(0))
    return total, total + Fraction(1, 81*q**81)


def _constants():
    # Twice doubling tan(atan(1/5)) gives 120/119. Subtracting atan(1/239)
    # gives tangent 1 in (0, pi/2), hence pi=16 atan(1/5)-4 atan(1/239).
    a, b = _atan_inverse(5)
    c, d = _atan_inverse(239)
    scale = 10**50
    lo = (16*a - 4*d)*scale
    hi = (16*b - 4*c)*scale
    pi_lo = lo.numerator // lo.denominator
    pi_hi = -(-hi.numerator // hi.denominator)
    # pi is strictly between pi_lo/scale and pi_hi/scale.
    root_lo = isqrt(pi_lo*scale)
    root_hi = isqrt(pi_hi*scale) + 1
    return ((Fraction(pi_lo, scale), Fraction(pi_hi, scale)),
            (Fraction(root_lo, scale), Fraction(root_hi, scale)))


_PI, _SQRT_PI = _constants()


def sqrt_pi_bounds():
    """Return (A, A+1)/10**50, A=177245385090551602729816748334114518279754945612238.

    _constants derives both integers from alternating sums and integer square
    roots, so the certificate can be reproduced without a table of constants.
    """
    return _SQRT_PI


def _hermite_bounds(p, q, n, kinetic):
    """Exact R_n(i p/q), and its neighboring convergent for the Maxwellian."""
    # Multiply the continued-fraction diagonal y by 2q. Continuants then
    # have diagonal m and squared off-diagonal j*c. R=1-y F has initial
    # numerators 1,0 and denominators 1,m (empty and one-node determinants).
    m, c = 2*p, 2*q*q
    prev_a, a = 1, 0
    prev_b, b = 1, m
    for j in range(1, n):
        jc = j*c
        prev_a, a = a, m*a + jc*prev_a
        prev_b, b = b, m*b + jc*prev_b
    current = Fraction(a, b)
    if not kinetic:
        return current, current
    following = Fraction(m*a + n*c*prev_a, m*b + n*c*prev_b)
    return (current, following) if n % 2 else (following, current)


def _endpoint(p, q, tau, kind, n):
    """Enclosure for the screened integrand at y=p/q>0."""
    common = gcd(p, q)
    p, q = p//common, q//common
    if kind == "landau":
        y = Fraction(p, q)
        base = 1 + tau + 2*y*y
        lo, hi = _SQRT_PI
        return 1/(base + hi*y), 1/(base + lo*y)
    lo, hi = _hermite_bounds(p, q, n, kind == "kinetic")
    return lo/(1+tau*lo), hi/(1+tau*hi)


def _integer(value, name, minimum):
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _canonical_fraction(value):
    # Fraction can retain NumPy integer components with fixed-width arithmetic.
    value = Fraction(value)
    return Fraction(int(value.numerator), int(value.denominator))


def coefficient_bounds(tau, kind="kinetic", *, order=4, a=1, panels=1024, depth=128):
    """Return positive Fraction endpoints enclosing the M2 coefficient.

    tau >= 0 and a > 0 accept Fraction inputs, decimal strings and finite
    numbers. A float denotes its exact binary value. panels is the number
    of equal rectangles on *each* compact interval. depth and depth+1 are
    the kinetic convergents; order is the actual even Padé node count.
    """
    try:
        tau, a = _canonical_fraction(tau), _canonical_fraction(a)
    except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("tau and a must be finite rational numbers") from exc
    if tau < 0 or a <= 0:
        raise ValueError("require tau >= 0 and a > 0")
    if kind == "fluid":
        # sqrt(A/B)=sqrt(AB)/B. Integer squares give relative precision
        # even when a+tau is extremely small or large.
        rad = 2*(a+tau)
        scale = 10**50
        n = isqrt(rad.numerator*rad.denominator*scale**2)
        multiplier = Fraction(rad.denominator*scale, 2)
        return _PI[0]*multiplier/(n+1), _PI[1]*multiplier/n
    if kind == "kinetic" and tau == 0:
        return _SQRT_PI[0]/2, _SQRT_PI[1]/2
    if kind == "pade":
        n = _integer(order, "order", 2)
        if n % 2:
            raise ValueError("Padé order must be even")
    elif kind == "kinetic":
        n = _integer(depth, "depth", 2)
    elif kind == "landau":
        n = None
    else:
        raise ValueError("unknown closure")
    panels = _integer(panels, "panels", 1)
    # Keep absolute roundoff small compared to 1/(1+tau), including for
    # very large rational tau. Denominators never accumulate across panels.
    units = 2**64 * (1 + tau.numerator//tau.denominator)

    def floor_units(x):
        return (units*x.numerator)//x.denominator

    def ceil_units(x):
        return -((-units*x.numerator)//x.denominator)

    # The first left endpoints are H(1) and E[T]. The final right endpoints
    # are both H(R(i)). Each interior bound is used once on each side.
    upper = ceil_units(1/(1+tau)) + ceil_units(Fraction(1, 2))
    lower = 0
    for i in range(1, panels):
        lo, hi = _endpoint(i, panels, tau, kind, n)
        tail_lo, tail_hi = _endpoint(panels, i, tau, kind, n)
        jacobian = Fraction(panels**2, i**2)
        lower += floor_units(lo) + floor_units(tail_lo*jacobian)
        upper += ceil_units(hi) + ceil_units(tail_hi*jacobian)
    end_lo, _ = _endpoint(1, 1, tau, kind, n)
    lower += 2*floor_units(end_lo)
    denominator = panels*units
    return Fraction(lower, denominator), Fraction(upper, denominator)
