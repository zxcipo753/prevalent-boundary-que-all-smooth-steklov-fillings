#!/usr/bin/env python3
"""Finite checks for the boundary quantum unique ergodicity manuscript.

These examples do not certify the analytic estimates or the theorem.
"""

from fractions import Fraction as Q
from itertools import product
from collections import Counter
from random import Random
import cmath
import math

STATS = Counter()


def check(label, condition):
    if not condition:
        raise AssertionError(label)
    STATS[label] += 1


def close(label, a, b, tol=2e-11):
    error = abs(a - b)
    if not error <= tol * max(1.0, abs(a), abs(b)):
        raise AssertionError((label, a, b, error))
    check(label, True)


def spectral_checks():
    # Two eigenvalues L and L^4 with unnormalized coefficients 1 and L^-5.
    for L in (10, 100, 10**3, 10**6):
        mass = 1 + Q(1, L**10)
        width_sq = Q((L**4 - L)**2, L**10) / mass
        squared_residual_sq = Q((L**6 - 1)**2, L**10) / mass
        check("cutoff before squaring", width_sq < Q(1, L**2)
              and squared_residual_sq > Q(L**2, 2))
        # The unwanted eigenvalue is outside the spectral cutoff.
        check("spectral tail norm", L**3 > 2 and Q(1, L**10) / mass
              <= width_sq / L**2)

    # Local Fourier model Lambda=|D|+cos(x) in a positive momentum annulus.
    # The diagonal multiplier does not commute with the shift.
    def V(k, l):
        return Q(int(abs(k-l) == 1), 2)

    def lam(k, l):
        return abs(k) * int(k == l) + V(k, l)

    for L in (16, 29, 103):
        h = Q(1, L)
        for k, l in product(range(L-3, L+4), repeat=2):
            actual = h**2 * sum(lam(k, j)*lam(j, l) for j in range(k-1, k+2))
            principal = h**2 * k**2 * int(k == l)
            # Weyl symbol 2|xi| cos(x) at the semiclassical midpoint.
            correction = 2 * abs(h*(k+l)/2) * V(k, l)
            remainder = sum(V(k, j)*V(j, l) for j in range(k-1, k+2))
            check("annular order-one correction",
                  actual - principal - h*correction == h**2 * remainder)
        check("nonzero first-order effect", (2*L+1)*h**2/2 > h)

    # Poisson profile recursion p''-2q p'=source, p(0)=0.
    for q, degree in product((Q(2, 3), Q(11, 5)), range(9)):
        rhs = [Q((-1)**i, i+2) for i in range(degree+1)]
        p = [Q(0)] * (degree + 3)
        for i in reversed(range(degree+1)):
            p[i+1] = ((i+2)*(i+1)*p[i+2] - rhs[i]) / (2*q*(i+1))
        check("Poisson normal profiles", p[0] == 0 and
              [(i+2)*(i+1)*p[i+2] - 2*q*(i+1)*p[i+1]
               for i in range(degree+1)] == rhs)


# Matrices are immutable rows. These operations preserve rational coefficients.
def transpose(a):
    return tuple(zip(*a))


def add(a, b):
    return tuple(tuple(x+y for x, y in zip(u, v)) for u, v in zip(a, b))


def scale(t, a):
    return tuple(tuple(t*x for x in row) for row in a)


def sub(a, b):
    return add(a, scale(-1, b))


def mul(a, *others):
    for b in others:
        cols = transpose(b)
        a = tuple(tuple(sum(x*y for x, y in zip(u, v)) for v in cols) for u in a)
    return a


def det(a):
    return a[0][0]*a[1][1] - a[0][1]*a[1][0]


def inv(a):
    (x, y), (z, w) = a
    return scale(Q(1)/det(a), ((w, -y), (-z, x)))


I = ((Q(1), Q(0)), (Q(0), Q(1)))
O = scale(0, I)


def propagate(slab, data, backward=False):
    # The slab transfer matrix has blocks (C,S;F,C).
    C, S, F = slab
    X, P = data
    sign = -1 if backward else 1
    return (add(mul(C, X), scale(sign, mul(S, P))),
            add(scale(sign, mul(F, X)), mul(C, P)))


def slab(rot, speeds):
    # Constant curvature matrix -R diag(speeds^2) R^t, duration log(2).
    a, b = rot
    R = ((a, -b), (b, a))

    def matrix(fn):
        return mul(R, ((fn(speeds[0]), 0), (0, fn(speeds[1]))), transpose(R))

    C = matrix(lambda x: (Q(2)**x + Q(2)**(-x))/2)
    S = matrix(lambda x: (Q(2)**x - Q(2)**(-x))/(2*x))
    F = matrix(lambda x: x*(Q(2)**x - Q(2)**(-x))/2)
    return C, S, F


def jacobi_checks():
    # Piecewise constant Jacobi system with noncommuting normal matrices.
    slabs = [slab((Q(1), Q(0)), (1, 2)),
             slab((Q(3, 5), Q(4, 5)), (2, 1)),
             slab((Q(5, 13), Q(-12, 13)), (1, 3)),
             slab((Q(4, 5), Q(-3, 5)), (3, 2))]
    stable = (I, scale(-1, I))
    for step in reversed(slabs):
        stable = propagate(step, stable, True)
    Uminus = mul(stable[1], inv(stable[0]))
    check("symmetric stable slope", Uminus == transpose(Uminus))
    H = inv(sub(I, Uminus))
    plus, minus, radial = (I, I), (I, Uminus), (O, I)
    earlier = []
    wrong_order_detected = False
    for v, step in enumerate(slabs, 1):
        plus = propagate(step, plus)
        minus = propagate(step, minus)
        radial = propagate(step, radial)
        B, P = plus
        C, J = minus
        A, D = radial
        check("Jacobi linear superposition", A == mul(sub(B, C), H)
              and D == mul(sub(P, J), H))
        output = sub(I, mul(C, inv(B)))
        check("output-side factor", mul(output, B, H) == A)
        if mul(B, output, H) != A:
            wrong_order_detected = True
        shape = mul(D, inv(A))
        Up, Um = mul(P, inv(B)), mul(J, inv(C))
        check("sphere Riccati difference", shape == transpose(shape)
              and sub(shape, Up) == mul(sub(Up, Um), C, H, inv(A)))
        rev = (O, I)
        for prev in reversed(slabs[:v]):
            rev = propagate(prev, rev)
        check("polar reciprocity", rev[0] == transpose(A) and det(A) > 0)
        for u, oldA, oldB, oldout in earlier:
            inverse = mul(oldA, inv(A))
            check("inverse transverse transfer", inverse ==
                  mul(oldout, oldB, inv(B), inv(output)))
            W2 = Q(u, v) * det(inverse)
            check("polar integral cancellation", W2 * v * det(A) == u * det(oldA))
        earlier.append((v, A, B, output))
    check("noncommutation is detected", wrong_order_detected)
    # Crossing of multiplicity two, q=sin t and p=cos t in both slots.
    for h in (1e-3, 1e-5):
        def crossing(t):
            z = math.sin(t) + 1j*math.cos(t)
            return z/z.conjugate()
        rate = cmath.phase(crossing(h)/crossing(-h))/(2*h)
        close("vertical angle derivative", rate, -2)


def hyperbolic_checks():
    # In curvature -1 the polar area is sinh(r)^(n-1).
    # Angle pi-alpha joins rays on opposite sides of the small patch.
    for s, t, alpha in product((6, 12, 80), (7, 15, 95), (0, .005, .1)):
        coshL = math.cosh(s)*math.cosh(t)+math.sinh(s)*math.sinh(t)*math.cos(alpha)
        L = math.acosh(coshL)
        density_ratio = math.sinh(L)/(math.sinh(s)*math.sinh(t))
        check("joining density in H2", 1.98 < density_ratio < 2.01)
        check("joining excess in H2", -1e-12 <= s+t-L < 0.004)
        # Find the point at time s on the joining geodesic by sinh interpolation.
        cosh_dist = ((math.sinh(L-s)*math.cosh(s)+math.sinh(s)*math.cosh(t))
                     / math.sinh(L))
        check("joining passes the pole neighborhood", 1-1e-10 <= cosh_dist
              <= math.cosh(.1))
    for n, t, u in product((2, 3, 7), (1, 5, 23), (.2, .4)):
        rho = 1.125
        logW2 = math.log(u/t) + (n-1)*math.log(math.sinh(rho*u)/math.sinh(rho*t))
        rhs = u * math.sinh(rho*u)**(n-1)
        close("radial and angular volume factors", math.exp(logW2) * t
              * math.sinh(rho*t)**(n-1) / rhs, 1)
        def logw(v):
            return (math.log(u/v)+(n-1)*math.log(math.sinh(rho*u)/math.sinh(rho*v)))/2
        h = 1e-5
        derivative = (logw(t+h)-logw(t-h))/(2*h)
        close("divergence transport", 2*derivative, -1/t-(n-1)*rho/math.tanh(rho*t),
              2e-8)



def local_symbol_checks():
    # Compare the bilinear stationary phase formula against a normalized
    # Gaussian integral with two independent linear phases.
    def derivatives(t, count):
        coeffs = [1, 1j*t]
        for j in range(1, count):
            coeffs.append(1j*t*coeffs[-1] - j*coeffs[-2])
        return coeffs

    for theta, omega, h in product((-0.8, .4), (.3, 1.2), (.01, .025, .05)):
        exact = cmath.exp(-(h*h*(theta**2+omega**2)+2j*h*theta*omega)
                          / (2*(1+h**2))) / math.sqrt(1+h**2)
        a, b = derivatives(theta, 12), derivatives(omega, 12)
        approx = sum((1j*h)**i * a[i]*b[i]/math.factorial(i) for i in range(12))
        close("bilinear stationary phase and sign", approx, exact, 2e-12)

    # Real central corrections can be large. Complex errors split over
    # disjoint time intervals and the right-line imaginary part cancels.
    rng = Random(271828)
    for parts, y, epsilon in product((1, 3, 17, 90), (0, 7, 125), (.01, .1, .4)):
        total = 0.
        integral = 0.
        transport = 1.
        for _ in range(parts):
            dt = rng.uniform(0.01, .8)
            B = rng.uniform(-2, 2)
            a = rng.uniform(-1e5, 1e5) + 1j*epsilon*rng.uniform(-1, 1)
            transport *= cmath.exp(dt*((1+1j*y)*B-1j*a)/2)
            total += dt
            integral += dt*B
        check("single squared circle cost",
              abs(transport)**2 <= math.exp(integral + epsilon*total)*(1+2e-12))
    for y in (-54, 0, 17):
        vals = [cmath.exp(((1+1j*y)*B - 1j*(x+.05j))*t/2) for (x, B, t)
                in ((903, .1, 7), (-331, -.2, 13))]
        close("circle cost attained", abs(math.prod(vals))**2, math.exp(.7-2.6+1.))


def order_checks():
    # Differentiate monomials exactly for A -> d(A / Phi')/dv.
    # A monomial is indexed by (derivative of A, denominator power,
    # sorted orders of numerator derivatives of Phi).
    terms = Counter({(0, 0, ()): 1})
    for b in range(1, 15):
        dest = Counter()
        for (order, power, jets), coef in terms.items():
            dest[(order+1, power+1, jets)] += coef
            dest[(order, power+2, (2,)+jets)] -= (power+1)*coef
            for i in range(len(jets)):
                updated = list(jets)
                updated[i] += 1
                dest[(order, power+1, tuple(sorted(updated)))] += coef
        terms = Counter({t: c for t, c in dest.items() if c})
        check("IBP numerator and denominator orders",
              max(order for order, _, _ in terms) == b and
              max(power for _, power, _ in terms) == 2*b and
              max(jet for _, _, jets in terms for jet in jets) == b+1)
        check("IBP leading denominator coefficient",
              terms[(0, 2*b, (2,)*b)] == (-1)**b*math.prod(range(1, 2*b, 2)))

    # d measures curvature and M bounds the fixed test B. No symbol
    # dimension is an argument of this schedule.
    def orders(n, d, K, M):
        L = 8*n*d
        m = math.floor(Q(n, 2) + K*(L+M)+4)+1
        b = math.floor(K*(2*L+M)+4)+1
        return L, m, b, 2*m+b+2*n+10

    for n, d, K, M in product((2, 3, 9), (1, 5), (1, 11, 98), (Q(7, 4), Q(13))):
        L, m, b, s = orders(n, d, K, M)
        check("generator residual exponent", -(m+1-Q(n, 2))+K*(L+M) < -5)
        check("fixed-order jet budget",
              2*m+b+1 <= s and n+m+1 <= s and
              all(2*l+2*(m-l+1)+2*n+2 <= s for l in (0, m//2, m-1, m)))
        # Set j=x^3. At x>=8b the sublinear part of the IBP logarithm
        # consumes less than a unit multiple of j.
        x = 8*b
        main = (-b+K*(2*L+M))*x**3+2*b*(x*x+x)
        check("net pair exponent before polynomial factors", main < -3*x**3)
        power = 7
        x = 4*(s+n+power)
        check("probe tail against bump powers",
              -x*x+(n+s+power)*x <= -x*x//2)
        # The energy exponent on the right edge is divided by R.
        for q in (1, 30, 1000):
            j = 157
            R = K*j
            eps = Q(1, q)
            check("Markov cost independent of K", j+eps*R-(3*j+eps*R) == -2*j)
            check("strip loss after rescaling", ((n+3)*j+eps*R)/R == Q(n+3, K)+eps)

    # Explicitly traverse all recurrence edges for a finite jet budget.
    m, b, n = 6, 7, 3
    s = 2*m+b+2*n+10
    pending = {(m, b, 1, 0)}
    pending.update((l, 0, 0, 2*(m-l+1)+2*n+2) for l in range(m+1))
    visited = set()
    ok = True
    while pending:
        state = pending.pop()
        if state in visited:
            continue
        visited.add(state)
        l, p, e, k = state
        ok &= 2*l+p+e+k <= s
        earlier = [(l-i, p, e, k+2*i) for i in range(1, l+1)]
        if p:
            earlier.append((l, p-1, e, k+1))
        if e:
            earlier.append((l, p, 0, k))
        if k:
            earlier.append((l, p, e, k-1))
        for ll, pp, ee, kk in earlier:
            ok &= (ll, pp+ee, kk) < (l, p+e, k)
        pending.update(earlier)
    check("triangular jet recursion", ok and (0, 0, 0, 2*m+b) in visited)


def polydisc_checks():
    rng = Random(314159)
    # Coordinates are divided by their outer radii. Values are in C^3.
    for D in range(1, 5):
        ratio = [1/(2*(i+1)**2) for i in range(1, D+1)]
        constant = math.prod(1/(1-r*r) for r in ratio)
        beta = list(product(range(3), repeat=D))
        # Two 'rays' with overlapping coefficients, so cross terms matter.
        u = [[complex(rng.randrange(-3, 4), rng.randrange(-3, 4)) for _ in range(3)]
             for _ in beta]
        v = [[-c+complex(rng.randrange(-1, 2), rng.randrange(-1, 2)) for c in block]
             for block in u]
        coeff = [tuple(x+y for x, y in zip(p, q)) for p, q in zip(u, v)]

        def energy(cs):
            return sum(abs(z)**2 for vec in cs for z in vec)

        def size(z):
            out = [0j]*3
            for bi, co in zip(beta, coeff):
                mon = math.prod(x**k for x, k in zip(z, bi))
                for i, a in enumerate(co):
                    out[i] += mon*a
            return sum(abs(c)**2 for c in out)

        # Three roots integrate squared degrees through two in each coordinate.
        roots = [cmath.exp(2j*math.pi*k/3) for k in range(3)]
        torus = math.fsum(size(z) for z in product(roots, repeat=D)) / 3**D
        close("vector Parseval on the sum", torus, energy(coeff))
        check("cross terms survive circle averaging", torus < energy(u)+energy(v))
        for phases in product((-1, 1, 1j, 0), repeat=D):
            point = tuple(x*r for x, r in zip(phases, ratio))
            check("polydisc evaluation", size(point) <= constant*torus+1e-10)
        # Near extremizer given by truncating the reproducing kernel.
        value = math.prod(sum(r**(2*k) for k in range(8)) for r in ratio)
        close("sharp geometric factor", value, constant, 5e-14)

    for D in (1, 8, 100, 10000):
        log_product = math.fsum(-math.log1p(-1/(4*(1+i)**4)) for i in range(1, D+1))
        check("bounded infinite product", 0 < log_product < .025)
        for s in (2, 17, 100):
            # Evaluate the budget without underflow by using the ratio
            # norm/(1+norm). Here the norm model is (1+i)^s.
            cost = math.fsum(1/((1+i)**2*(1+(1+i)**(-s))) for i in range(1, D+1))
            check("outer weighted seminorm cost", cost < .645)
    # With equal inner/outer ratio 1/2 in every coordinate the product diverges.
    check("constant ratios fail", (4/3)**100 > 10**12)



def expm2(A):
    """Closed formula for the exponential of a two-by-two complex matrix."""
    t = (A[0][0] + A[1][1])/2
    E = ((1., 0.), (0., 1.))
    traceless = sub(A, scale(t, E))
    v = cmath.sqrt(-det(traceless))
    sinch = cmath.sinh(v)/v if abs(v) > 1e-8 else 1 + v*v/6
    return scale(cmath.exp(t), add(scale(cmath.cosh(v), E), scale(sinch, traceless)))


def strip_checks():
    # Skew generator fixes e1 and does not commute with the gain.
    gap = .71
    A = ((0j, 0j), (0j, 1j*gap))
    B = ((.4, .8+1j), (.8-1j, -.3))
    check("noncommuting test", mul(A, B) != mul(B, A))
    for R in (1, 3, 11, 73):
        def prop(z):
            return expm2(scale(R, add(A, scale(z/2, B))))

        for y in (-13, 0, .5, 9):
            V = prop(1j*y)
            adj = tuple(tuple(a.conjugate() for a in row) for row in transpose(V))
            gram = mul(adj, V)
            for i, k in product(range(2), repeat=2):
                close("unitarity on imaginary axis", gram[i][k], int(i == k))
        h = 1e-5/R
        diff = scale(1/(2*h*R), sub(prop(h), prop(-h)))
        close("strip derivative on the fixed state", diff[0][0], B[0][0]/2, 6e-8)
        off = B[1][0]*(cmath.exp(1j*gap*R)-1)/(2j*gap*R)
        close("off-diagonal Duhamel integral", diff[1][0], off, 6e-8)
        for s in (.001, .01, .1):
            val = math.exp((s/R)**2) * prop(s/R)[0][0]
            check("quadratic strip remainder", abs(val-1-s*B[0][0]/2) < 3*s*s)

    # Frequency shell cost when frequency is differentiated at fixed j.
    # D_lambda D_y acts on an elementary ray with h^l times its transport.
    for ell, phi, gain in product((0, 2), (3.1, 8.9), (-.4, .6)):
        x, y = 113., 5.7

        def ray(xx, yy):
            return xx**(-ell) * cmath.exp(1j*xx*phi+(1+1j*yy)*gain/2)

        target = (1j*phi-ell/x)*1j*gain/2
        h = 1e-4
        mixed = sum(i*k*ray(x+i*h, y+k*h) for i, k in product((-1, 1), repeat=2))
        close("mixed frequency differentiation", mixed/(4*h*h*ray(x, y)),
              target, 2e-6)


def classical_checks():
    # Model the block argument with a two-state stationary finite chain.
    # Each starting state has mass 1/2, giving a uniform gluing cost <=2.
    transition = ((.9, .1), (.1, .9))

    def moment(t, theta):
        acc = (.5, .5)
        for _ in range(t):
            vec = (math.exp(theta)*acc[0], math.exp(-theta)*acc[1])
            acc = tuple(sum(vec[i]*transition[i][k] for i in range(2)) for k in range(2))
        return sum(acc)

    for theta, a, b in product((-.08, .001, .04), (1, 10, 300), (1, 17, 123)):
        check("finite block moment inequality",
              moment(a+b, theta) <= 2*moment(a, theta)*moment(b, theta))
    eta = .25
    A = 6.
    T = 512
    theta = A/T
    check("one small gain per accuracy", math.log(4) < eta*A and moment(T, theta) < 2)
    for k in (1, 3, 5):
        check("iteration at fixed gain", moment(k*T, theta) <= 4**k
              < math.exp(eta*theta*k*T))
    # Variable-speed change of time in (41), Simpson quadrature for cos.
    for speed in (.5, 1., 1.5):
        N = 800
        R = 7.
        integral = math.fsum((1 if i in (0, N) else 2 if i % 2 == 0 else 4)
                             *speed*math.cos(speed*R*i/N) for i in range(N+1))*R/(3*N)
        close("fiber-scaled time change", integral, math.sin(speed*R), 3e-10)


def main():
    spectral_checks()
    jacobi_checks()
    hyperbolic_checks()
    local_symbol_checks()
    order_checks()
    polydisc_checks()
    strip_checks()
    classical_checks()
    print(f"PASS | {sum(STATS.values())} checks in {len(STATS)} groups")
    print("Finite identities and examples only. The analytic QUE claim requires review.")


if __name__ == "__main__":
    main()

