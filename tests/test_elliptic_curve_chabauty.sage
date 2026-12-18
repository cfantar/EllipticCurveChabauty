# Tests for src/elliptic_curve_chabauty.py
#
# Run from the root of the repository:
#
#     sage tests/test_elliptic_curve_chabauty.sage
#
# Every test is a plain function with asserts; the script runs them all and
# prints one line per test.

import os
import sys
import time

sys.path.insert(0, os.getcwd())
from src.elliptic_curve_chabauty import EllipticCurveChabauty


# ----------------------------------------------------------------------
# Example curves
# ----------------------------------------------------------------------

def quartic_example():
    """K = Q(beta), beta^4 - 5 beta^2 + 5 (d = 4), E: y^2 = x^3 - 5x^2 + 5x,
    psi = ((6 beta - 2 beta^3) x + (3 beta^3 - 10 beta)) / 5 (tests/test1.py).
    Rank 1 <= d - 1 = 3; psi has a double pole at O."""
    t = polygen(QQ, 't')
    K = NumberField(t^4 - 5*t^2 + 5, 'beta')
    beta = K.gen()
    E = EllipticCurve(K, [0, -5, 0, 5, 0])
    x, y, z = E.ambient_space().gens()
    phi = ((6*beta - 2*beta^3)*x + (3*beta^3 - 10*beta)*z) / 5
    return K, E, phi


def quadratic_example(D, coeffs):
    """E over Q(sqrt(D)) with a-invariants coeffs ('s' = sqrt(D)), psi = x."""
    K = QuadraticField(D, 's')
    s = K.gen()
    E = EllipticCurve(K, [s if c == 's' else c for c in coeffs])
    x, y, z = E.ambient_space().gens()
    return K, E, x


# ----------------------------------------------------------------------
# Unit tests
# ----------------------------------------------------------------------

def test_phi_representations():
    """The four ways of giving psi define the same function."""
    K, E, phi = quartic_example()
    beta = K.gen()
    x, y, z = E.ambient_space().gens()
    a, b = (6*beta - 2*beta^3) / 5, (3*beta^3 - 10*beta) / 5
    R2 = PolynomialRing(K, ['u', 'w'])
    u, w = R2.gens()
    versions = [phi,                                   # one form: (F : z)
                (a*x + b*z, z),                        # a pair (F, G)
                (a*x + b*z) / z,                       # a quotient
                a*u + b]                               # affine in 2 variables
    G = E.gens()[0]
    points = [G, 2*G, G + E(0, 0)]
    values = [[EllipticCurveChabauty(E, v)._phi_value(P) for P in points]
              for v in versions]
    assert all(vals == values[0] for vals in values), values


def test_ramification_at_O():
    """x has a double pole at O, so psi = x is ramified there with e = 2;
    at a point with y != 0 it is unramified."""
    K, E, x = quadratic_example(2, [0, 0, 1, 's', 0])
    ecc = EllipticCurveChabauty(E, x)
    loc = ecc._local_data(E(0))
    assert loc['flip'] and loc['e'] == 2
    loc = ecc._local_data(E(0, 0))
    assert not loc['flip'] and loc['e'] == 1 and loc['alpha'] == 1 / loc['lead']


def test_uniformizer():
    """tau(P0) = 0, and tau(P0 + Q) = t(Q)."""
    K, E, phi = quartic_example()
    ecc = EllipticCurveChabauty(E, phi)
    G = E.gens()[0]
    tau = ecc._compute_uniformize(G)
    assert tau(G) == 0
    Q = E(0, 0) + G
    assert tau(G + Q) == -Q[0] / Q[1]


def test_padic_log_homomorphism():
    """log_v(P + Q) = log_v(P) + log_v(Q) and log_v(nP) = n log_v(P), at a
    split prime (19) and at a prime with residue degree 2 (11)."""
    K, E, phi = quartic_example()
    ecc = EllipticCurveChabauty(E, phi)
    G = ecc._mordell_weil_data()['gens'][0]
    H = G + E(0, 0)                      # differs from G by torsion
    for p in [19, 11]:
        for comp in ecc._completions(p):
            lg = ecc._padic_log(G, comp)
            assert (ecc._padic_log(3*G, comp) - 3*lg).valuation() >= 15
            assert (ecc._padic_log(H, comp) - lg).valuation() >= 15
            assert (ecc._padic_log(G + H, comp) - 2*lg).valuation() >= 15


def test_zp_hermite():
    """U is unimodular over Z_p and the last j rows of U M are zero, with
    j = (number of rows) - rank."""
    K, E, phi = quartic_example()
    ecc = EllipticCurveChabauty(E, phi)
    p = 7
    Qpp = Qp(p, 30)
    set_random_seed(1)
    for trial in range(5):
        r = 2
        B = random_matrix(ZZ, 2, r, x=-50, y=50)
        rows = [list(row) for row in (random_matrix(ZZ, 4, 2, x=-5, y=5) * B * p).rows()]
        rows = [[Qpp(c) for c in row] for row in rows]
        h, A = ecc._scaled_matrix(rows, p)
        U, UM, j = ecc._zp_hermite(A, p)
        n = len(A)
        Umat = matrix(GF(p), [[ecc._mod_p(c, p) for c in row] for row in U])
        assert Umat.det() != 0                         # unimodular over Z_p
        rank = matrix(QQ, [[c.lift() for c in row] for row in A]).rank()
        assert j == n - rank
        for i in range(n - j, n):
            prod_row = [sum(U[i][t] * A[t][c] for t in range(n)) for c in range(r)]
            assert all(x.is_zero() or x.valuation() >= 20 for x in prod_row)


# ----------------------------------------------------------------------
# End-to-end tests
# ----------------------------------------------------------------------

def test_quartic_example_proved():
    """tests/test1.py: H = {O}, proved with Theorem 3.7 at p0 = 19."""
    K, E, phi = quartic_example()
    ecc = EllipticCurveChabauty(E, phi)
    H = ecc.solve()
    assert H == [E(0)]
    assert ecc.certificate['status'] == 'proved'
    assert ecc.certificate['chabauty'][0]['theorem'] == '3.7'


def test_quadratic_example_theorems_3_4_and_3_9():
    """y^2 + y = x^3 + sqrt(2) x over Q(sqrt 2), psi = x: four unramified points
    (Theorem 3.4) and O, ramified, with an inert prime (Theorem 3.9)."""
    K, E, x = quadratic_example(2, [0, 0, 1, 's', 0])
    ecc = EllipticCurveChabauty(E, x)
    H = ecc.solve(search_bound=6)
    assert ecc.certificate['status'] == 'proved'
    assert len(H) == 5
    theorems = sorted(res['theorem'] for res in ecc.certificate['chabauty'])
    assert theorems == ['3.4', '3.4', '3.4', '3.4', '3.9']
    assert all(ecc._is_in_P1Q(ecc._phi_value(P)) for P in H)


def test_quadratic_example_theorem_3_7():
    """y^2 + xy = x^3 + sqrt(5) x over Q(sqrt 5), psi = x: two ramified points
    handled with a split prime (Theorem 3.7)."""
    K, E, x = quadratic_example(5, [1, 0, 0, 's', 0])
    ecc = EllipticCurveChabauty(E, x)
    H = ecc.solve(search_bound=6)
    assert ecc.certificate['status'] == 'proved'
    assert set(H) == {E(0), E(0, 0)}
    assert all(res['theorem'] == '3.7' for res in ecc.certificate['chabauty'])


def test_must_fail():
    """37a1 over Q(i), psi = x. E(Q) has rank 1 and the twist by -1 has rank 0,
    so E(K) has rank 1 = d - 1, but H contains all of E(Q): it is INFINITE.
    The method must never claim a proof here."""
    E0 = EllipticCurve('37a1')
    assert E0.quadratic_twist(-1).rank() == 0
    K = QuadraticField(-1, 'i')
    E = E0.change_ring(K)
    x, y, z = E.ambient_space().gens()
    ecc = EllipticCurveChabauty(E, x)
    ecc.solve(search_bound=3, chabauty_bound=60)
    assert ecc.certificate['status'] != 'proved'


def test_planted_point():
    """If a point of H is left out of H_search, the sieve must keep its
    residue class: here O (n = 0, T = O) in the quartic example."""
    K, E, phi = quartic_example()
    ecc = EllipticCurveChabauty(E, phi)
    sieve = ecc._mordell_weil_sieve(19, [], max_primes=3)
    assert not sieve['success']
    by_torsion = {dt['torsion']: dt['survivors'] for dt in sieve['details']}
    assert by_torsion[E(0)] >= 1


# ----------------------------------------------------------------------

# Run every test_* function (sage runs this file top to bottom).
tests = [v for k, v in list(globals().items())
         if k.startswith('test_') and callable(v)]
failed = 0
for test in tests:
    t0 = time.time()
    try:
        test()
        print("PASS  %-45s %6.1fs" % (test.__name__, time.time() - t0))
    except Exception as err:
        failed += 1
        print("FAIL  %-45s %r" % (test.__name__, err))
print("%s of %s tests passed" % (len(tests) - failed, len(tests)))
