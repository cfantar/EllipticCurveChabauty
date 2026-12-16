
from sage.all import QQ, Infinity, EllipticCurve_from_cubic, prime_range, gcd
from sage.schemes.elliptic_curves.ell_generic import EllipticCurve_generic

class EllipticCurveChabauty:

    def __init__(self, E, phi):
        self.E = E
        self.phi = phi
        self._K = E.base_ring()

        # Maps between the original curve and the Weierstrass curve
        self._to_weierstrass = None
        self._from_weierstrass = None

        # Bring E to Weierstrass form
        self._weierstrass_form()
        

    def __repr__(self) -> str:
        return f"Elliptic Curve Chabauty class for {self.E} for the map {self.phi}"

    def _weierstrass_form(self):
        """
        Replace self.E by an isomorphic curve in Weierstrass form,
        and keep the change of coordinates in both directions.
        """
        # If E is already an elliptic curve in Weierstrass form, do nothing
        if isinstance(self.E, EllipticCurve_generic):
            return

        # E is a cubic polynomial F(x, y, z); Sage finds a point on it
        # and the change of coordinates to Weierstrass form
        f = EllipticCurve_from_cubic(self.E, morphism=True)

        self._to_weierstrass = f              # original curve -> Weierstrass curve
        self._from_weierstrass = f.inverse()  # Weierstrass curve -> original curve
        self.E = f.codomain()                 # the Weierstrass curve


    def _mordell_weil_data(self):
        """
        Compute the rank r of E(K), r independent generators of infinite order,
        the torsion points of E(K), and check the Chabauty condition r <= d - 1.

        :return: (r, generators, torsion_points, condition)
        """
        E, K = self.E, self._K

        # Rank r of E(K)
        r = E.rank()

        # Generators: E.gens() may return extra points that differ only by
        # torsion, so keep r independent points of infinite order.
        # Points are independent when their height pairing matrix has det != 0.
        generators = []
        for P in E.gens():
            if P.order() == Infinity:
                candidate = generators + [P]
                if E.height_pairing_matrix(candidate).det() > 1e-10:
                    generators = candidate
            if len(generators) == r:
                break

        # All torsion points of E(K)
        torsion_points = E.torsion_points()

        # Degree d = [K:Q]
        d = K.absolute_degree()

        # Chabauty condition: r <= d - 1  (True or False)
        condition = r <= d - 1

        return r, generators, torsion_points, condition

    def _phi_value(self, P):
        """
        Value phi(P) for a point P of the Weierstrass curve E.
        Returns an element of K, or Infinity if phi has a pole at P.
        """
        # Move P to the original curve, where phi is defined
        if self._from_weierstrass is not None:
            x0, y0, z0 = self._from_weierstrass(P)
        else:
            x0, y0, z0 = P

        num = self.phi.numerator()(x0, y0, z0)
        den = self.phi.denominator()(x0, y0, z0)

        if den != 0:
            return num / den
        if num != 0:
            return Infinity
        # num = den = 0: phi is 0/0 in these coordinates, use the series instead
        s = self._phi_series_at(P)
        return Infinity if s.valuation() < 0 else s[0]

    def _search_H(self, bound=10):
        """
        Find the points of H = { P in E(K) : phi(P) in P^1(Q) } by a search.

        By Mordell-Weil, every P in E(K) is  P = n_1 G_1 + ... + n_r G_r + T,
        with G_i the generators and T a torsion point. We try all |n_i| <= bound
        and every T, and keep P when phi(P) is rational or oo.

        :param bound: largest |n_i| to try
        :return: list H_search of the points found (on the Weierstrass curve)
        """
        from itertools import product

        E = self.E

        # Generators and torsion points of E(K)
        r, generators, torsion_points, condition = self._mordell_weil_data()

        H_search = []

        # All coefficient vectors (n_1, ..., n_r) with -bound <= n_i <= bound
        for ns in product(range(-bound, bound + 1), repeat=r):

            # n_1 G_1 + ... + n_r G_r   (start the sum at the zero point O = E(0))
            P_free = sum((n * G for n, G in zip(ns, generators)), E(0))

            for T in torsion_points:
                P = P_free + T

                # Keep P if phi(P) is in P^1(Q): either oo or a rational number
                value = self._phi_value(P)
                if value == Infinity or value in QQ:
                    H_search.append(P)

        return H_search


    def _phi_series_at(self, P0, prec=20):
        """
        Expand phi around the point P0 of the Weierstrass curve E.

        Near P0 every point is P0 + Q(t), where Q(t) = (x(t), y(t)) is the
        point of E with local parameter t near O (from the formal group).
        Returns phi(P0 + Q(t)) as a Laurent series in t over K.
        """
        E = self.E
        #E is the Weierstrass curve y² + a₁xy + a₃y = x³ + a₂x² + a₄x + a₆.
        a1, a2, a3, a4, a6 = E.a_invariants()


        # Q(t): coordinates of a point near O, as Laurent series in t
        xt = E.formal().x(prec)
        yt = E.formal().y(prec)

        # P0 + Q(t), using the addition formula on E
        if P0.is_zero():
            X, Y = xt, yt
        else:
            x0, y0 = P0.xy()
            lam = (yt - y0) / (xt - x0)          # slope of the line through P0 and Q(t)
            nu = y0 - lam * x0
            X = lam**2 + a1*lam - a2 - x0 - xt
            Y = -(lam + a1)*X - nu - a3

        # phi is written in the coordinates of the original curve but the point is on the Weierstrass curve,
        # so first move P0 + Q(t) back to the original curve
        if self._from_weierstrass is not None:
            coords = [g(X, Y, 1) for g in self._from_weierstrass.defining_polynomials()]
        else:
            coords = [X, Y, 1]

        # Evaluate phi = numerator / denominator at these coordinates
        return self.phi.numerator()(*coords) / self.phi.denominator()(*coords)

    def _ramification_index(self, P0):
        """
        Ramification index e of phi at P0.

        - If phi(P0) is finite, e = order of vanishing of phi - phi(P0) at P0.
        - If phi(P0) = oo,     e = order of the pole of phi at P0.
        phi is unramified at P0 exactly when e = 1.
        """
        s = self._phi_series_at(P0)
        #s is the series from above, s.valuation() is the lowest power of t that appears in it
        v = s.valuation()

        if v < 0:                  # pole: phi(P0) = oo
            return -v
        phi_P0 = s[0]              # constant term = phi(P0)
        return (s - phi_P0).valuation()

    def _ramification_type(self, P0):
        """
        Returns (e, "unramified") if phi is unramified at P0 (e = 1),
        and     (e, "ramified")   if phi is ramified at P0   (e >= 2).
        """
        e = self._ramification_index(P0)
        if e == 1:
            return e, "unramified"
        else:
            return e, "ramified"

    def _linear_coefficient(self, P0):
        """
        Coefficient a_1 of t in the expansion  phi(P0 + Q(t)) - phi(P0) = a_1 t + a_2 t^2 + ...
        If phi(P0) = oo, phi is replaced by 1/phi (as in Mourao, Section 3.1).
        """
        s = self._phi_series_at(P0)
        if s.valuation() < 0:          # phi(P0) = oo  ->  use 1/phi
            s = 1 / s
        return (s - s[0])[1]           # coefficient of t^1


    def _determine_chabauty_primes(self, points, chabauty_primes_bound=50):
        """
        Odd primes p <= chabauty_primes_bound satisfying, for every P0 in points
        (points of H where phi is unramified), the conditions of Mourao, Section 3.1:

        (p1) p does not ramify in K,
        (p2) E has good reduction at every prime v | p,
        (p3) red_v(P0) is not a ramification point of the reduced map phi_v, for every v | p.

        :return: list of primes p
        """
        E, K = self.E, self._K

        disc_K = K.discriminant()      # p ramifies in K  <=>  p | disc(K)
        N = E.conductor()              # conductor of E: an ideal of O_K
        N_norm = N.norm()              # some v | p divides N  <=>  p | Norm(N)
        Delta = E.discriminant()       # discriminant of our Weierstrass model

        # a_1 for every point P0 (computed once, it does not depend on p)
        linear_coeffs = [self._linear_coefficient(P0) for P0 in points]

        good_primes = []
        for p in prime_range(3, chabauty_primes_bound + 1):    # odd primes only

            # (p1) p unramified in K
            #disc_K % p is the remainder of disc(K) divided by p. If it's 0, p divides disc(K), so p ramifies and is rejected.
            if disc_K % p == 0:
                continue

            # (p2) good reduction at every v | p
            #If p divides Norm(N), some prime ideal p above p divides the conductor, so E has bad reduction there, and p is rejected.
            if N_norm % p == 0:
                continue

            primes_above_p = K.primes_above(p)                  # the ideals v | p

            # Our Weierstrass model must itself have good reduction at v,
            # so that t is a well-behaved uniformizer at P0 (needed for (p3))
            #Delta.valuation(v) counts how many times 𝔭 divides Δ,
            if any(Delta.valuation(v) != 0 for v in primes_above_p):
                continue

            # (p3) phi_v unramified at red_v(P0)  <=>  a_1 is a unit at v
            if all(a1.valuation(v) == 0
                   for a1 in linear_coeffs
                   for v in primes_above_p):
                good_primes.append(p)

        return good_primes

    def _splitting_type(self, p):
        """
        How the rational prime p factors in O_K:
          "split"     p O_K = p_1 ... p_d   (d = [K:Q] distinct primes, each of norm p)
          "inert"     p O_K = p             (one prime, of norm p^d)
          "ramified"  some p_i appears with exponent > 1
          "other"     unramified, but neither split nor inert
        """
        K = self._K
        d = K.absolute_degree()
        primes_above_p = K.primes_above(p)

        # ramification indices e_i and residue degrees f_i of the primes p_i | p
        e = [P.ramification_index() for P in primes_above_p]
        f = [P.residue_class_degree() for P in primes_above_p]

        if any(ei > 1 for ei in e):
            return "ramified"
        if len(primes_above_p) == d:          # d primes, all with f_i = 1
            return "split"
        if len(primes_above_p) == 1:          # one prime with f = d
            return "inert"
        return "other"

    def _leading_coefficient(self, P0):
        """
        Write  phi(P0 + Q(t)) - phi(P0) = a_e t^e + ...   (phi replaced by 1/phi if phi(P0) = oo).
        Returns (e, a_e): the ramification index and the first nonzero coefficient.
        """
        s = self._phi_series_at(P0)
        if s.valuation() < 0:          # phi(P0) = oo  ->  use 1/phi
            s = 1 / s
        s = s - s[0]                   # remove the constant term phi(P0)
        e = s.valuation()              # lowest power of t
        return e, s[e]

    def _determine_chabauty_primes_ramified(self, points, chabauty_primes_bound=50):
        """
        Odd primes p <= chabauty_primes_bound for the ramified case (Mourao, Section 3.2):
        for every P0 in points (points of H where phi is ramified, e = e_phi(P0) >= 2)

        (p1)split  p splits completely in O_K and gcd(p, e) = 1,  or
        (p1)inert  p is inert in O_K  (only allowed when [K:Q] = 2),
        (p2)       E has good reduction at every prime v | p,
        (p3)ram    the reduced map has the same ramification index e at red_v(P0), for every v | p.

        :return: list of pairs (p, "split") or (p, "inert")
        """
        E, K = self.E, self._K
        d = K.absolute_degree()

        N_norm = E.conductor().norm()           # for (p2)
        Delta = E.discriminant()                # our Weierstrass model must be good at v

        # (e, a_e) for every ramified point P0 (does not depend on p)
        leading = [self._leading_coefficient(P0) for P0 in points]

        good_primes = []
        for p in prime_range(3, chabauty_primes_bound + 1):    # odd primes only

            # (p1) split or inert
            kind = self._splitting_type(p)
            if kind == "split":
                if any(gcd(p, e) != 1 for e, a_e in leading):
                    continue
            elif kind == "inert":
                if d != 2:                       # inert primes only for quadratic K
                    continue
            else:
                continue

            # (p2) good reduction at every v | p
            if N_norm % p == 0:
                continue

            primes_above_p = K.primes_above(p)
            if any(Delta.valuation(v) != 0 for v in primes_above_p):
                continue

            # (p3)ram  ramification index stays e mod v  <=>  a_e is a unit at v
            if all(a_e.valuation(v) == 0
                   for e, a_e in leading
                   for v in primes_above_p):
                good_primes.append((p, kind))

        return good_primes

    def _compute_uniformize(self, P0):
        """
        Well-behaved uniformizer at the point P0 of the Weierstrass curve E.

        tau(P) = t(P - P0),  where t = -x/y is the local parameter of E at O.
        - tau(P0) = 0,
        - P lies in the residue disk of P0 mod v  <=>  tau(P) is divisible by v,
        - it is the same parameter t as in _phi_series_at:  P = P0 + Q(t)  <=>  t = tau(P).

        :return: the function tau (a Python function: point of E -> element of K)
        """
        def tau(P):
            Q = P - P0                    # move P0 to O
            #Q = P - P0 subtracts P₀ using the group law of E
            if Q.is_zero():               # P = P0
                return self._K(0)
            x, y = Q.xy()
            return -x / y                 # local parameter t = -x/y at O
        return tau

    

    def _residue_disk_computation(self, P0):
        tP = self._compute_uniformize(P0)
        pass

    def _mordell_weil_sieve(self):
        pass

    def solve(self, chabauty_primes_bound=50):
        """
        This function applies Elliptic Curve Chabauty method in order to compute the points P on E over K
        such that phi(P) lies in Q.

        :return: List of points P on E over K
        """
        chabauty_primes = self._determine_chabauty_primes(chabauty_primes_bound=chabauty_primes_bound)
        self._residue_disk_computation()






    

