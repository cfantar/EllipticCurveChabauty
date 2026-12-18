r"""
Elliptic Curve Chabauty over number fields, following

    M. Mourão, "Extending Elliptic Curve Chabauty to higher genus curves",
    manuscripta math. 143 (2014), 355-377.

The paper works with a curve C of genus g; this module is the case g = 1,
C = E an elliptic curve. The dictionary between the paper and this code is:

    paper (genus g)                    here (genus 1)
    ---------------------------------  ----------------------------------------
    C / K                              E / K, a Weierstrass model
    Jacobian J, iota(P) = [P - Q]      J = E, base point O, iota = identity
    [P - P0] in J(K)                   P - P0 in E(K)  (group law)
    basis w_1..w_g of 1-forms          the invariant differential dx/(2y+a1x+a3)
    Coleman integral from P0 to P      log_v(P - P0), the p-adic elliptic log
    L = <D_1..D_r>, index N            generators G_1..G_r and torsion, N = 1
    rank condition r <= d*g - 1        r <= d - 1,  d = [K : Q]

PROBLEM (1.1). Given a number field K of degree d, an elliptic curve E / K and a
non-constant morphism psi : E -> P^1 defined over K, determine

        H = { P in E(K) : psi(P) in P^1(Q) }.

STRATEGY (Section 2 of the paper).
  1. Search: find H_search, a set of points of H.
  2. Chabauty (Section 3): fix one odd prime p0. For every P0 in H_search prove
     that the residue class of P0 mod p0 contains no other point of H
     (Theorem 3.4, 3.7 or 3.9 depending on whether psi is ramified at P0 and
     on how p0 splits in K).
  3. Mordell-Weil sieve (Section 4, Theorem 4.1): prove that the remaining
     residue classes mod p0 that could contain points of H contain none.
  Steps 2 and 3 together prove H = H_search.

Two facts are used again and again (see docs/PLAN.md, Section 0):

  (F1) In the parameter t = -x/y at O, the formal logarithm of E is
       L(T) = T + c_2 T^2 + ...; its linear coefficient is 1. Hence
       log(P - P0) = T + O(T^2) where T = t(P - P0).
  (F2) If psi is unramified at P0 and S(T) = psi(P0 + Q(T)) - psi(P0)
       = a_1 T + a_2 T^2 + ..., then T = tau / a_1 + O(tau^2) for
       tau = psi - psi(P0), so log(P - P0) = (1/a_1) tau + O(tau^2):
       the constant alpha of Lemma 3.3 is 1 / a_1.
"""

from itertools import product
from math import ceil, log as real_log

from sage.all import (QQ, ZZ, GF, Qp, Qq, Zp, Infinity, Integer, PolynomialRing,
                      matrix, vector, identity_matrix, prime_range, gcd,
                      EllipticCurve, EllipticCurve_from_cubic)
from sage.schemes.elliptic_curves.ell_generic import EllipticCurve_generic


class EllipticCurveChabauty:
    r"""
    Elliptic Curve Chabauty for the set H = { P in E(K) : psi(P) in P^1(Q) }.

    INPUT:

    - ``E`` -- an elliptic curve over an absolute number field K, or a plane
      cubic F(x, y, z) over K (it is then put in Weierstrass form).

    - ``phi`` -- the morphism psi : E -> P^1, in one of these forms, written in
      the coordinates x, y, z of the curve you passed:

        * a pair (F, G) of homogeneous polynomials of the same degree:
          psi = (F : G);
        * one homogeneous polynomial F of degree k: psi = (F : z^k);
          for example  a*x + b*z  means the affine function a*x + b;
        * a quotient F/G of homogeneous polynomials of the same degree;
        * a polynomial or quotient in two variables (x, y): the affine
          function psi(x, y), homogenised with z.

    - ``generators`` -- (optional) points of infinite order that generate E(K)
      modulo torsion. Use it when Sage cannot compute E(K) itself.

    - ``saturate`` -- (default True) saturate the generators with
      ``E.saturation``, so that they generate E(K) / torsion (index N = 1,
      which the sieve needs).

    - ``base_point`` -- (optional) a point on the cubic, used only when ``E``
      is a cubic polynomial.

    - ``prec`` -- p-adic working precision (default 30).

    - ``series_prec`` -- precision of the Laurent series of psi (default 20).

    EXAMPLES::

        sage: t = polygen(QQ, 't')
        sage: K.<beta> = NumberField(t^4 - 5*t^2 + 5)
        sage: E = EllipticCurve(K, [0, -5, 0, 5, 0])
        sage: x, y, z = E.ambient_space().gens()
        sage: phi = ((6*beta - 2*beta^3)*x + (3*beta^3 - 10*beta)*z)/5
        sage: ecc = EllipticCurveChabauty(E, phi)      # not tested
        sage: ecc.solve()                              # not tested
        [(0 : 1 : 0)]
        sage: ecc.certificate['status']                # not tested
        'proved'
    """

    # ------------------------------------------------------------------
    # 1. Input and normalisation
    # ------------------------------------------------------------------

    def __init__(self, E, phi, generators=None, saturate=True, base_point=None,
                 prec=30, series_prec=20):
        self._user_curve = E               # the curve exactly as the user gave it
        self._prec = prec                  # p-adic precision
        self._series_prec = series_prec    # Laurent series precision
        self._saturate = saturate
        self._user_generators = generators

        # Maps between the user's curve and the Weierstrass curve self.E.
        # They stay None when the user already gave a Weierstrass curve.
        self._to_weierstrass = None
        self._from_weierstrass = None
        self.E = E
        self._weierstrass_form(base_point)

        # The base field K must be an absolute number field (or Q).
        self._K = self.E.base_ring()
        if self._K is not QQ and not self._K.is_absolute():
            raise ValueError("K must be an absolute number field; "
                             "use K.absolute_field() first")
        self._d = self._K.absolute_degree()          # d = [K : Q]

        # psi = (F : G), F and G homogeneous in the coordinates of self.E.
        self.phi = phi
        self._F, self._G = self._normalize_phi(phi)

        # Caches: each of these is computed once and then reused.
        self._mw = None             # Mordell-Weil data (Step 2)
        self._completion_cache = {} # p -> list of completions K_v, v | p
        self._log_cache = {}        # p -> p-adic logs of the generators
        self._formal_log_cache = {} # number of terms -> formal log over K
        self._sieve_cache = {}      # l -> data for the sieve at the prime l

        # Filled by solve(): everything needed to check the proof.
        self.certificate = None

    def __repr__(self):
        return ("Elliptic Curve Chabauty for psi = (%s : %s) on %s"
                % (self._F, self._G, self.E))

    def _weierstrass_form(self, base_point=None):
        """
        Replace self.E by an isomorphic curve in Weierstrass form and keep the
        change of coordinates in both directions.
        """
        # Already an elliptic curve in Weierstrass form: nothing to do.
        if isinstance(self.E, EllipticCurve_generic):
            return

        # self.E is a cubic polynomial F(x, y, z). Sage finds the change of
        # coordinates to Weierstrass form (using base_point if given).
        f = EllipticCurve_from_cubic(self.E, base_point, morphism=True)
        self._to_weierstrass = f              # user's curve -> Weierstrass curve
        self._from_weierstrass = f.inverse()  # Weierstrass curve -> user's curve
        self.E = f.codomain()

    def _normalize_phi(self, phi):
        """
        Return (F, G): homogeneous polynomials of the same degree in the
        coordinate ring of the Weierstrass curve self.E, with psi = (F : G).

        Why: a polynomial is not a function on P^2 unless it is homogeneous of
        degree 0, so psi has to be stored as a quotient of two forms. Writing it
        directly in the coordinates of self.E means we never have to move points
        back to the user's curve to evaluate psi.
        """
        # --- split phi into numerator F and denominator G -----------------
        if isinstance(phi, (tuple, list)):
            if len(phi) != 2:
                raise ValueError("phi as a tuple must be a pair (F, G)")
            F, G = phi
        else:
            if phi.parent().is_field():      # an element of Frac(K[x,y,z])
                F, G = phi.numerator(), phi.denominator()
            else:                            # a polynomial
                F, G = phi, None

        # --- the coordinates of the user's curve, written on self.E --------
        # If the user gave a cubic, the user's x, y, z are polynomials in the
        # Weierstrass coordinates (the defining polynomials of the inverse map).
        S = self.E.ambient_space().coordinate_ring()
        if self._from_weierstrass is None:
            target = list(S.gens())
        else:
            target = [S(g) for g in self._from_weierstrass.defining_polynomials()]

        nvars = F.parent().ngens()

        if nvars == 2:
            # Affine phi(x, y). Homogenise F and G with z to the same degree D.
            if G is None:
                G = F.parent()(1)
            D = max(F.total_degree(), G.total_degree())
            Fh = self._homogenize_affine(F, D, target)
            Gh = self._homogenize_affine(G, D, target)
        elif nvars == 3:
            # Projective phi in x, y, z.
            if G is None:
                # A single form F of degree k means (F : z^k).
                G = F.parent().gens()[2] ** F.degree()
            G = F.parent()(G)
            if not (F.is_homogeneous() and G.is_homogeneous()):
                raise ValueError("F and G must be homogeneous")
            if F.degree() != G.degree():
                raise ValueError("F and G must have the same degree")
            Fh, Gh = F(*target), G(*target)
        else:
            raise ValueError("phi must be written in 2 (affine) or 3 "
                             "(projective) variables")

        if Gh == 0:
            raise ValueError("the denominator of phi is zero")
        return S(Fh), S(Gh)

    def _homogenize_affine(self, poly, D, target):
        """
        Homogenise poly(x, y) to degree D:  sum c x^i y^j z^(D-i-j),
        with x, y, z replaced by the polynomials in ``target``.
        """
        X, Y, Z = target
        result = 0
        for (i, j), c in poly.dict().items():
            result += self._K(c) * X**i * Y**j * Z**(D - i - j)
        return result

    def _to_user_point(self, P):
        """Point of self.E -> the same point on the user's curve."""
        if self._from_weierstrass is None:
            return P
        return self._from_weierstrass(P)

    def _to_weierstrass_point(self, P):
        """Point (or coordinates) on the user's curve -> point of self.E."""
        if self._to_weierstrass is None:
            return self.E(P)
        return self._to_weierstrass(self._to_weierstrass.domain()(P))

    # ------------------------------------------------------------------
    # 2. Mordell-Weil data
    # ------------------------------------------------------------------

    def _mordell_weil_data(self):
        """
        Rank r, generators G_1..G_r of E(K) modulo torsion, the torsion points,
        and the rank condition r <= d - 1 (r <= d*g - 1 with g = 1).

        Returns a dict with keys 'rank', 'gens', 'torsion', 'd', 'condition',
        'saturated'. Computed once, then cached.
        """
        if self._mw is not None:
            return self._mw

        E = self.E
        torsion = list(E.torsion_points())

        if self._user_generators is not None:
            # The user's points (on their own curve) moved to self.E.
            points = [self._to_weierstrass_point(P) for P in self._user_generators]
            points = [P for P in points if not P.has_finite_order()]
            gens = self._independent_subset(points)
            if len(gens) != len(points):
                raise ValueError("the given generators are not independent")
            r = len(gens)
        else:
            # Sage's 2-descent over number fields. It raises an error if the
            # upper and lower bounds for the rank do not meet.
            try:
                r = E.rank()
            except (ValueError, RuntimeError) as err:
                raise ValueError("Sage could not determine the rank of E(K) "
                                 "(rank bounds %s). Pass generators=[...] "
                                 "instead. Original error: %s"
                                 % (E.rank_bounds(), err))
            # E.gens() may contain torsion points or points that differ only
            # by torsion: keep an independent set of points of infinite order.
            points = [P for P in E.gens() if not P.has_finite_order()]
            gens = self._independent_subset(points)
            if len(gens) != r:
                raise ValueError("found %s independent points but the rank is "
                                 "%s; pass generators=[...]" % (len(gens), r))

        # Saturation: after it, gens generate E(K) / torsion, so the index N
        # of L = <gens> + torsion in E(K) is 1 (needed by Theorem 4.1 (iii)).
        saturated = False
        if self._saturate and r > 0:
            gens, index, _ = E.saturation(gens)
            gens = list(gens)
            saturated = True

        d = self._d
        self._mw = {'rank': r,
                    'gens': gens,
                    'torsion': torsion,
                    'd': d,
                    'condition': r <= d - 1,
                    'saturated': saturated}
        return self._mw

    def _independent_subset(self, points, tol=1e-8):
        """
        Greedy choice of linearly independent points.

        Points are independent when their height pairing matrix is
        non-singular. To make the test independent of the size of the heights
        we use the Hadamard ratio det(M) / prod(M_ii), which lies in (0, 1] for
        independent points and is 0 for dependent ones.
        """
        chosen = []
        for P in points:
            candidate = chosen + [P]
            M = self.E.height_pairing_matrix(candidate)
            diag = 1
            for i in range(M.nrows()):
                diag *= M[i, i]
            if diag > 0 and M.det() / diag > tol:
                chosen = candidate
        return chosen

    # ------------------------------------------------------------------
    # 3. Evaluating psi and searching for points
    # ------------------------------------------------------------------

    def _phi_value(self, P):
        """
        psi(P) for a point P of self.E: an element of K, or Infinity.
        """
        coords = [self._K(c) for c in P]   # projective coordinates (x : y : z)
        num = self._F(*coords)
        den = self._G(*coords)
        if den != 0:
            return num / den
        if num != 0:
            return Infinity
        # F(P) = G(P) = 0: this representation of psi is 0/0 at P.
        # Use the Laurent expansion of psi at P instead.
        s = self._phi_series(P)
        return Infinity if s.valuation() < 0 else s[0]

    @staticmethod
    def _is_in_P1Q(value):
        """True if value (an element of K, or Infinity) lies in P^1(Q)."""
        if value == Infinity:
            return True
        try:
            return value.is_rational()
        except AttributeError:
            return value in QQ

    def _search_H(self, bound=5):
        """
        Search for points of H = { P in E(K) : psi(P) in P^1(Q) }.

        Every P in E(K) is P = n_1 G_1 + ... + n_r G_r + T with T torsion. We
        try every |n_i| <= bound and every T.

        Returns a list of dicts with keys
          'point' : the point P (on self.E),
          'n'     : the tuple (n_1, ..., n_r),
          'torsion': the torsion point T,
          'value' : psi(P).
        The coefficients n are kept because the sieve needs them.
        """
        mw = self._mordell_weil_data()
        gens, torsion, r = mw['gens'], mw['torsion'], mw['rank']
        O = self.E(0)

        found = []
        for n in product(range(-bound, bound + 1), repeat=r):
            # n_1 G_1 + ... + n_r G_r  (the sum starts at the zero point O)
            P_free = sum((ni * G for ni, G in zip(n, gens)), O)
            for T in torsion:
                P = P_free + T
                value = self._phi_value(P)
                if self._is_in_P1Q(value):
                    found.append({'point': P,
                                  'n': tuple(Integer(c) for c in n),
                                  'torsion': T,
                                  'value': value})
        return found

    # ------------------------------------------------------------------
    # 4. Local expansions at a point P0
    # ------------------------------------------------------------------

    def _phi_series(self, P0, prec=None):
        """
        Laurent expansion of psi around the point P0 of self.E.

        Near P0 every point is P0 + Q(T), where Q(T) = (x(T), y(T)) is the point
        with parameter t = -x/y equal to T (the formal group of E). So T is the
        well-behaved uniformiser T(P) = t(P - P0) at P0.

        Returns psi(P0 + Q(T)) as a Laurent series in T over K.
        """
        if prec is None:
            prec = self._series_prec
        E = self.E
        a1, a2, a3, a4, a6 = E.a_invariants()

        # Extra precision: substituting into F and G and dividing loses terms.
        work = prec + 2 * max(self._F.degree(), self._G.degree()) + 10

        # Q(T): coordinates of the point near O with parameter T.
        formal = E.formal_group()
        xt = formal.x(work)
        yt = formal.y(work)

        if P0.is_zero():
            X, Y = xt, yt
        else:
            # P0 + Q(T) by the addition law on a general Weierstrass curve
            #   lambda = (y2 - y1)/(x2 - x1),   nu = y1 - lambda x1,
            #   x3 = lambda^2 + a1 lambda - a2 - x1 - x2,
            #   y3 = -(lambda + a1) x3 - nu - a3.
            x0, y0 = P0.xy()
            lam = (yt - y0) / (xt - x0)
            nu = y0 - lam * x0
            X = lam**2 + a1 * lam - a2 - x0 - xt
            Y = -(lam + a1) * X - nu - a3

        return self._F(X, Y, 1) / self._G(X, Y, 1)

    def _local_data(self, P0):
        """
        Everything about psi near P0 that Chabauty needs.

        Returns a dict with keys
          'point'  : P0,
          'value'  : psi(P0) (an element of K, or Infinity),
          'flip'   : True if psi(P0) = oo; then psi is replaced by 1/psi,
                     as the paper does in Sections 3.1 and 3.2,
          'series' : S(T) = psi~(P0 + Q(T)) - psi~(P0), psi~ = psi or 1/psi,
          'e'      : the ramification index e = valuation of S,
          'lead'   : a_e, the first non-zero coefficient of S
                     (upsilon in Lemmas 3.6 and 3.8),
          'alpha'  : 1/a_1 if e = 1 (fact F2), else None.
        """
        s = self._phi_series(P0)
        if s.valuation() < 0:
            flip, value = True, Infinity
            s = 1 / s               # 1/psi has a zero at P0
        else:
            flip, value = False, s[0]
        S = s - s[0]                # remove the constant term psi~(P0)

        if S.is_zero() or S.valuation() >= S.prec():
            raise ValueError("psi looks constant near %s: increase "
                             "series_prec, or check phi" % (P0,))
        e = S.valuation()
        lead = S[e]
        if S.prec() - e < 2:
            raise ValueError("series precision too small at %s; increase "
                             "series_prec" % (P0,))
        return {'point': P0,
                'value': value,
                'flip': flip,
                'series': S,
                'e': e,
                'lead': lead,
                'alpha': 1 / lead if e == 1 else None}

    def _compute_uniformize(self, P0):
        """
        The well-behaved uniformiser at P0:  tau(P) = t(P - P0), t = -x/y.

        tau(P0) = 0, and P lies in the residue class of P0 mod v exactly when
        tau(P) is divisible by v. It is the parameter T of _phi_series:
        P = P0 + Q(T)  <=>  T = tau(P).
        """
        def tau(P):
            Q = P - P0                      # subtract P0 with the group law
            if Q.is_zero():
                return self._K(0)
            x, y = Q.xy()
            return -x / y
        return tau

    # ------------------------------------------------------------------
    # 5. Choosing the Chabauty prime
    # ------------------------------------------------------------------

    def _model_is_good_at(self, v):
        """
        The Weierstrass model self.E has good reduction at the prime ideal v:
        all a-invariants are v-integral and the discriminant is a v-unit.

        This is condition (p2) for *this model*. It is what makes t = -x/y
        (and so T = t(P - P0)) a well-behaved uniformiser at every point.
        """
        if any(a != 0 and a.valuation(v) < 0 for a in self.E.a_invariants()):
            return False
        return self.E.discriminant().valuation(v) == 0

    @staticmethod
    def _series_integral_at(S, v):
        """All coefficients of the Laurent series S (to its precision) are
        v-integral, so that psi reduces well near P0 mod v."""
        for i in range(S.valuation(), S.prec()):
            c = S[i]
            if c != 0 and c.valuation(v) < 0:
                return False
        return True

    def _splitting_type(self, p):
        """
        How the rational prime p factors in O_K:
          'split'    p O_K = p_1 ... p_d  (d distinct primes of norm p),
          'inert'    p O_K is prime        (norm p^d),
          'ramified' some p_i has exponent > 1,
          'other'    unramified, but neither split nor inert.
        """
        K = self._K
        primes_above_p = K.primes_above(p)
        if any(P.ramification_index() > 1 for P in primes_above_p):
            return 'ramified'
        if len(primes_above_p) == self._d:
            return 'split'
        if len(primes_above_p) == 1:
            return 'inert'
        return 'other'

    def _chabauty_prime_candidates(self, local_data, bound):
        """
        Odd primes p <= bound that can be used for EVERY point of H_search.

        One prime p0 must work for all points, because the sieve removes
        residue classes modulo a single prime. For every v | p we require:

          (p1)     p unramified in K;
          (p2)     the model is good at v (see _model_is_good_at);
          series   the series S of every P0 is v-integral;
          unramified P0 (e = 1):
          (p3)     a_1 is a v-unit (red_v(P0) is not a ramification point);
          ramified P0 (e >= 2), Section 3.2:
          (p1)split  p splits completely and gcd(p, e) = 1, or
          (p1)inert  p is inert and d = 2;
          (p3)ram    a_e is a v-unit (the reduced map has the same index e).
        """
        K, d = self._K, self._d
        disc_K = K.discriminant()
        candidates = []
        for p in prime_range(3, bound + 1):          # odd primes only
            if disc_K % p == 0:                      # (p1): p ramified in K
                continue
            primes_above_p = K.primes_above(p)
            if not all(self._model_is_good_at(v) for v in primes_above_p):
                continue                             # (p2)
            kind = self._splitting_type(p)

            ok = True
            for loc in local_data:
                if not all(self._series_integral_at(loc['series'], v)
                           for v in primes_above_p):
                    ok = False
                    break
                e = loc['e']
                if e >= 2:
                    # (p1)split or (p1)inert
                    if kind == 'split' and gcd(p, e) == 1:
                        pass
                    elif kind == 'inert' and d == 2:
                        pass
                    else:
                        ok = False
                        break
                # (p3) for e = 1 and (p3)ram for e >= 2: a_e is a v-unit
                if not all(loc['lead'].valuation(v) == 0 for v in primes_above_p):
                    ok = False
                    break
            if ok:
                candidates.append(p)
        return candidates

    # ------------------------------------------------------------------
    # 6. Completions K_v and coordinates
    # ------------------------------------------------------------------

    def _completions(self, p):
        """
        For each prime v | p (p unramified): the completion K_v and an
        embedding sigma_v : K -> K_v.

        K_v = Qp(p) if the residue degree f_v is 1, and the unramified
        extension Qq(p^f_v) otherwise. sigma_v sends the generator of K to a
        root of the defining polynomial of K in K_v. A root belongs to v exactly
        when sigma_v maps the generators of v into the maximal ideal. For
        f_v > 1 there are f_v such roots (Frobenius conjugates); we take one
        and use the same one everywhere.

        Returns a list of dicts with keys 'v', 'f', 'ring', 'emb', 'k' (residue
        field), 'Ev' (E over K_v), 'm' (#E(k_v)), 'log_coeffs' (filled later).
        """
        if p in self._completion_cache:
            return self._completion_cache[p]

        K = self._K
        fK = K.defining_polynomial()
        comps = []
        for v in K.primes_above(p):
            fv = v.residue_class_degree()
            if fv == 1:
                R = Qp(p, self._prec)
            else:
                R = Qq(p**fv, self._prec, names='a')

            emb = None
            for root in fK.change_ring(R).roots(multiplicities=False):
                cand = K.hom([root])
                if all(cand(g).valuation() > 0 for g in v.gens()):
                    emb = cand
                    break
            if emb is None:
                raise RuntimeError("no embedding of K into the completion at %s"
                                   % (v,))

            k = K.residue_field(v)
            Ek = EllipticCurve(k, [k(a) for a in self.E.a_invariants()])
            Ev = EllipticCurve(R, [emb(a) for a in self.E.a_invariants()])
            comps.append({'v': v, 'f': fv, 'ring': R, 'emb': emb, 'k': k,
                          'Ev': Ev, 'm': Ek.cardinality(), 'log_coeffs': None})
        self._completion_cache[p] = comps
        return comps

    def _coords(self, x, comp):
        """
        Coordinates of x in K_v with respect to the integral basis
        theta = (1, a, ..., a^(f-1)) of O_v over Z_p: a list of f elements of
        Qp. (For f = 1 this is just [x].)
        """
        p, f = comp['v'].smallest_integer(), comp['f']
        Qpp = Qp(p, self._prec)
        if f == 1:
            return [Qpp(x)]
        coeffs = list(x.polynomial().list()) if x != 0 else []
        coeffs = [Qpp(c) for c in coeffs]
        return coeffs + [Qpp(0)] * (f - len(coeffs))

    # ------------------------------------------------------------------
    # 7. p-adic elliptic logarithms
    # ------------------------------------------------------------------

    def _formal_log(self, M):
        """The formal logarithm of E over K, as a power series in t = -x/y,
        computed exactly to M terms (fact F1: it starts with t)."""
        if M not in self._formal_log_cache:
            self._formal_log_cache[M] = self.E.formal_group().log(M)
        return self._formal_log_cache[M]

    def _padic_log(self, P, comp):
        """
        log_v(P) in K_v, for a point P of E(K):

            log_v(P) = L( t(m P) ) / m,     m = #E(k_v).

        m P lies in the kernel of reduction E_1(K_v), where t = -x/y has
        valuation >= 1 and the formal log L converges. Because log is a
        homomorphism, log_v(P) = log_v(mP) / m.

        m P is computed in E(K_v), never in E(K): there the height of m P grows
        like m^2 and m is about p^f.
        """
        p = comp['v'].smallest_integer()
        R, emb, Ev, m = comp['ring'], comp['emb'], comp['Ev'], comp['m']
        if P.is_zero():
            return R(0)

        # Number of terms of L: the term T^n/n has valuation >= n - log_p(n),
        # so about prec + log_p(prec) + 3 terms give full precision.
        M = self._prec + int(ceil(real_log(self._prec) / real_log(p))) + 3
        if comp['log_coeffs'] is None or len(comp['log_coeffs']) < M:
            L = self._formal_log(M)
            comp['log_coeffs'] = [emb(c) for c in L.padded_list(M)]
        coeffs = comp['log_coeffs']

        x, y = P.xy()
        Pv = Ev(emb(x), emb(y))
        Q = m * Pv
        if Q.is_zero():
            raise ValueError("P is torsion: its logarithm is 0")
        T = -Q[0] / Q[1]
        if T.valuation() < 1:
            raise ArithmeticError("t(mP) is not in the maximal ideal; "
                                  "increase prec")
        # Horner evaluation of L(T) = sum c_n T^n.
        value = R(0)
        for c in reversed(coeffs):
            value = value * T + c
        return value / m

    def _generator_logs(self, p):
        """
        For each completion v | p, the theta-coordinates of log_v(G_q) for all
        generators: logs[i][q] is the coordinate list of log_{v_i}(G_q).
        Torsion points have log 0, so they never enter the Chabauty equations.
        """
        if p not in self._log_cache:
            gens = self._mordell_weil_data()['gens']
            comps = self._completions(p)
            self._log_cache[p] = [[self._coords(self._padic_log(G, comp), comp)
                                   for G in gens] for comp in comps]
        return self._log_cache[p]

    # ------------------------------------------------------------------
    # 8. Linear algebra over Z_p
    # ------------------------------------------------------------------

    def _scaled_matrix(self, rows, p):
        """
        Given rows of a matrix A with entries in Qp, return (h, A') where h is
        the smallest integer such that p^h A has entries in Z_p, and A' = p^h A
        with entries in Z_p (capped absolute precision).
        """
        vals = [x.valuation() for row in rows for x in row if not x.is_zero()]
        h = -min(vals) if vals else 0
        ZCA = Zp(p, self._prec, type='capped-abs')
        scale = Integer(p)**h
        return h, [[ZCA(scale * x) for x in row] for row in rows]

    def _zp_hermite(self, rows, p):
        """
        Row reduction of a matrix M over Z_p by a unimodular matrix U.

        Returns (U, UM, j): U in GL_n(Z_p), UM = U*M in echelon form, and j the
        number of zero rows of UM (they are the last j rows).

        The paper takes the Hermite Normal Form A~ = U (p^h A). Theorems 3.4,
        3.7 and 3.9 only use that U is unimodular over Z_p and that the last j
        rows of U (p^h A) vanish, so an echelon form is enough. We do the
        elimination ourselves: Sage's left_kernel() is not implemented over Z_p,
        and its smith_form() can return a U with entries 1/p, which is not
        unimodular over Z_p.

        Pivot rule: in each column take the entry of smallest valuation. Then
        every multiplier M[i][col] / pivot is in Z_p, so all row operations,
        and hence U, are defined over Z_p.
        """
        n = len(rows)
        ncols = len(rows[0]) if n else 0
        ZCA = Zp(p, self._prec, type='capped-abs')
        M = [list(row) for row in rows]
        U = [[ZCA(1) if i == j else ZCA(0) for j in range(n)] for i in range(n)]

        row = 0
        for col in range(ncols):
            if row >= n:
                break
            # pivot: smallest valuation in this column, rows row..n-1
            best = None
            for i in range(row, n):
                x = M[i][col]
                if x.is_zero():
                    continue
                if best is None or x.valuation() < M[best][col].valuation():
                    best = i
            if best is None:          # column is zero (to precision)
                continue
            M[row], M[best] = M[best], M[row]
            U[row], U[best] = U[best], U[row]

            piv = M[row][col]
            k = piv.valuation()
            unit_inv = piv.unit_part().inverse_of_unit()
            for i in range(row + 1, n):
                x = M[i][col]
                if x.is_zero():
                    continue
                # c = x / piv = p^(v(x) - k) * unit(x) / unit(piv), in Z_p
                c = Integer(p)**(x.valuation() - k) * x.unit_part() * unit_inv
                M[i] = [M[i][t] - c * M[row][t] for t in range(ncols)]
                U[i] = [U[i][t] - c * U[row][t] for t in range(n)]
            row += 1

        j = n - row
        return U, M, j

    @staticmethod
    def _mod_p(x, p):
        """Reduction mod p of a p-adic integer (or an integer)."""
        if hasattr(x, 'lift'):
            return GF(p)(x.lift())
        return GF(p)(x)

    # ------------------------------------------------------------------
    # 9. Theorem 3.4: unramified case
    # ------------------------------------------------------------------

    def _chabauty_unramified(self, loc, p):
        """
        Theorem 3.4 for a point P0 where psi is unramified (e = 1).

        For P in B_p(P0) with psi(P) rational, t = psi(P) - psi(P0) (or
        1/psi(P)) is a rational number with t in p Z_p, the SAME for all v | p.
        Writing P - P0 = n_1 G_1 + ... + n_r G_r + T and taking logs at every
        v | p (Lemma 3.3 and fact F2):

            n_1 log_v(G_1) + ... + n_r log_v(G_r) = alpha t + beta t^2.

        Taking theta-coordinates at all v | p gives A n = t w + t^2 w', with
        A a d x r matrix over Qp and w in Z_p^d (coordinates of alpha = 1/a_1).
        Multiply by U with U (p^h A) in echelon form: the last j rows give
        0 = t E + t^2 w''. If E = (last j entries of U w) is non-zero mod p,
        dividing by p^s (s = ord_p t) and reducing mod p is a contradiction.
        So B_p(P0) contains no other point of H.
        """
        r = self._mordell_weil_data()['rank']
        comps = self._completions(p)
        logs = self._generator_logs(p)

        A_rows, w = [], []
        for comp, comp_logs in zip(comps, logs):
            alpha_coords = self._coords(comp['emb'](loc['alpha']), comp)
            for c in range(comp['f']):
                A_rows.append([comp_logs[q][c] for q in range(r)])
                w.append(alpha_coords[c])

        h, A_scaled = self._scaled_matrix(A_rows, p)
        U, _, j = self._zp_hermite(A_scaled, p)
        ZCA = Zp(p, self._prec, type='capped-abs')
        w = [ZCA(x) for x in w]                       # alpha is a unit
        n = len(A_rows)

        # E_p(P0) = { last j entries of U w }
        E_vec = [sum((U[i][t] * w[t] for t in range(n)), ZCA(0))
                 for i in range(n - j, n)]
        success = j > 0 and any(x.valuation() == 0 for x in E_vec)
        return {'theorem': '3.4', 'p': p, 'e': 1, 'h': h, 'j': j,
                'E': [self._mod_p(x, p) for x in E_vec],
                'success': success}

    # ------------------------------------------------------------------
    # 10. Theorem 3.7: ramified case, p splits completely
    # ------------------------------------------------------------------

    def _chabauty_ramified_split(self, loc, p):
        """
        Theorem 3.7 for a point P0 with ramification index e >= 2 and a prime
        p that splits completely, p O_K = p_1 ... p_d, all K_c = Qp.

        Now T_c = sigma_c(t(P - P0)) is a different p-adic number for each c.
        - Logs: n_1 log_c(G_1) + ... + n_r log_c(G_r) = T_c + O(T_c^2) (fact F1),
          so A is the d x r matrix (log_c(G_q)) and w = I_d. Hence
          E_0 = last j rows of U (U w = U).
        - psi: psi(P) - psi(P0) = upsilon_c T_c^e + ...  with upsilon_c =
          sigma_c(a_e) a unit. Equality for all c (psi(P) is rational) gives,
          by Lemma 3.6, T_1 - gamma_c T_c = 0 mod p^(2s) for a root gamma_c of
          upsilon_1 X^e - upsilon_c. Since p does not divide e and the upsilons
          are units, the roots are simple mod p and lift uniquely (Hensel), so
          we may find gamma_c mod p in GF(p).
        - For each choice of roots, stack E_0 over E^(i) (rows e_1 - gamma_c
          e_c). If every stacked matrix has rank d over F_p, or some
          upsilon_1 X^e - upsilon_c has no root, B_p(P0) contains no other
          point of H.
        """
        d, e = self._d, loc['e']
        r = self._mordell_weil_data()['rank']
        comps = self._completions(p)
        logs = self._generator_logs(p)
        Fp = GF(p)

        A_rows = [[logs[c][q][0] for q in range(r)] for c in range(d)]
        h, A_scaled = self._scaled_matrix(A_rows, p)
        U, _, j = self._zp_hermite(A_scaled, p)
        E0 = [[self._mod_p(U[i][t], p) for t in range(d)] for i in range(d - j, d)]

        # upsilon_c = sigma_c(a_e) mod p
        ups = [self._mod_p(comp['emb'](loc['lead']), p) for comp in comps]
        X = PolynomialRing(Fp, 'X').gen()
        gammas = []
        for c in range(1, d):
            roots = (ups[0] * X**e - ups[c]).roots(multiplicities=False)
            if not roots:
                # E_p(P0) is empty: Theorem 3.7 applies directly
                return {'theorem': '3.7', 'p': p, 'e': e, 'h': h, 'j': j,
                        'E0': E0, 'gammas': None, 'ranks': [],
                        'success': True}
            gammas.append(roots)

        ranks = []
        for choice in product(*gammas):
            rows = [list(row) for row in E0]
            for c, g in zip(range(1, d), choice):
                row = [Fp(0)] * d
                row[0] = Fp(1)
                row[c] = -g
                rows.append(row)
            ranks.append(matrix(Fp, rows).rank())
        success = all(rk == d for rk in ranks)
        return {'theorem': '3.7', 'p': p, 'e': e, 'h': h, 'j': j, 'E0': E0,
                'gammas': gammas, 'ranks': ranks, 'success': success}

    # ------------------------------------------------------------------
    # 11. Theorem 3.9: ramified case, p inert, d = 2
    # ------------------------------------------------------------------

    def _chabauty_ramified_inert(self, loc, p):
        """
        Theorem 3.9 for a point P0 with e >= 2, [K : Q] = 2 and p inert.

        K_v = Qq(p^2) with integral basis theta = (1, a). Write
        T = t(P - P0) = t_1 + t_2 a with t_1, t_2 in Z_p and
        upsilon = sigma(a_e) = v_1 + v_2 a. Then

            upsilon (T_1 + T_2 a)^e = W_1(T_1, T_2) + W_2(T_1, T_2) a,

        W_2 a binary form of degree e. psi(P) rational forces W_2(t_1, t_2) to be
        small, and when disc(W_2) is a unit, (t_1, t_2) is close to a root of a
        linear factor g_1 T_1 - g_2 T_2 of W_2 (Lemma 3.8). As in 3.7, w = I_2
        and E_0 = last j rows of U; E^(i) = (g_1, -g_2).

        Because disc(W_2) is a unit, the linear factors over Z_p correspond to
        the linear factors mod p (Hensel), so we work in GF(p) throughout.
        """
        e = loc['e']
        r = self._mordell_weil_data()['rank']
        comp = self._completions(p)[0]
        logs = self._generator_logs(p)[0]
        Fp = GF(p)

        A_rows = [[logs[q][c] for q in range(r)] for c in range(2)]
        h, A_scaled = self._scaled_matrix(A_rows, p)
        U, _, j = self._zp_hermite(A_scaled, p)
        E0 = [[self._mod_p(U[i][t], p) for t in range(2)] for i in range(2 - j, 2)]

        # upsilon = v1 + v2 a  mod p, and the minimal polynomial of a mod p
        v1, v2 = [self._mod_p(x, p) for x in self._coords(comp['emb'](loc['lead']), comp)]
        modulus = [self._mod_p(c, p) for c in comp['ring'].modulus().list()]

        # W_1 + W_2 a = upsilon (T_1 + T_2 a)^e  in  F_p[T_1, T_2][a] / (modulus)
        S2 = PolynomialRing(Fp, ['T1', 'T2'])
        T1, T2 = S2.gens()
        B = PolynomialRing(S2, 'A')
        Avar = B.gen()
        expr = ((v1 + v2 * Avar) * (T1 + T2 * Avar)**e) % B(modulus)
        W2 = expr[1]

        result = {'theorem': '3.9', 'p': p, 'e': e, 'h': h, 'j': j, 'E0': E0,
                  'W2': W2}
        if W2 == 0:
            result.update(success=False, reason='W2 = 0 mod p')
            return result

        # ord_p(disc W_2) = 0  <=>  W_2 mod p is a squarefree binary form of
        # degree e  <=>  g(X) = W_2(X, 1) is squarefree and T_2^2 does not
        # divide W_2 (that is, deg g >= e - 1).
        Xvar = PolynomialRing(Fp, 'X').gen()
        g = W2(Xvar, 1)
        if e - g.degree() > 1 or not g.is_squarefree():
            result.update(success=False, reason='p divides disc(W2)')
            return result

        # linear factors g1 T1 - g2 T2 of W_2
        factors = [(Fp(1), rho) for rho in g.roots(multiplicities=False)]
        if g.degree() == e - 1:
            factors.append((Fp(0), Fp(-1)))       # the factor T2
        result['factors'] = factors
        if not factors:
            result.update(success=True, ranks=[])  # E_p(P0) is empty
            return result

        ranks = [matrix(Fp, [list(row) for row in E0] + [[g1, -g2]]).rank()
                 for g1, g2 in factors]
        result.update(ranks=ranks, success=all(rk == 2 for rk in ranks))
        return result

    def _chabauty_at(self, loc, p):
        """Choose Theorem 3.4, 3.7 or 3.9 for the point described by loc."""
        if loc['e'] == 1:
            return self._chabauty_unramified(loc, p)
        kind = self._splitting_type(p)
        if kind == 'split':
            return self._chabauty_ramified_split(loc, p)
        if kind == 'inert' and self._d == 2:
            return self._chabauty_ramified_inert(loc, p)
        return {'theorem': None, 'p': p, 'success': False,
                'reason': 'p is neither split nor inert (d = 2) at a '
                          'ramified point'}

    # ------------------------------------------------------------------
    # 12. Mordell-Weil sieve (Theorem 4.1)
    # ------------------------------------------------------------------

    def _reduce_point(self, P, comp):
        """red_v(P) in E(k_v). The model is integral at v, so a point whose
        x-coordinate is not v-integral reduces to O."""
        Ek, k, v = comp['Ek'], comp['k'], comp['v']
        if P.is_zero():
            return Ek(0)
        x, y = P.xy()
        if x != 0 and x.valuation(v) < 0:
            return Ek(0)
        return Ek(k(x), k(y))

    def _sieve_data(self, ell, smooth=None):
        """
        Everything the sieve needs at the prime l (cached):

          'comps'   : for each v | l: residue field k, E(k_v), its generators
                      g_i of orders m_i (a basis: E(k_v) = sum Z/m_i g_i) and a
                      table point -> coordinates (our own discrete log);
          'moduli'  : the orders of the cyclic factors of the group we sieve
                      with: G_l = prod_v E(k_v), or its quotient (see below);
          'M'       : r x K integer matrix, row q = coordinates of red_l(G_q);
          'lattice' : Lambda_l = { n in Z^r : n M = 0 }, the kernel of
                      reduction restricted to <G_1, ..., G_r>;
          'H'       : the set H_l of Theorem 4.1, as coordinate tuples:
                      points (P_v) of G_l with psi_v(P_v) all equal and in
                      P^1(F_l).

        ``smooth`` (an integer M, optional): replace G_l by its quotient
        G_l / M G_l = sum Z/gcd(m_i, M), and H_l by its image there.
        Theorem 4.1 only uses that red_l is a homomorphism and that
        red_l(P) is in H_l for P in H; both survive the projection, so the
        sieve stays correct. It helps because the index of the lattices never
        exceeds M^r, so the number of classes cannot explode (Bruin-Stoll).
        It is never used at p0: there the residue classes themselves matter.
        """
        if (ell, smooth) in self._sieve_cache:
            return self._sieve_cache[(ell, smooth)]
        full = self._sieve_group_data(ell)
        r = self._mordell_weil_data()['rank']

        if smooth is None:
            moduli = list(full['moduli'])
        else:
            moduli = [gcd(m, smooth) for m in full['moduli']]

        def project(c):
            return tuple(ci % mi for ci, mi in zip(c, moduli))

        data = {'ell': ell, 'smooth': smooth, 'comps': full['comps'],
                'moduli': moduli,
                'H': set(project(c) for c in full['H'])}
        gens = self._mordell_weil_data()['gens']
        data['M'] = [list(self._reduce_coords(G, data)) for G in gens]

        # Lambda_l: n in Z^r with n M = 0 mod the moduli. It is the projection
        # to the first r coordinates of the left kernel over Z of [M ; diag].
        Kdim = len(moduli)
        if Kdim == 0:
            lattice = (ZZ**r).span(identity_matrix(ZZ, r).rows())
        else:
            S = matrix(ZZ, data['M'] + [[moduli[i] if i == jj else 0
                                         for jj in range(Kdim)]
                                        for i in range(Kdim)])
            ker = S.left_kernel().basis_matrix()
            lattice = (ZZ**r).span([row[:r] for row in ker.rows()])
        data['lattice'] = lattice
        self._sieve_cache[(ell, smooth)] = data
        return data

    def _sieve_group_data(self, ell):
        """
        The groups E(k_v) for v | l with their discrete log tables, the
        reduced map psi_v, and the full set H_l (as coordinate tuples).
        Cached; shared by every projection in _sieve_data.
        """
        if ell in self._sieve_cache:
            return self._sieve_cache[ell]

        K = self._K
        comps = []
        for v in K.primes_above(ell):
            k = K.residue_field(v)
            Ek = EllipticCurve(k, [k(a) for a in self.E.a_invariants()])
            gk = [g.element() for g in Ek.abelian_group().gens()]
            orders = [g.order() for g in gk]

            # Enumerate E(k_v) = { sum c_i g_i } and record the coordinates
            # of every point. This is the discrete log table.
            multiples = []
            for g, o in zip(gk, orders):
                lst, acc = [], Ek(0)
                for _ in range(o):
                    lst.append(acc)
                    acc = acc + g
                multiples.append(lst)
            table = {}
            for c in product(*[range(o) for o in orders]):
                P = sum((multiples[i][ci] for i, ci in enumerate(c)), Ek(0))
                table[tuple(P)] = c
            if len(table) != Ek.cardinality():
                raise RuntimeError("generators of E(k_v) are not a basis")

            # The reduction psi_v. Scale F, G by a power of a uniformiser so
            # that both are v-integral and not both zero mod v.
            coeffs = [c for c in list(self._F.coefficients()) +
                      list(self._G.coefficients()) if c != 0]
            mval = min(c.valuation(v) for c in coeffs)
            scale = K.uniformizer(v)**(-mval)
            Rk = PolynomialRing(k, ['X', 'Y', 'Z'])
            Fbar = sum((k(c * scale) * Rk.monomial(*exps)
                        for exps, c in self._F.dict().items()), Rk(0))
            Gbar = sum((k(c * scale) * Rk.monomial(*exps)
                        for exps, c in self._G.dict().items()), Rk(0))

            # Sort the points of E(k_v) by the value of psi_v. Values in the
            # prime field F_l are recorded as integers 0..l-1, infinity as
            # 'inf'. Points where Fbar = Gbar = 0 have an unknown value: they
            # are put in every bucket. This only makes H_l bigger, which can
            # weaken the sieve but never makes it wrong.
            prime_field = {k(a): a for a in range(ell)}
            buckets, unknown = {}, []
            for pt, c in table.items():
                fv, gv = Fbar(*pt), Gbar(*pt)
                if gv != 0:
                    val = fv / gv
                    if val in prime_field:
                        buckets.setdefault(prime_field[val], []).append(c)
                elif fv != 0:
                    buckets.setdefault('inf', []).append(c)
                else:
                    unknown.append(c)

            comps.append({'v': v, 'k': k, 'Ek': Ek, 'orders': orders,
                          'table': table, 'buckets': buckets,
                          'unknown': unknown})

        moduli = [o for comp in comps for o in comp['orders']]

        # H_l: for each value x0 in P^1(F_l), all tuples (P_v) with
        # psi_v(P_v) = x0 for every v.
        H = set()
        for key in list(range(ell)) + ['inf']:
            lists = [comp['buckets'].get(key, []) + comp['unknown']
                     for comp in comps]
            for combo in product(*lists):
                H.add(sum(combo, ()))

        full = {'ell': ell, 'comps': comps, 'moduli': moduli, 'H': H}
        self._sieve_cache[ell] = full
        return full

    def _reduce_coords(self, P, data):
        """Coordinates of red_l(P), P in E(K), in the group of ``data``:
        G_l = prod_v E(k_v), reduced modulo data['moduli'] (a no-op unless
        the group was projected to G_l / M G_l)."""
        out = ()
        for comp in data['comps']:
            out += comp['table'][tuple(self._reduce_point(P, comp))]
        return tuple(c % m for c, m in zip(out, data['moduli']))

    @staticmethod
    def _image(n, data, cT):
        """Coordinates of red_l(n_1 G_1 + ... + n_r G_r + T), from the
        precomputed images: n M + c(T) mod the moduli (integer arithmetic)."""
        M, moduli = data['M'], data['moduli']
        return tuple(int((sum(n[q] * M[q][i] for q in range(len(n))) + cT[i])
                         % moduli[i]) for i in range(len(moduli)))

    @staticmethod
    def _coset_reps(B_big, B_small):
        """
        Representatives of L_big / L_small for lattices given by basis matrices
        (rows), L_small inside L_big, both of full rank r.

        In the basis of L_big, L_small is the row space of the integer matrix
        C = B_small B_big^(-1). With the Smith form D = U C V, n is in the row
        space of C iff n V is in the row space of D, so the vectors
        a V^(-1), 0 <= a_i < D_ii, are coset representatives of Z^r / rowspace(C).
        Multiplying by B_big takes them back to Z^r.
        """
        C = (B_small * B_big.inverse()).change_ring(ZZ)
        D, _, V = C.smith_form()
        Vinv = V.inverse().change_ring(ZZ)
        sizes = [abs(D[i, i]) for i in range(C.nrows())]
        for a in product(*[range(s) for s in sizes]):
            yield vector(ZZ, a) * Vinv * B_big

    def _sieve_primes(self, p0, bound, max_primes, max_group_size):
        """
        Primes l for the sieve, satisfying the conditions of Theorem 4.1:
          (i)   l unramified in K;
          (ii)  the model is good at every v | l;
          (iii) #prod_v E(k_v) coprime to the index N. With saturated
                generators N = 1, so (iii) always holds.
        Ordered as the paper suggests: smoothest group orders first (by the
        largest prime factor of #G_l, then by size).
        """
        K, disc_K = self._K, self._K.discriminant()
        cands = []
        for ell in prime_range(3, bound + 1):
            if ell == p0 or disc_K % ell == 0:
                continue
            primes_above = K.primes_above(ell)
            if not all(self._model_is_good_at(v) for v in primes_above):
                continue
            size = 1
            for v in primes_above:
                k = K.residue_field(v)
                size *= EllipticCurve(k, [k(a) for a in self.E.a_invariants()]).cardinality()
            if size > max_group_size:
                continue
            largest = max(Integer(size).prime_factors() or [1])
            cands.append((largest, size, ell))
        cands.sort()
        return [ell for _, _, ell in cands[:max_primes]]

    def _mordell_weil_sieve(self, p0, H_search, sieve_bound=150,
                            max_primes=15, max_cosets=10**6,
                            max_group_size=10**6, smooth_bound=None,
                            verbose=False):
        """
        Theorem 4.1, for genus 1 (iota = identity, L = <G_1..G_r> + torsion).

        Every P in E(K) is n G + T  (n in Z^r, T torsion). For each T we keep
        the set W of n modulo the lattice L_i of "n invisible at the primes so
        far" that are still possible:

          W_0 = { n mod Lambda_p0 : red_p0(nG + T) in H_p0 \\ red_p0(H_search) }
          L_0 = Lambda_p0
          for each further prime l:
              L_new = L_i  intersect  Lambda_l
              W     = { w + l' : w in W, l' in L_i / L_new,
                        red_l((w + l')G + T) in H_l }

        If W becomes empty for every T, no point of H lies in a residue class
        mod p0 other than the classes of the points in H_search (which
        Chabauty already handled).

        ``smooth_bound`` B (optional): at every prime except p0, sieve with
        G_l / M G_l, M = lcm(1, ..., B), instead of G_l (see _sieve_data).
        None means the plain Theorem 4.1, exactly as in the paper.

        Returns a dict with 'success', 'primes', and per-torsion details.
        """
        mw = self._mordell_weil_data()
        r, torsion = mw['rank'], mw['torsion']
        data0 = self._sieve_data(p0)

        # residue classes mod p0 already handled by Chabauty
        excluded = set(self._reduce_coords(entry['point'], data0)
                       for entry in H_search)

        primes = self._sieve_primes(p0, sieve_bound, max_primes, max_group_size)
        smooth = None
        if smooth_bound is not None:
            smooth = 1
            for i in range(1, smooth_bound + 1):
                smooth = smooth * i // gcd(smooth, i)      # lcm(1, ..., B)
        if verbose:
            print("sieve primes:", primes, "smooth part M =", smooth)

        details = []
        identity = identity_matrix(ZZ, r)
        for T in torsion:
            cT0 = self._reduce_coords(T, data0)
            L = data0['lattice']
            index0 = abs(L.basis_matrix().det())
            if index0 > max_cosets:
                details.append({'torsion': T, 'survivors': None,
                                'primes': [], 'reason': 'Z^r / Lambda_p0 too big'})
                continue
            # W_0: classes n mod Lambda_p0 whose reduction lies in
            # H_p0 \ red_p0(H_search)
            W = []
            for n in self._coset_reps(identity, L.basis_matrix()):
                c = self._image(n, data0, cT0)
                if c in data0['H'] and c not in excluded:
                    W.append(n)
            used = []
            reason = None
            for ell in primes:
                if not W:
                    break
                data = self._sieve_data(ell, smooth)
                L_new = L.intersection(data['lattice'])
                idx = abs(L_new.basis_matrix().det()) // abs(L.basis_matrix().det())
                if len(W) * idx > max_cosets:
                    reason = 'too many cosets at l = %s' % ell
                    break
                reps = list(self._coset_reps(L.basis_matrix(), L_new.basis_matrix()))
                cT = self._reduce_coords(T, data)
                W = [w + l for w in W for l in reps
                     if self._image(w + l, data, cT) in data['H']]
                L = L_new
                used.append(ell)
                if verbose:
                    print("  T = %s, l = %s: %s classes left" % (T, ell, len(W)))
            details.append({'torsion': T, 'survivors': len(W), 'primes': used,
                            'remaining': W[:20], 'reason': reason})

        success = all(dt['survivors'] == 0 for dt in details)
        return {'success': success, 'p0': p0, 'primes': primes,
                'smooth': smooth, 'details': details}

    # ------------------------------------------------------------------
    # 13. The whole method
    # ------------------------------------------------------------------

    def solve(self, search_bound=5, chabauty_bound=100, sieve_bound=150,
              max_sieve_primes=15, max_cosets=10**6, max_group_size=10**6,
              smooth_bound=None, verbose=False):
        """
        Compute H = { P in E(K) : psi(P) in P^1(Q) } with Elliptic Curve
        Chabauty (Section 3) and the Mordell-Weil sieve (Section 4).

        Returns the list of points found, on the user's curve. Whether they
        are PROVED to be all of H is recorded in self.certificate['status']:

          'proved'              Chabauty and the sieve both succeeded;
          'chabauty_failed'     no prime <= chabauty_bound worked for every
                                point of H_search (the list may be incomplete);
          'sieve_inconclusive'  Chabauty worked but some residue classes
                                survived the sieve (more primes needed, or a
                                point of H was missed by the search).

        Parameters: search_bound (|n_i| in the search), chabauty_bound
        (largest prime tried for Chabauty), sieve_bound / max_sieve_primes
        (which primes the sieve may use), max_cosets / max_group_size (limits
        on the work of the sieve), smooth_bound (see _mordell_weil_sieve;
        None = Theorem 4.1 exactly as in the paper), verbose.

        Raises ValueError if the rank condition r <= d - 1 fails.
        """
        mw = self._mordell_weil_data()
        r, d = mw['rank'], mw['d']
        cert = {'rank': r, 'd': d, 'generators': mw['gens'],
                'saturated': mw['saturated']}
        self.certificate = cert

        # Rank 0: E(K) is finite, H is read off from the torsion points.
        if r == 0:
            H = [T for T in mw['torsion'] if self._is_in_P1Q(self._phi_value(T))]
            cert.update(status='proved', method='E(K) is finite')
            return [self._to_user_point(P) for P in H]

        # The rank condition of the paper with g = 1.
        if not mw['condition']:
            cert.update(status='not_applicable')
            raise ValueError("rank %s > d - 1 = %s: the method does not apply"
                             % (r, d - 1))

        # Step 1: search.
        H_search = self._search_H(search_bound)
        cert['H_search'] = [entry['point'] for entry in H_search]
        if verbose:
            print("H_search:", cert['H_search'])

        # Step 2: Chabauty, one prime p0 for every point of H_search.
        local = [self._local_data(entry['point']) for entry in H_search]
        candidates = self._chabauty_prime_candidates(local, chabauty_bound)
        if verbose:
            print("ramification indices:", [loc['e'] for loc in local])
            print("candidate primes:", candidates)

        p0, chabauty_results, attempts = None, None, []
        for p in candidates:
            results = []
            for loc in local:
                res = self._chabauty_at(loc, p)
                results.append(res)
                if not res['success']:
                    break
            attempts.append((p, [res['success'] for res in results]))
            if verbose:
                print("p = %s:" % p, [res['success'] for res in results])
            if len(results) == len(local) and all(res['success'] for res in results):
                p0, chabauty_results = p, results
                break

        cert['chabauty_attempts'] = attempts
        if p0 is None:
            cert.update(status='chabauty_failed')
            return [self._to_user_point(entry['point']) for entry in H_search]
        cert['p0'] = p0
        cert['chabauty'] = chabauty_results

        # Step 3: Mordell-Weil sieve from p0.
        sieve = self._mordell_weil_sieve(p0, H_search, sieve_bound,
                                         max_sieve_primes, max_cosets,
                                         max_group_size, smooth_bound, verbose)
        cert['sieve'] = sieve
        cert['status'] = 'proved' if sieve['success'] else 'sieve_inconclusive'
        return [self._to_user_point(entry['point']) for entry in H_search]
