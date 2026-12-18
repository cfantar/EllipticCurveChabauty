# `EllipticCurveChabauty`: implementation plan

Source: M. Mourão, *Extending Elliptic Curve Chabauty to higher genus curves*,
manuscripta math. 143 (2014) 355–377. "§", "Thm" and "(p1)" etc. refer to that paper.

The paper works for a curve C of any genus g. Our class is the case **g = 1**,
C = E an elliptic curve. Everything below is the paper specialised to that case.

---

## 0. The problem and the genus‑1 dictionary

**Input.** A number field K with d = [K:Q], an elliptic curve E/K, and a non‑constant
morphism ψ : E → P¹ defined over K.

**Output.** The set (1.1)

    H = { P ∈ E(K) : ψ(P) ∈ P¹(Q) }.

**Strategy (§2).** Search for points and get H_search ⊆ H. Fix one odd prime p₀. Prove

* (a) **Chabauty (§3):** for every P₀ ∈ H_search the residue class B_p₀(P₀) contains no
  point of H except P₀ (Thm 3.4, 3.7 or 3.9, depending on the point and the prime);
* (b) **Mordell–Weil sieve (§4):** every other residue class mod p₀ that could contain a
  point of H (an element of H̄ \ red(H_search)) contains none (Thm 4.1).

(a) + (b) ⇒ H = H_search.

| Paper (genus g)                              | `EllipticCurveChabauty` (genus 1)                        |
|----------------------------------------------|----------------------------------------------------------|
| C/K                                          | E/K in Weierstrass form, integral at the primes we use   |
| J, ι(P) = [P − Q]                            | J = E, base point O, ι = identity                        |
| [P − P₀] ∈ J(K)                              | P − P₀ ∈ E(K) (group law)                                 |
| basis ω₁,…,ω_g of holomorphic 1‑forms        | one form: ω = dx / (2y + a₁x + a₃)                       |
| ∫_{P₀}^{P} ω (Coleman integral)              | log_v(P − P₀) = formal logarithm, extended by log(mQ)/m  |
| L = ⟨D₁,…,D_r⟩ of index N in J(K)            | free generators G₁,…,G_r (+ torsion); N = 1 if saturated |
| rank condition r ≤ dg − 1                    | **r ≤ d − 1**                                            |
| well‑behaved uniformiser at P₀               | unramified: τ = ψ − ψ(P₀); ramified: T(P) = t(P − P₀), t = −x/y |

**Two facts used throughout.**

1. The formal logarithm of E in the parameter t = −x/y is
   `L(T) = T + c₂T² + c₃T³ + …` (Sage: `E.formal_group().log(prec)`; checked:
   `t - 5/3*t^3 + 7*t^5 + …`). Its **linear coefficient is 1**, so
   `log(P − P₀) = T + O(T²)` with T = t(P − P₀).
2. Unramified case: write `S(T) = ψ(P₀ + Q(T)) − ψ(P₀) = a₁T + a₂T² + …`
   (`_phi_series_at`, `_linear_coefficient`). Inverting gives T = τ/a₁ + O(τ²), so

       log(P − P₀) = (1/a₁)·τ + O(τ²),  i.e.  α = 1/a₁   (Lemma 3.3).

   (p3) "red_v(P₀) is not a ramification point of ψ_v" ⇔ the series has v‑integral
   coefficients **and** a₁ is a v‑unit.

   If ψ(P₀) = ∞, replace ψ by 1/ψ first (both in §3.1 and §3.2).

---

## 1. Architecture

### 1.1 Data flow

```
__init__ ──► _weierstrass_form ──► _mordell_weil_data (cached)
                                        │
solve() ──► _search_H ──► H_search ──► _local_data(P0) for each P0
              │                            (value, flip, e, a_e, α)
              ▼
     _chabauty_prime_candidates ──► for p in candidates:
              │                        _completions(p), _padic_log(G_q, v)
              │                        _zp_hermite(A')
              │                        Thm 3.4 / 3.7 / 3.9 for every P0
              │                     first p that works for all P0 = p0
              ▼
     _mordell_weil_sieve(p0, H_search) ──► proved / inconclusive
              ▼
     return H (on the user's curve) + self.certificate
```

### 1.2 Method list (status relative to `src/elliptic_curve_chabauty.py`)

| Method | Purpose | Status |
|---|---|---|
| `__init__(E, phi, generators=None, prec=30)` | store input, normalise ψ, Weierstrass form | **fix** (ψ representation) |
| `_weierstrass_form()` | cubic → Weierstrass, keep both maps | exists |
| `_mordell_weil_data()` | r, G₁..G_r (saturated), torsion, index N, test r ≤ d−1 | **fix** (cache, saturation, user gens) |
| `_phi_value(P)` | ψ(P) ∈ K ∪ {∞} | **fix** (crashes) |
| `_search_H(bound)` | H_search, keep (n, T) for each point | fix (keep coefficients) |
| `_phi_series_at(P0, prec)` | ψ(P₀ + Q(T)) ∈ K((T)) | exists (uses ψ repr.) |
| `_local_data(P0)` | dict: ψ(P₀), flip, e, a_e, α | **new** (merges 4 existing helpers) |
| `_splitting_type(p)` | split / inert / ramified / other | exists |
| `_chabauty_prime_candidates(bound)` | primes satisfying (p1)(p2)(p3) / ram. versions **for all P₀ at once** | **new** (merges the two existing ones) |
| `_completions(p)` | for each v∣p: ring K_v, embedding σ_v, f_v | **new** |
| `_coords(x, comp)` | coordinates of x ∈ K_v in the basis 1, a, …, a^{f−1} | **new** |
| `_padic_log(G, comp)` | log_v(G) ∈ K_v | **new** |
| `_zp_hermite(M)` | unimodular U over Z_p with last j rows of U·M zero | **new** |
| `_chabauty_unramified(P0, p)` | Thm 3.4 | **new** (replaces `_residue_disk_computation`) |
| `_chabauty_ramified_split(P0, p)` | Thm 3.7 | **new** |
| `_chabauty_ramified_inert(P0, p)` | Thm 3.9 (d = 2 only) | **new** |
| `_sieve_prime_data(ℓ)` | groups Π_v E(k_v), images of G_q, T, kernel lattice, Ĥ_ℓ | **new** |
| `_mordell_weil_sieve(p0, H_search, primes)` | Thm 4.1 | **new** |
| `solve(...)` | orchestrates, returns H + certificate | **rewrite** |
| `_compute_uniformize(P0)` | τ(P) = t(P − P₀) | exists (used by sieve tests / debugging) |

---

## 2. Step by step

### Step 1: input and normalisation (`__init__`)

1. **E.** Either an `EllipticCurve` over an *absolute* number field K, or a plane cubic
   (keep the `EllipticCurve_from_cubic` path and both maps). Refuse relative number
   fields (`K.absolute_degree() != K.degree()`) to keep the p‑adic code simple.
2. **ψ: decide one representation.** Today `phi` is a polynomial in K[x,y,z], and
   `phi.denominator()` on a polynomial returns an `Integer` (the lcm of coefficient
   denominators), which is why `_search_H` crashes. A polynomial is not a function on
   P² unless it has degree 0. Recommended:
   * accept a pair `(F, G)` of homogeneous polynomials of the same degree in the
     coordinates of the curve, ψ = (F : G);
   * for convenience, a single homogeneous polynomial F of degree k means (F : z^k)
     (this is what `tests/test1.py` intends with `a*x + b*z`);
   * also accept an element of `Frac(K[x,y,z])` that is homogeneous of degree 0.

   Store `self._F, self._G`. Everything else (`_phi_value`, `_phi_series_at`,
   reduction mod v) uses only these two.
3. **Integrality.** Let the user's model be anything. Inside, work with a model that is
   integral (`E.global_integral_model()` plus `E.isomorphism_to(...)`), and compose ψ with
   the isomorphism. Alternatively keep the model and just reject primes v where it is
   not integral (Step 5). Either way, keep the maps so the final answer is given on the
   user's curve.
4. **Optional `generators=`.** The paper (§1) assumes a known finite‑index subgroup L.
   Sage cannot always compute E(K) over number fields, so let the user pass G₁,…,G_r.
5. `prec` = p‑adic working precision (default 30), `series_prec` for Laurent series (20).

### Step 2: Mordell–Weil data (`_mordell_weil_data`)

1. `r = E.rank()`. Over number fields this can raise if the 2‑descent bounds don't
   meet. Catch it, fall back to `E.rank_bounds()`, and require `generators=`.
2. Generators: `[P for P in E.gens() if P.has_infinite_order()]`, then
   `E.saturation(points)`. With the default `max_prime=-1`, Sage computes a bound and
   saturates at every prime up to it, so the result generates E(K)/E(K)_tors and
   **N = 1**. Replace the `det > 1e-10` test with an assertion that the regulator is
   non‑zero (relative tolerance).
3. Torsion: `E.torsion_points()`.
4. Rank condition **r ≤ d − 1**:
   * r = 0: E(K) is finite and H = {T ∈ E(K)_tors : ψ(T) ∈ P¹(Q)}. Return directly.
   * r > d − 1: the method does not apply; raise an informative error.
5. **Cache the result** (`self._mw`). Today `_search_H` recomputes the whole thing.

### Step 3: search (`_search_H(bound)`)

Keep the existing loop over n ∈ [−B, B]^r and T ∈ E(K)_tors, but store
`(P, n, T)` for every hit, not just P. The sieve needs the coordinates n.
On the example in `tests/test1.py` (with ψ = (a x + b z : z)), bound 4 finds only O.

### Step 4: local data at each P₀ (`_local_data(P0)`)

One dictionary per point, computed once:

| key | meaning | from |
|---|---|---|
| `value` | ψ(P₀) ∈ K ∪ {∞} | `_phi_value` |
| `flip` | True if ψ(P₀) = ∞ (we use 1/ψ) | |
| `series` | S(T) = ψ̃(P₀ + Q(T)) − ψ̃(P₀) ∈ K((T)) | `_phi_series_at` |
| `e` | valuation of S = ramification index | `_ramification_index` |
| `lead` | a_e, first non‑zero coefficient (υ in the paper) | `_leading_coefficient` |
| `alpha` | 1/a₁ (only if e = 1) | fact 2 in §0 |

Check e < `series_prec`. If S is 0 to that precision, ψ is constant (error).
Sanity check: for ψ = x and P₀ = O, e = 2 (x has a double pole at O).

### Step 5: choosing the Chabauty prime (`_chabauty_prime_candidates`)

All P₀ ∈ H_search must be handled **with the same prime p₀**, because the sieve
removes residue classes mod one prime. So a prime is a candidate only if it works for
every P₀. For each odd p ≤ bound:

1. **Model conditions at every v | p** (replace (p2)):
   * all a‑invariants v‑integral and Δ a v‑unit. This means good reduction **of this
     model**, which is what makes t = −x/y and T = t(P − P₀) well‑behaved uniformisers.
     The existing `E.conductor()` test can go: it is slow over number fields, and it is
     implied by the Δ test.
   * ψ reduces well: every coefficient of every `series` up to `series_prec` is
     v‑integral.
2. **Unramified P₀ (e = 1):** (p1) p ∤ disc(K); (p3) a₁ ∈ O_v* for all v | p.
3. **Ramified P₀ (e ≥ 2):** either (p1)split (p splits completely and p ∤ e) or
   (p1)inert (allowed **only if d = 2**); and (p3)ram: a_e ∈ O_v* for all v | p.
   With d > 2, a ramified point forces split primes.
4. Keep p only if 1–3 hold for **every** P₀. Return them in increasing order.

The existing `_determine_chabauty_primes` and `_determine_chabauty_primes_ramified`
compute two separate lists. `solve` must use their **intersection** (as described here).

### Step 6: completions (`_completions(p)`, `_coords`)

For each v | p (unramified, so e_v = 1, f_v = residue degree):

* ring K_v = `Qp(p, prec)` if f_v = 1, else `Qq(p**f_v, prec, names='a')`;
* embedding σ_v = `K.hom([r])` where r is a root of `K.defining_polynomial()` in K_v;
* match root ↔ prime: σ_v belongs to v iff `all(σ_v(g).valuation() > 0 for g in v.gens())`
  (checked: works). For f_v > 1 there are f_v matching roots (Frobenius conjugates);
  take one and **use the same one everywhere**;
* integral basis θ of O_v over Z_p: 1, a, …, a^{f_v−1} (power basis of Qq);
  `_coords(x)` = `x.polynomial().list()` padded with zeros to length f_v (checked).

Since p is unramified, Σ_v f_v = d.

### Step 7: p‑adic logarithms of generators (`_padic_log(G, comp)`)

    log_v(G) = L(t(m·G)) / m,   m = #E(k_v)

1. `Ev = EllipticCurve(K_v, [σ_v(a) for a in E.a_invariants()])`, `Gv = Ev(σ_v(x), σ_v(y))`.
2. `k = K.residue_field(v)`, `m = EllipticCurve(k, …).cardinality()`.
3. `Q = m*Gv` computed **in E(K_v)**, never in E(K) (the height of m·G grows like m²,
   and m ≈ p^f).
4. `T = -Q[0]/Q[1]` (valuation ≥ 1), `log = Ev.formal_group().log(M)(T) / m`.
5. Truncation: the term T^n/n has valuation ≥ n − log_p n, so M ≈ prec + log_p(prec) + 2
   is enough. Dividing by m costs v_p(m) digits of precision.
6. Torsion has log 0, so torsion never enters the Chabauty equations.

Tested on `tests/test1.py` at p = 19 (split) and p = 11 (f = 2): valuation of t(mG) is 1
as expected. In that example the four 19‑adic logs are **equal**, because E is defined
over Q and G is a Q‑point up to torsion. That makes rows of A equal, which is expected.

Unit tests: log(G₁ + G₂) = log G₁ + log G₂; log(T) = 0 for torsion T.

### Step 8: Hermite form over Z_p (`_zp_hermite(M)`)

The theorems need U ∈ GL_n(**Z_p**) with the last j rows of U·M zero.
**Do not use Sage for this:** `left_kernel()` over `Zp` raises `NotImplementedError`,
and `smith_form()` returns a U with an entry 19⁻¹ (seen in testing), so its U is not
unimodular over Z_p.

Own routine (M has entries in Z_p, n rows, r columns):

```
U = identity(n); row = 0
for col in 0..r-1:
    pick i ≥ row with M[i,col] of minimal valuation; if all are 0 (to precision): continue
    swap rows i,row in M and U
    for every k > row:  c = M[k,col] / M[row,col]       # in Z_p (minimal valuation)
                        M[k] -= c*M[row];  U[k] -= c*U[row]
    row += 1
j = n - row          # the last j rows of U·M are 0
return U, j
```

A full HNF normalisation is not needed; the proofs only use "U unimodular, last j rows
zero". h = the smallest integer with p^h·A integral (= −min valuation of the entries).
Shortcut (Remark 3.11): if A' = p^h A has rank r mod p, everything can be done over
F_p (`A'.change_ring(GF(p)).left_kernel()`). Use it as a fast path and a cross‑check.

### Step 9: Theorem 3.4, unramified P₀ (`_chabauty_unramified(P0, p)`)

Here t = ψ(P) − ψ(P₀) ∈ Q (or for 1/ψ), the same for all v | p, and t ∈ pZ_p.

1. **A** (d × r): for each v | p and each θ‑coordinate c = 1..f_v, a row
   (coord_c log_v(G₁), …, coord_c log_v(G_r)).
2. **w** (length d): the same coordinates of σ_v(α), α = 1/a₁.
3. A' = p^h A; (U, j) = `_zp_hermite(A')`; **E** = last j entries of U·w ∈ Z_p^j.
4. **Success ⇔ E ≢ 0 mod p** (some entry has valuation 0). Then B_p(P₀) ∩ H = {P₀}.
   j ≥ d − r ≥ 1 because r ≤ d − 1.
5. Return `(success, E)` so it can go in the certificate (like Table 3).

### Step 10: Theorem 3.7, ramified P₀, p split (`_chabauty_ramified_split(P0, p)`)

p splits completely: d embeddings σ₁, …, σ_d into Q_p. T_c = σ_c(t(P − P₀)) differ per c.

1. **A** (d × r): A[c, q] = log_c(G_q).
2. **w = I_d**, because the linear coefficient of log in T_c is 1 (fact 1).
   So **E₀ = last j rows of U** (from `_zp_hermite(p^h A)`).
3. υ_c = σ_c(a_e) ∈ Z_p*. For c = 2..d, find the roots γ̂ of υ₁X^e − υ_c.
   **Simplification:** p ∤ e and υ_c are units, so roots mod p are simple and lift
   uniquely (Hensel). Only γ̂ mod p is needed, so compute the roots of ῡ₁X^e − ῡ_c in
   GF(p).
4. If some c has no root, **E_p(P₀) = ∅ ⇒ success.**
5. Else, for every tuple (γ₂, …, γ_d) build E^{(i)} ((d−1) × d), row c−1 = e₁ − γ_c e_c,
   stack `[[E₀],[E^{(i)}]]`, reduce mod p and compute its rank over GF(p).
   **Success ⇔ rank = d for every tuple** (at most e^{d−1} tuples).

### Step 11: Theorem 3.9, ramified P₀, p inert, d = 2 (`_chabauty_ramified_inert(P0, p)`)

K_v = Qq(p²), basis θ = (1, a), a² = −c₁a − c₀ (`R.modulus()`).

1. τ(P) = T = t₁ + t₂a with t₁, t₂ ∈ Z_p. υ = σ(a_e) = v₁ + v₂a.
2. Expand υ(T₁ + T₂a)^e in Z_p[T₁,T₂][a]/(a² + c₁a + c₀) = W₁ + W₂·a.
   W₂ is a binary form of degree e.
3. Δ = disc(W₂). **If p | Δ, this p cannot be used for P₀** (go to the next prime).
4. Linear factors g₁T₁ − g₂T₂ of W₂ over Z_p: since Δ is a unit, they correspond to
   linear factors mod p: each root ρ of W₂(X,1) mod p gives (g₁, g₂) = (1, ρ). If
   deg W₂(X,1) mod p < e, then T₂ is a factor: (g₁, g₂) = (0, −1).
5. **A** (2 × r, and r ≤ 1 here): coordinates of log(G_q). **w = I₂** (α = 1).
   E₀ = last j rows of U. E^{(i)} = (g₁⁽ⁱ⁾, −g₂⁽ⁱ⁾).
6. No factors ⇒ success. Otherwise **success ⇔ rank_{F_p} [E₀; E^{(i)}] = 2 for all i.**

### Step 12: Mordell–Weil sieve (`_mordell_weil_sieve`), Thm 4.1

Every point of E(K) is P = Σ n_q G_q + T, with n ∈ Z^r and T torsion (N = 1).
Loop over the torsion points T (a short list) and sieve n ∈ Z^r for each T.

**Sieve primes ℓ** (p₀ first, then p₁, …, p_b), each satisfying: (i) unramified in K,
(ii) the model is good and ψ reduces well at every v | ℓ, (iii) gcd(Π_v #E(k_v), N) = 1
(automatic when N = 1). Order: the paper's heuristic is "smooth group orders first",
so sort by the largest prime factor of Π_v #E(k_v).

**Data per ℓ (`_sieve_prime_data`)**, all exact integer arithmetic:

* G_ℓ = Π_{v|ℓ} E(k_v), each via `Ek.abelian_group()` ≅ ⊕ Z/m_k;
  coordinates via `A.coordinate_vector(point)` (checked: returns e.g. `(1, -3)`).
* M_ℓ: r × K integer matrix, row q = coordinates of red_ℓ(G_q); c_ℓ(T) = coordinates of red_ℓ(T).
* Kernel lattice Λ_ℓ = { n : n·M_ℓ ≡ 0 } ⊂ Z^r: left kernel over ZZ of
  `block_matrix([[M_ℓ],[diagonal_matrix(m)]])`, projected to the first r coordinates.
* Ĥ_ℓ ⊂ G_ℓ = { (P̄_v) : ψ_v(P̄_v) all equal and in P¹(F_ℓ) }. Enumerate each E(k_v)
  once, bucket points by ψ_v value, keep buckets with value in P¹(F_ℓ), and take
  products over v. Store as a `set` of coordinate tuples. If F̄ = Ḡ = 0 at a point,
  ψ_v is not determined there by this representation: **put the point in all buckets**.
  A larger Ĥ_ℓ only weakens the sieve and never makes it wrong.

**Algorithm (Thm 4.1, ι = id):**

```
for T in torsion:
    W = { n mod Λ_p0 : n·M_p0 + c_p0(T) ∈ Ĥ_p0 \ red_p0(H_search) }   # W_{0,P}
    L = Λ_p0
    for ℓ in p1..pb:
        L_new = L ∩ Λ_ℓ                                   # FreeModule intersection over ZZ
        R = coset representatives of L / L_new            # Smith form of L_new in a basis of L
        W = { w + l : w ∈ W, l ∈ R, (w+l)·M_ℓ + c_ℓ(T) ∈ Ĥ_ℓ }
        L = L_new
        if W empty: break
    if W not empty: inconclusive for T
```

* No duplicates arise: distinct w mod L plus distinct coset reps are distinct mod L_new.
* W₀: enumerating Z^r/Λ_p0 has size ≤ #G_p0 ≈ p₀^d (fine for p₀^d ≲ 10⁶). For larger
  sizes, solve n·M ≡ h − c(T) for each target h instead.
* **Success:** W empty for every T ⇒ (b) holds.
* **Failure:** W stays non‑empty. Add primes, or there is an unfound point: check the
  short vectors n in W directly and raise the search bound.

### Step 13: `solve(search_bound=10, chabauty_bound=100, sieve_primes=None, max_sieve_primes=30, verbose=False)`

1. `_mordell_weil_data()`; check r ≤ d − 1 (r = 0 shortcut).
2. H_search = `_search_H(search_bound)`.
3. `_local_data(P0)` for each point.
4. For p in `_chabauty_prime_candidates(chabauty_bound)`: run Thm 3.4 / 3.7 / 3.9 on
   **every** P₀. The first p where all succeed is p₀. If none: report which P₀ failed at
   which p.
5. `_mordell_weil_sieve(p0, H_search, …)`.
6. Return H_search mapped back to the user's curve. Store `self.certificate`
   (p₀, E vectors per point, sieve primes, final lattice index, status
   `"proved" | "chabauty_failed" | "sieve_inconclusive"`). Never return a list
   presented as "proved" when step 4 or 5 failed.

### Step 14: testing

Turn the examples into doctests (`sage -t src/elliptic_curve_chabauty.py`).
`tests/test1.py` uses Sage syntax (`K.<beta>`), so rename it to `.sage` or move it into
doctests.

* **Units:** series of ψ = x at O has e = 2; log is a homomorphism; log(torsion) = 0;
  `_zp_hermite`: det U is a p‑adic unit and the last j rows of U·M are 0.
* **End to end:** the example in `tests/test1.py`.
* **Must‑fail test (important):** E/Q of rank 1, K quadratic with the twist of rank 0
  (so r = 1 = d − 1) and ψ = x. Then H ⊇ E(Q) is infinite, so the class must **never**
  report "proved". This catches sign and precision bugs.
* **Planted point:** remove a known point from H_search. The sieve must keep its class
  (W non‑empty) and Chabauty at the other points must still pass.
* **Cross‑check:** Magma's `Chabauty(MWmap, Ecov)` implements Bruin's elliptic
  Chabauty, if you have access.
* The paper's own examples (C₁, C₂, C₃) are genus 2, so they can't be run with this
  class. Our outputs (A, U, w, E_p(P₀)) have the same shape as Tables 2–5.

---

## 3. Problems found in the current `src/elliptic_curve_chabauty.py`

1. **Crash:** `_phi_value` line 88 and `_phi_series_at` line 170 call
   `self.phi.denominator()(…)`. For a polynomial ψ this is an `Integer`:
   `TypeError: 'sage.rings.integer.Integer' object is not callable` (reproduced with
   `tests/test1.py`). Fix: Step 1.2.
2. `solve` (lines 384–385) calls `_determine_chabauty_primes` without `points` and
   `_residue_disk_computation()` without `P0`.
3. Unramified and ramified prime lists are never intersected. One p₀ is needed for all
   points (Step 5).
4. The unramified case needs α = 1/a₁ in the parameter τ = ψ − ψ(P₀), not
   `_compute_uniformize` (whose values differ per v and are not rational). See §0, fact 2.
5. `_mordell_weil_data` (line 60): `det > 1e-10` is not scale‑invariant. Use saturation
   (Step 2). The result is recomputed on every call; cache it.
6. Lines 225 / 312: `E.conductor()` is slow over number fields and redundant once Δ of
   the model is a v‑unit. Also check that the a‑invariants are v‑integral
   (`Delta.valuation(v) != 0` doesn't catch non‑integral coefficients with a unit Δ).
7. (p3) is tested only through a₁ / a_e. Also require the whole series to be
   v‑integral (Step 5.1).
8. The repo exists twice (`~/Documents/EllipticCurveChabauty` and
   `~/projects/EllipticCurveChabauty`, same commit `a91ae62`). Work in one.

---

## 4. Suggested order of work

| # | Milestone | Done when |
|---|---|---|
| 1 | ψ representation, `_phi_value`, cached MW data | `tests/test1.py` runs `_search_H` |
| 2 | `_local_data`, merged prime selection | candidate primes listed for test1 |
| 3 | `_completions`, `_coords`, `_padic_log` | homomorphism test passes at split and f=2 primes |
| 4 | `_zp_hermite` | unimodularity test passes, agrees with F_p kernel when rank is full mod p |
| 5 | Thm 3.4 | unramified points of an example pass, must‑fail test fails |
| 6 | Thm 3.7 | ramified point (e.g. O with ψ = x) passes with a split prime |
| 7 | Thm 3.9 | same with an inert prime, d = 2 |
| 8 | sieve | planted‑point test behaves, test1 proved |
| 9 | `solve` + certificate + doctests | `sage -t` green |

---

## 5. Implementation notes (what the code in `src/` does differently from the plan)

* **Integral model.** The class keeps the user's Weierstrass model and simply
  rejects primes where it is not integral or has non‑unit discriminant
  (`_model_is_good_at`). This avoids a second change of coordinates.
* **Discrete logs in E(k_v).** `abelian_group().coordinate_vector()` does not
  match the order of the generators it lists, so `_sieve_group_data` enumerates
  E(k_v) once from the generators of `abelian_group()`, checks they are a basis
  (table size = #E(k_v)), and uses the table as the discrete log.
* **Independent generators.** `E.saturation` refuses dependent points, so
  `_independent_subset` picks them first, with the scale‑free Hadamard ratio
  det(M) / Π M_ii of the height pairing matrix.
* **Sieve option `smooth_bound`.** Theorem 4.1 exactly as in the paper is the
  default. With `smooth_bound=B`, every sieve prime except p₀ uses
  G_ℓ / M·G_ℓ (M = lcm(1..B)) instead of G_ℓ (Bruin–Stoll). This is still correct,
  because the proof of Thm 4.1 only uses that reduction is a homomorphism. It
  stops the number of classes from exploding. p₀ always uses the full group:
  there the residue classes themselves are what Chabauty proved things about.
* **Unknown values of ψ_v.** If F̄ = Ḡ = 0 at a point of E(k_v), that point is
  put in every fibre of ψ_v. H_ℓ gets bigger, which can only weaken the sieve,
  never make it wrong.
