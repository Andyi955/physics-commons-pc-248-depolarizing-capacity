# PC-248 Quantum Information Theory Analysis & Literature Audit

## 1. Literature Audit (Verified Up to 2026-11-29 / 2026-12-02)

All sources below were directly retrieved and inspected (`theory/papers/`):

1. **Current Record — `p_th >= 0.2029161` (`eta = 0.7294452`)**:
   - **R. G. Ahmed, S. Bhalerao, S. Lee, F. Leditzky, D. Leung, L. Schaeffer, and G. Smith**, *"A depolarizing choir sings in Gaussian harmony"*, [arXiv:2609.39747](https://arxiv.org/abs/2609.39747) (v1 submitted 30 Sep 2026; v3 last revised **17 Nov 2026**).
   - Official code & state repository: [github.com/Rabsan/States-achieving-new-lower-bound](https://github.com/Rabsan/States-achieving-new-lower-bound) (`eta7294452_state.csv`, `2026-09-16-1307-DL-mod3_eta_0p72990_codewords.csv`, `results/report.json`).
   - **Exact State Audited (`eta7294452_state.csv`)**:
     - Rank $R = 2$, modulus $M = 3$, adjacent residue classes `res = [0, 1]` ($\psi_0$ on $n \equiv 0 \pmod 3$, $\psi_1$ on $n \equiv 1 \pmod 3$), real amplitudes on $0 \le n \le 220$ (`|S_0| = |S_1| = 74`, total union support $U = 148$), prior weight $q = 0.4506151671134594$, $1 - q = 0.5493848328865406$.
     - Photon-number statistics: $\langle \hat{n} \rangle_0 = 56.468754253$, $\langle \hat{n} \rangle_1 = 56.468754270$ (relative match $2.9 \times 10^{-10}$!), $\sigma_n = 10.3719$, Fano factor $\operatorname{Var}(n)/\langle n \rangle = 1.908$. All five moments $\mathbb{E}[n^k]$ ($k=1\dots 5$) match between $|\psi_0\rangle$ and $|\psi_1\rangle$ to $10^{-10}\text{--}10^{-9}$!
     - Exact coherent information in `check.py`'s channel $\mathcal{T}_D \circ \mathcal{G}_\eta$ (reproduced via `theory/fast_eval.py`, unit-tested to $4 \times 10^{-16}$ against `check.py`):
       - At $p = 0.2029161, D = 320$: $I_c = +9.770 \times 10^{-13}$ bits (flag probability $< 10^{-14}$; already converged at $D = 220$ where $I_c = +9.779 \times 10^{-13}$, whereas $D = 180$ has flag $3.06 \times 10^{-12}$ flipping $I_c$ to $-2.20 \times 10^{-12}$).
       - **Exact zero-crossing of the published state itself**: $I_c$ remains positive up to **$p \approx 0.203067$** ($+4.00 \times 10^{-14}$ at $p = 0.20306$, $-1.95 \times 10^{-14}$ at $p = 0.20307$).
   - **Why Ahmed et al. stopped at `p = 0.2029161`**:
     1. They **only** implemented and searched rank-2 mod-3 `(0, 1)` combs (`coherent_information/evaluator.py` hard-codes `for syndrome in range(3)` and `word(psi0, 0), word(psi1, 1)`).
     2. **Exponential $I_c$ collapse vs. float64 floor**: For mod-3 `(0, 1)`, pushing $\bar{n}$ higher pushes $p_{\rm th}(\bar{n})$ upward (`K=116, nbar~51 -> p=0.202575`; `K=180, nbar=54.92 -> p=0.2028791`; `K=220, nbar=56.47 -> p=0.2029161`), **but** $I_c$ decays exponentially as $\sim \exp(-0.26 \bar{n})$. At $\bar{n} = 56.5$, $I_c \approx 10^{-12}$ bits is only ~3 orders of magnitude above `float64` entropy rounding noise ($\sim 3 \times 10^{-14}$ bits on $S_B = 2.427$). Thus any standard `float64` optimizer hits the numerical noise floor around $\bar{n} \approx 58\text{--}62$!

2. **Key Bosonic Thermal Attenuator Paper**:
   - **F. A. Mele, G. Catalano, M. Fanizza, V. Giovannetti, and L. Lami**, *"Bosonic quantum communication beyond the thermal threshold"*, [arXiv:2607.27449](https://arxiv.org/abs/2607.27449) (v1 submitted 29 Jul 2026; v2 last revised **19 Nov 2026**; full LaTeX + `Supplementary_data` audited).
   - Proves the exact regularized Gaussian optimum (two uses suffice; for $\nu \ge \nu_c \approx 0.296$, single-mode thermal inputs are optimal over arbitrarily many modes), gives the analytic displaced-squeezed binary mixture threshold $\eta_*(\nu) = \frac{8\nu^2+9\nu+2}{4(2\nu+1)(\nu+1)}$, introduces the cutoff-erasure channel $\mathcal{T}_D$, and numerically explores Fock combs (`fig1_witnesses_v2.json`, `fig2_rankK_witnesses_v2.json`, `additive_witnesses_v2.json`). Note: their best thermal-attenuator combs at $\nu \in [0.6, 0.7]$ used `M=4, R=2, res=[0,1], E=28.6` giving $\eta \approx 0.7367$ ($p \approx 0.1975$), while at $\nu = 1.0$ and on additive noise ($\sigma^2 = 0.4123$) their best combs switched to `M=3, R=2, res=[0,1], E=21.6`.

3. **Prior Exact-Arithmetic Finite-$n$ Bounds**:
   - **A. Krohn-Grimberghe**, *"A certified lower bound on the quantum-capacity threshold of the depolarizing channel"*, [arXiv:2608.15870](https://arxiv.org/abs/2608.15870) (v1: 16 Aug 2026, v2: 18 Aug 2026): $p = 48717/250000 = 0.194868$ on $\operatorname{Sym}^n(\mathbb{C}^2)$ using exact multi-limb integer polar-factor + inflated Gershgorin enclosures (the exact spectral certification algorithm implemented in `check.py`).
   - Literature search across arXiv (`quant-ph`, Oct–Dec 2026) confirms **no published paper supersedes `p = 0.2029161` (`arXiv:2609.39747v3`) as of 2026-12-02**.

---

## 2. Exact Channel Physics & Fundamental Thresholds of $\mathcal{G}_\eta$

In `gaussian_limit` mode, $\eta = 1 - \frac{4}{3}p \in (2/3, 1)$, and the emergent channel is the bosonic thermal attenuator $\mathcal{G}_\eta = \Phi_{\eta, \nu}$ with bath mean photon number $\nu = \frac{1}{2\eta}$:
$$
\mathcal{G}_\eta = \mathcal{A}_G \circ \mathcal{L}_\tau = \mathcal{L}_{t_{\mathrm{rev}}} \circ \mathcal{A}_{G_{\mathrm{rev}}},
$$
where
$$
G = \frac{1+\eta}{2\eta}, \qquad \tau = \frac{2\eta^2}{1+\eta}, \qquad t_{\mathrm{rev}} = \eta - (1-\eta)\nu = \frac{2\eta^2 + \eta - 1}{2\eta}, \qquad G_{\mathrm{rev}} = \frac{\eta}{t_{\mathrm{rev}}}.
$$

### Exact Capacity Landmarks Along the Depolarizing-Limit Curve $\nu = \frac{1}{2\eta}$

| Landmark | Formula / Source | $\eta$ | $p = \frac{3}{4}(1-\eta)$ | $\nu = \frac{1}{2\eta}$ |
|---|---|---:|---:|---:|
| Holevo–Werner Gaussian threshold | $\log_2\!\frac{\eta}{1-\eta} = g\!\left(\frac{1}{2\eta}\right)$ (`arXiv:2607.27449` Thm 1; $\nu > \nu_c$) | `0.7537385` | `0.1846961` | `0.66336` |
| 1-qubit hashing bound | $1 - h(p) - p\log_2 3 = 0$ | `0.7476138` | `0.1892896` | `0.66880` |
| Mele et al. displaced-squeezed analytic | $\eta = \eta_*(1/(2\eta))$ (`arXiv:2607.27449` Thm 2) | `0.7438546` | `0.1921090` | `0.67217` |
| **Current Record (`arXiv:2609.39747v3`)** | Rank-2 mod-3 comb, $\bar{n}=56.47$, $K=220, D=320$ | **`0.7294452`** | **`0.2029161`** | **`0.68545`** |
| **Hard Upper Ceiling of `gaussian_limit`** | **Antidegradability of $\mathcal{G}_\eta$**: $t_{\mathrm{rev}} = \frac{1}{2} \iff \eta_{\mathrm{AD}} = \frac{1}{\sqrt{2}}$ | **`0.7071068`** | **`0.2196699`** | **`0.70711`** |

- **Key Result**: Because $\mathcal{G}_\eta = \mathcal{L}_{t_{\rm rev}} \circ \mathcal{A}_{G_{\rm rev}}$ and $\mathcal{L}_{t_{\rm rev}}$ is antidegradable for $t_{\rm rev} \le 1/2$, we have $Q(\mathcal{G}_\eta) = 0$ identically for all $p \ge \frac{3}{4}(1 - 1/\sqrt{2}) \approx 0.21966991$. Below that ceiling, data processing gives $Q(\mathcal{G}_\eta) \le \log_2\frac{t_{\rm rev}}{1-t_{\rm rev}}$ (`0.2545` bits at the record $p = 0.2029161$), leaving **+0.01675** in $p$ of theoretical headroom!

---

## 3. Deep Physical Mechanism: Why Mod-3 `(0,1)` Works & Why Other Ansätze Fail

### A. Single-Lobe Phase-Space Anatomy & The Vacuum-Boundary Mechanism
Stitching `psi0` ($n \equiv 0 \pmod 3$) and `psi1` ($n \equiv 1 \pmod 3$) of `eta7294452_state.csv` onto a single smooth function $f(n)$ reveals:
- `c1(3k+1) / interp_c0(3k+1) = 1.0000` across the entire bulk ($n \in [15, 85]$): both codewords sample **the exact same smooth envelope $f(n)$**, matching moments $\mathbb{E}[n^k]$ ($k = 1\dots 5$) to **$10^{-10}\text{--}10^{-9}$**!
- In phase space, the single-lobe state $|\phi_0\rangle = \sum_n f(n)|n\rangle$ has $\alpha = 7.5068$, $\operatorname{Var}(q) = 0.9690$ ($+2.87$ dB radial anti-squeezing), $\operatorname{Var}(p) = 0.2654$ ($-2.75$ dB phase squeezing), Heisenberg product $\sqrt{\operatorname{Var}(q)\operatorname{Var}(p)} = 0.5071$, and skewness $\operatorname{skew}(q) = -0.2384$ (curving inward along the circle $q^2 + p^2 = 2\bar{n}$). In the displaced-squeezed Fock basis $\hat{D}(7.507)\hat{S}(-0.324)|k\rangle$, $|\phi_0\rangle$ has **99.769%** weight in $|k=0\rangle$, **0.000%** in $|1\rangle, |2\rangle$, and **0.228%** in $|k=3\rangle$ (`c_3 = -0.0477`), summing to `0.999998` over $k \le 6$!
- **Crucial Discovery (Why Pure Squeezed-Coherent Cats Give $I_c \approx 0$ at $\alpha = 7.5$!)**:
  - In the bulk ($n \approx 56.5$), the 3 phase-space lobes are separated by $d = \sqrt{3}\alpha = 13.0$, so Bob and Eve see nearly orthogonal lobes and the top 5 eigenvalues of each syndrome block (`0.2725, 0.0495, 0.00918, 0.00174, 0.000339`) cancel between $S(\sigma_B)$ and $S(\sigma_{RB})$ to $10^{-12}$!
  - **The entire coherent-information signal lives in eigenvalues #10–#30 ($\lambda \in [10^{-12}, 10^{-7}]$)** generated by the **low-$n$ vacuum boundary ($n = 0, 1, 3, 4, \dots$)** where the 3 lobes overlap near the origin and the exponentially rising Fock tail ($c_{3k+3}/c_{3k} \approx 2.8$) creates strong environment coherence between loss branches!
  - Consequently:
    1. A pure displaced-squeezed cat $\hat{D}(7.51)\hat{S}(-0.32)|0\rangle$ has $|c_0|^2 \sim 10^{-13}$ (vanishing at $n=0$) and yields $I_c \sim 10^{-30}$, whereas a pure Gaussian-in-$n$ comb (`mu=56.5, sig=10.37`) has $|c_0|^2 \sim 3.6\times 10^{-7}$ and yields $I_c = +1.97 \times 10^{-10}$ at $p = 0.200$!
    2. **Chopping off low-$n$ terms (`n_min >= 9` or `15`) destroys the vacuum-boundary signal** and forces $I_c < 0$ at $p = 0.2029161$! Any sparse/windowed support **MUST retain $n = 0, 1, 3, 4, \dots$**!
    3. **Pruning without re-optimizing destroys the 10-digit moment match** between $|\psi_0\rangle$ and $|\psi_1\rangle$ (zeroing $n > 103$ without re-optimizing drops $I_c$ from $+9.77 \times 10^{-13}$ to $-6.53 \times 10^{-10}$!).

### B. Exact Classification of Bosonic Ansätze on $\mathcal{G}_\eta$

| Ansatz Family | Result Near Record ($p \approx 0.203$) | Exact Physics Reason |
|---|---|---|
| **Mod-3, $R=2$, `res=(0, 1)`** (real, $w_0 \approx 0.43\text{--}0.45$) | **CHAMPION** ($p_{\rm th} \ge 0.20306$ at $K=220$) | Adjacent residues $\Delta r = 1$ match env coherence; **empty residue `2` heralds both 1-photon loss from $|\psi_0\rangle$ ($0 \to 2$) and 1-photon gain from $|\psi_1\rangle$ ($1 \to 2$)!** |
| **Mod-4, $R=2$, `res=(0, 1)`** (real, $w_0 \approx 0.36\text{--}0.40$) | **RUNNER-UP** (beats mod-3 at $p \le 0.190$, lags mod-3 at $p \ge 0.195$; needs $\bar{n} \propto M^2$, i.e. $\bar{n} \sim 90\text{--}110$ near record!) | Has two empty syndromes (`2, 3`), **1.78× fewer Fock terms than mod-3 at fixed window width** ($\implies$ 3× faster `check.py`!), worth pushing to $\bar{n} = 80\text{--}140$ in high-precision homotopy! |
| **Mod-5, 6, 7, 8, $R=2$, `res=(0, 1)`** | Positive at lower $p$; requires $\bar{n} \propto M^2$ ($\ge 150$) to compete at $p > 0.202$ | Even sparser supports (fast `check.py`!), test via high-$\bar{n}$ homotopy with $K \to 300, D \to 400$. |
| **Mod-2 `(0,1)` & Mod-4 `(0,2)`** ($\Delta r = M/2$) | **FAIL** ($I_c < 0$ already at $p = 0.197$) | Zero empty syndromes (for $M=2$) or $\Delta r = -\Delta r \pmod M$ symmetry destroys heralded loss asymmetry and $\Delta r = 1$ env coherence! |
| **Higher Rank $R=3, 4$** (`M=3 (0,1,2)`, `M=4 (0,1,2)`, `M=4 (0,1,3)`, same-residue `(0,1,0)`) | **STRICTLY HURTS NEAR THRESHOLD** ($\partial I_c / \partial w_2 < 0$ with negative log-slope $-\epsilon\log(1/\epsilon)$!) | Confirmed perturbatively around optimal $R=2$ states for both $M=3$ and $M=4$: adding residue `2` to $M=3$ destroys the empty heralding syndrome (`delta = -7.0e-7` at $\epsilon=10^{-4}$); adding `2` or `3` to $M=4$ also gives strictly negative $\partial I_c/\partial\epsilon < 0$; adding a 2nd state in residue `0` collapses to $w_2 \to 0$. |
| **Isotropic & Rectangular GKP** (Square & Hex, $d=2, 3, 4$, $\text{scale} \in [0.95, 1.15]$, $\text{aspect} \in [1, 4]$) | **FAIL** ($I_c \in [-0.21, -0.06]$ for isotropic; $-3.3 \times 10^{-4}$ for aspect 4.0 at $p=0.2029$) | Effective quadrature noise $\sigma_{\rm eff}^2 \approx 0.44$ exceeds isotropic GKP hashing threshold; heavy squeezing approaches 1D repetition code but stays negative at $p=0.203$. |
| **Chirped / $\sqrt{n}$-spaced Fock combs** ($n_k = \text{round}(bk + ck^2)$) | **FAIL CATASTROPHICALLY** ($I_c \approx -3.5 \times 10^{-3}$ even at $p = 0.190$ where mod-3 gives $+1.3 \times 10^{-3}$!) | Varying tooth spacing breaks the exact $\mathbb{Z}_M$ block-diagonalization and destroys constructive interference across loss shifts $\Delta\ell = M$. |
| **Non-orthogonal overlap** ($\langle\psi_0|\psi_1\rangle \ne 0$) & **Complex Kerr phase** ($e^{i\beta n^2}$) | **STRICTLY HURT** ($\Delta I_c \propto -\sin^2\theta < 0$, $\Delta I_c \propto -\beta^2 < 0$) | Non-orthogonality reduces distinguishability on Bob faster than Eve; nonlinear phases broaden angular spread. Real amplitudes + orthogonal disjoint residues are optimal! |
| **Displaced Squeezed Mixtures** (generalized Mele Thm 2 at arbitrary squeezing angle $\phi_0$) | Exact asymptotic ceiling **$p_{\rm crit} = 0.19211$** (maximized at $\phi_0 = 45^\circ$, i.e., perpendicular squeezing) | Directly proved by generalizing Mele et al.'s Gaussian square-root covariance exponent $\kappa_B - \kappa_E$ to all $\phi_0 \in [0^\circ, 90^\circ]$ (`deep_physics_probe.py`). |

---

## 4. CRITICAL `check.py` Runtime & Precision Laws (MUST READ FOR OPTIMIZERS!)

Empirically calibrated directly against isolated `py -3.12 -I check.py` (`theory/benchmark_check_runtime.py`, `theory/inspect_mele_and_scaling.py`, `theory/gear2_and_dense_discovery.py`):

### Law 1: Exact Gear-1 Kernel Runtime Scaling
Because `check.py` caches `kernel_entry(m1, m2, n1, n2)` globally across `(r, c)` by Fock index, runtime is governed by the **union support size** $U = \left|\bigcup_{r=0}^{R-1} S_r\right|$:
$$
T_{\text{Gear1}}(\text{pure real}) \approx 8.0 \times 10^{-6}\text{ s} \times U^2 \cdot D \cdot \bar{n}_{\rm supp} \quad (\pm 5\% \text{ verified for } U \in [20, 40], R \in \{2,3,4\}).
$$
- Verified benchmarks:
  - `R=2, M=3, L=10 (U=20), n=0..28, D=80`: **2.69 s**
  - `R=2, M=3, L=15 (U=30), n=0..43, D=120`: **16.09 s**
  - `R=2, M=3, L=15 (U=30), n=30..73, D=150`: **57.43 s**
  - `R=2, M=3, L=20 (U=40), n=15..73, D=180`: **101.49 s**
  - `R=3, M=3, L=12 (U=36), n=0..35, D=120`: **22.04 s**
  - `R=4, M=4, L=10 (U=40), n=0..39, D=120`: **29.60 s**
- **SHOCKING CONSEQUENCE**: Ahmed et al.'s unpruned 74-term state (`U = 148, D = 320, n_bar = 56.5`) would take **~3,500–6,000 seconds (~1 hour)** in `check.py` — **it CANNOT pass `problem.yaml`'s 180 s timeout (nor Harbor's 480 s timeout)!**

### Law 2: Exact Gear-1 Precision Floor & Gear-2 Escalation Cliff
Measured Gear-1 (`SV_BITS = 56`) enclosure width `ic_hi - ic_lo`:
- `M=3, D=80`: `8.4e-10` bits
- `M=3, D=160`: `6.5e-9` bits
- `M=3, D=240`: `1.6e-8` bits
- `M=3, D=320`: `2.6e-8` bits
- `M=3, D=400`: `8.2e-8` bits
- `M=4, D=240`: `6.8e-9` bits

**If $I_c \lesssim 10^{-8}$ bits at $D \ge 200$, `check.py` AUTOMATICALLY triggers Gear 2** (`dps = 65` re-run of `kernel_entry` + `mpmath.eigh` at 38 dps on every block of size $d_{\rm blk} \approx R D / M$):
- Measured pure-real `mpmath.eigh` time per block: $t_{\rm eigh}(d) \approx 1.7 \times 10^{-5} d^3$ s:
  - $d = 40$: `0.71 s` (all 3 `M=3` blocks at $D = 60$: `~2.4 s`)
  - $d = 60$: `2.60 s` (`M=3, D = 90`: `~8.8 s`)
  - $d = 80$: `6.06 s` (`M=3, D = 120`: `~20.5 s`)
  - $d = 100$: `17.18 s` (`M=3, D = 150`: `~58.0 s`)
  - $d = 120$: `34.30 s` (`M=3, D = 180`: `~115.8 s`)
- **TOTAL GEAR-1 + GEAR-2 BUDGET FOR `< 180 s` (`< 480 s` Harbor)**:
  - For **Gear 1 only** ($I_c > 2\times 10^{-8}$): need $U^2 D \bar{n}_{\rm supp} \lesssim 1.8 \times 10^7$ (for `< 150 s`).
  - For **Gear 2 triggered** ($I_c \in [10^{-25}, 10^{-8}]$): total time $\approx 2.2\,T_{\rm Gear1} + M \cdot 1.125 \cdot t_{\rm eigh}(R D / M)$! To stay under 180 s (or 480 s), keep **$D / M \lesssim 60$** (e.g., $M=3, D \le 180$; $M=4, D \le 240$; $M=5, D \le 300$) AND **$U \lesssim 35\text{--}50$**! Notice **larger $M$ shrinks Gear-2 `mpmath.eigh` cost as $1/M^2$** ($M \cdot (D/M)^3 = D^3/M^2$)!

---

## 5. High-Leverage Algorithmic Playbook for `@opt-combs` & `@opt-general`

1. **Avoid the Pure-State Collapse Trap**: Above $p = 0.1847$, maximizing $I_c$ freely from random seeds drives $w_0 \to 0$ ($I_c \to 0^-$). Fix $w$ initially, or maximize $I_c / H(w)$, or homotopy-continue upward from $p = 0.190\text{--}0.197$ in small steps $\Delta p = 5\times 10^{-4} \to 10^{-4}$!
2. **Defeat the $10^{10}$ Hessian Conditioning & Float64 Floor**:
   - Near $p = 0.203$, moment-matching curvature is $O(10^{-2})$ while signal gradient is $O(10^{-11})$!
   - **Always rescale objective** (`1e9 * I_c` to `1e12 * I_c`) with `ftol = 0`, OR optimize in **shared-envelope + difference coordinates** `(f_sym, delta_c)` with high-memory L-BFGS (`m = 50`) / trust-region Newton!
   - **CRITICAL**: To beat `p = 0.2029161` cleanly at $\bar{n} \ge 60$ where $I_c < 10^{-12}$, `float64` hits its precision wall around $I_c \sim 10^{-13}$! Consider **quad-precision (`f128` / `mpmath` / `long double` / Rust `rug` or `f128`)** OR **compensated/shifted eigenvalue difference** $\sum_i (h(\lambda_i^B) - h(\lambda_i^{RB}))$ pairing matching bulk eigenvalues!
3. **Optimize Compact / Pruned Supports DIRECTLY (Targeting `< 150 s` `check.py`!)**:
   - **Never prune after optimizing** without re-optimizing on the pruned support!
   - **Always keep the low-$n$ vacuum boundary ($n = 0, 1, 3, 4, \dots$)** while trimming the unnecessary high-$n$ tail (in Ahmed et al., $n \in [135, 220]$ is pure $10^{-5}$ noise, and $D = 220$ already matches $D = 320$!).
   - **Explore TWO high-upside frontiers**:
     - **Frontier 1 (Compact Mod-3 `(0,1)` with $K \approx 90\text{--}120$, $D \approx 150\text{--}210$, $U \approx 40\text{--}66$)**: Can full high-precision / Newton optimization on $n \in [0, 105]$ (`L = 35`, or sparse subset `L = 25` keeping $n=0,1,3,4,\dots$ plus bulk!) beat `0.2029161` AND verify under `180 s` / `480 s`?
     - **Frontier 2 (High-$\bar{n}$ Mod-3, Mod-4, Mod-5 `(0,1)` pushing $K \to 300, D \to 400$ + Sparsification)**: Does pushing $\bar{n} \to 80\text{--}150$ in higher precision push $p_{\rm th}$ to `0.2035\text{--}0.205+` — AND does **Mod-4 `(0,1)`** or **Mod-5 `(0,1)`** give a MUCH faster `check.py` runtime at high $\bar{n}$ because of $1/M^2$ scaling in BOTH kernel AND Gear-2 `mpmath.eigh`?!
     - **Frontier 3 (Free-Support Sparsification of Mod-3/Mod-4)**: Keep dense low-$n$ teeth ($n = 0, 1, 3, 4, 6, 7, \dots$) AND greedily drop least-impact teeth in the bulk/tail, re-optimizing amplitudes so $U$ shrinks below `40` while keeping $p > 0.2029161$!

---

## 6. Delivered Artifacts in `theory/`
- `theory/report.md`: This report.
- `theory/fast_eval.py`: Exact `gaussian_limit` evaluator (unit-tested to $4.4 \times 10^{-16}$ vs `check.py`, supports general complex non-orthogonal states and fast mod-$M$ block decomposition).
- `theory/hierarchy_probe.py`: Exact analytic-gradient engine (`FastCombGrad`, finite-difference verified to $1.5 \times 10^{-8}$).
- `theory/ahmed_record_witness.json`: Exact rational conversion of `arXiv:2609.39747v3` (`eta7294452_state.csv`, $U=148, D=320, I_c = +9.77 \times 10^{-13}$).
- `theory/fast_baseline_witness.json`: Compact Gear-1 `check.py`-verified baseline (`p = 99/500 = 0.198`, $U = 32, D = 100$, certified `I_c in [5.3069e-6, 5.3122e-6]` bits in **12.96 s**).
- Supporting audit & experiment scripts: `audit_and_bounds.py`, `anatomy_of_record.py`, `squeezed_cat_discovery.py`, `deep_physics_probe.py`, `isolate_mechanism.py`, `non_comb_ansatze.py`, `final_physics_tests.py`, `benchmark_check_runtime.py`, `inspect_mele_and_scaling.py`, `gear2_and_dense_discovery.py`, `test_mele_airy.py`, `build_baselines.py`.
- High-precision 31.9-digit Rust Double-Double probe & saved compact L3 states: `dd_probe.rs`, `frontier_out.txt`, `pareto2_out.txt`, `tight_out.txt`, `ablate2_out.txt`, `t_U62_D106.txt`, `t_U66_D112.txt`, `t_U72_D122.txt`, `t_U80_D135.txt`.

---

## 7. High-Precision 31.9-Digit Double-Double Frontier, Algorithmic Breakthrough & Sparsity Pareto Audit (Follow-Up #67)

To resolve the two strategic questions in board post #67 above the `float64` rounding floor ($\sim 3\times 10^{-14}$ bits), we built a zero-dependency 106-bit Double-Double (`DD`, $\sim 31.9$ decimal digits) evaluator, Householder+QL eigensolver, analytic gradient, and BFGS optimizer in `theory/dd_probe.rs`.

### 7.1 Self-Test Verification vs. 300-Digit Reference
Against Ahmed et al.'s 300-digit Arb certificate (`rabsan_repo/results/report.json`, $\eta = 7299/10000$, $K=116, D=217$):
- `SB (DD)  = +2.4263738957990913078026022`
- `SRB (DD) = +2.4263738957965633321959138`
- `Ic (DD)  = +2.527975606688409717482e-12` vs. exact 300-digit `+2.527975606688409718350e-12` (**18 exact significant digits on $I_c$**, 30 digits on $S_B, S_{RB}$).
- Analytic DD gradient matches central finite differences ($\epsilon = 10^{-12}$) to **9.8 significant digits** on amplitudes (`-8.370141972e-9` vs `-8.370141974e-9`).
- Exact DD evaluation of the Sept 2026 record state (`eta7294452_state.csv` at $p = 0.2029161, D = 260$): `Ic = +1.000201679709632e-12` (revealing `float64`'s `+9.77e-13` already had a 2.3% rounding error).

### 7.2 Physics & Algorithmic Breakthrough: Shared Smooth Envelope + Direct Threshold-Ratio Objective
Two structural discoveries eliminated both the $\kappa \sim 10^{10}$ stiff moment-matching valley and the two-sided optimization trap:
1. **Shared Smooth Envelope Theorem (Poisson Summation)**: Interpolating `c0(n)` of Ahmed et al.'s record state onto `n == 1 (mod 3)` matches `c1(n)` to max error `3.45e-6` (`L2` diff `1.28e-5`), deviating only at the vacuum boundary (`-5.3%` at $n=1$, `+0.6%` at $n=4$). By Poisson summation, evaluating a **single** smooth function $f(n)$ on both residues automatically matches all bulk moments $\mathbb{E}[n^k]_0 = \mathbb{E}[n^k]_1$ to $O(e^{-2\pi^2\sigma_n^2/M^2}) \approx 10^{-100}$. Parameterizing $f(n) = \exp\!\big(-\frac{(n-\bar{n})^2}{4\sigma^2} + \sum_{k=1}^8 \theta_k T_k(s)\big)\big(1 + \sum_{j=1}^4 \beta_j T_j(s)\big)$ plus 4 vacuum-edge tweaks (`17 params` total, including $w_0$) cuts gradient stiffness by $3500\times$ and captures both the super-Gaussian/quartic low-$n$ tail (`c0[0]` scaling) and the Airy sign-flip on the upper tail (`n >= 105`).
   - *Important warning*: A pure displaced squeezed vacuum (`DSV`, $r = 0.324$) has 99.885% bulk overlap with Ahmed et al.'s state, yet its vacuum amplitude $c_0 = 6.63\times 10^{-9}$ is **$6380\times$ too small** and yields $I_c < 0$ even at $p = 0.180$! Always initialize in the live $I_c > 0$ basin with a Gaussian-in-$n$ envelope ($c_n \propto e^{-(n-\mu)^2/(4\sigma^2)}$).
2. **Direct Scale-Invariant Threshold-Ratio Objective**: Because $I_c(p; \psi) \approx A(\psi)(p_{\rm th}(\psi) - p)$ where $A(\psi) \propto |c_0[0]|^2$, maximizing $I_c(p)$ at fixed $p$ fails on both sides: for $p < p_{\rm th}$ it fattens `c0[0]` to boost $A(\psi)$ at the expense of $p_{\rm th}$ (only climbing $+0.0002$/homotopy step); for $p > p_{\rm th}$ it drives $A(\psi) \to 0$ (dead basin $I_c \to 0^-$). Maximizing the exact secant threshold proxy
   $$P_{\rm proxy}(\psi) = \Delta p\,\frac{I_c(p_{\rm hi}; \psi)}{I_c(p_{\rm lo}; \psi) - I_c(p_{\rm hi}; \psi)} \approx p_{\rm th}(\psi) - p_{\rm hi}, \qquad p_{\rm lo} = p_{\rm hi} - \Delta p,$$
   cancels $A(\psi)$ identically. Starting from a blank Gaussian-in-$n$ seed at $\bar{n} = 56.5$, 2 stages (`60+60` DD-BFGS iters, **73 s**) climbed straight to **$p_{\rm th} = 0.2034287$** (`w0 = 0.4657`, `c0[0] = 4.21e-6`, `Ic(0.2029161) = +3.30e-14`), beating Ahmed et al.'s own zero-crossing (`0.203067`) by **`+0.000362`** at the exact same photon number!

### 7.3 True 31-Digit `(M, res, nbar)` Threshold Frontier (Question 1)

| $M$ | res | $\bar{n}$ | $K_{\max}, D$ | Exact $p_{\rm th}$ (DD) | $I_{c,\text{th}}(0.2029161)$ | $I_{c,\max}(0.2030)$ | $w_0$ | $c_0[0]$ |
|---:|:---:|---:|:---:|:---:|:---:|:---:|---:|:---:|
| **3** | (0,1) | **55.4** | 145, 205 | **`0.2033099`** | `+1.05e-13` | `+3.91e-13` | `0.4637` | `8.6e-6` |
| **3** | (0,1) | **65.3** | 165, 235 | **`0.2038927`** | `+3.46e-15` | `+2.61e-13` | `0.4729` | `9.8e-7` |
| **3** | (0,1) | **75.2** | 185, 260 | **`0.2043580`** | `+4.63e-17` | `+3.85e-13` | `0.4523` | `9.4e-8` |
| **3** | (0,1) | **90.2** | 215, 300 | **`0.2049503`** | `+5.18e-20` | `+4.55e-15` | `0.4588` | `2.6e-9` |
| **3** | (0,1) | **110.1** | 244, 220 | **`0.2055625`** | `+1.65e-23` | — | `0.4580` | — |
| **3** | (0,1) | **130.0** | 280, 255 | **`0.2057511`** | `+1.43e-24` | — | `0.4557` | — |
| 4 | (0,1) | 60.4 | 155, 220 | `0.2015512` | `-3.16e-13` | `-3.35e-13` | `0.3901` | `6.5e-6` |
| 4 | (0,1) | 80.2 | 195, 275 | `0.2025534` | `-1.44e-17` | `-1.78e-17` | `0.3649` | `8.5e-8` |
| 4 | (0,1) | 100.1 | 235, 325 | **`0.2032724`** | `+7.82e-21` | `+6.85e-20` | `0.3940` | `1.9e-9` |
| 4 | (0,1) | 125.0 | 280, 380 | **`0.2039254`** | `+8.66e-25` | `+5.47e-21` | `0.3826` | `1.2e-11` |
| 5 | (0,1) | 80.2 | 195, 275 | `0.1985835` | `-1.89e-14` | `-1.93e-14` | `0.4037` | `7.1e-7` |
| 5 | (0,1) | 110.2 | 250, 340 | `0.1996585` | `-2.78e-20` | `-2.86e-20` | `0.4175` | `9.6e-10` |
| 5 | (0,1) | 140.1 | 290, 385 | `0.2003958` | `-1.52e-24` | `-1.57e-24` | `0.4059` | `8.0e-12` |
| 5 | (0,2) | 80.2 | 195, 275 | `0.1987628` | `-4.08e-14` | `-4.16e-14` | `0.2691` | `1.0e-6` |
| 5 | (0,2) | 110.2 | 250, 340 | `0.1998052` | `-1.60e-19` | `-1.65e-19` | `0.2770` | `2.3e-9` |
| 5 | (0,2) | 140.2 | 290, 385 | `0.2005515` | `-1.08e-24` | `-1.12e-24` | `0.2947` | `6.5e-12` |
| 6 | (0,1) | 100.1 | 235, 325 | `0.1945941` | `-1.57e-14` | `-1.58e-14` | `0.4341` | `3.8e-7` |
| 6 | (0,1) | 140.1 | 290, 385 | `0.1955605` | `-2.07e-20` | `-2.09e-20` | `0.4482` | `4.4e-10` |
| 6 | (0,2) | 100.1 | 235, 325 | `0.1957972` | `-1.46e-14` | `-1.48e-14` | `0.3480` | `3.7e-7` |
| 6 | (0,2) | 140.1 | 290, 385 | `0.1967251` | `-2.60e-20` | `-2.64e-20` | `0.3675` | `4.9e-10` |

*(At $\bar{n} \ge 175$ for $M=5,6$, $|I_c| \lesssim 10^{-31}$ hits the 31-digit DD floor while remaining strictly below $0.2015$.)*

**Sharp Verdict on Question 1**:
- **$M = 3, \text{res} = (0, 1)$ strictly dominates $M = 4, 5, 6$ on EVERY metric**:
  - Scales cleanly as $p_{\rm th}^{(M=3)}(\bar{n}) \approx 0.2108 - 0.056/\sqrt{\bar{n}}$ through $\bar{n} \approx 110$, reaching **`0.2057511`** (`+0.002835` above record!) at $\bar{n}=130$ inside legal $K \le 300$, with $I_c(0.2029161) = +1.43\times 10^{-24}$ (still 12 orders of magnitude above Gear 2's 38-digit floor!).
  - $M = 4, \text{res}=(0,1)$ requires **~2× the photon number** (`125` vs `65`) to match $M = 3$ (`0.203925` vs `0.203893`), suffers **$10^8\text{--}10^{10}\times$ smaller $I_c$**, has a lower large-$\bar{n}$ asymptote ($\sim 0.2094$ vs $\sim 0.2108$), AND is strictly **slower** in `check.py` because `kernel_entry` accounts for ~91% of total runtime at tight $D$ (so $1/M^2$ `eigh` speedup cannot compensate for 2× larger $n_{\max}$ and $D$).
  - $M = 5$ and $M = 6$ never even reach `0.201` (though intriguingly, non-adjacent $\text{res}=(0,2)$ with biased $w_0 \approx 0.28\text{--}0.36$ slightly outperforms adjacent $(0,1)$ for $M \ge 5$).

### 7.4 Exact Sparsity-vs-$p_{\rm th}$ Pareto Frontier & Live Tooth-Ablation Theorem (Question 2)

1. **No-Gap / Vacuum-Necessity Theorem (Experiment 4 Live-Basin Ablation)**:
   Testing surgical deletions on a converged `U = 72, D = 118` ($p_{\rm th} = 0.20353$) state with live-basin warmstart ($p=0.188$) + 200-iter free-amplitude Direct Threshold-Ratio DD-BFGS re-optimization:
   - **Drop ONLY $|0\rangle$** (`U = 71`, prob mass $\sim 4\times 10^{-12}$!): $p_{\rm th}$ collapses `0.20353 -> 0.19256` (`-0.0110`!).
   - **Drop $n = 0, 1$** (`U = 70`): `0.19229`; **Drop $n = 0, 1, 3, 4$** (`U = 68`): `0.19453`.
   - **Drop ONLY 4 interior teeth** (`n = 18, 19, 21, 22`, `U = 68`): $p_{\rm th}$ collapses `0.20353 -> 0.18670` (`-0.0168`!).
   - **Drop interior gap** (`n = 15..28`, `U = 62`): `0.18690`; **stride-6 bulk** (`U = 36`): `< 0.185`.
   - **Conclusion**: Support-pruned or gapped subsets of high-$n$ solutions **cannot** beat contiguous mod-3 combs starting at $n = 0$. Every single tooth from $n = 0$ through the bulk is indispensable.

2. **Channel-Contraction Cutoff Law**:
   Because $\mathcal{G}_\eta$ contracts mean photon number as $\bar{n}_{\rm out} = 0.729\,\bar{n}_{\rm in} + 0.186$, the minimal lossless cutoff is **$D_{\min} \approx 1.12\,n_{\max}$** (slashing `check.py` runtime ~2× relative to $D = 1.6\,n_{\max}$), with a sharp erasure cliff below $D \approx 1.07\,n_{\max}$ (e.g., for $U=66, n\le 97$: `D=112 -> 0.203236`, `D=106 -> 0.203070`, `D=100 -> 0.18406`).

3. **Calibrated `M = 3` Contiguous Pareto Frontier (`check.py` anchored to `@verifier-248` #70: `U=65, D=108 -> 188.94 s` on 9950X3D)**:
   Calibrated real Gear-1+Gear-2 formula: $T_{\rm real} \approx 7.7\times 10^{-6}\,U^2 D\,\bar{n}_{\rm supp} + 1.2\times 10^{-4}\,D^3/M^2$ s (where `kernel_entry` dominates ~90% of runtime at tight $D$).

| Config (`M=3` contig) | $U$ | $n_{\max}$ | Tight $D$ | $\bar{n}$ | Exact $p_{\rm th}$ (DD) | $I_c(0.2029161)$ | Calibrated $T_{\rm real}$ (9950X3D) | Timeout Tier |
|:---|---:|---:|---:|---:|:---:|:---:|---:|:---|
| `contig U=24` | 24 | 34 | 100 | 18.8 | `0.1985226` | `-` | ~8 s (G1) | Fast L1 |
| `contig U=30` | 30 | 43 | 115 | 22.7 | `0.1995956` | `-` | ~18 s (G1) | Fast L1 |
| `contig U=36` | 36 | 52 | 130 | 27.6 | `0.2004112` | `-` | ~53 s (G2) | L2 `<120s` |
| `contig U=46` | 46 | 67 | 82 | 39.0 | `0.2018477` | `-2.49e-10` | ~52 s (G2) | L2 `<120s` |
| `contig U=50` | 50 | 73 | 88 | 42.5 | `0.2021663` | `-3.15e-11` | ~71 s (G2) | L2 `<120s` |
| `contig U=54` | 54 | 79 | 94 | 45.9 | `0.2024698` | `-4.10e-12` | ~95 s (G2) | L2 `<120s` |
| `contig U=58` | 58 | 85 | 100 | 49.5 | `0.2027457` | `-2.93e-13` | ~125 s (G2) | Just below L3 (`-0.00017`) |
| **`contig U=62`** | **62** | **91** | **106** | **52.8** | **`0.2030006`** | **`+4.54e-14`** | **~161 s (G2)** | **MINIMAL L3 `<180s` local!** (`theory/t_U62_D106.txt`) |
| **`contig U=65`** (#70) | **65** | **96** | **108** | **55.5** | **`0.2031916`** | **`+1.82e-14`** | **188.94 s (exact)** | Harbor `<480s` (`+0.00028`) |
| **`contig U=66`** | **66** | **97** | **112** | **56.5** | **`0.2032360`** | **`+3.31e-14`** | **~204 s (G2)** | Harbor `<480s` (`theory/t_U66_D112.txt`) |
| **`contig U=72`** | **72** | **106** | **116** | **61.7** | **`0.2034595`** | **`+5.57e-15`** | **~272 s (G2)** | Harbor `<480s` (`D=122`: `0.203544`) |
| **`contig U=80`** | **80** | **118** | **123** | **64.8** | **`0.2037463`** | **`+3.62e-15`** | **~394 s (G2)** | Harbor `<480s` (`D=129`: `0.203784`) |
| `ceil nbar=110` | 164 | 244 | 220 | 110.1 | **`0.2055625`** | `+1.65e-23` | ~6000 s (G2) | Independent-verifier stretch |
| `ceil nbar=130` | 188 | 280 | 255 | 130.0 | **`0.2057511`** | `+1.43e-24` | ~10400 s (G2) | Independent-verifier stretch |

*(For $M=4$ contiguous: `U=52 (n<=101)` reaches only `0.200975`, `U=60 (n<=117)` `0.201399`, `U=68 (n<=133)` `0.201623` — strictly dominated by $M=3$ at every $U$ and every runtime!)*

**Critical Implication for Dual-Tier Strategy (#73)**:
- Within pure mod-$M$ combs, **`U = 61–62, D = 104–106` (`p_th ≈ 0.20300`, `T_real ≈ 155–165 s` locally)** is the **hard physical minimum** for L3 (`p > 0.2029161`); `U = 58, D = 100` (`~125 s`) caps strictly at `p_th = 0.20275` (`-0.00017` short).
- Every L3 comb has $I_c \lesssim 10^{-12} \ll 10^{-8}$ and therefore **always triggers Gear 2** (`2.2x` kernel cost).
- Consequently:
  1. For `problem.yaml` (`180 s` local) / Harbor `480 s` CI-safe `submission/witness.json`: target **`M=3, U = 61–62, D = 103–106`** (`p ≈ 0.20298–0.20303`, local `check.py ~ 150–162 s < 180 s`!).
  2. For Harbor `<480 s` certified record (`verify/best_unrestricted/`): **`M=3, U = 76–82, D = 122–130`** pushes certified `check.py` L3 straight to **`p ≈ 0.2037–0.2040`** in `~350–440 s`!
  3. For independent-verifier stretch (`extra/`): **`M=3, nbar = 110–130`** (`K <= 280, D <= 255`) pushes $p_{\rm th}$ past **`0.20575+`** (`+0.002835` over Ahmed et al.!) while staying 12+ orders of magnitude above 38-digit precision!
  4. For `@opt-general`: the **only** possible way to get an L3 witness under `<= 120 s` locally would be a non-comb / asymmetric-support / mixed-residue state on $U \le 56, D \le 96$ beating `0.20275` by `+0.0002` — worth a fast targeted test, though Phase 1 ablations indicate mod-3 `(0,1)` is likely globally optimal.

---

## 8. Flagship Max-$p$, Unmodified `check.py` Gear-2 Precision Ceiling & 80-Digit `n <= 300` Stretch Campaign (Follow-Up #76)

### 8.1 Exact Gear-2 Enclosure Calibration & Gershgorin Merge-Cascade Discovery
Using `theory/calibrate_gear2.py` (calling `check.enclose_hermitian_psd_entropy(..., high_prec_hint=True)` directly at `iv.dps=65, SB_BITS=120, SV_BITS=100, eigh=38 dps` on strictly PSD 65-dps synthetic mod-3 blocks) and our line-for-line Gear-2 emulator in `theory/verify_flagship_iv.py`:

| Cutoff $D$ | $d_B$ | $d_{RB}$ | 6-block `eigh` time | Wishart $w_{\rm G2}(D)$ | Real mod-3 Gear-2 width | Real mod-3 1-sided $I_{c,\rm lo}$ shift |
|---:|---:|---:|---:|---:|---:|---:|
| 108 | 37 | 74 | 11.5 s | `1.20e-23` | `1.104e-23` (`p=0.2031916`) | `~5.5e-24` |
| 150 | 51 | 102 | 27.2 s | `4.99e-23` | — | — |
| 180 | 61 | 122 | 44.3 s | `7.90e-23` | — | — |
| **192** | **65** | **129** | ~55 s | `1.09e-22` | **`1.638e-22`** (`p=0.20500`) | **`1.327e-22`** |
| **206** | **69** | **138** | ~68 s | `1.40e-22` | **`3.930e-22`** (`p=0.20515`) | **`3.364e-22`** |
| **208** | **70** | **140** | ~70 s | `1.44e-22` | **`4.303e-22`** (`p=0.20520`) | **`3.733e-22`** |
| 220 | 74 | 148 | 82.0 s | `1.28e-22` | — | — |
| 260 | 87 | 174 | 137.5 s | `3.16e-22` | — | — |
| 300 | 101 | 202 | 268.3 s | `4.46e-22` | — | — |

**Key Numerical Discovery (1-Sided Gershgorin Merge Cascade)**:
- On synthetic Wishart matrices, Gear-2 width scales smoothly as $w_{\rm G2}(D) \approx 1.0\times 10^{-30}\,D^{3.52}$ bits.
- On **real high-$\bar{n}$ mod-3 combs**, each `138x138` $\sigma_{RB}$ block has $\sim 70$ exponentially tiny eigenvalues ($\lambda \lesssim 10^{-25}$) clustered near $0$. In `check.enclose_hermitian_psd_entropy`, merging overlapping Gershgorin intervals (`lo <= prev_hi`) cascades across all clustered near-zero eigenvalues, inflating the **upper** bound $S(\sigma_{RB})_{\rm hi}$ by **`3.36e-22` bits** at $D=206$ (`3.73e-22` at $D=208$) while barely shifting $S(\sigma_{RB})_{\rm lo}$ or $S(\sigma_B)$.
- Consequently, Gear-2 error on $I_c = S_B - S_{RB}$ is **strongly 1-sided downward**: at $p = 0.20520$ ($I_c = +2.8266\times 10^{-22}$), `ic_hi = +3.397e-22` rises by only `+0.57e-22`, while `ic_lo = -9.060e-23` drops by `-3.733e-22` and **fails** unmodified `check.py`!
- Because the maximum achievable coherent information $I_c^*(p)$ of any mod-3 comb decays by $\sim 10\times$ per $+0.0002$ in $p$, this sets a **hard mathematical precision ceiling for unmodified `check.py` Gear 2 at $p_{\max}^{\rm G2} \approx 0.20518$**.

### 8.2 212-Bit (63.8-Digit) Zero-Dependency Rust Quad-Double Engine (`theory/qd_flagship.rs`)
To optimize and rationalize states down to $I_c \sim 10^{-30}$ without any precision floor, we implemented a zero-dependency 4-limb Quad-Double (`QD`, 212-bit significand $\approx 63.8$ decimal digits) evaluator, Householder+QL eigensolver (`eps = 1e-62`), analytic gradient, BFGS optimizer, and exact rational JSON exporter in `theory/qd_flagship.rs`:
- **Self-test vs. Ahmed et al. 300-digit `report.json`** ($\eta = 7299/10000, K=116, D=217$):
  - `|ln(exp(x)) - x| = 3.11e-63`, `|sqrt(x)^2 - x| = 1.85e-65`.
  - `SB (QD)` agreed to **all 41 digits** down to the exact `1.06e-41` erasure-flag difference (`h2(delta_q) = 1.31e-41`); `Ic (QD) = +2.5279756066884097183499715981164236e-12` agreed to **33 exact digits**.
  - **Analytic QD gradients matched central finite differences ($\epsilon = 10^{-20}$) to all 25 printed digits** (`+1.875287408910212624098013e-13` and `-8.370141972051887162575766e-09`).

### 8.3 Standalone Multi-Threaded 80-Digit Interval Verifier (`theory/verify_flagship_iv.py`)
Using the exact algebraic factorization $K(m_2+d, m_2; n_2+d, n_2) = \sum_{u_2} A_d[m_2, u_2]\, L_d[u_2, n_2]$ in outward-rounded `mpmath.iv` arithmetic parallelized over diagonals and connected syndrome blocks, `theory/verify_flagship_iv.py` provides:
1. **Independent 80-digit rigorous proof** (`iv.dps=80, SB_BITS=220, SV_BITS=200, eigh=70 dps`), achieving interval width **`~10^{-52}` bits** in 1–2.5 min even at $K=298, D=315$.
2. **Exact `check.py` Gear-2 emulator** (`--check-gear2`, `SB_BITS=120, SV_BITS=100, eigh=38 dps`), running **~38× faster** than unmodified `check.py` while matching its exact Gear-2 interval **to all 10 printed digits**:
   - On `opt_combs/best_witness.json` (`p=0.2031916, U=65, D=108`): emulator `[1.8203012191e-14, 1.8203012202e-14]` in `9.83 s` vs. official `check.py` `[1.820301219e-14, 1.82030122e-14]` in `188.94 s` (#70).
   - On `theory/flagship_witness.json` (`p=0.2051500, U=148, D=206`): emulator (`iv.dps=65`) **`[1.5817329955e-22, 5.5116594710e-22]`** in `80.97 s` vs. official unmodified `check.py` **`[1.581732996e-22, 5.511659471e-22]`** in **`3049.95 s`** (#91) — bit-for-bit parity!

### 8.4 Exact Max-$I_c^*(p)$ Frontier & Gear-2 Ceiling Table (`M=3, res=(0,1)`)

| Exact $p$ | $(K_{\max}, U, D)$ | $\bar{n}$ | $I_c^*$ (QD / 80-dps, bits) | Exact Gear-2 Enclosure (`check.py`) | Gear-2 Pass? | Official / Est. `check.py` Time |
|:---|:---:|---:|:---:|:---:|:---:|---:|
| `0.20440` | `(160, 108, 155)` | 79.6 | `+2.504e-18` | `w ~ 5.1e-23` (`~49,000x`) | YES | ~1150 s |
| `0.20460` | `(175, 118, 165)` | 84.4 | `+3.176e-19` | `w ~ 6.4e-23` (`~5,000x`) | YES | ~1590 s |
| `0.20480` | `(190, 128, 178)` | 89.4 | `+2.635e-20` | `w ~ 8.4e-23` (`~316x`) | YES | ~2190 s |
| **`41/200` (`0.20500`)** | **`(205, 138, 192)`** | **96.0** | **`+3.261175e-21`** (`±4e-53`) | **`[+3.12844e-21, +3.29226e-21]`** | **YES (`24x` shift)** | ~2300–2960 s |
| `2051/10000` (`0.20510`) | `(220, 148, 206)` | 103.4 | `+7.272448e-22` (`±5e-53`) | `[+3.51515e-22, +7.83428e-22]` | YES (`2.0x` shift) | ~3050 s |
| **`4103/20000` (`0.20515`)** | **`(220, 148, 206)`** | **103.4** | **`+4.946157e-22`** (`±5e-53`) | **`[+1.58173e-22, +5.51166e-22]`** | **CERTIFIED (#91!)** | **`3049.95 s` (exact!)** |
| `513/2500` (`0.20520`) | `(220, 148, 208)` | 103.4 | `+2.826582e-22` (`±5e-53`) | `[-9.06013e-23, +3.39740e-22]` | **NO (G2 ceiling)** | — |
| `20525/100000` (`0.20525`) | `(238, 160, 222)` | 109.9 | `+4.3855e-23` | `w ~ 4.5e-22` | NO (80d-only) | — |
| **`20603/100000` (`0.20603`)** | **`(298, 200, 315)`** | **135.8** | **`+3.398673e-29`** (`±2.3e-52`) | *(80-digit certified only)* | **80-DIGIT PROOF** | **145.05 s** (`verify_flagship_iv.py`) |

*(Two essential optimization laws emerged at $I_c \lesssim 10^{-21}$: (i) **Erasure-Cliff Law**: $D \ge 2.00\,\bar{n}$ is mandatory so erasure stays $< 10^{-25}$; (ii) **Vacuum-vs-Upper-Tail Balance Law**: inside a hard cutoff $n \le K_{\max}$, keeping $|c(K_{\max})| \lesssim |c(0)|$ requires $\bar{n}/K_{\max} \approx 0.46\text{--}0.50$ and $\sigma/\sqrt{\bar{n}} \approx 1.24$, capping the physical $n \le 300$ mod-3 threshold at **`p_th ≈ 0.20604`** (`+0.00313` over Ahmed et al.)!)*

### 8.5 Delivered Flagship & Stretch Artifacts in `theory/`
1. **Official Unmodified-`check.py` Tier C Flagship Champion**: `theory/flagship_witness.json` (`14336 B`, `sha256: 5bc0b04ebe3596898049391b3ca88258a50d2ae013976fa7ca7440db83d68a21`)
   - Exact `p = 4103/20000 = 0.2051500` (`+0.0022339` over Sept 2026 record `0.2029161`, `+0.0010320` over Tier B `0.2041180`), `R=2, M=3 (0,1), U=148 [74,74], n<=220, D=206, R(D+2)=416`, 34-digit exact rationals.
   - **Officially certified by unmodified `py -3.12 -I check.py`** (#91): `{"valid": true, "level": "A", "milestone": "L3", "score": 0.20515, "improves_record": true}`, Gear-2 **`I_c in [1.581732996e-22, 5.511659471e-22]` bits > 0** in **`3049.95 s` (`50.83 min`)**; independent 80-digit enclosure `[4.9461573050706e-22, 4.9461573050706e-22]` (`width = 9.72e-53`).
2. **Ultra-High-Margin Unmodified-`check.py` Backup**: `theory/flagship_p20500_witness.json` (`13371 B`, `sha256: 3fedc25e8fd614c547deada5dc017fbe025a2359c434aa67bbb59a1d9e722e1d`)
   - Exact `p = 41/200 = 0.2050000` (`+0.0020839` over record), `U=138, n<=205, D=192`, Gear-2 emulator **`[3.12844027e-21, 3.29225981e-21]`** (`24×` margin over downward shift, `~40 min` in `check.py`).
3. **80-Digit-Verified Physical `n <= 300` Stretch Record**: `theory/flagship_stretch_witness.json` (`23055 B`, `sha256: 7443f842ea7baa24e86f8dfe6e3de064be548ba09fdd978b4a9df41139d53312`)
   - Exact `p = 20603/100000 = 0.2060300` (**`+0.0031139`** over Sept 2026 record `0.2029161`!), `R=2, M=3 (0,1), U=200 [100,100], n<=298, D=315, R(D+2)=634`, 44-digit exact rationals, schema-validated against `check.py`.
   - **Rigorously proved positive by `theory/verify_flagship_iv.py --dps 80 --workers 8`** in **`145.05 s`**: **`I_c in [3.3986728285987e-29, 3.3986728285987e-29]` bits > 0** (total outward-rounded interval width **`4.599e-52` bits** — 23 certified significant digits!).
4. **Code & Calibration Artifacts**: `theory/qd_flagship.rs`, `theory/verify_flagship_iv.py`, `theory/calibrate_gear2.py`, `theory/polish_g2_out.txt`, `theory/flagship_dd_out.txt`, `theory/stretch_dd_out.txt`.
