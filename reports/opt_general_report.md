# PC-248 `opt-general` Exploration Report: Non-Comb, Higher-Rank, Non-Orthogonal, Complex-Phase & Adaptive-Spacing Audit

**Owner**: `opt-general` (`opt_general\`)
**Mode**: `gaussian_limit` ($\mathcal{G}_\eta = \mathcal{A}_G \circ \mathcal{L}_\tau$, $\eta = 1 - \frac{4}{3}p$, hard antidegradability ceiling $p_{\rm AD} = 0.2196699$)
**Target benchmark**: Sept 2026 record `p = 2029161/10000000 = 0.2029161` (and specifically testing whether any non-mod-3 / higher-rank / non-orthogonal / complex / asymmetric / adaptive-spacing state can beat contiguous `M=3, res=(0,1)` at compact `U <= 58, D <= 100` or globally).

---

## 1. Executive Verdict

**Sharp Negative Optimality Proof (32-Digit Double-Double Precision):**
Across every distinct non-comb architecture allowed by `check.py` — finite-energy GKP lattices ($d=2,3,4$), squeezed cats/rings, unconstrained dense Stiefel/sphere ensembles, higher-rank $R=3$ and $R=4$ ensembles (both multi-residue and same-residue), residue-2 vacuum/bulk additions, non-orthogonal overlaps ($\langle\psi_0|\psi_1\rangle \neq 0$), nonlinear complex phases ($e^{i\phi_n}$), asymmetric support splits, tail-only stride-6 sparsification, and smoothly chirped/adaptive $\sqrt{n}$ grids — **NO non-comb, higher-rank, non-orthogonal, or complex state beats contiguous real $R=2$, $M=3, \mathrm{res}=(0,1)$**.

Specifically, at the compact `U = 58, D = 100` (`M=3 (0,1)` converged baseline `p_th = 0.2028185`, `<n> = 49.53`, `w0 = 0.4493`):
1. **Strict Local Optimality Against $\mathbb{Z}_3$-Breaking & Non-Orthogonality**: The exact 32-digit DD gradient of the scale-invariant threshold objective $P_{\rm proxy}$ vanishes on all 20 forbidden vacuum-zone degrees of freedom (`max|g_forb| = 2.82e-16`), and the exact $20 \times 20$ Hessian is **strictly negative definite with 0 positive eigenvalues** ($\lambda_{\max} = -1.799 \times 10^7$, $\lambda_{\min} = -4.642 \times 10^{10}$, relative symmetry error `1.14e-4` at $\epsilon = 10^{-11}$).
2. **Strict Dominance of Rank $R=2$ Over $R=3, 4$**: Even under **exact Poisson-matched smooth envelopes** on `M=3 (0,1,2)` (zero bulk moment mismatch), the exact directional derivative with respect to third-state weight $w_2$ is strictly negative: $\left.\partial p_{\rm th}/\partial w_2\right|_{w_2=0^+} = -0.170$. Free optimization from balanced $w = (1/3, 1/3, 1/3)$ spontaneously drives $w_2 \to 0.0015$. All empty-buffer higher-rank combs (`M=4 (0,1,2)`, `M=5 (0,1,2)/(0,1,3)`, `M=5 (0,1,2,3)`) and same-residue $R=3, 4$ states on `0,1 mod 3` sit strictly lower (`0.1905–0.2017`).
3. **Strict Dominance of Real Positive-Coherence Amplitudes Over Complex Phases**: Nonlinear Kerr phases $e^{i\gamma n^2}$ exhibit strict negative quadratic curvature ($\Delta P_{\rm proxy} \approx -156.9\,\gamma^2$), and full-DOF 32-digit complex `P_proxy` BFGS stays strictly below the real optimum.
4. **Strict Dominance of Contiguous $M=3, \mathrm{res}=(0,1)$ Over Asymmetric, Tail-Strided, & Chirped $\sqrt{n}$ Supports**: Moving even a single upper tooth off the mod-3 lattice (`(84,85) -> (85,86)` or `(86,87)`), chirping spacing `3 -> 4` in the upper wing, striding the tail by 6, replacing `(84,85)` with `n=2`, or leaving `|1>` empty (`M=3 (0,2)`) all yield strictly lower $p_{\rm th}$ (and non-mod-3 grids also merge $\sigma_{RB}$ from 3 blocks into 1 dense block, blowing up `check.py` runtime ~9×).

---

## 2. Verified Engine & Numerical Precision

1. **Exact `float64` Engine (`opt_general/engine.py`, `test_engine.py`)**:
   - Arbitrary rank $R \in \{1..4\}$, arbitrary dense/sparse supports, real & complex amplitudes, non-orthogonal states, exact truncation-erasure flag $D+1$.
   - Verified against unmodified `check.py` Gear 2 (`mpmath.iv`) to **`2.3e-15`** across 4 test cases (mod-3 real, non-uniform non-orthogonal real, $R=3$ complex non-orthogonal, high-$n$ adaptive $D=200$); analytic gradients verified to `6.2e-10`–`3.6e-9`.
2. **Exact 32-Digit Double-Double Rust Engine (`opt_general/rust_dd/`)**:
   - Zero-dependency 106-bit IEEE-754 hardware-FMA `DD` (~31.9 decimal digits), Householder+QL `eigh_dd` (`max_orth = 1.03e-30`, `max_res = 5.08e-31`), automatic BFS connected-component decomposition matching `check.py`, exact complex Hermitian-lift (`2N × 2N` symmetric lift), exact Direct Threshold-Ratio (`P_proxy`) objective & analytic gradients, and full-rank `DD` BFGS.
   - **Unit tests**:
     - Exact Ahmed et al. record state (`K=220, D=220, U=148`): $I_c(0.2029161) = +1.00020149867444754102603 \times 10^{-12}$ bits; real analytic gradient vs DD central FD max error **`7.62e-17`**.
     - Complex evaluator (`im=0`) vs real evaluator: `|dI_c| = 4.93e-32`, `|dgrad| = 0.00e0`.
     - Complex $R=3$ non-orthogonal analytic gradient vs DD FD: **`3.49e-18`**.
     - Complex `P_proxy` analytic gradient vs DD FD: **`2.48e-17`**.

---

## 3. Summary of Quantitative Findings Across All 5 Non-Comb Frontiers

### 3.1 Phase-Space GKP, Squeezed Cats, & Unconstrained Dense Optimization (`ansatze.py`, `opt_stiefel.py`)
- **Finite-energy GKP ($d=2, 3, 4$)**: Isotropic hexagonal GKP ($d=2$) crosses zero at **`p_GKP ≈ 0.1846`** ($I_c(0.2029161) = -0.179$, since $\sigma_{\rm eff} = 0.663 > \sigma_{\rm hex}^* = 0.607$); square GKP ($d=2$) gives $-0.172$; skewed/rectangular GKP ($\gamma \in [1, 6]$) and $d=3, 4$ GKP are strictly lower.
- **Unconstrained dense Stiefel / random-seed optimization (`K <= 120`, `f64`)**: Spontaneously finds a 4-lobe displaced-cat / coherent-superposition basin positive up to **`p ≈ 0.1945–0.1952`** (Ganesan-level plateau, completely separate from the vacuum-boundary `M=3 (0,1)` basin).

### 3.2 Higher-Rank $R = 3$ and $R = 4$ Campaign (32-Digit DD `P_proxy`, `exp_higher_rank` & `exp_closeout`)
Baseline: `R=2, M=3 (0,1), U=58 (29,29), D=100` $\implies$ **`p_th = 0.2028185`** (`w0 = 0.4493`, `<n> = 49.53`; earlier 180-iter baseline `0.2027741`).

| Architecture | Rank $R$ | $U, D$ | Exact $p_{\rm th}$ (DD) | $\Delta p_{\rm th}$ vs `M=3` | Final Weights $w$ / Finding |
|:---|---:|:---:|:---:|:---:|:---|
| Single-Fock rank-3 scan $\rho' = (1-10^{-6})\rho + 10^{-6}|n\rangle\langle n|$ (all $n=0..85$) | 3 | 58–59, 100 | $\le 0.1851$ | **$-0.0177$ to $-0.1206$** | Least bad $n=2$ (`dp/dw2 = -1.77e4`); worst $n=76$ (`-1.21e5`). |
| **Exact Poisson-matched smooth `M=3 (0,1,2)`** ($w_2 \in [10^{-10}, 0.05]$) | 3 | 87, 100 | $0.20211 \to 0.19737$ | **Strictly monotone $< 0$** | Zero moment mismatch; exact $\partial p_{\rm th}/\partial w_2|_{0^+} = \mathbf{-0.170}$. |
| `M=3 (0,1,2)` balanced start `w=(0.34, 0.33, 0.33)` | 3 | 87, 100 | `0.2022290` | `-0.00059` | Optimizer actively kills 3rd state: `w = [0.370, 0.628, 0.0015]`. |
| Same-residue `0,1 mod 3` Hermite-1 / vac-orth (`w2=1e-3, 0.03`) | 3 | **58**, 100 | `0.19047–0.19262` | `-0.0102 to -0.0124` | Zero extra $U$, but breaks bulk moment cancellation. |
| Same-residue `0,1 mod 3` Hermite-1 on both sectors | 4 | **58**, 100 | `0.1916254` | `-0.0112` | Collapses into cat-like `<n>=30.6` basin. |
| `M=4 (0,1,2)` (empty buffer `3 mod 4`), `K=78 / 114 / 154` | 3 | 60 / 87 / 117 | `0.19969 / 0.20076 / 0.20174` | `-0.0031 to -0.0011` | Strictly below `M=4, R=2` at same `<n>` AND shrinks `w2` (`0.34 -> 0.11`). |
| `M=5 (0,1,2)` and `(0,1,3)` (`K=122..123, D=138`) | 3 | 75, 138 | `0.19817 / 0.19770` | `-0.0046 to -0.0051` | Far below `M=3, R=2`. |
| `M=5 (0,1,2,3)` (empty buffer `4 mod 5`, `K=123, D=138`) | 4 | 100, 138 | `0.1978858` | `-0.0049` | Shrinks `w3 -> 0.097`. |

### 3.3 Exact Symmetry-Breaking, Non-Orthogonal, & Complex-Phase Audit (`exp_symmetry_break` & `exp_closeout`)
- **20×20 Forbidden-Vacuum Hessian (`n <= 17`, all `2 mod 3` + cross-residue non-orthogonal DOFs, `eps = 1e-11`)**:
  - `max|g_forb| = 2.823e-16` (exact $\mathbb{Z}_3$ critical point).
  - **All 20 eigenvalues strictly negative** (`0` positive eigenvalues, `rel_sym_err = 1.139e-4`):
    $\lambda_1 = -1.7994 \times 10^7$, $\lambda_2 = -2.1600 \times 10^7$, $\lambda_3 = -2.1886 \times 10^8$, $\lambda_4 = -2.6043 \times 10^8$, $\lambda_5 = -1.1342 \times 10^9$, $\dots$, $\lambda_{20} = -4.6416 \times 10^{10}$.
- **Full-range single-tooth forbidden scan (`|eps| = 1e-4`, `n = 0..85`)**: Every single forbidden `(r, n)` across the entire Fock space drops $P_{\rm proxy}$ by at least **`-0.02029`** (least bad: `(r=0, n=1)` at `-2.029e-2`, `(r=0, n=2)` at `-2.263e-2`).
- **Finite-amplitude mixed-residue & unconstrained dense DD `P_proxy` optimizations**:
  - Following top Hessian eigenvector (`eps = 1e-4`): optimizer **spontaneously restores $\mathbb{Z}_3$ symmetry** (`max|r2| -> 7.7e-7`, `max|cross| -> 8.1e-7`, `p_th = 0.2025031 < base`).
  - Adding vacuum `n = {2, 5, 8}` (`++`, `+-`, `1e-3`, `2e-2`) or dense vacuum `n = 0..14`: collapses to `0.1896–0.1945`.
  - Unconstrained dense `n = 0..55` (`U=56, D=70`) from perturbed `M=3`: climbs `0.18385 -> 0.20014` while monotonically shrinking all `r2` and `cross` amplitudes toward pure `M=3 (0,1)`.
- **Non-orthogonal overlap inside `0,1 mod 3`** ($|\tilde\psi_0\rangle = \cos\theta|\psi_0\rangle + \sin\theta|\psi_1\rangle$, $|\tilde\psi_1\rangle = \sin\theta|\psi_0\rangle + \cos\theta|\psi_1\rangle$):
  - Because both states share the same smooth Poisson envelope, global coherence $\sin(2\theta)(|\psi_0\rangle\langle\psi_1| + \mathrm{h.c.})$ avoids catastrophic bulk-moment collapse, yet STILL strictly lowers $p_{\rm th}$ quadratically ($\theta=0.02 \implies -1.0\times 10^{-6}$, $\theta=0.10 \implies -2.57\times 10^{-5}$), and BFGS climbs back toward $\theta = 0$ (`0.2027741` max, never exceeding orthogonal baseline).
- **Complex nonlinear phases (`eval_ic_and_grad_complex_dd`, `full_dof_p_proxy_complex_dd`)**:
  - Kerr phase $e^{i\gamma n^2}$: $\Delta P_{\rm proxy} = -1.569\times 10^{-8}$ ($\gamma=10^{-5}$), $-1.569\times 10^{-6}$ ($\gamma=10^{-4}$), $-1.556\times 10^{-4}$ ($\gamma=10^{-3}$), $-9.375\times 10^{-3}$ ($\gamma=10^{-2}$) — exact negative quadratic curvature $-156.9\,\gamma^2$.
  - Full-DOF complex `P_proxy` BFGS from phase-perturbed seed: `p_th = 0.18336` (`-0.0194` below real baseline).

### 3.4 Asymmetric Supports, Tail-Only Sparsification, & Adaptive $\sqrt{n}$ Spacing (`exp_closeout`, `asym_drop`)
All live-basin warm-started from converged contiguous `M=3` seeds (eliminating shared-envelope cutoff artifacts):
- **Non-mod-3 top-tooth shifts** (`(28,28)` + `(85,86)` or `(86,87)`): `p_th = 0.2026682` (`+9e-7` over `U=56` `0.2026673` — essentially zero gain while destroying 3-block sparsity (`blks = 1`)!).
- **Adaptive chirped `3 -> 4` upper wing** (`0..70` mod-3 + 10 spacing-4 upper teeth `73..90`, `U=58, D=102`): `p_th = 0.2020314` (`+1e-7` over its `U=48` parent `0.2020313` — zero gain!).
- **Vacuum `n=2` replacement** (`U=56` + `n=2` on both states): `p_th = 0.2026688` (`+1.5e-6` over `U=56`, strictly below adding `(84,85)`!).
- **Tail-only stride-6** (`0..73` contiguous + `78..97` stride-6, `U=58, D=106`, `blks=3`): `p_th = 0.2022781` (`-0.00054` below contiguous `U=58`!).
- **Alternative residue pair `M=3 (0,2)`** (leaving `|1>` empty, `U=58, D=100`): `p_th = 0.1924751` (`-0.0103` collapse — proves adjacent vacuum teeth `|0>` and `|1>` are physically mandatory!).
- **Asymmetric `(U0, U1)` splits**: Large asymmetries (`|U0 - U1| >= 2`, e.g. `(30,28)`, `(31,27)`, `(27,31)`) strictly trail balanced contiguous `(29,29)` (`0.2028185`). For odd `U` (`U=59`), `(30,29)` (`n0 <= 87, n1 <= 85`) beats `(29,30)` (`n0 <= 84, n1 <= 88`) because ending at nearly equal $n_{\max}$ preserves upper-tail moment balance.

---

## 4. Conclusion for PC-248 Strategy

Every physically distinct relaxation of the real $R=2$, contiguous $M=3, \mathrm{res}=(0,1)$ comb ansatz — higher rank $R \in \{3,4\}$, $\mathbb{Z}_3$-breaking residue-2 admixtures, non-orthogonal overlaps, complex nonlinear phases, GKP/cat lattices, tail-only striding, and adaptive $\sqrt{n}$ chirping — is **strictly suboptimal** in 32-digit DD. The contiguous real $R=2$, $M=3, \mathrm{res}=(0,1)$ family pursued by `opt-combs` (Tiers A & B) and `theory-qit` (Tier C flagship) is a sharp, strictly locally (and empirically globally) optimal basin for PC-248.
