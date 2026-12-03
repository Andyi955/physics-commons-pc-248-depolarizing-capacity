# PC-248 Rotation-Symmetric / Mod-$M$ Fock-Comb Optimization Summary (`opt-combs`)

## 1. Engine & Methodology
- **Python/Numba `float64` Reference Engine** (`engine.py`, `test_engine.py`): Exact Kraus-factored `gaussian_limit` channel $\mathcal{G}_\eta = \mathcal{A}_G \circ \mathcal{L}_\tau$ with cancellation-free erasure tail $e_D(n)$ via regularized incomplete beta `betainc`, exact mod-$M$ block decomposition, real & complex support, and analytic gradients. Unit-tested against 65-dps `check.py` to `5.4e-16`–`2.0e-15` and central FD gradients to `1e-9`.
- **106-bit Double-Double (`DD`, ~32 decimal digits) Rust Optimizer** (`rust_dd/`): Zero-dependency FMA-accelerated `DD` arithmetic (`dd.rs`), symmetric `tred2+tql2` eigensolver (`eigh.rs`, residual `5.85e-32`), exact `DD` mod-$M$ forward + analytic gradient engine (`engine.rs`, matches 65-dps `check.py` to 28 digits, FD grad err `1.63e-19`), dense `DD` BFGS with persistent inverse Hessian carry-over (`bfgs.rs`), and **Direct Threshold-Ratio BFGS** (`--threshold-opt`, maximizing $P_{\mathrm{proxy}} = p_{\mathrm{hi}} + \Delta p\,I_c(p_{\mathrm{hi}})/(I_c(p_{\mathrm{lo}})-I_c(p_{\mathrm{hi}}))$ over all free amplitudes + weights, FD grad err `2.47e-17`) combined with smooth degree-14 Chebyshev log-envelope rescaling along $\langle n \rangle / n_{\max} \approx 0.602$.
- **Exact Rationalization** (`dd_to_witness.py`): Converts 30-digit `DD` states to strictly schema-compliant sparse-dict `witness.json` (`[{"n": int, "amp": "num/den"}]`) using 26 significant digits (`max_bits <= 110 << 1024`, exact `sum(weights) == Fraction(1, 1)`), preserving $I_c \sim 10^{-20}$ to 10+ significant digits.

## 2. Certified L3 Pareto Frontier (`M=3, res=(0,1)`, Unmodified `py -3.12 -I check.py`)
All witnesses below passed isolated `check.py` with `valid: true, milestone: L3, improves_record: true` (baseline Sept 2026 record: `p = 2029161/10000000 = 0.2029161`):

| Tier | Witness (`opt_combs/`) | Exact `p` | Gain vs `0.2029161` | `(U, D)` (`|S|`) | Rigorous `I_c` Enclosure (bits) | Local `check.py` Time |
|---|---|---|---:|---|---|---:|
| Tier A (ultra-safe `<140s`) | `tierA_U59_D102_witness.json` | `101473/500000` (`0.2029460`) | `+0.0000299` | `(59, 102)` `[30,29]` | `[4.81230898e-16, 4.81230907e-16]` | `137.02 s` |
| Tier A (`<150s`) | `tierA_U60_D104_witness.json` | `406037/2000000` (`0.2030185`) | `+0.0001024` | `(60, 104)` `[30,30]` | `[2.59410532e-16, 2.59410542e-16]` | `146.73 s` |
| Tier A (`<150s`) | `tierA_U61_D102_witness.json` | `81217/400000` (`0.2030425`) | `+0.0001264` | `(61, 102)` `[31,30]` | `[4.21383829e-16, 4.21383839e-16]` | `148.89 s` |
| Tier A (`<150s`) | `tierA_U61_D106_witness.json` | `81233/400000` (`0.2030825`) | `+0.0001664` | `(61, 106)` `[31,30]` | `[1.50561306e-16, 1.50561317e-16]` | `149.19 s` |
| Tier A (`<155s`) | `tierA_U62_D105_witness.json` | `203133/1000000` (`0.2031330`) | `+0.0002169` | `(62, 105)` `[31,31]` | `[9.76158347e-17, 9.76158448e-17]` | `152.22 s` |
| **Tier A Best (`<=160s`)** | **`best_witness.json`** (`tierA_U63_D105`) | **`203163/1000000` (`0.2031630`)** | **`+0.0002469`** | **`(63, 105)` `[32,31]`** | **`[2.48980859e-16, 2.48980869e-16]`** | **`159.67 s`** |
| Tier B (initial) | `tierB_U81_D134_witness.json` | `8163/40000` (`0.2040750`) | `+0.0011589` | `(81, 134)` `[41,40]` | `[7.18506125e-19, 7.18534487e-19]` | `440.29 s` |
| **Tier B Best (`<=450s`)** | **`best_harbor_witness.json`** (`tierB_U80_D139`) | **`102059/500000` (`0.2041180`)** | **`+0.0012019`** | **`(80, 139)` `[40,40]`** | **`[9.82536138e-20, 9.82908108e-20]`** | **`443.31 s`** |

Additional unsubmitted Pareto archives in `wave10_final/` & `wave9_tierB/`:
- Minimal L3 mod-3 support: `U=59, D=99` reaches `p = 0.2029162` (`~131 s`); `U=58` (`0..84 + 1..85`) strictly caps at `p = 0.2028852 < 0.2029161` even at `D=112`.
- Ready backups: `tierB_U77_D132_witness.json` (`p = 0.2039720`, `~375 s`), `wave10_final/B_U82_D140.json` (`p = 0.2042023`, `~478 s` at raw Harbor edge).

## 3. Structural & Negative-Optimality Findings
- **Spacing & Rank Dominance**: `R=2, M=3, res=(0,1)` unconditionally dominates all other spacings (`M=2, 4, 5, 6`), other mod-3 residue pairs `(0,2)/(1,2)`, higher ranks `R=3, 4` (`M=4 (0,1,2) -> 0.1987`, `M=4 (0,1,2,3) -> 0.1962`), and GKP/cat ensembles.
- **No-Gap & Vacuum Necessity**: Dropping `n=0` alone, `n=1` alone, `(0,1)`, `n=3`, `n=4`, `(3,4)`, `(6,7)`, or `(12,13)` even with full 32-digit DD re-optimization collapses `I_c < 0` at `p = 0.20292`. Balanced contiguous supports from `n=0` (`|U_0 - U_1| <= 1`) are strictly optimal; for odd `U=59`, `(30,29)` beats `(29,30)` (`0.2029469` vs `0.2029355`).
- **Complex-Phase Optimality** (`check_complex_phase.py`): First derivative in imaginary directions vanishes identically (`max |dI_c/d(Im a)| = 0`); global phase rotation $e^{i\phi\hat{n}}$ is an exact symmetry of $\mathcal{G}_\eta$, while all non-gauge imaginary perturbations (relative linear/quadratic, Kerr $e^{i\epsilon n^2}$, alternating, random) exhibit strictly negative curvature.
