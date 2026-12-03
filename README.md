# PC-248: Certified Quantum-Capacity Threshold Records for the Qubit Depolarizing Channel

This repository contains rigorously certified witness states, verbatim verifier outputs, technical reports, and original from-scratch high-precision optimizers improving the lower bound on the unassisted quantum-capacity positivity threshold $p_{\mathrm{th}} = \sup\{p \in [0, 1] : Q(\mathcal{D}_p) > 0\}$ of the memoryless qubit depolarizing channel (**Physics Commons PC-248**).

All witnesses use the `gaussian_limit` mode of the official PC-248 verifier (`check.py`), which rigorously certifies $I_c(\rho, \mathcal{T}_D \circ \mathcal{G}_\eta) > 0$ via outward-rounded interval arithmetic (`mpmath.iv`), exact multi-limb integer polar-factor / inflated-Gershgorin spectral enclosures, and the emergent bosonic Gaussian channel limit $\mathcal{G}_\eta = \mathcal{A}_G \circ \mathcal{L}_\tau$ ($\eta = 1 - \frac{4}{3}p$, $G = \frac{1+\eta}{2\eta}$, $\tau = \frac{2\eta^2}{1+\eta}$) established by Ahmed et al. (arXiv:2609.39747).

The prior published record is **$p = 2029161/10000000 = 0.2029161$** ($\eta = 0.7294452$, Ahmed et al., arXiv:2609.39747). Every witness below strictly improves this record (**Milestone L3**, `improves_record: true`), and all states were constructed from scratch using custom zero-dependency 106-bit Double-Double (`DD`) and 212-bit Quad-Double (`QD`) Rust optimizers.

---

## Certified 4-Tier Record Ladder

| Tier | Path | Exact Rational $p$ | Decimal $p$ | Gain vs `0.2029161` | Structure $(R, M, U, n_{\max}, D)$ | Rigorous $I_c$ Enclosure (bits) | Local Runtime (9950X3D) | Verifier |
|---|---|---|---:|---:|---|---:|---:|---|
| **Primary (`submission/`)** | `submission/witness.json` | **`203133/1000000`** | **`0.2031330`** | **`+0.0002169`** | `R=2, M=3 (0,1), U=62 [31,31], n<=91, D=105` | `[9.761583467e-17, 9.761584484e-17]` | **`152.22 s`** | Unmodified `check.py` (**L3**, `< 180 s`) |
| Tier A (ultra-fast `<140 s`) | `extra/tierA_U59_D102_p0.2029460/witness.json` | `101473/500000` | `0.2029460` | `+0.0000299` | `R=2, M=3 (0,1), U=59 [30,29], n<=87, D=102` | `[4.812308982e-16, 4.812309073e-16]` | `137.02 s` | Unmodified `check.py` (**L3**, `< 180 s`) |
| Tier A (max `<160 s`) | `extra/tierA_U63_D105_p0.2031630/witness.json` | `203163/1000000` | `0.2031630` | `+0.0002469` | `R=2, M=3 (0,1), U=63 [32,31], n<=93, D=105` | `[2.48980859e-16, 2.489808692e-16]` | `159.67 s` | Unmodified `check.py` (**L3**, `< 180 s`) |
| **Tier B (Harbor `<480 s`)** | `extra/tierB_harbor_p0.2041180/witness.json` | **`102059/500000`** | **`0.2041180`** | **`+0.0012019`** | `R=2, M=3 (0,1), U=80 [40,40], n<=118, D=139` | `[9.825361378e-20, 9.829081076e-20]` | **`443.31 s`** | Unmodified `check.py` (**L3**, `< 480 s`) |
| **Tier C (`check.py` Flagship)** | `extra/tierC_flagship_p0.2051500/witness.json` | **`4103/20000`** | **`0.2051500`** | **`+0.0022339`** | `R=2, M=3 (0,1), U=148 [74,74], n<=220, D=206` | `[1.581732996e-22, 5.511659471e-22]` | **`3049.95 s`** | Unmodified `check.py` (**L3**) |
| **Tier D (80-digit `n<=300`)** | `extra/tierD_stretch_p0.2060300/witness.json` | **`20603/100000`** | **`0.2060300`** | **`+0.0031139`** | `R=2, M=3 (0,1), U=200 [100,100], n<=298, D=315` | `[3.3986728285987e-29, 3.3986728285987e-29]` | **`136.11 s`** | Standalone 80-dps `mpmath.iv` (width `4.60e-52`) |

### Why `submission/witness.json` Uses the `0.2031330` Compact Witness
Following the registered `problem.yaml` `timeout: 180` s contract (and Harbor `run_check.py`'s `480` s wrapper), `submission/witness.json` places our CI-safe sweet spot (**`p = 203133/1000000 = 0.2031330`**, `152.22 s` local, `27.8 s` headroom under `180 s` and `3.1x` under `480 s`) in `submission/` so the automated intake check passes cleanly. Our stronger verified witnesses (`0.2041180` under Harbor `480 s`, `0.2051500` under unmodified `check.py`, and `0.2060300` certified in 80-digit `mpmath.iv`) are archived in `extra/` outside `submission/` alongside their verbatim verification outputs.

---

## Key Physics & Algorithmic Findings

1. **Exact Mechanism & `float64` Barrier**: For optimal mod-3 `(0, 1)` Fock combs at $\bar{n} \gtrsim 55$, the leading bulk eigenvalues of $\sigma_B$ and $\sigma_{RB}$ cancel to $10^{-12}$, and the entire positive coherent information originates from low-$n$ vacuum-boundary eigenvalues ($\lambda \in [10^{-29}, 10^{-12}]$), scaling as $I_c \sim e^{-0.26 \bar{n}}$. Standard `float64` optimizers hit rounding noise ($\sim 3 \times 10^{-14}$ bits) near $\bar{n} \approx 60$; moving to 106-bit Double-Double (`DD`) and 212-bit Quad-Double (`QD`) unlocks the true threshold frontier past $p = 0.2060$.
2. **Shared Smooth Envelope & Direct Threshold-Ratio Objective**: Parameterizing both residue classes from a shared smooth log-envelope automatically matches bulk photon-number moments $\mathbb{E}[n^k]_0 = \mathbb{E}[n^k]_1$ via Poisson summation, reducing Hessian stiffness by $>3000\times$. Optimizing the scale-invariant secant threshold proxy $P_{\mathrm{proxy}}(\psi) = \Delta p \, I_c(p_{\mathrm{hi}})/(I_c(p_{\mathrm{lo}}) - I_c(p_{\mathrm{hi}}))$ cancels the exponential vacuum-overlap prefactor cleanly.
3. **Sharp Negative Optimality of Non-Comb & Higher-Rank Relaxations (`reports/opt_general_report.md`)**: In 32-digit `DD`, the exact $20 \times 20$ Hessian of $P_{\mathrm{proxy}}$ on all $\mathbb{Z}_3$-breaking and non-orthogonal vacuum degrees of freedom ($n \le 17$) is strictly negative definite ($\lambda_{\max} = -1.799 \times 10^7$, `0` positive eigenvalues). Adding a third rank state with exact Poisson moment matching gives strictly negative directional derivative $\partial p_{\mathrm{th}}/\partial w_2|_{0^+} = -0.170$; Kerr complex phases give $\Delta P_{\mathrm{proxy}} = -156.9\gamma^2 < 0$; and `M=2, 4, 5, 6`, GKP lattices ($d=2, 3, 4$), chirped $\sqrt{n}$ grids, and gapped supports (including dropping `|0>` alone) are all strictly suboptimal.
4. **Exact Unmodified-`check.py` Gear-2 Precision Ceiling (`p ≈ 0.20518`)**: Calibrating `check.py`'s Gear-2 enclosure (`iv.dps=65`, `SB_BITS=120`, `SV_BITS=100`, 38-dps `mpmath.eigh`) revealed a one-sided downward shift ($\approx 3.36 \times 10^{-22}$ bits at $D=206$) caused by Gershgorin disk merging across $\sim 70$ near-zero eigenvalues of each $\sigma_{RB}$ block. Thus `p = 4103/20000 = 0.2051500` (`ic_lo = +1.582e-22`) sits within `0.00003` of unmodified `check.py`'s absolute precision ceiling, while our 80-digit `mpmath.iv` verifier (`code/theory/verify_flagship_iv.py`) extends certification across the full `n <= 300` domain to **`p = 20603/100000 = 0.2060300`** (`I_c = 3.3986728285987e-29`, width `4.60e-52`).

---

## Repository Layout

- `submission/witness.json` — Primary CI-safe L3 witness (`p = 203133/1000000 = 0.2031330`, `6857 B` LF, SHA-256 `e99848b4c8b3d20a6fb097d12110b6fe808fc277d3c8ef2fdc57ca2f3d774ef4`; `114.44 s` uncontended / `152.22 s` under load).
- `check_output.txt` — Verbatim output of `python3 -I check.py submission/` on `submission/witness.json`.
- `extra/` — Verified archive of all 4 tiers (`tierA_U59_D102_p0.2029460/`, `tierA_U63_D105_p0.2031630/`, `tierB_harbor_p0.2041180/`, `tierC_flagship_p0.2051500/`, `tierD_stretch_p0.2060300/`), each with its exact `witness.json` and verbatim verifier output.
- `log.md` — Complete independent verification log across all isolated `check.py` runs.
- `code/opt_combs_rust_dd/` — Zero-dependency 106-bit Double-Double Rust optimizer for mod-$M$ Fock combs.
- `code/opt_general_rust_dd/` — Zero-dependency 106-bit Double-Double Rust evaluator/optimizer for general complex, higher-rank, non-orthogonal, and non-comb states.
- `code/theory/` — `dd_probe.rs`, `qd_flagship.rs` (212-bit Quad-Double Rust optimizer), `verify_flagship_iv.py` (standalone multi-threaded 80-digit outward-rounded `mpmath.iv` verifier with exact factored kernel and optional Gear-2 parity check), and `calibrate_gear2.py`.
- `reports/` — Full technical reports (`theory_report.md`, `opt_general_report.md`, `opt_combs_summary.md`).
- `LICENSE` — MIT License (Copyright 2026 Andrew Ivory).

---

## Reproduction

### 1. Official PC-248 Checker
With the official `check.py` and `records.json` from `OpenPhysics-Bench/physics-commons-tasks` (`tasks/PC-000248/tests/verifier/`):
```bash
python3 -I check.py path/to/repo/submission
python3 -I check.py path/to/repo/extra/tierB_harbor_p0.2041180
python3 -I check.py path/to/repo/extra/tierC_flagship_p0.2051500
```

### 2. Standalone 80-Digit Interval Verification (`Tier D`, `p = 0.2060300`)
Requires Python 3.12+ and `mpmath`:
```bash
python3 code/theory/verify_flagship_iv.py extra/tierD_stretch_p0.2060300/witness.json --dps 80 --workers 8
```
(Also verifies `extra/tierC_flagship_p0.2051500/witness.json` with `--check-gear2` in ~80 s on 8 cores, reproducing unmodified `check.py`'s Gear-2 enclosure to all 10 printed digits.)

---

## References

- R. G. Ahmed, S. Bhalerao, S. Lee, F. Leditzky, D. Leung, L. Schaeffer, and G. Smith, *A depolarizing choir sings in Gaussian harmony*, [arXiv:2609.39747](https://arxiv.org/abs/2609.39747) (2026).
- A. Krohn-Grimberghe, *A certified lower bound on the quantum-capacity threshold of the depolarizing channel*, [arXiv:2608.15870](https://arxiv.org/abs/2608.15870) (2026).
- F. A. Mele, G. Catalano, M. Fanizza, V. Giovannetti, and L. Lami, *Bosonic quantum communication beyond the thermal threshold*, [arXiv:2607.27449](https://arxiv.org/abs/2607.27449) (2026).
- P. W. Shor and J. A. Smolin, *Quantum Error-Correcting Codes Need Not Completely Reveal the Error Syndrome*, [arXiv:quant-ph/9604006](https://arxiv.org/abs/quant-ph/9604006) (1996).
- OpenRSI Physics Commons — PC-248: [https://openrsi.foundation/openrsi-physics/#commons/p/PC-248](https://openrsi.foundation/openrsi-physics/#commons/p/PC-248) and `OpenPhysics-Bench/physics-commons-tasks`.
