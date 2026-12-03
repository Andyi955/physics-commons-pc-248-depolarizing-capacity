"""Exact Gear-2 enclosure-width & eigh-runtime calibration using check.py's actual function."""
import sys, time, math
import numpy as np
import mpmath
from mpmath import iv

import os
sys.path.insert(0, os.environ.get("PC248_VERIFIER_DIR", "."))
import check

def make_realistic_mod3_block(d, scale_trace=1/3.0, seed=0):
    """Build a strictly PSD d x d real symmetric block in 65-dps arithmetic via H = X X^T."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d))
    Q, _ = np.linalg.qr(A)
    # Build X = Q * sqrt(ev) in high precision and form H = X @ X.T (strictly PSD to 65 dps!)
    ev = np.array([scale_trace * (0.35 ** k) for k in range(d)], dtype=np.float64)
    ev *= scale_trace / np.sum(ev)
    # Use mpmath matrix multiply at 65 dps
    X = mpmath.matrix([[mpmath.mpf(float(Q[i, k])) * mpmath.sqrt(mpmath.mpf(float(ev[k]))) for k in range(d)] for i in range(d)])
    H = X * X.T
    H_iv = [[iv.mpc(iv.mpf(H[i, j]), iv.mpf(0)) for j in range(d)] for i in range(d)]
    return H_iv

def main():
    mpmath.mp.dps = 65
    iv.dps = 65
    print("Exact Gear-2 (dps=65, SB=120, SV=100, eigh=38dps) calibration for M=3 (3 blocks of d_B=D/3 + 3 blocks of d_RB=2D/3):")
    print(f"{'D':>4s} {'d_B':>4s} {'d_RB':>4s} | {'t_1blk_B':>8s} {'t_1blk_RB':>9s} {'t_6blks':>8s} | {'w_1blk_RB':>12s} {'w_total_Ic':>12s} {'20*w_Ic':>12s}")
    for D in [108, 150, 180, 220, 260, 300]:
        d_B = D // 3 + 1
        d_RB = 2 * (D // 3 + 1)
        H_B = make_realistic_mod3_block(d_B, 1/3.0, seed=D)
        t0 = time.perf_counter()
        sB = check.enclose_hermitian_psd_entropy(H_B, high_prec_hint=True)
        tB = time.perf_counter() - t0
        wB = float(mpmath.mpf(sB.b) - mpmath.mpf(sB.a))

        H_RB = make_realistic_mod3_block(d_RB, 1/3.0, seed=D + 1000)
        t0 = time.perf_counter()
        sRB = check.enclose_hermitian_psd_entropy(H_RB, high_prec_hint=True)
        tRB = time.perf_counter() - t0
        wRB = float(mpmath.mpf(sRB.b) - mpmath.mpf(sRB.a))

        # Total over 3 blocks of sigma_B + 3 blocks of sigma_RB
        t_6 = 3 * (tB + tRB)
        w_tot = 3 * (wB + wRB)
        print(f"{D:4d} {d_B:4d} {d_RB:4d} | {tB:7.2f}s {tRB:8.2f}s {t_6:7.1f}s | {wRB:12.4e} {w_tot:12.4e} {20*w_tot:12.4e}", flush=True)

if __name__ == "__main__":
    main()
