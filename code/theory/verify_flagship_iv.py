"""Standalone multi-threaded rigorous interval verifier (mpmath.iv, dps=80) for PC-248 gaussian_limit.

Mathematically identical to `package/tests/verifier/check.py` (exact Fraction parsing, exact
attenuation-then-amplification Kraus channel A_G o L_tau, exact erasure flag, exact trace checks,
and rigorous outward-rounded Weyl/Gershgorin eigenvalue-entropy enclosure), accelerated ~200x via:
  1. Exact algebraic factorization K(m2+d, m2; n2+d, n2) = sum_u A_d[m2, u] * L_d[u, n2]
     (reduces O(U^2 D nbar) interval ops to O(D^2 nbar / M) with ZERO approximation!).
  2. Multiprocessing across diagonal offsets `d` and syndrome blocks.
  3. High-precision enclosure (`iv.dps=80`, `SB_BITS=220`, `SV_BITS=200`, `eigh` at 70 dps -> ~1e-52 bits width)
     PLUS optional exact `check.py` Gear-2 (`SB_BITS=120, SV_BITS=100, eigh=38 dps`) pass/fail predictor!

Usage:
  py -3.12 verify_flagship_iv.py <path/to/witness.json> [--workers 6] [--check-gear2]
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import mpmath
from mpmath import iv

MAX_FRAC_BITS = 1024


def parse_rational(val, name):
    if isinstance(val, int) and not isinstance(val, bool):
        q = Fraction(val, 1)
    elif isinstance(val, str):
        s = val.strip()
        if "/" in s:
            a, b = s.split("/", 1)
            q = Fraction(int(a.strip()), int(b.strip()))
        else:
            q = Fraction(int(s), 1)
    else:
        raise ValueError(f"{name}: expected int or rational string, got {type(val).__name__}")
    if q.numerator.bit_length() > MAX_FRAC_BITS or q.denominator.bit_length() > MAX_FRAC_BITS:
        raise ValueError(f"{name}: fraction exceeds {MAX_FRAC_BITS} bits")
    return q


def frac_to_iv(q: Fraction):
    return iv.mpf(q.numerator) / iv.mpf(q.denominator)


def load_witness(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("mode") != "gaussian_limit":
        raise ValueError(f"Expected gaussian_limit mode, got {data.get('mode')!r}")
    p_frac = parse_rational(data["p"], "p")
    D_cut = int(data["cutoff_D"])
    if not (1 <= D_cut <= 400):
        raise ValueError(f"cutoff_D={D_cut} out of [1, 400]")
    weights_q = [parse_rational(w, f"weights[{i}]") for i, w in enumerate(data["weights"])]
    if sum(weights_q, Fraction(0, 1)) != Fraction(1, 1):
        raise ValueError("weights do not sum to 1 exactly")
    R_rank = len(weights_q)
    if R_rank * (D_cut + 2) > 1000:
        raise ValueError(f"R*(D+2)={R_rank*(D_cut+2)} > 1000")
    states_q = []
    for r, st in enumerate(data["states"]):
        d = {}
        for item in st:
            if isinstance(item, dict):
                n = int(item["n"])
                if not (0 <= n <= 300):
                    raise ValueError(f"Fock index {n} out of [0, 300]")
                amp = item["amp"]
                if isinstance(amp, list):
                    re_q = parse_rational(amp[0], f"s[{r}][{n}].re")
                    im_q = parse_rational(amp[1], f"s[{r}][{n}].im")
                else:
                    re_q = parse_rational(amp, f"s[{r}][{n}]")
                    im_q = Fraction(0, 1)
                if re_q != 0 or im_q != 0:
                    d[n] = (re_q, im_q)
            else:
                raise ValueError("Only sparse {n, amp} format supported in verify_flagship_iv.py")
        states_q.append(d)
    return p_frac, D_cut, weights_q, states_q


def _compute_diag_worker(args):
    """Exact factored interval kernel evaluation for one (r, c, diff) diagonal at iv.dps."""
    dps, p_num, p_den, D_cut, r, c, diff, pairs_q, norm_sq_r, norm_sq_c, w_r, w_c = args
    mpmath.mp.dps = dps
    iv.dps = dps

    p_iv = iv.mpf(p_num) / iv.mpf(p_den)
    eta = iv.mpf(1) - (iv.mpf(4) * p_iv) / iv.mpf(3)
    G = (iv.mpf(1) + eta) / (iv.mpf(2) * eta)
    tau = (iv.mpf(2) * eta * eta) / (iv.mpf(1) + eta)
    omt = iv.mpf(1) - tau
    Gm1 = G - iv.mpf(1)

    pref = iv.sqrt((iv.mpf(w_r[0]) / iv.mpf(w_r[1])) * (iv.mpf(w_c[0]) / iv.mpf(w_c[1])))
    inv_nr = iv.mpf(1) / iv.sqrt(iv.mpf(norm_sq_r[0]) / iv.mpf(norm_sq_r[1]))
    inv_nc = iv.mpf(1) / iv.sqrt(iv.mpf(norm_sq_c[0]) / iv.mpf(norm_sq_c[1]))
    scale_rc = pref * inv_nr * inv_nc

    delta = abs(diff)
    # Using K(m2+d, m2; n2+d, n2) = sum_{u=0}^{min(m2,n2)} A_d(m2, u) * L_d(u, n2)
    # where n_lo = min(n1, n2), so (n1, n2) = (n_lo + delta, n_lo) if diff >= 0 else (n_lo, n_lo + delta).
    u_max = max(min(n1, n2) for n1, n2, _, _ in pairs_q)
    max_idx = max(u_max + delta, D_cut)
    # Precompute powers up to max needed
    pow_tau_half = [tau ** (iv.mpf(k) / iv.mpf(2)) for k in range(2 * (u_max + delta) + 3)]
    pow_omt = [omt ** k for k in range(u_max + 2)]
    pow_G_half = [G ** (iv.mpf(k) / iv.mpf(2)) for k in range(2 * D_cut + 5)]
    pow_Gm1 = [Gm1 ** k for k in range(D_cut + 2)]

    # Build y_u = sum_{(n1,n2)} L_delta(u, n_lo) * (a1 * conj(a2)) for u = 0..u_max
    zero_c = iv.mpc(0, 0)
    y_vec = [zero_c] * (u_max + 1)
    for n1, n2, re_p, im_p in pairs_q:
        amp_iv = iv.mpc(
            (iv.mpf(re_p[0]) / iv.mpf(re_p[1])) * scale_rc,
            (iv.mpf(im_p[0]) / iv.mpf(im_p[1])) * scale_rc,
        )
        n_lo = min(n1, n2)
        n_hi = n_lo + delta
        for u in range(n_lo + 1):
            l_idx = n_lo - u
            c_int = math.comb(n_hi, l_idx) * math.comb(n_lo, l_idx)
            l_val = iv.sqrt(iv.mpf(c_int)) * pow_tau_half[2 * u + delta] * pow_omt[l_idx]
            y_vec[u] += amp_iv * iv.mpc(l_val, 0)

    # Now multiply A_delta(m_lo, u) @ y_vec for m_lo = 0 .. D_cut - delta
    m_len = D_cut + 1 - delta
    out_entries = []
    for m_lo in range(m_len):
        u_lim = min(m_lo, u_max)
        m_hi = m_lo + delta
        acc = zero_c
        inv_g_fac = iv.mpf(1) / pow_G_half[2 * m_lo + delta + 2]
        for u in range(u_lim + 1):
            k_idx = m_lo - u
            c_int = math.comb(m_hi, k_idx) * math.comb(m_lo, k_idx)
            a_val = iv.sqrt(iv.mpf(c_int)) * pow_Gm1[k_idx] * inv_g_fac
            acc += iv.mpc(a_val, 0) * y_vec[u]
        m1 = m_lo + delta if diff >= 0 else m_lo
        m2 = m_lo if diff >= 0 else m_lo + delta
        # Serialize exact internal binary _mpi_ tuples (100% lossless, zero string rounding!)
        out_entries.append((m1, m2, acc.real._mpi_, acc.imag._mpi_))
    return (r, c, diff, out_entries)


def exact_gauss_int_matmul(Ar, Ai, Br, Bi, pure_real=False):
    n = len(Ar)
    m = len(Br[0])
    k_len = len(Br)
    Cr = [[0] * m for _ in range(n)]
    Ci = [[0] * m for _ in range(n)]
    if pure_real:
        # Transpose Br for fast Python inner dot loop
        Bt = [[Br[k][j] for k in range(k_len)] for j in range(m)]
        for i in range(n):
            ar_i = Ar[i]
            cr_i = Cr[i]
            for j in range(m):
                bt_j = Bt[j]
                cr_i[j] = sum(a * b for a, b in zip(ar_i, bt_j))
        return Cr, Ci
    for i in range(n):
        for j in range(m):
            sr = 0; si = 0
            for k in range(k_len):
                sr += Ar[i][k] * Br[k][j] - Ai[i][k] * Bi[k][j]
                si += Ar[i][k] * Bi[k][j] + Ai[i][k] * Br[k][j]
            Cr[i][j] = sr; Ci[i][j] = si
    return Cr, Ci


def h_bin_iv(lam_iv):
    zero = mpmath.mpf(0)
    one = mpmath.mpf(1)
    a = max(mpmath.mpf(lam_iv.a), zero)
    b = min(mpmath.mpf(lam_iv.b), one)
    if a > b:
        raise ValueError(f"Empty eigenvalue enclosure after clipping to [0,1]: {lam_iv}")
    ln2 = iv.log(iv.mpf(2))

    def point_h(pt):
        if pt <= zero or pt >= one:
            return iv.mpf(0)
        x = iv.mpf(pt)
        return -(x * iv.log(x)) / ln2

    ha = point_h(a); hb = point_h(b)
    lo = min(mpmath.mpf(ha.a), mpmath.mpf(hb.a))
    hi = max(mpmath.mpf(ha.b), mpmath.mpf(hb.b))
    inv_e = iv.exp(iv.mpf(-1))
    if a <= mpmath.mpf(inv_e.b) and b >= mpmath.mpf(inv_e.a):
        h_max = inv_e / ln2
        hi = max(hi, mpmath.mpf(h_max.b))
    return iv.mpf([max(zero, lo), hi])


def mpi_to_iv(mpi_tup):
    v = iv.mpf(0)
    v._mpi_ = mpi_tup
    return v


def _enclose_block_worker(args):
    """Rigorous outward-rounded Weyl/Gershgorin entropy enclosure of one connected block."""
    tag, dps, sb_bits, sv_bits, eigh_dps, sub_ser = args
    t0 = time.perf_counter()
    mpmath.mp.dps = dps
    iv.dps = dps
    d = len(sub_ser)
    sub = [
        [iv.mpc(mpi_to_iv(re_mpi), mpi_to_iv(im_mpi)) for (re_mpi, im_mpi) in row]
        for row in sub_ser
    ]
    if d == 1:
        s_val = h_bin_iv(sub[0][0].real)
        return (tag, d, time.perf_counter() - t0, s_val._mpi_)

    pure_real = all(
        mpmath.mpf(sub[i][j].imag.a) == 0 and mpmath.mpf(sub[i][j].imag.b) == 0
        for i in range(d) for j in range(d)
    )
    two_pow_SB = mpmath.mpf(1 << sb_bits)
    two_pow_SV = mpmath.mpf(1 << sv_bits)
    two_pow_neg_SB = iv.mpf(1) / iv.mpf(1 << sb_bits)
    two_pow_neg_2SV = iv.mpf(1) / iv.mpf(1 << (2 * sv_bits))
    two_pow_neg_T = iv.mpf(1) / iv.mpf(1 << (sb_bits + 2 * sv_bits))

    Br = [[0] * d for _ in range(d)]
    Bi = [[0] * d for _ in range(d)]
    M_sq_sum = iv.mpf(0)
    B_norm_sq_int = 0

    for i in range(d):
        mid_re = mpmath.mpf(sub[i][i].real.mid)
        b_re = int(mpmath.nint(mid_re * two_pow_SB))
        Br[i][i] = b_re
        B_norm_sq_int += b_re * b_re
        dre = sub[i][i].real - iv.mpf(b_re) * two_pow_neg_SB
        dim = sub[i][i].imag
        rub = max(abs(mpmath.mpf(dre.a)), abs(mpmath.mpf(dre.b)))
        iub = max(abs(mpmath.mpf(dim.a)), abs(mpmath.mpf(dim.b)))
        M_sq_sum += iv.mpf(rub) ** 2 + iv.mpf(iub) ** 2
        for j in range(i + 1, d):
            m_re = mpmath.mpf("0.5") * (mpmath.mpf(sub[i][j].real.mid) + mpmath.mpf(sub[j][i].real.mid))
            b_ij_re = int(mpmath.nint(m_re * two_pow_SB))
            b_ij_im = 0 if pure_real else int(mpmath.nint(
                mpmath.mpf("0.5") * (mpmath.mpf(sub[i][j].imag.mid) - mpmath.mpf(sub[j][i].imag.mid)) * two_pow_SB
            ))
            Br[i][j] = Br[j][i] = b_ij_re
            Bi[i][j] = b_ij_im; Bi[j][i] = -b_ij_im
            B_norm_sq_int += 2 * (b_ij_re * b_ij_re + b_ij_im * b_ij_im)
            b_re_iv = iv.mpf(b_ij_re) * two_pow_neg_SB
            b_im_iv = iv.mpf(b_ij_im) * two_pow_neg_SB
            for u_idx, v_idx, sgn in ((i, j, 1), (j, i, -1)):
                dre_uv = sub[u_idx][v_idx].real - b_re_iv
                dim_uv = sub[u_idx][v_idx].imag - (b_im_iv if sgn == 1 else -b_im_iv)
                rub_uv = max(abs(mpmath.mpf(dre_uv.a)), abs(mpmath.mpf(dre_uv.b)))
                iub_uv = max(abs(mpmath.mpf(dim_uv.a)), abs(mpmath.mpf(dim_uv.b)))
                M_sq_sum += iv.mpf(rub_uv) ** 2 + iv.mpf(iub_uv) ** 2

    M_frob = iv.sqrt(M_sq_sum)
    B_frob = iv.sqrt(iv.mpf(B_norm_sq_int)) * two_pow_neg_SB

    old_dps = mpmath.mp.dps
    mpmath.mp.dps = eigh_dps
    try:
        scale_b = mpmath.mpf(1) / mpmath.mpf(1 << sb_bits)
        if pure_real:
            M_mp = mpmath.matrix([[mpmath.mpf(Br[i][j]) * scale_b for j in range(d)] for i in range(d)])
            _, Q_mp = mpmath.eigh(M_mp)
            Vr = [[int(mpmath.nint(Q_mp[i, j] * two_pow_SV)) for j in range(d)] for i in range(d)]
            Vi = [[0] * d for _ in range(d)]
        else:
            M_mp = mpmath.matrix([[mpmath.mpc(Br[i][j], Bi[i][j]) * scale_b for j in range(d)] for i in range(d)])
            _, Q_mp = mpmath.eigh(M_mp)
            Vr = [[int(mpmath.nint(mpmath.re(Q_mp[i, j]) * two_pow_SV)) for j in range(d)] for i in range(d)]
            Vi = [[int(mpmath.nint(mpmath.im(Q_mp[i, j]) * two_pow_SV)) for j in range(d)] for i in range(d)]
    finally:
        mpmath.mp.dps = old_dps

    Vdr = [[Vr[j][i] for j in range(d)] for i in range(d)]
    Vdi = [[-Vi[j][i] for j in range(d)] for i in range(d)]
    Gr, Gi = exact_gauss_int_matmul(Vdr, Vdi, Vr, Vi, pure_real=pure_real)
    diag_unit = 1 << (2 * sv_bits)
    gram_sq_int = 0
    for i in range(d):
        Gr[i][i] -= diag_unit
        for j in range(d):
            gram_sq_int += Gr[i][j] * Gr[i][j] + Gi[i][j] * Gi[i][j]
    delta_iv = iv.sqrt(iv.mpf(gram_sq_int)) * two_pow_neg_2SV
    if mpmath.mpf(delta_iv.b) >= mpmath.mpf(1):
        raise ValueError(f"{tag}: eigenbasis unitarity defect delta >= 1")

    one_iv = iv.mpf(1)
    rho_1 = one_iv - iv.sqrt(one_iv - delta_iv)
    rho_2 = iv.sqrt(one_iv + delta_iv) - one_iv
    rho_ub = iv.mpf(max(mpmath.mpf(rho_1.b), mpmath.mpf(rho_2.b)))
    eps_iv = M_frob + rho_ub * B_frob * (one_iv + iv.sqrt(one_iv + delta_iv))
    d_eps = iv.mpf(d) * iv.mpf(mpmath.mpf(eps_iv.b))

    Wr, Wi = exact_gauss_int_matmul(Br, Bi, Vr, Vi, pure_real=pure_real)
    Tr, Ti = exact_gauss_int_matmul(Vdr, Vdi, Wr, Wi, pure_real=pure_real)

    intervals = []
    for i in range(d):
        s_i = iv.mpf(0)
        row_r = Tr[i]; row_i = Ti[i]
        for j in range(d):
            if i != j:
                re_j = row_r[j]; im_j = row_i[j]
                if im_j == 0:
                    s_i += iv.mpf(abs(re_j)) * two_pow_neg_T
                else:
                    s_i += iv.sqrt(iv.mpf(re_j * re_j + im_j * im_j)) * two_pow_neg_T
        t_ii = iv.mpf(row_r[i]) * two_pow_neg_T
        rad_i = s_i + d_eps
        intervals.append((mpmath.mpf((t_ii - rad_i).a), mpmath.mpf((t_ii + rad_i).b), 1))

    intervals.sort(key=lambda t: (t[0], t[1]))
    merged = []
    for lo, hi, cnt in intervals:
        if merged and lo <= merged[-1][1]:
            plo, phi, pcnt = merged[-1]
            merged[-1] = (plo, max(phi, hi), pcnt + cnt)
        else:
            merged.append((lo, hi, cnt))

    total_S = iv.mpf(0)
    for lo, hi, cnt in merged:
        if hi < 0 or lo > 1:
            raise ValueError(f"{tag}: Gershgorin component [{lo}, {hi}] disjoint from [0,1]")
        lam_iv = iv.mpf([max(mpmath.mpf(0), lo), min(mpmath.mpf(1), hi)])
        total_S += iv.mpf(cnt) * h_bin_iv(lam_iv)

    return (tag, d, time.perf_counter() - t0, total_S._mpi_)


def connected_blocks(H_iv):
    d = len(H_iv)
    visited = [False] * d
    comps = []
    def is_zero(z):
        return mpmath.mpf(z.real.a) == 0 and mpmath.mpf(z.real.b) == 0 and mpmath.mpf(z.imag.a) == 0 and mpmath.mpf(z.imag.b) == 0
    for start in range(d):
        if visited[start]:
            continue
        comp = []
        stack = [start]
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            row_u = H_iv[u]
            for v in range(d):
                if not visited[v] and not (is_zero(row_u[v]) and is_zero(H_iv[v][u])):
                    visited[v] = True
                    stack.append(v)
        comp.sort()
        comps.append(comp)
    return comps


def serialize_sub(H_iv, comp, _dps):
    return [
        [(H_iv[i][j].real._mpi_, H_iv[i][j].imag._mpi_) for j in comp]
        for i in comp
    ]


def verify_witness(path, dps=80, workers=6, check_gear2=False):
    t_start = time.perf_counter()
    p_frac, D_cut, weights_q, states_q = load_witness(path)
    R_rank = len(weights_q)
    U_supp = len(set().union(*[set(d.keys()) for d in states_q]))
    K_max = max(max(d.keys()) for d in states_q)
    print(f"=== INDEPENDENT RIGOROUS INTERVAL VERIFIER (iv.dps={dps}, workers={workers}) ===")
    print(f"  File: {path}")
    print(f"  p = {p_frac} ({float(p_frac):.10f}), R={R_rank}, K_max={K_max}, U={U_supp}, D_cut={D_cut}")

    mpmath.mp.dps = dps
    iv.dps = dps

    norm_sq_q = [
        sum((re * re + im * im for re, im in d.values()), Fraction(0, 1))
        for d in states_q
    ]

    # Assemble diagonal tasks for all (r <= c) and all distinct diffs
    diag_tasks = []
    for r in range(R_rank):
        for c in range(r, R_rank):
            diff_map = {}
            for n1, (re1, im1) in states_q[r].items():
                for n2, (re2, im2) in states_q[c].items():
                    # a1 * conj(a2)
                    re_p = re1 * re2 + im1 * im2
                    im_p = im1 * re2 - re1 * im2
                    d_val = n1 - n2
                    # For r == c, only need diff >= 0 (mirror by conjugate symmetry!)
                    if r == c and d_val < 0:
                        continue
                    diff_map.setdefault(d_val, []).append(
                        (n1, n2, (re_p.numerator, re_p.denominator), (im_p.numerator, im_p.denominator))
                    )
            for diff, pairs_q in diff_map.items():
                diag_tasks.append((
                    dps, p_frac.numerator, p_frac.denominator, D_cut, r, c, diff, pairs_q,
                    (norm_sq_q[r].numerator, norm_sq_q[r].denominator),
                    (norm_sq_q[c].numerator, norm_sq_q[c].denominator),
                    (weights_q[r].numerator, weights_q[r].denominator),
                    (weights_q[c].numerator, weights_q[c].denominator),
                ))

    t_k0 = time.perf_counter()
    dim_B = D_cut + 2
    zero_c = iv.mpc(0, 0)
    blocks = [[[None] for _ in range(R_rank)] for _ in range(R_rank)]
    for r in range(R_rank):
        for c in range(r, R_rank):
            blocks[r][c] = [[zero_c for _ in range(dim_B)] for _ in range(dim_B)]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, c, diff, entries in ex.map(_compute_diag_worker, diag_tasks):
            blk = blocks[r][c]
            for m1, m2, re_mpi, im_mpi in entries:
                cell = iv.mpc(mpi_to_iv(re_mpi), mpi_to_iv(im_mpi))
                if r == c and m1 == m2:
                    cell = iv.mpc(cell.real, 0)
                blk[m1][m2] = cell
                if r == c and m1 != m2:
                    blk[m2][m1] = iv.mpc(cell.real, -cell.imag)

    # Exact overlaps & erasure flags
    weights_iv = [frac_to_iv(w) for w in weights_q]
    sqrt_w = [iv.sqrt(w) for w in weights_iv]
    inv_n = [iv.mpf(1) / iv.sqrt(frac_to_iv(ns)) for ns in norm_sq_q]

    for r in range(R_rank):
        for c in range(r, R_rank):
            blk = blocks[r][c]
            if r == c:
                overlap = iv.mpc(weights_iv[r], 0)
            else:
                ov = zero_c
                for n1, (re1, im1) in states_q[r].items():
                    if n1 in states_q[c]:
                        re2, im2 = states_q[c][n1]
                        a1 = iv.mpc(frac_to_iv(re1) * inv_n[r], frac_to_iv(im1) * inv_n[r])
                        a2 = iv.mpc(frac_to_iv(re2) * inv_n[c], -frac_to_iv(im2) * inv_n[c])
                        ov += a1 * a2
                overlap = iv.mpc(sqrt_w[r] * sqrt_w[c], 0) * ov
            tr_ret = sum((blk[m][m] for m in range(D_cut + 1)), zero_c)
            flag_val = overlap - tr_ret
            if r == c:
                if mpmath.mpf(flag_val.real.b) < mpmath.mpf(0):
                    raise ValueError(f"Negative erasure flag on diag block {r}: {flag_val.real}")
                flag_val = iv.mpc(flag_val.real, 0)
            blk[D_cut + 1][D_cut + 1] = flag_val
            if c != r:
                blocks[c][r] = [[iv.mpc(blk[j][i].real, -blk[j][i].imag) for j in range(dim_B)] for i in range(dim_B)]

    sigma_B = [[zero_c for _ in range(dim_B)] for _ in range(dim_B)]
    for r in range(R_rank):
        for i in range(dim_B):
            for j in range(dim_B):
                sigma_B[i][j] += blocks[r][r][i][j]
    for i in range(dim_B):
        sigma_B[i][i] = iv.mpc(sigma_B[i][i].real, 0)

    sigma_RB = [[zero_c for _ in range(R_rank * dim_B)] for _ in range(R_rank * dim_B)]
    for r in range(R_rank):
        for c in range(R_rank):
            for i in range(dim_B):
                for j in range(dim_B):
                    sigma_RB[r * dim_B + i][c * dim_B + j] = blocks[r][c][i][j]

    tr_B = sum((sigma_B[i][i].real for i in range(dim_B)), iv.mpf(0))
    tr_RB = sum((sigma_RB[i][i].real for i in range(R_rank * dim_B)), iv.mpf(0))
    assert mpmath.mpf(tr_B.a) <= 1 <= mpmath.mpf(tr_B.b), f"tr_B invalid: {tr_B}"
    assert mpmath.mpf(tr_RB.a) <= 1 <= mpmath.mpf(tr_RB.b), f"tr_RB invalid: {tr_RB}"
    t_ker = time.perf_counter() - t_k0
    print(f"  Factored exact kernel build ({len(diag_tasks)} diags, iv.dps={dps}): {t_ker:.2f}s | tr_B err={float(tr_B.b - tr_B.a):.2e}")

    comps_B = connected_blocks(sigma_B)
    comps_RB = connected_blocks(sigma_RB)
    print(f"  Connected blocks: sigma_B={sorted([len(c) for c in comps_B], reverse=True)}, sigma_RB={sorted([len(c) for c in comps_RB], reverse=True)}")

    def run_enclosure_pass(label, p_dps, sb_bits, sv_bits, eigh_dps):
        t_e0 = time.perf_counter()
        tasks = []
        for idx, comp in enumerate(comps_B):
            tasks.append((f"B_{idx}", p_dps, sb_bits, sv_bits, eigh_dps, serialize_sub(sigma_B, comp, p_dps)))
        for idx, comp in enumerate(comps_RB):
            tasks.append((f"RB_{idx}", p_dps, sb_bits, sv_bits, eigh_dps, serialize_sub(sigma_RB, comp, p_dps)))
        SB = iv.mpf(0)
        SRB = iv.mpf(0)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for tag, d_blk, dt, s_mpi in ex.map(_enclose_block_worker, tasks):
                val = mpi_to_iv(s_mpi)
                if tag.startswith("B_"):
                    SB += val
                else:
                    SRB += val
        Ic = SB - SRB
        lo = mpmath.mpf(Ic.a)
        hi = mpmath.mpf(Ic.b)
        width = float(hi - lo)
        passed = lo > mpmath.mpf(0)
        print(f"  [{label}] ({time.perf_counter() - t_e0:.2f}s): PASSED={passed}")
        print(f"    I_c in [{mpmath.nstr(lo, 14)}, {mpmath.nstr(hi, 14)}] bits  (width = {width:.3e})")
        return passed, lo, hi, width

    # Pass 1: Independent 80-digit certificate (SB=220, SV=200, eigh=70 dps)
    p80, lo80, hi80, w80 = run_enclosure_pass(f"INDEP-{dps}dps (SB=220,SV=200)", dps, 220, 200, 70)

    # Pass 2 (optional): Exact check.py Gear-2 emulator (dps=65, SB=120, SV=100, eigh=38 dps)
    if check_gear2:
        mpmath.mp.dps = 65; iv.dps = 65
        run_enclosure_pass("CHECK.PY-GEAR2-EMULATOR (SB=120,SV=100,38dps)", 65, 120, 100, 38)

    print(f"  Total wall time: {time.perf_counter() - t_start:.2f}s")
    return p80


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("witness", help="Path to witness.json")
    ap.add_argument("--dps", type=int, default=80)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--check-gear2", action="store_true")
    args = ap.parse_args()
    ok = verify_witness(args.witness, dps=args.dps, workers=args.workers, check_gear2=args.check_gear2)
    sys.exit(0 if ok else 1)
