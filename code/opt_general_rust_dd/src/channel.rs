//! Exact 32-digit Double-Double (DD) PC-248 `gaussian_limit` channel evaluator + analytic gradient.
//! Supports arbitrary rank R (1..=4), arbitrary supports S_r subset {0..=K}, K<=300, D<=400,
//! with automatic exact connected-component block decomposition (identical to check.py).

use std::collections::{HashMap, HashSet, VecDeque};

use crate::dd::DD;
use crate::eigh::eigh_dd;

pub struct ChannelDD {
    pub p: DD,
    pub eta: DD,
    pub g_gain: DD,
    pub tau: DD,
    pub k_max: usize,
    pub d_cut: usize,
    /// L[j * (k_max+1) + n] = sqrt(C(n, j) tau^j (1-tau)^{n-j})
    pub l_mat: Vec<DD>,
    /// A[m * (j_max+1) + j] = sqrt(C(m, j) (G-1)^{m-j} / G^{m+1}), j_max = min(k_max, d_cut)
    pub a_mat: Vec<DD>,
    pub j_max: usize,
    /// Cached exact kernel columns: (delta, n2) -> Vec<DD> of length (d_cut + 1 - delta),
    /// entry m2 is K(m2 + delta, m2; n2 + delta, n2).
    pub col_cache: HashMap<(usize, usize), Vec<DD>>,
}

impl ChannelDD {
    pub fn new(p: DD, k_max: usize, d_cut: usize) -> Self {
        let eta = DD::ONE - (DD::from_i64(4) * p) / DD::from_i64(3);
        let g_gain = (DD::ONE + eta) / (DD::TWO * eta);
        let tau = (DD::TWO * eta * eta) / (DD::ONE + eta);
        let omt = DD::ONE - tau;

        let kp1 = k_max + 1;
        let mut l2 = vec![DD::ZERO; kp1 * kp1];
        l2[0] = DD::ONE;
        for n in 1..=k_max {
            l2[n] = omt * l2[n - 1];
            for j in 1..=n {
                l2[j * kp1 + n] = tau * l2[(j - 1) * kp1 + (n - 1)] + omt * l2[j * kp1 + (n - 1)];
            }
        }
        let l_mat: Vec<DD> = l2.into_iter().map(|v| v.sqrt()).collect();

        let q = DD::ONE / g_gain;
        let omq = (g_gain - DD::ONE) / g_gain;
        let j_max = k_max.min(d_cut);
        let jp1 = j_max + 1;
        let dp1 = d_cut + 1;
        let mut a2 = vec![DD::ZERO; dp1 * jp1];
        a2[0] = q;
        for m in 1..=d_cut {
            let jm = m.min(j_max);
            a2[m * jp1] = omq * a2[(m - 1) * jp1];
            for j in 1..=jm {
                a2[m * jp1 + j] = q * a2[(m - 1) * jp1 + (j - 1)] + omq * a2[(m - 1) * jp1 + j];
            }
        }
        let a_mat: Vec<DD> = a2.into_iter().map(|v| v.sqrt()).collect();

        ChannelDD {
            p,
            eta,
            g_gain,
            tau,
            k_max,
            d_cut,
            l_mat,
            a_mat,
            j_max,
            col_cache: HashMap::new(),
        }
    }

    /// Ensure all kernel columns (delta, n2) required by `supports` are precomputed.
    pub fn ensure_columns(&mut self, supports: &[Vec<usize>]) {
        let mut needed: HashSet<(usize, usize)> = HashSet::new();
        let max_d = self.k_max.min(self.d_cut);
        for s1 in supports {
            for s2 in supports {
                for &n1 in s1 {
                    for &n2 in s2 {
                        let (lo, hi) = if n1 >= n2 { (n2, n1) } else { (n1, n2) };
                        let delta = hi - lo;
                        if delta <= max_d && !self.col_cache.contains_key(&(delta, lo)) {
                            needed.insert((delta, lo));
                        }
                    }
                }
            }
        }
        if needed.is_empty() {
            return;
        }
        let pairs: Vec<(usize, usize)> = needed.into_iter().collect();
        let kp1 = self.k_max + 1;
        let jp1 = self.j_max + 1;
        let d_cut = self.d_cut;
        let j_max = self.j_max;
        let l_mat = &self.l_mat;
        let a_mat = &self.a_mat;

        for (delta, n2) in pairs {
            let n1 = n2 + delta;
            let n_m = d_cut + 1 - delta;
            let j_lim = n2.min(j_max - delta);
            // Precompute w_l[j2] = L[j2+delta, n1] * L[j2, n2]
            let mut wl = vec![DD::ZERO; j_lim + 1];
            let mut j_start = j_lim + 1;
            let mut j_end = 0usize;
            for j2 in 0..=j_lim {
                let v = l_mat[(j2 + delta) * kp1 + n1] * l_mat[j2 * kp1 + n2];
                wl[j2] = v;
                if v.hi > 1e-40 {
                    if j2 < j_start {
                        j_start = j2;
                    }
                    j_end = j2;
                }
            }
            let mut col = vec![DD::ZERO; n_m];
            if j_start <= j_end {
                for m2 in 0..n_m {
                    let m1 = m2 + delta;
                    let hi_j = j_end.min(m2);
                    if j_start > hi_j {
                        continue;
                    }
                    let mut acc = DD::ZERO;
                    let row_m1 = m1 * jp1 + delta;
                    let row_m2 = m2 * jp1;
                    for j2 in j_start..=hi_j {
                        let wa = a_mat[row_m1 + j2] * a_mat[row_m2 + j2];
                        if wa.hi > 1e-40 {
                            acc += wa * wl[j2];
                        }
                    }
                    col[m2] = acc;
                }
            }
            self.col_cache.insert((delta, n2), col);
        }
    }
}

/// Precomputed sparsity & exact connected-component plan for fixed supports `S_0, ..., S_{R-1}`.
pub struct SupportPlan {
    pub r_rank: usize,
    pub d_cut: usize,
    pub supports: Vec<Vec<usize>>,
    /// Exact connected components of sigma_B (on 0..=d_cut)
    pub comps_b: Vec<Vec<usize>>,
    /// Exact connected components of sigma_RB (on 0..r_rank*(d_cut+1)), node = r*(d_cut+1) + m
    pub comps_rb: Vec<Vec<usize>>,
    /// For each (r, c) with r <= c: list of signed deltas (delta_signed, Vec<(idx_in_Sr, idx_in_Sc, n_lo)>)
    /// where delta_signed = n1 - n2.
    pub pair_deltas: Vec<Vec<Vec<(isize, Vec<(usize, usize, usize)>)>>>,
}

impl SupportPlan {
    pub fn new(supports: &[Vec<usize>], d_cut: usize) -> Self {
        let r_rank = supports.len();
        let dim_f = d_cut + 1;
        let max_d = d_cut as isize;

        let mut pair_deltas: Vec<Vec<Vec<(isize, Vec<(usize, usize, usize)>)>>> =
            vec![vec![vec![]; r_rank]; r_rank];
        let mut diag_deltas_b: HashSet<isize> = HashSet::new();
        let mut block_deltas: Vec<Vec<Vec<isize>>> = vec![vec![vec![]; r_rank]; r_rank];

        for r in 0..r_rank {
            for c in r..r_rank {
                let mut map: HashMap<isize, Vec<(usize, usize, usize)>> = HashMap::new();
                for (ir, &n1) in supports[r].iter().enumerate() {
                    for (ic, &n2) in supports[c].iter().enumerate() {
                        let d = (n1 as isize) - (n2 as isize);
                        if d.abs() <= max_d {
                            if r == c && d < 0 {
                                // Mirror upper triangle automatically
                                continue;
                            }
                            let n_lo = n1.min(n2);
                            map.entry(d).or_default().push((ir, ic, n_lo));
                        }
                    }
                }
                let mut vec_d: Vec<(isize, Vec<(usize, usize, usize)>)> = map.into_iter().collect();
                vec_d.sort_by_key(|t| t.0);
                for &(d, _) in &vec_d {
                    block_deltas[r][c].push(d);
                    if r == c {
                        diag_deltas_b.insert(d);
                        if d > 0 {
                            diag_deltas_b.insert(-d);
                            block_deltas[r][c].push(-d);
                        }
                    } else {
                        block_deltas[c][r].push(-d);
                    }
                }
                pair_deltas[r][c] = vec_d;
            }
        }

        // BFS connected components for sigma_B on 0..dim_f
        let deltas_b_vec: Vec<isize> = diag_deltas_b.into_iter().filter(|&d| d != 0).collect();
        let mut vis_b = vec![false; dim_f];
        let mut comps_b = Vec::new();
        let mut q = VecDeque::new();
        for start in 0..dim_f {
            if vis_b[start] {
                continue;
            }
            vis_b[start] = true;
            q.push_back(start);
            let mut comp = Vec::new();
            while let Some(u) = q.pop_front() {
                comp.push(u);
                for &d in &deltas_b_vec {
                    let v = (u as isize) + d;
                    if v >= 0 && (v as usize) < dim_f {
                        let vu = v as usize;
                        if !vis_b[vu] {
                            vis_b[vu] = true;
                            q.push_back(vu);
                        }
                    }
                }
            }
            comp.sort_unstable();
            comps_b.push(comp);
        }

        // BFS connected components for sigma_RB on 0..r_rank*dim_f
        let tot_rb = r_rank * dim_f;
        let mut vis_rb = vec![false; tot_rb];
        let mut comps_rb = Vec::new();
        for start in 0..tot_rb {
            if vis_rb[start] {
                continue;
            }
            vis_rb[start] = true;
            q.push_back(start);
            let mut comp = Vec::new();
            while let Some(node) = q.pop_front() {
                comp.push(node);
                let r = node / dim_f;
                let m1 = (node % dim_f) as isize;
                for c in 0..r_rank {
                    for &d in &block_deltas[r][c] {
                        // blk[r, c] has nonzero at (m1, m2) where m1 - m2 = d -> m2 = m1 - d
                        let m2 = m1 - d;
                        if m2 >= 0 && (m2 as usize) < dim_f {
                            let nxt = c * dim_f + (m2 as usize);
                            if !vis_rb[nxt] {
                                vis_rb[nxt] = true;
                                q.push_back(nxt);
                            }
                        }
                    }
                }
            }
            comp.sort_unstable();
            comps_rb.push(comp);
        }

        SupportPlan {
            r_rank,
            d_cut,
            supports: supports.to_vec(),
            comps_b,
            comps_rb,
            pair_deltas,
        }
    }
}

fn entropy_and_grad_dd(n: usize, h_mat: &[DD], need_grad: bool) -> (DD, Vec<DD>) {
    if n == 0 {
        return (DD::ZERO, vec![]);
    }
    if n == 1 {
        let lam = h_mat[0];
        if lam.hi > 1e-300 {
            let ln_l = lam.ln();
            let s = -(lam * ln_l) * DD::INV_LN2;
            let g = if need_grad {
                vec![-(ln_l + DD::ONE) * DD::INV_LN2]
            } else {
                vec![]
            };
            return (s, g);
        } else {
            return (DD::ZERO, if need_grad { vec![DD::ZERO] } else { vec![] });
        }
    }

    let (evals, evecs) = eigh_dd(n, h_mat);
    let mut s_tot = DD::ZERO;
    let mut g_eig = vec![DD::ZERO; n];
    // Eigenvalue floor for gradient: 1e-30 in DD (well above 1e-31 rounding noise!)
    let grad_floor = 1e-30_f64;

    for i in 0..n {
        let lam = evals[i];
        if lam.hi > 1e-300 {
            let ln_l = lam.ln();
            s_tot -= (lam * ln_l) * DD::INV_LN2;
            if need_grad && lam.hi > grad_floor {
                g_eig[i] = -(ln_l + DD::ONE) * DD::INV_LN2;
            }
        }
    }

    if !need_grad {
        return (s_tot, vec![]);
    }

    // G = U * diag(g_eig) * U^T (symmetric)
    let mut g_mat = vec![DD::ZERO; n * n];
    // Pre-scale U_scaled[i, k] = U[i, k] * g_eig[k]
    let mut u_sc = vec![DD::ZERO; n * n];
    for i in 0..n {
        let base = i * n;
        for k in 0..n {
            u_sc[base + k] = evecs[base + k] * g_eig[k];
        }
    }
    for i in 0..n {
        let bi = i * n;
        for j in i..n {
            let bj = j * n;
            let mut acc = DD::ZERO;
            for k in 0..n {
                acc += u_sc[bi + k] * evecs[bj + k];
            }
            g_mat[bi + j] = acc;
            g_mat[bj + i] = acc;
        }
    }
    (s_tot, g_mat)
}

/// Evaluate exact 32-digit I_c and exact analytic gradient w.r.t. real unconstrained amplitudes `x_vecs`
/// (where `x_vecs[r]` has length `plan.supports[r].len()`).
pub fn eval_ic_and_grad_dd(
    chan: &ChannelDD,
    plan: &SupportPlan,
    x_vecs: &[Vec<DD>],
    need_grad: bool,
) -> (DD, Vec<Vec<DD>>) {
    let r_rank = plan.r_rank;
    let d_cut = plan.d_cut;
    let dim_f = d_cut + 1;

    // Global normalization: xh = x / ||x||_2
    let mut norm_sq = DD::ZERO;
    for xv in x_vecs {
        for &v in xv {
            norm_sq += v.sqr();
        }
    }
    let norm_x = norm_sq.sqrt();
    let inv_norm = DD::ONE / norm_x;
    let xh: Vec<Vec<DD>> = x_vecs
        .iter()
        .map(|xv| xv.iter().map(|&v| v * inv_norm).collect())
        .collect();

    // Build sparse-entry maps or full matrices for sigma_B and sigma_RB!
    // Since dim_f <= 401 and r_rank*dim_f <= 1000, wait: 1000*1000*16B = 16 MB (totally tiny),
    // OR even cleaner: store ONLY within each connected component via (comp_id, local_idx) lookup!
    let mut b_comp_of = vec![(0usize, 0usize); dim_f];
    for (cid, comp) in plan.comps_b.iter().enumerate() {
        for (loc, &m) in comp.iter().enumerate() {
            b_comp_of[m] = (cid, loc);
        }
    }
    let tot_rb = r_rank * dim_f;
    let mut rb_comp_of = vec![(0usize, 0usize); tot_rb];
    for (cid, comp) in plan.comps_rb.iter().enumerate() {
        for (loc, &node) in comp.iter().enumerate() {
            rb_comp_of[node] = (cid, loc);
        }
    }

    let mut sig_b_blocks: Vec<Vec<DD>> = plan
        .comps_b
        .iter()
        .map(|c| vec![DD::ZERO; c.len() * c.len()])
        .collect();
    let mut sig_rb_blocks: Vec<Vec<DD>> = plan
        .comps_rb
        .iter()
        .map(|c| vec![DD::ZERO; c.len() * c.len()])
        .collect();

    let mut tr_ret = vec![DD::ZERO; r_rank * r_rank];

    // Forward channel application
    for r in 0..r_rank {
        for c in r..r_rank {
            for (d_signed, pairs) in &plan.pair_deltas[r][c] {
                let d_abs = d_signed.unsigned_abs();
                let n_m = d_cut + 1 - d_abs;
                // y[m_lo] = sum_{(ir, ic, n_lo)} xh[r][ir] * xh[c][ic] * K^(d_abs)[m_lo, n_lo]
                let mut y = vec![DD::ZERO; n_m];
                for &(ir, ic, n_lo) in pairs {
                    let prod = xh[r][ir] * xh[c][ic];
                    if prod.is_zero() {
                        continue;
                    }
                    let col = &chan.col_cache[&(d_abs, n_lo)];
                    for m_lo in 0..n_m {
                        y[m_lo] += prod * col[m_lo];
                    }
                }
                if *d_signed == 0 {
                    let mut s_tr = DD::ZERO;
                    for m in 0..n_m {
                        let val = y[m];
                        s_tr += val;
                        if r == c {
                            let (cid_b, lb) = b_comp_of[m];
                            let nb = plan.comps_b[cid_b].len();
                            sig_b_blocks[cid_b][lb * nb + lb] += val;
                            let (cid_rb, lrb) = rb_comp_of[r * dim_f + m];
                            let nrb = plan.comps_rb[cid_rb].len();
                            sig_rb_blocks[cid_rb][lrb * nrb + lrb] = val;
                        } else {
                            let (cid_rb, lr) = rb_comp_of[r * dim_f + m];
                            let (cid_rb2, lc) = rb_comp_of[c * dim_f + m];
                            debug_assert_eq!(cid_rb, cid_rb2);
                            let nrb = plan.comps_rb[cid_rb].len();
                            sig_rb_blocks[cid_rb][lr * nrb + lc] = val;
                            sig_rb_blocks[cid_rb][lc * nrb + lr] = val;
                        }
                    }
                    tr_ret[r * r_rank + c] = s_tr;
                    tr_ret[c * r_rank + r] = s_tr;
                } else if *d_signed > 0 {
                    // m1 = m_lo + d_abs, m2 = m_lo
                    for m_lo in 0..n_m {
                        let m1 = m_lo + d_abs;
                        let m2 = m_lo;
                        let val = y[m_lo];
                        if r == c {
                            let (cid_b, l1) = b_comp_of[m1];
                            let (_, l2) = b_comp_of[m2];
                            let nb = plan.comps_b[cid_b].len();
                            sig_b_blocks[cid_b][l1 * nb + l2] += val;
                            sig_b_blocks[cid_b][l2 * nb + l1] += val;

                            let (cid_rb, lr1) = rb_comp_of[r * dim_f + m1];
                            let (_, lr2) = rb_comp_of[r * dim_f + m2];
                            let nrb = plan.comps_rb[cid_rb].len();
                            sig_rb_blocks[cid_rb][lr1 * nrb + lr2] = val;
                            sig_rb_blocks[cid_rb][lr2 * nrb + lr1] = val;
                        } else {
                            let (cid_rb, lr1) = rb_comp_of[r * dim_f + m1];
                            let (_, lc2) = rb_comp_of[c * dim_f + m2];
                            let nrb = plan.comps_rb[cid_rb].len();
                            sig_rb_blocks[cid_rb][lr1 * nrb + lc2] = val;
                            sig_rb_blocks[cid_rb][lc2 * nrb + lr1] = val;
                        }
                    }
                } else {
                    // d_signed < 0 (only occurs for r < c): m1 = m_lo, m2 = m_lo + d_abs
                    for m_lo in 0..n_m {
                        let m1 = m_lo;
                        let m2 = m_lo + d_abs;
                        let val = y[m_lo];
                        let (cid_rb, lr1) = rb_comp_of[r * dim_f + m1];
                        let (_, lc2) = rb_comp_of[c * dim_f + m2];
                        let nrb = plan.comps_rb[cid_rb].len();
                        sig_rb_blocks[cid_rb][lr1 * nrb + lc2] = val;
                        sig_rb_blocks[cid_rb][lc2 * nrb + lr1] = val;
                    }
                }
            }
        }
    }

    // Overlap & erasure flag block
    let mut overlap = vec![DD::ZERO; r_rank * r_rank];
    for r in 0..r_rank {
        for c in r..r_rank {
            // Two-pointer inner product on sorted supports
            let sr = &plan.supports[r];
            let sc = &plan.supports[c];
            let (mut i, mut j) = (0usize, 0usize);
            let mut ov = DD::ZERO;
            while i < sr.len() && j < sc.len() {
                if sr[i] == sc[j] {
                    ov += xh[r][i] * xh[c][j];
                    i += 1;
                    j += 1;
                } else if sr[i] < sc[j] {
                    i += 1;
                } else {
                    j += 1;
                }
            }
            overlap[r * r_rank + c] = ov;
            overlap[c * r_rank + r] = ov;
        }
    }
    let mut flag_rb = vec![DD::ZERO; r_rank * r_rank];
    let mut flag_b = DD::ZERO;
    for r in 0..r_rank {
        for c in 0..r_rank {
            let v = overlap[r * r_rank + c] - tr_ret[r * r_rank + c];
            flag_rb[r * r_rank + c] = v;
        }
        flag_b += flag_rb[r * r_rank + r];
    }

    // Entropies & spectral gradients
    let (mut s_b, g_flag_b_vec) = entropy_and_grad_dd(1, &[flag_b], need_grad);
    let g_flag_b = if need_grad { g_flag_b_vec[0] } else { DD::ZERO };
    let (mut s_rb, g_flag_rb) = entropy_and_grad_dd(r_rank, &flag_rb, need_grad);

    let mut gb_blocks: Vec<Vec<DD>> = Vec::with_capacity(plan.comps_b.len());
    for (cid, comp) in plan.comps_b.iter().enumerate() {
        let (sb_c, gb_c) = entropy_and_grad_dd(comp.len(), &sig_b_blocks[cid], need_grad);
        s_b += sb_c;
        gb_blocks.push(gb_c);
    }

    let mut grb_blocks: Vec<Vec<DD>> = Vec::with_capacity(plan.comps_rb.len());
    for (cid, comp) in plan.comps_rb.iter().enumerate() {
        let (srb_c, grb_c) = entropy_and_grad_dd(comp.len(), &sig_rb_blocks[cid], need_grad);
        s_rb += srb_c;
        grb_blocks.push(grb_c);
    }

    let ic = s_b - s_rb;
    if !need_grad {
        return (ic, vec![]);
    }

    // ---- Exact 32-digit analytic backward pass ----
    // m_flag[r, c] = delta_{r,c} g_flag_b - g_flag_rb[c, r] (real symmetric!)
    let mut m_flag = vec![DD::ZERO; r_rank * r_rank];
    for r in 0..r_rank {
        for c in 0..r_rank {
            m_flag[r * r_rank + c] =
                (if r == c { g_flag_b } else { DD::ZERO }) - g_flag_rb[c * r_rank + r];
        }
    }

    let mut g_xh: Vec<Vec<DD>> = plan
        .supports
        .iter()
        .map(|s| vec![DD::ZERO; s.len()])
        .collect();

    // Flag overlap identity term: d(sum_{r,c} m_flag[r,c] <xh_c|xh_r>) / d xh_r
    for r in 0..r_rank {
        for c in 0..r_rank {
            let mf = m_flag[r * r_rank + c];
            if mf.is_zero() {
                continue;
            }
            let sr = &plan.supports[r];
            let sc = &plan.supports[c];
            let (mut i, mut j) = (0usize, 0usize);
            while i < sr.len() && j < sc.len() {
                if sr[i] == sc[j] {
                    g_xh[r][i] += DD::TWO * mf * xh[c][j];
                    i += 1;
                    j += 1;
                } else if sr[i] < sc[j] {
                    i += 1;
                } else {
                    j += 1;
                }
            }
        }
    }

    // Channel term: loop over (r, c) with r <= c and each active signed delta!
    // Note: in forward pass:
    //   dI_c = sum_{r=c} Tr(M_{r,r} d blk_{r,r}) + 2 * sum_{r<c} Tr(M_{r,c} d blk_{r,c})  (real symmetric!)
    // Wait: check factor of 2 carefully!
    //   blk_{r,r} for d_signed > 0 contributes BOTH (m1, m2) and (m2, m1) -> factor 2 in Tr!
    //   blk_{r,c} for r < c appears in BOTH (r, c) and (c, r) -> factor 2 in Tr!
    // And d(xh_r[ir] * xh_c[ic]) = d(xh_r[ir]) * xh_c[ic] + xh_r[ir] * d(xh_c[ic])!
    // So for each term (r, c, d_signed) with weight `mult`:
    //   If r == c && d_signed == 0: mult = 1 (appears once on diagonal)
    //   If r == c && d_signed > 0:  mult = 2 (appears on +d and -d of blk_{r,r})
    //   If r < c (any d_signed):    mult = 2 (appears in blk_{r,c} and blk_{c,r})
    // Let coeff = mult * sum_{m_lo} Mtilde_{r,c}[m2, m1] * K^(d_abs)[m_lo, n_lo]
    // Then:
    //   g_xh[r][ir] += coeff * xh[c][ic]
    //   g_xh[c][ic] += coeff * xh[r][ir]
    // DOUBLE-CHECK:
    //   Case r == c, d == 0, ir == ic: adds coeff*xh[r][ir] TWICE = 2 * Mtilde * K * xh[r][ir] (derivative of x^2 is 2x! EXACT!)
    //   Case r == c, d == 0, ir != ic: impossible since n1 == n2 implies ir == ic!
    //   Case r == c, d > 0: d(x_{ir} x_{ic}) gives coeff * x_{ic} to ir and coeff * x_{ir} to ic, with mult = 2 (since both (m1,m2) and (m2,m1) equal x_{ir}x_{ic}K! EXACT!)
    //   Case r < c: mult = 2 (both blk_{r,c} and blk_{c,r}), adds coeff*xh[c][ic] to g_xh[r][ir] and coeff*xh[r][ir] to g_xh[c][ic]! EXACT!
    for r in 0..r_rank {
        for c in r..r_rank {
            let mf_rc = m_flag[r * r_rank + c];
            for (d_signed, pairs) in &plan.pair_deltas[r][c] {
                let d_abs = d_signed.unsigned_abs();
                let n_m = d_cut + 1 - d_abs;
                let mult = if r == c && *d_signed == 0 { DD::ONE } else { DD::TWO };

                // Gather m_vec[m_lo] = (Mtilde_{r,c})_{m2, m1}
                // Recall: M_{r,c} = delta_{r,c} GB - GRB_{c, r}, so (M_{r,c})_{m2, m1} = delta_{r,c} GB[m2, m1] - GRB[(c, m2), (r, m1)].
                let mut m_vec = vec![DD::ZERO; n_m];
                for m_lo in 0..n_m {
                    let (m1, m2) = if *d_signed >= 0 {
                        (m_lo + d_abs, m_lo)
                    } else {
                        (m_lo, m_lo + d_abs)
                    };
                    let (cid_rb, lc2) = rb_comp_of[c * dim_f + m2];
                    let (_, lr1) = rb_comp_of[r * dim_f + m1];
                    let nrb = plan.comps_rb[cid_rb].len();
                    let mut val = -grb_blocks[cid_rb][lc2 * nrb + lr1];
                    if r == c {
                        let (cid_b, lb2) = b_comp_of[m2];
                        let (_, lb1) = b_comp_of[m1];
                        let nb = plan.comps_b[cid_b].len();
                        val += gb_blocks[cid_b][lb2 * nb + lb1];
                    }
                    if *d_signed == 0 {
                        val -= mf_rc;
                    }
                    m_vec[m_lo] = val * mult;
                }

                for &(ir, ic, n_lo) in pairs {
                    let col = &chan.col_cache[&(d_abs, n_lo)];
                    let mut h_val = DD::ZERO;
                    for m_lo in 0..n_m {
                        h_val += m_vec[m_lo] * col[m_lo];
                    }
                    g_xh[r][ir] += h_val * xh[c][ic];
                    g_xh[c][ic] += h_val * xh[r][ir];
                }
            }
        }
    }

    // Pull back global normalization: grad_x = (g_xh - <xh, g_xh> * xh) / ||x||
    let mut inner = DD::ZERO;
    for r in 0..r_rank {
        for i in 0..xh[r].len() {
            inner += xh[r][i] * g_xh[r][i];
        }
    }
    let grad_x: Vec<Vec<DD>> = (0..r_rank)
        .map(|r| {
            (0..xh[r].len())
                .map(|i| (g_xh[r][i] - inner * xh[r][i]) * inv_norm)
                .collect()
        })
        .collect();

    (ic, grad_x)
}

/// Complex Hermitian entropy S(A + iB) and exact spectral derivatives (dS/dA, dS/dB)
/// via exact 2n x 2n real symmetric lift [[A, -B], [B, A]] in 32-digit DD.
fn entropy_and_grad_hermitian_dd(
    n: usize,
    a_mat: &[DD],
    b_mat: &[DD],
    need_grad: bool,
) -> (DD, Vec<DD>, Vec<DD>) {
    if n == 0 {
        return (DD::ZERO, vec![], vec![]);
    }
    if n == 1 {
        let (s, ga) = entropy_and_grad_dd(1, a_mat, need_grad);
        let gb = if need_grad { vec![DD::ZERO] } else { vec![] };
        return (s, ga, gb);
    }
    let n2 = 2 * n;
    let mut lift = vec![DD::ZERO; n2 * n2];
    for i in 0..n {
        for j in 0..n {
            let aij = a_mat[i * n + j];
            let bij = b_mat[i * n + j];
            lift[i * n2 + j] = aij;
            lift[(n + i) * n2 + (n + j)] = aij;
            lift[i * n2 + (n + j)] = -bij;
            lift[(n + i) * n2 + j] = bij;
        }
    }
    let (s_lift, g_lift) = entropy_and_grad_dd(n2, &lift, need_grad);
    let s = s_lift * DD::HALF;
    if !need_grad {
        return (s, vec![], vec![]);
    }
    let mut ga = vec![DD::ZERO; n * n];
    let mut gb = vec![DD::ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            ga[i * n + j] = DD::HALF * (g_lift[i * n2 + j] + g_lift[(n + i) * n2 + (n + j)]);
            gb[i * n + j] = DD::HALF * (g_lift[(n + i) * n2 + j] - g_lift[i * n2 + (n + j)]);
        }
    }
    (s, ga, gb)
}

/// Evaluate exact 32-digit complex-amplitude I_c and exact analytic gradient w.r.t. (x_re, x_im)
/// on arbitrary rank R and arbitrary supports.
pub fn eval_ic_and_grad_complex_dd(
    chan: &ChannelDD,
    plan: &SupportPlan,
    x_re: &[Vec<DD>],
    x_im: &[Vec<DD>],
    need_grad: bool,
) -> (DD, Vec<Vec<DD>>, Vec<Vec<DD>>) {
    let r_rank = plan.r_rank;
    let d_cut = plan.d_cut;
    let dim_f = d_cut + 1;

    let mut norm_sq = DD::ZERO;
    for r in 0..r_rank {
        for i in 0..x_re[r].len() {
            norm_sq += x_re[r][i].sqr() + x_im[r][i].sqr();
        }
    }
    let norm_x = norm_sq.sqrt();
    let inv_norm = DD::ONE / norm_x;
    let xh_re: Vec<Vec<DD>> = x_re
        .iter()
        .map(|xv| xv.iter().map(|&v| v * inv_norm).collect())
        .collect();
    let xh_im: Vec<Vec<DD>> = x_im
        .iter()
        .map(|xv| xv.iter().map(|&v| v * inv_norm).collect())
        .collect();

    let mut b_comp_of = vec![(0usize, 0usize); dim_f];
    for (cid, comp) in plan.comps_b.iter().enumerate() {
        for (loc, &m) in comp.iter().enumerate() {
            b_comp_of[m] = (cid, loc);
        }
    }
    let tot_rb = r_rank * dim_f;
    let mut rb_comp_of = vec![(0usize, 0usize); tot_rb];
    for (cid, comp) in plan.comps_rb.iter().enumerate() {
        for (loc, &node) in comp.iter().enumerate() {
            rb_comp_of[node] = (cid, loc);
        }
    }

    let mut sb_re: Vec<Vec<DD>> = plan.comps_b.iter().map(|c| vec![DD::ZERO; c.len() * c.len()]).collect();
    let mut sb_im: Vec<Vec<DD>> = plan.comps_b.iter().map(|c| vec![DD::ZERO; c.len() * c.len()]).collect();
    let mut srb_re: Vec<Vec<DD>> = plan.comps_rb.iter().map(|c| vec![DD::ZERO; c.len() * c.len()]).collect();
    let mut srb_im: Vec<Vec<DD>> = plan.comps_rb.iter().map(|c| vec![DD::ZERO; c.len() * c.len()]).collect();

    let mut tr_re = vec![DD::ZERO; r_rank * r_rank];
    let mut tr_im = vec![DD::ZERO; r_rank * r_rank];

    for r in 0..r_rank {
        for c in r..r_rank {
            for (d_signed, pairs) in &plan.pair_deltas[r][c] {
                let d_abs = d_signed.unsigned_abs();
                let n_m = d_cut + 1 - d_abs;
                let mut y_re = vec![DD::ZERO; n_m];
                let mut y_im = vec![DD::ZERO; n_m];
                for &(ir, ic, n_lo) in pairs {
                    // x_r[ir] * conj(x_c[ic])
                    let pr = xh_re[r][ir] * xh_re[c][ic] + xh_im[r][ir] * xh_im[c][ic];
                    let pi = xh_im[r][ir] * xh_re[c][ic] - xh_re[r][ir] * xh_im[c][ic];
                    if pr.is_zero() && pi.is_zero() {
                        continue;
                    }
                    let col = &chan.col_cache[&(d_abs, n_lo)];
                    for m_lo in 0..n_m {
                        y_re[m_lo] += pr * col[m_lo];
                        y_im[m_lo] += pi * col[m_lo];
                    }
                }
                if *d_signed == 0 {
                    let mut sr = DD::ZERO;
                    let mut si = DD::ZERO;
                    for m in 0..n_m {
                        let vr = y_re[m];
                        let vi = y_im[m];
                        sr += vr;
                        si += vi;
                        if r == c {
                            let (cid_b, lb) = b_comp_of[m];
                            let nb = plan.comps_b[cid_b].len();
                            sb_re[cid_b][lb * nb + lb] += vr;
                            let (cid_rb, lrb) = rb_comp_of[r * dim_f + m];
                            let nrb = plan.comps_rb[cid_rb].len();
                            srb_re[cid_rb][lrb * nrb + lrb] = vr;
                        } else {
                            let (cid_rb, lr) = rb_comp_of[r * dim_f + m];
                            let (_, lc) = rb_comp_of[c * dim_f + m];
                            let nrb = plan.comps_rb[cid_rb].len();
                            srb_re[cid_rb][lr * nrb + lc] = vr;
                            srb_im[cid_rb][lr * nrb + lc] = vi;
                            srb_re[cid_rb][lc * nrb + lr] = vr;
                            srb_im[cid_rb][lc * nrb + lr] = -vi;
                        }
                    }
                    tr_re[r * r_rank + c] = sr;
                    tr_im[r * r_rank + c] = si;
                    tr_re[c * r_rank + r] = sr;
                    tr_im[c * r_rank + r] = -si;
                } else if *d_signed > 0 {
                    for m_lo in 0..n_m {
                        let m1 = m_lo + d_abs;
                        let m2 = m_lo;
                        let vr = y_re[m_lo];
                        let vi = y_im[m_lo];
                        if r == c {
                            let (cid_b, l1) = b_comp_of[m1];
                            let (_, l2) = b_comp_of[m2];
                            let nb = plan.comps_b[cid_b].len();
                            sb_re[cid_b][l1 * nb + l2] += vr;
                            sb_im[cid_b][l1 * nb + l2] += vi;
                            sb_re[cid_b][l2 * nb + l1] += vr;
                            sb_im[cid_b][l2 * nb + l1] -= vi;

                            let (cid_rb, lr1) = rb_comp_of[r * dim_f + m1];
                            let (_, lr2) = rb_comp_of[r * dim_f + m2];
                            let nrb = plan.comps_rb[cid_rb].len();
                            srb_re[cid_rb][lr1 * nrb + lr2] = vr;
                            srb_im[cid_rb][lr1 * nrb + lr2] = vi;
                            srb_re[cid_rb][lr2 * nrb + lr1] = vr;
                            srb_im[cid_rb][lr2 * nrb + lr1] = -vi;
                        } else {
                            let (cid_rb, lr1) = rb_comp_of[r * dim_f + m1];
                            let (_, lc2) = rb_comp_of[c * dim_f + m2];
                            let nrb = plan.comps_rb[cid_rb].len();
                            srb_re[cid_rb][lr1 * nrb + lc2] = vr;
                            srb_im[cid_rb][lr1 * nrb + lc2] = vi;
                            srb_re[cid_rb][lc2 * nrb + lr1] = vr;
                            srb_im[cid_rb][lc2 * nrb + lr1] = -vi;
                        }
                    }
                } else {
                    for m_lo in 0..n_m {
                        let m1 = m_lo;
                        let m2 = m_lo + d_abs;
                        let vr = y_re[m_lo];
                        let vi = y_im[m_lo];
                        let (cid_rb, lr1) = rb_comp_of[r * dim_f + m1];
                        let (_, lc2) = rb_comp_of[c * dim_f + m2];
                        let nrb = plan.comps_rb[cid_rb].len();
                        srb_re[cid_rb][lr1 * nrb + lc2] = vr;
                        srb_im[cid_rb][lr1 * nrb + lc2] = vi;
                        srb_re[cid_rb][lc2 * nrb + lr1] = vr;
                        srb_im[cid_rb][lc2 * nrb + lr1] = -vi;
                    }
                }
            }
        }
    }

    let mut ov_re = vec![DD::ZERO; r_rank * r_rank];
    let mut ov_im = vec![DD::ZERO; r_rank * r_rank];
    for r in 0..r_rank {
        for c in r..r_rank {
            let sr = &plan.supports[r];
            let sc = &plan.supports[c];
            let (mut i, mut j) = (0usize, 0usize);
            let mut or = DD::ZERO;
            let mut oi = DD::ZERO;
            while i < sr.len() && j < sc.len() {
                if sr[i] == sc[j] {
                    or += xh_re[r][i] * xh_re[c][j] + xh_im[r][i] * xh_im[c][j];
                    oi += xh_im[r][i] * xh_re[c][j] - xh_re[r][i] * xh_im[c][j];
                    i += 1;
                    j += 1;
                } else if sr[i] < sc[j] {
                    i += 1;
                } else {
                    j += 1;
                }
            }
            ov_re[r * r_rank + c] = or;
            ov_im[r * r_rank + c] = oi;
            ov_re[c * r_rank + r] = or;
            ov_im[c * r_rank + r] = -oi;
        }
    }
    let mut flag_rb_re = vec![DD::ZERO; r_rank * r_rank];
    let mut flag_rb_im = vec![DD::ZERO; r_rank * r_rank];
    let mut flag_b = DD::ZERO;
    for r in 0..r_rank {
        for c in 0..r_rank {
            flag_rb_re[r * r_rank + c] = ov_re[r * r_rank + c] - tr_re[r * r_rank + c];
            flag_rb_im[r * r_rank + c] = ov_im[r * r_rank + c] - tr_im[r * r_rank + c];
        }
        flag_b += flag_rb_re[r * r_rank + r];
    }

    let (mut s_b, g_flag_b_v) = entropy_and_grad_dd(1, &[flag_b], need_grad);
    let g_flag_b = if need_grad { g_flag_b_v[0] } else { DD::ZERO };
    let (mut s_rb, g_frb_re, g_frb_im) =
        entropy_and_grad_hermitian_dd(r_rank, &flag_rb_re, &flag_rb_im, need_grad);

    let mut gb_re = Vec::with_capacity(plan.comps_b.len());
    let mut gb_im = Vec::with_capacity(plan.comps_b.len());
    for (cid, comp) in plan.comps_b.iter().enumerate() {
        let (sc, gar, gai) = entropy_and_grad_hermitian_dd(comp.len(), &sb_re[cid], &sb_im[cid], need_grad);
        s_b += sc;
        gb_re.push(gar);
        gb_im.push(gai);
    }

    let mut grb_re = Vec::with_capacity(plan.comps_rb.len());
    let mut grb_im = Vec::with_capacity(plan.comps_rb.len());
    for (cid, comp) in plan.comps_rb.iter().enumerate() {
        let (sc, gar, gai) = entropy_and_grad_hermitian_dd(comp.len(), &srb_re[cid], &srb_im[cid], need_grad);
        s_rb += sc;
        grb_re.push(gar);
        grb_im.push(gai);
    }

    let ic = s_b - s_rb;
    if !need_grad {
        return (ic, vec![], vec![]);
    }

    // Backward pass: dS = sum G_re[i,j] dH_re[i,j] + sum G_im[i,j] dH_im[i,j]
    // For any scalar contribution mult * (M_re * Re(z) + M_im * Im(z)) where z = x_r[ir] * conj(x_c[ic]):
    //   Re(z) = a*c + b*d,  Im(z) = b*c - a*d  (a=xr_re, b=xr_im, c=xc_re, d=xc_im)
    //   d/da = M_re*c - M_im*d
    //   d/db = M_re*d + M_im*c
    //   d/dc = M_re*a + M_im*b
    //   d/dd = M_re*b - M_im*a
    let mut g_re: Vec<Vec<DD>> = plan.supports.iter().map(|s| vec![DD::ZERO; s.len()]).collect();
    let mut g_im: Vec<Vec<DD>> = plan.supports.iter().map(|s| vec![DD::ZERO; s.len()]).collect();

    // Flag overlap term: sum_{r <= c} mult * (mf_re * Re(ov[r,c]) + mf_im * Im(ov[r,c]))
    // where mf_re = delta_{r,c} g_flag_b - g_frb_re[r,c], mf_im = -g_frb_im[r,c]
    // (Note: H_re[r,c] = H_re[c,r] and H_im[r,c] = -H_im[c,r], and G_re symmetric, G_im skew-symmetric,
    //  so (r,c) and (c,r) contribute equally -> mult = 2 for r < c, mult = 1 for r == c!)
    for r in 0..r_rank {
        for c in r..r_rank {
            let mult = if r == c { DD::ONE } else { DD::TWO };
            let mf_re = mult * ((if r == c { g_flag_b } else { DD::ZERO }) - g_frb_re[r * r_rank + c]);
            let mf_im = mult * (-g_frb_im[r * r_rank + c]);
            let sr = &plan.supports[r];
            let sc = &plan.supports[c];
            let (mut i, mut j) = (0usize, 0usize);
            while i < sr.len() && j < sc.len() {
                if sr[i] == sc[j] {
                    let (a, b) = (xh_re[r][i], xh_im[r][i]);
                    let (cc, dd) = (xh_re[c][j], xh_im[c][j]);
                    g_re[r][i] += mf_re * cc - mf_im * dd;
                    g_im[r][i] += mf_re * dd + mf_im * cc;
                    g_re[c][j] += mf_re * a + mf_im * b;
                    g_im[c][j] += mf_re * b - mf_im * a;
                    i += 1;
                    j += 1;
                } else if sr[i] < sc[j] {
                    i += 1;
                } else {
                    j += 1;
                }
            }
        }
    }

    // Channel term
    for r in 0..r_rank {
        for c in r..r_rank {
            let mf_rc_re = (if r == c { g_flag_b } else { DD::ZERO }) - g_frb_re[r * r_rank + c];
            let mf_rc_im = -g_frb_im[r * r_rank + c];
            for (d_signed, pairs) in &plan.pair_deltas[r][c] {
                let d_abs = d_signed.unsigned_abs();
                let n_m = d_cut + 1 - d_abs;
                let mult = if r == c && *d_signed == 0 { DD::ONE } else { DD::TWO };
                let mut mv_re = vec![DD::ZERO; n_m];
                let mut mv_im = vec![DD::ZERO; n_m];
                for m_lo in 0..n_m {
                    let (m1, m2) = if *d_signed >= 0 {
                        (m_lo + d_abs, m_lo)
                    } else {
                        (m_lo, m_lo + d_abs)
                    };
                    // Entry placed at row=(r,m1), col=(c,m2) in srb, and (m1,m2) in sb (when r==c)
                    let (cid_rb, lr1) = rb_comp_of[r * dim_f + m1];
                    let (_, lc2) = rb_comp_of[c * dim_f + m2];
                    let nrb = plan.comps_rb[cid_rb].len();
                    let mut vr = -grb_re[cid_rb][lr1 * nrb + lc2];
                    let mut vi = -grb_im[cid_rb][lr1 * nrb + lc2];
                    if r == c {
                        let (cid_b, l1) = b_comp_of[m1];
                        let (_, l2) = b_comp_of[m2];
                        let nb = plan.comps_b[cid_b].len();
                        vr += gb_re[cid_b][l1 * nb + l2];
                        vi += gb_im[cid_b][l1 * nb + l2];
                    }
                    if *d_signed == 0 {
                        vr -= mf_rc_re;
                        vi -= mf_rc_im;
                    }
                    mv_re[m_lo] = vr * mult;
                    mv_im[m_lo] = vi * mult;
                }
                for &(ir, ic, n_lo) in pairs {
                    let col = &chan.col_cache[&(d_abs, n_lo)];
                    let mut hr = DD::ZERO;
                    let mut hi = DD::ZERO;
                    for m_lo in 0..n_m {
                        hr += mv_re[m_lo] * col[m_lo];
                        hi += mv_im[m_lo] * col[m_lo];
                    }
                    let (a, b) = (xh_re[r][ir], xh_im[r][ir]);
                    let (cc, dd) = (xh_re[c][ic], xh_im[c][ic]);
                    g_re[r][ir] += hr * cc - hi * dd;
                    g_im[r][ir] += hr * dd + hi * cc;
                    g_re[c][ic] += hr * a + hi * b;
                    g_im[c][ic] += hr * b - hi * a;
                }
            }
        }
    }

    // Pull back global normalization
    let mut inner = DD::ZERO;
    for r in 0..r_rank {
        for i in 0..xh_re[r].len() {
            inner += xh_re[r][i] * g_re[r][i] + xh_im[r][i] * g_im[r][i];
        }
    }
    let grad_re: Vec<Vec<DD>> = (0..r_rank)
        .map(|r| {
            (0..xh_re[r].len())
                .map(|i| (g_re[r][i] - inner * xh_re[r][i]) * inv_norm)
                .collect()
        })
        .collect();
    let grad_im: Vec<Vec<DD>> = (0..r_rank)
        .map(|r| {
            (0..xh_im[r].len())
                .map(|i| (g_im[r][i] - inner * xh_im[r][i]) * inv_norm)
                .collect()
        })
        .collect();

    (ic, grad_re, grad_im)
}
