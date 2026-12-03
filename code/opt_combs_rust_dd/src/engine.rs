//! Exact 106-bit Double-Double Mod-M Fock-Comb forward & analytic gradient engine
//! for PC-248 `gaussian_limit` mode (real amplitudes, arbitrary R in 1..4, M >= 1,
//! arbitrary residue tuple including shared residues, exact truncation-erasure flag D+1).

use std::collections::HashMap;

use crate::dd::{DD, DD_HALF, DD_INV_LN2, DD_ONE, DD_TWO, DD_ZERO};
use crate::eigh::eigh_dd;

pub struct LATables {
    pub n_max: usize,
    pub d_cut: usize,
    pub l_tab: Vec<DD>, // (n_max+1) x (n_max+1), row-major L[j, n]
    pub a_tab: Vec<DD>, // (d_cut+1) x (n_max+1), row-major A[m, j]
    pub e_d: Vec<DD>,   // n_max+1, exact cancellation-free erasure probability
}

pub fn build_la_tables_dd(p: DD, n_max: usize, d_cut: usize) -> LATables {
    let three = DD::from_f64(3.0);
    let four = DD::from_f64(4.0);
    let eta = DD_ONE - (four * p) / three;
    let g = (DD_ONE + eta) / (DD_TWO * eta);
    let tau = (DD_TWO * eta * eta) / (DD_ONE + eta);

    let ln_tau = tau.ln();
    let ln_omt = (DD_ONE - tau).ln();
    let ln_g = g.ln();
    let ln_gm1 = (g - DD_ONE).ln();
    let q_prob = (g - DD_ONE) / g; // (G-1)/G

    let max_idx = n_max.max(d_cut) + 2;
    let mut log_fact = vec![DD_ZERO; max_idx + 1];
    for k in 1..=max_idx {
        log_fact[k] = log_fact[k - 1] + DD::from_f64(k as f64).ln();
    }

    let nw = n_max + 1;
    let mut l_tab = vec![DD_ZERO; nw * nw];
    for n in 0..=n_max {
        let lf_n = log_fact[n];
        for j in 0..=n {
            let log_c = lf_n - log_fact[j] - log_fact[n - j];
            let log_val = DD_HALF
                * (log_c
                    + DD::from_f64(j as f64) * ln_tau
                    + DD::from_f64((n - j) as f64) * ln_omt);
            l_tab[j * nw + n] = log_val.exp();
        }
    }

    let mut a_tab = vec![DD_ZERO; (d_cut + 1) * nw];
    for m in 0..=d_cut {
        let lf_m = log_fact[m];
        let j_max = m.min(n_max);
        let m1_lng = DD::from_f64((m + 1) as f64) * ln_g;
        for j in 0..=j_max {
            let log_c = lf_m - log_fact[j] - log_fact[m - j];
            let log_val = DD_HALF * (log_c + DD::from_f64((m - j) as f64) * ln_gm1 - m1_lng);
            a_tab[m * nw + j] = log_val.exp();
        }
    }

    // Exact cancellation-free erasure tail probability T(j) = sum_{m=D+1}^infty A(m, j)^2
    // Recurrence: A(m+1, j)^2 / A(m, j)^2 = ((m+1)/(m+1-j)) * (G-1)/G
    let mut tail_j = vec![DD_ONE; nw];
    let j_lim = n_max.min(d_cut);
    let m0 = d_cut + 1;
    let lf_m0 = log_fact[m0];
    let m01_lng = DD::from_f64((m0 + 1) as f64) * ln_g;
    for j in 0..=j_lim {
        let log_c = lf_m0 - log_fact[j] - log_fact[m0 - j];
        let log_p0 = log_c + DD::from_f64((m0 - j) as f64) * ln_gm1 - m01_lng;
        if log_p0.hi < -690.0 {
            tail_j[j] = DD_ZERO;
            continue;
        }
        let mut term = log_p0.exp();
        let mut sum = term;
        let mut m = m0;
        for _ in 0..4000 {
            m += 1;
            let ratio = (DD::from_f64(m as f64) / DD::from_f64((m - j) as f64)) * q_prob;
            term *= ratio;
            sum += term;
            if term.hi <= sum.hi * 1e-34 {
                break;
            }
        }
        tail_j[j] = sum;
    }

    let mut e_d = vec![DD_ZERO; nw];
    for n in 0..=n_max {
        let mut acc = DD_ZERO;
        for j in 0..=n {
            let ljn = l_tab[j * nw + n];
            acc += ljn.sqr() * tail_j[j];
        }
        e_d[n] = acc;
    }

    LATables {
        n_max,
        d_cut,
        l_tab,
        a_tab,
        e_d,
    }
}

fn compute_k_delta_cols_dd(
    la: &LATables,
    delta: usize,
    n2_list: &[usize],
) -> Vec<DD> {
    let d_cut = la.d_cut;
    let nw = la.n_max + 1;
    let ncols = n2_list.len();
    if ncols == 0 || delta > d_cut || delta > la.n_max {
        return vec![];
    }
    let nrows = d_cut + 1 - delta;
    let max_n2 = *n2_list.iter().max().unwrap();
    let j2_max = (d_cut - delta).min(max_n2);
    let j2_len = j2_max + 1;

    // P[m2, j2] = A[m2+delta, j2+delta] * A[m2, j2] (nonzero for j2 <= m2)
    // Q[j2, col] = L[j2+delta, n2+delta] * L[j2, n2] (nonzero for j2 <= n2)
    let mut q_mat = vec![DD_ZERO; j2_len * ncols];
    for (col, &n2) in n2_list.iter().enumerate() {
        let j_lim = j2_max.min(n2);
        let n1 = n2 + delta;
        for j2 in 0..=j_lim {
            let j1 = j2 + delta;
            q_mat[j2 * ncols + col] = la.l_tab[j1 * nw + n1] * la.l_tab[j2 * nw + n2];
        }
    }

    let mut k_mat = vec![DD_ZERO; nrows * ncols];
    let mut p_row = vec![DD_ZERO; j2_len];
    for m2 in 0..nrows {
        let m1 = m2 + delta;
        let j_lim = j2_max.min(m2);
        for j2 in 0..=j_lim {
            let j1 = j2 + delta;
            p_row[j2] = la.a_tab[m1 * nw + j1] * la.a_tab[m2 * nw + j2];
        }
        let k_row_off = m2 * ncols;
        for j2 in 0..=j_lim {
            let pv = p_row[j2];
            if pv.hi == 0.0 && pv.lo == 0.0 {
                continue;
            }
            let q_off = j2 * ncols;
            for col in 0..ncols {
                k_mat[k_row_off + col] += pv * q_mat[q_off + col];
            }
        }
    }
    k_mat
}

struct KernelTask {
    r: usize,
    c: usize,
    delta: usize,
    is_neg: bool,
    nrows: usize,
    ncols: usize,
    idx1: Vec<usize>,
    idx2: Vec<usize>,
    k_data: Vec<DD>, // nrows x ncols, row-major
}

struct ErasurePair {
    r: usize,
    c: usize,
    ir: Vec<usize>,
    ic: Vec<usize>,
    ed_vals: Vec<DD>,
}

pub struct ModMEngineDD {
    pub p: DD,
    pub d_cut: usize,
    pub m_mod: usize,
    pub r_rank: usize,
    pub residues: Vec<usize>,
    pub supports: Vec<Vec<usize>>,
    pub state_lens: Vec<usize>,
    pub d_t: Vec<usize>,
    pub offsets_q: Vec<Vec<usize>>,
    pub block_dims: Vec<usize>,
    tasks: Vec<KernelTask>,
    erasure_pairs: Vec<ErasurePair>,
}

impl ModMEngineDD {
    pub fn new(
        p: DD,
        d_cut: usize,
        m_mod: usize,
        residues: Vec<usize>,
        supports: Vec<Vec<usize>>,
        la_opt: Option<&LATables>,
    ) -> Self {
        let r_rank = residues.len();
        assert_eq!(supports.len(), r_rank);
        let state_lens: Vec<usize> = supports.iter().map(|s| s.len()).collect();
        let n_max = supports
            .iter()
            .flat_map(|s| s.iter().copied())
            .max()
            .unwrap_or(0);

        let owned_la;
        let la: &LATables = if let Some(l) = la_opt {
            if l.n_max >= n_max && l.d_cut >= d_cut {
                l
            } else {
                owned_la = build_la_tables_dd(p, n_max, d_cut);
                &owned_la
            }
        } else {
            owned_la = build_la_tables_dd(p, n_max, d_cut);
            &owned_la
        };

        let mut d_t = vec![0usize; m_mod];
        for t in 0..m_mod {
            if t <= d_cut {
                d_t[t] = (d_cut - t) / m_mod + 1;
            }
        }

        let mut offsets_q = vec![vec![0usize; r_rank]; m_mod];
        let mut block_dims = vec![0usize; m_mod];
        for q in 0..m_mod {
            let mut off = 0usize;
            for r in 0..r_rank {
                let t = (residues[r] + q) % m_mod;
                offsets_q[q][r] = off;
                off += d_t[t];
            }
            block_dims[q] = off;
        }

        // Build kernel tasks (with caching by (delta, n_min))
        let mut k_cache: HashMap<(usize, Vec<usize>), Vec<DD>> = HashMap::new();
        let mut tasks = Vec::new();
        for r in 0..r_rank {
            for c in r..r_rank {
                let mut diff_map: HashMap<isize, Vec<(usize, usize, usize)>> = HashMap::new();
                for (i, &n1) in supports[r].iter().enumerate() {
                    for (j, &n2) in supports[c].iter().enumerate() {
                        let diff = (n1 as isize) - (n2 as isize);
                        if r == c && diff < 0 {
                            continue;
                        }
                        if diff.unsigned_abs() > d_cut {
                            continue;
                        }
                        let n_min = if diff >= 0 { n2 } else { n1 };
                        diff_map.entry(diff).or_default().push((i, j, n_min));
                    }
                }
                let mut diffs: Vec<isize> = diff_map.keys().copied().collect();
                diffs.sort();
                for diff in diffs {
                    let entries = &diff_map[&diff];
                    let is_neg = diff < 0;
                    let delta = diff.unsigned_abs();
                    let idx1: Vec<usize> = entries.iter().map(|e| e.0).collect();
                    let idx2: Vec<usize> = entries.iter().map(|e| e.1).collect();
                    let n_min: Vec<usize> = entries.iter().map(|e| e.2).collect();
                    let nrows = d_cut + 1 - delta;
                    let ncols = n_min.len();
                    let key = (delta, n_min.clone());
                    let k_data = k_cache
                        .entry(key)
                        .or_insert_with(|| compute_k_delta_cols_dd(la, delta, &n_min))
                        .clone();
                    tasks.push(KernelTask {
                        r,
                        c,
                        delta,
                        is_neg,
                        nrows,
                        ncols,
                        idx1,
                        idx2,
                        k_data,
                    });
                }
            }
        }

        // Erasure pairs (r <= c with same residue)
        let mut erasure_pairs = Vec::new();
        for r in 0..r_rank {
            for c in r..r_rank {
                if residues[r] == residues[c] {
                    let mut map_c = HashMap::new();
                    for (j, &n) in supports[c].iter().enumerate() {
                        map_c.insert(n, j);
                    }
                    let mut ir = Vec::new();
                    let mut ic = Vec::new();
                    let mut ed_vals = Vec::new();
                    for (i, &n) in supports[r].iter().enumerate() {
                        if let Some(&j) = map_c.get(&n) {
                            ir.push(i);
                            ic.push(j);
                            ed_vals.push(la.e_d[n]);
                        }
                    }
                    if !ir.is_empty() {
                        erasure_pairs.push(ErasurePair { r, c, ir, ic, ed_vals });
                    }
                }
            }
        }

        Self {
            p,
            d_cut,
            m_mod,
            r_rank,
            residues,
            supports,
            state_lens,
            d_t,
            offsets_q,
            block_dims,
            tasks,
            erasure_pairs,
        }
    }

    /// Evaluate exact I_c in DD (and optionally exact analytic gradients wrt normalized a_list & weights).
    pub fn eval_and_grad(
        &self,
        a_list: &[Vec<DD>],
        weights: &[DD],
        need_grad: bool,
    ) -> (DD, Vec<Vec<DD>>, Vec<DD>) {
        let sqrt_w: Vec<DD> = weights.iter().map(|w| w.sqrt()).collect();
        let a_tilde: Vec<Vec<DD>> = (0..self.r_rank)
            .map(|r| a_list[r].iter().map(|&v| v * sqrt_w[r]).collect())
            .collect();

        // 1. Assemble M syndrome blocks of sigma_RB
        let mut sigma_rb: Vec<Vec<DD>> = (0..self.m_mod)
            .map(|q| vec![DD_ZERO; self.block_dims[q] * self.block_dims[q]])
            .collect();

        for task in &self.tasks {
            let s_r = self.residues[task.r];
            let at_r = &a_tilde[task.r];
            let at_c = &a_tilde[task.c];
            let mut x = vec![DD_ZERO; task.ncols];
            for j in 0..task.ncols {
                x[j] = at_r[task.idx1[j]] * at_c[task.idx2[j]];
            }
            for i in 0..task.nrows {
                let mut acc = DD_ZERO;
                let row_off = i * task.ncols;
                for j in 0..task.ncols {
                    acc += task.k_data[row_off + j] * x[j];
                }
                let (m1, m2) = if !task.is_neg {
                    (i + task.delta, i)
                } else {
                    (i, i + task.delta)
                };
                let q = (m1 + self.m_mod - (s_r % self.m_mod)) % self.m_mod;
                let dim_q = self.block_dims[q];
                let row = self.offsets_q[q][task.r] + (m1 / self.m_mod);
                let col = self.offsets_q[q][task.c] + (m2 / self.m_mod);
                sigma_rb[q][row * dim_q + col] = acc;
                if task.r != task.c || task.delta != 0 {
                    sigma_rb[q][col * dim_q + row] = acc;
                }
            }
        }

        // 2. Assemble M output blocks of sigma_B
        let mut sigma_b: Vec<Vec<DD>> = (0..self.m_mod)
            .map(|t| vec![DD_ZERO; self.d_t[t] * self.d_t[t]])
            .collect();
        for t in 0..self.m_mod {
            let dt = self.d_t[t];
            if dt == 0 {
                continue;
            }
            for r in 0..self.r_rank {
                let q = (t + self.m_mod - (self.residues[r] % self.m_mod)) % self.m_mod;
                let dim_q = self.block_dims[q];
                let off = self.offsets_q[q][r];
                for i in 0..dt {
                    let dst_row = i * dt;
                    let src_row = (off + i) * dim_q + off;
                    for j in 0..dt {
                        sigma_b[t][dst_row + j] += sigma_rb[q][src_row + j];
                    }
                }
            }
        }

        // 3. Erasure blocks
        let mut sigma_rb_er = vec![DD_ZERO; self.r_rank * self.r_rank];
        for ep in &self.erasure_pairs {
            let mut val = DD_ZERO;
            let at_r = &a_tilde[ep.r];
            let at_c = &a_tilde[ep.c];
            for k in 0..ep.ir.len() {
                val += at_r[ep.ir[k]] * at_c[ep.ic[k]] * ep.ed_vals[k];
            }
            sigma_rb_er[ep.r * self.r_rank + ep.c] = val;
            if ep.r != ep.c {
                sigma_rb_er[ep.c * self.r_rank + ep.r] = val;
            }
        }
        let mut sigma_b_er = DD_ZERO;
        for r in 0..self.r_rank {
            sigma_b_er += sigma_rb_er[r * self.r_rank + r];
        }

        // 4. Entropies and spectral derivatives
        let eps_eig = 1e-290_f64;
        let mut s_b_tot = DD_ZERO;
        let mut g_b_blocks: Vec<Vec<DD>> = Vec::with_capacity(self.m_mod);

        for t in 0..self.m_mod {
            let dt = self.d_t[t];
            if dt == 0 {
                g_b_blocks.push(vec![]);
                continue;
            }
            let (ev, z) = eigh_dd(dt, &sigma_b[t], need_grad);
            let mut s_t = DD_ZERO;
            let mut fp = if need_grad { vec![DD_ZERO; dt] } else { vec![] };
            for i in 0..dt {
                if ev[i].hi > eps_eig {
                    let ln_v = ev[i].ln();
                    s_t -= ev[i] * ln_v * DD_INV_LN2;
                    if need_grad {
                        fp[i] = -(ln_v + DD_ONE) * DD_INV_LN2;
                    }
                }
            }
            s_b_tot += s_t;
            if need_grad {
                g_b_blocks.push(reconstruct_sym_dd(dt, &z, &fp));
            }
        }

        let g_b_er = if sigma_b_er.hi > eps_eig {
            let ln_v = sigma_b_er.ln();
            s_b_tot -= sigma_b_er * ln_v * DD_INV_LN2;
            -(ln_v + DD_ONE) * DD_INV_LN2
        } else {
            DD_ZERO
        };

        let mut s_rb_tot = DD_ZERO;
        let mut g_rb_blocks: Vec<Vec<DD>> = Vec::with_capacity(self.m_mod);
        for q in 0..self.m_mod {
            let dq = self.block_dims[q];
            if dq == 0 {
                g_rb_blocks.push(vec![]);
                continue;
            }
            let (ev, z) = eigh_dd(dq, &sigma_rb[q], need_grad);
            let mut s_q = DD_ZERO;
            let mut fp = if need_grad { vec![DD_ZERO; dq] } else { vec![] };
            for i in 0..dq {
                if ev[i].hi > eps_eig {
                    let ln_v = ev[i].ln();
                    s_q -= ev[i] * ln_v * DD_INV_LN2;
                    if need_grad {
                        fp[i] = -(ln_v + DD_ONE) * DD_INV_LN2;
                    }
                }
            }
            s_rb_tot += s_q;
            if need_grad {
                g_rb_blocks.push(reconstruct_sym_dd(dq, &z, &fp));
            }
        }

        let (ev_er, z_er) = eigh_dd(self.r_rank, &sigma_rb_er, need_grad);
        let mut fp_er = if need_grad { vec![DD_ZERO; self.r_rank] } else { vec![] };
        for i in 0..self.r_rank {
            if ev_er[i].hi > eps_eig {
                let ln_v = ev_er[i].ln();
                s_rb_tot -= ev_er[i] * ln_v * DD_INV_LN2;
                if need_grad {
                    fp_er[i] = -(ln_v + DD_ONE) * DD_INV_LN2;
                }
            }
        }

        let ic = s_b_tot - s_rb_tot;
        if !need_grad {
            return (ic, vec![], vec![]);
        }

        let g_rb_er = reconstruct_sym_dd(self.r_rank, &z_er, &fp_er);

        // 5. Assemble H_blocks = delta_{r,c} G_B - G_RB
        let mut h_blocks: Vec<Vec<DD>> = Vec::with_capacity(self.m_mod);
        for q in 0..self.m_mod {
            let dq = self.block_dims[q];
            let mut hq: Vec<DD> = g_rb_blocks[q].iter().map(|&v| -v).collect();
            for r in 0..self.r_rank {
                let t = (self.residues[r] + q) % self.m_mod;
                let dt = self.d_t[t];
                if dt == 0 {
                    continue;
                }
                let off = self.offsets_q[q][r];
                let gb = &g_b_blocks[t];
                for i in 0..dt {
                    let dst_row = (off + i) * dq + off;
                    let src_row = i * dt;
                    for j in 0..dt {
                        hq[dst_row + j] += gb[src_row + j];
                    }
                }
            }
            h_blocks.push(hq);
        }

        let mut h_er: Vec<DD> = g_rb_er.iter().map(|&v| -v).collect();
        for r in 0..self.r_rank {
            h_er[r * self.r_rank + r] += g_b_er;
        }

        // 6. Pull back H_blocks through K^T -> W[(r, c)]
        let mut w_mats: Vec<Vec<DD>> = Vec::with_capacity(self.r_rank * self.r_rank);
        for r in 0..self.r_rank {
            for c in 0..self.r_rank {
                w_mats.push(vec![DD_ZERO; self.state_lens[r] * self.state_lens[c]]);
            }
        }

        for task in &self.tasks {
            let s_r = self.residues[task.r];
            let mut h_vec = vec![DD_ZERO; task.nrows];
            for i in 0..task.nrows {
                let (m1, m2) = if !task.is_neg {
                    (i + task.delta, i)
                } else {
                    (i, i + task.delta)
                };
                let q = (m1 + self.m_mod - (s_r % self.m_mod)) % self.m_mod;
                let dim_q = self.block_dims[q];
                let row = self.offsets_q[q][task.r] + (m1 / self.m_mod);
                let col = self.offsets_q[q][task.c] + (m2 / self.m_mod);
                h_vec[i] = h_blocks[q][row * dim_q + col];
            }

            let mut w_vec = vec![DD_ZERO; task.ncols];
            for i in 0..task.nrows {
                let hv = h_vec[i];
                if hv.hi == 0.0 && hv.lo == 0.0 {
                    continue;
                }
                let row_off = i * task.ncols;
                for j in 0..task.ncols {
                    w_vec[j] += task.k_data[row_off + j] * hv;
                }
            }

            let len_r = self.state_lens[task.r];
            let len_c = self.state_lens[task.c];
            if task.r == task.c {
                let w_rr = &mut w_mats[task.r * self.r_rank + task.r];
                for j in 0..task.ncols {
                    let u = task.idx1[j];
                    let v = task.idx2[j];
                    let val = w_vec[j];
                    w_rr[u * len_c + v] = val;
                    if task.delta != 0 {
                        w_rr[v * len_c + u] = val;
                    }
                }
            } else {
                let idx_rc = task.r * self.r_rank + task.c;
                let idx_cr = task.c * self.r_rank + task.r;
                for j in 0..task.ncols {
                    let u = task.idx1[j];
                    let v = task.idx2[j];
                    let val = w_vec[j];
                    w_mats[idx_rc][u * len_c + v] = val;
                    w_mats[idx_cr][v * len_r + u] = val;
                }
            }
        }

        // Add erasure contribution e_D(n) * H_er[r, c]
        for ep in &self.erasure_pairs {
            let h_val = h_er[ep.r * self.r_rank + ep.c];
            let len_r = self.state_lens[ep.r];
            let len_c = self.state_lens[ep.c];
            let idx_rc = ep.r * self.r_rank + ep.c;
            for k in 0..ep.ir.len() {
                w_mats[idx_rc][ep.ir[k] * len_c + ep.ic[k]] += h_val * ep.ed_vals[k];
            }
            if ep.r != ep.c {
                let idx_cr = ep.c * self.r_rank + ep.r;
                for k in 0..ep.ir.len() {
                    w_mats[idx_cr][ep.ic[k] * len_r + ep.ir[k]] += h_val * ep.ed_vals[k];
                }
            }
        }

        // 7. g_tilde[r] = 2 * sum_c W[r, c] @ a_tilde[c]
        let mut grad_a = Vec::with_capacity(self.r_rank);
        let mut grad_w = vec![DD_ZERO; self.r_rank];
        for r in 0..self.r_rank {
            let len_r = self.state_lens[r];
            let mut g_tilde = vec![DD_ZERO; len_r];
            for c in 0..self.r_rank {
                let len_c = self.state_lens[c];
                let w_rc = &w_mats[r * self.r_rank + c];
                let at_c = &a_tilde[c];
                for i in 0..len_r {
                    let mut acc = DD_ZERO;
                    let off = i * len_c;
                    for j in 0..len_c {
                        acc += w_rc[off + j] * at_c[j];
                    }
                    g_tilde[i] += acc;
                }
            }
            for i in 0..len_r {
                g_tilde[i] *= DD_TWO;
            }
            let ga_r: Vec<DD> = g_tilde.iter().map(|&v| v * sqrt_w[r]).collect();
            let mut dot_ag = DD_ZERO;
            for i in 0..len_r {
                dot_ag += a_list[r][i] * g_tilde[i];
            }
            grad_w[r] = dot_ag / (DD_TWO * sqrt_w[r]);
            grad_a.push(ga_r);
        }

        (ic, grad_a, grad_w)
    }
}

/// Compute symmetric matrix G = Z @ diag(fp) @ Z^T where column j of Z is z[i*n + j].
fn reconstruct_sym_dd(n: usize, z: &[DD], fp: &[DD]) -> Vec<DD> {
    let mut zf = vec![DD_ZERO; n * n];
    for i in 0..n {
        let off = i * n;
        for j in 0..n {
            zf[off + j] = z[off + j] * fp[j];
        }
    }
    let mut g = vec![DD_ZERO; n * n];
    for i in 0..n {
        let off_i = i * n;
        for k in i..n {
            let off_k = k * n;
            let mut acc = DD_ZERO;
            for j in 0..n {
                acc += zf[off_i + j] * z[off_k + j];
            }
            g[off_i + k] = acc;
            if k != i {
                g[off_k + i] = acc;
            }
        }
    }
    g
}
