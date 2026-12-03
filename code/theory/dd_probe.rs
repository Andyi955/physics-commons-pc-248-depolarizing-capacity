// Zero-dependency Double-Double (106-bit / ~31.9-digit) exact evaluator,
// analytic gradient, and L-BFGS optimizer for PC-248 gaussian_limit mod-M combs.
//
// Compile: rustc --edition 2021 -O -C target-cpu=native dd_probe.rs -o dd_probe.exe

use std::env;
use std::fs;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

// ======================== Double-Double (DD) Arithmetic ========================

#[derive(Clone, Copy, Debug, Default)]
struct DD {
    hi: f64,
    lo: f64,
}

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    (s, err)
}

#[inline(always)]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let err = b - (s - a);
    (s, err)
}

#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let err = a.mul_add(b, -p);
    (p, err)
}

impl DD {
    const ZERO: DD = DD { hi: 0.0, lo: 0.0 };
    const ONE: DD = DD { hi: 1.0, lo: 0.0 };
    // ln(2) to 34 digits: 0.6931471805599453094172321214581766
    const LN2: DD = DD {
        hi: 6.93147180559945309417e-1,
        lo: 2.31904681384629955842e-17,
    };
    // 1 / ln(2) = 1.4426950408889634073599246810018921
    const INV_LN2: DD = DD {
        hi: 1.44269504088896340736e0,
        lo: 2.03552737409310332625e-17,
    };

    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        DD { hi: x, lo: 0.0 }
    }

    #[inline(always)]
    fn from_i64(x: i64) -> Self {
        let hi = x as f64;
        let lo = (x - (hi as i64)) as f64;
        DD { hi, lo }
    }

    #[inline(always)]
    fn from_ratio(num: i128, den: i128) -> Self {
        // Exact conversion of up to ~106-bit integers to DD
        fn i128_to_dd(v: i128) -> DD {
            let neg = v < 0;
            let a = v.unsigned_abs();
            let hi_part = (a >> 52) as u128;
            let lo_part = (a & ((1u128 << 52) - 1)) as f64;
            let scale = DD::from_f64((1u64 << 52) as f64);
            let res = if hi_part == 0 {
                DD::from_f64(lo_part)
            } else {
                let mid_part = (hi_part & ((1u128 << 52) - 1)) as f64;
                let top_part = (hi_part >> 52) as f64;
                let mut r = DD::from_f64(top_part).mul(scale).add(DD::from_f64(mid_part));
                r = r.mul(scale).add(DD::from_f64(lo_part));
                r
            };
            if neg { res.neg() } else { res }
        }
        i128_to_dd(num).div(i128_to_dd(den))
    }

    #[inline(always)]
    fn neg(self) -> Self {
        DD { hi: -self.hi, lo: -self.lo }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            self.neg()
        } else {
            self
        }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let (s1, s2) = two_sum(self.hi, rhs.hi);
        let (t1, t2) = two_sum(self.lo, rhs.lo);
        let (c, e) = quick_two_sum(s1, s2 + t1);
        let (hi, lo) = quick_two_sum(c, e + t2);
        DD { hi, lo }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let (p1, p2) = two_prod(self.hi, rhs.hi);
        let p2 = p2 + (self.hi * rhs.lo + self.lo * rhs.hi);
        let (hi, lo) = quick_two_sum(p1, p2);
        DD { hi, lo }
    }

    #[inline(always)]
    fn mul_f64(self, b: f64) -> Self {
        let (p1, p2) = two_prod(self.hi, b);
        let p2 = p2 + self.lo * b;
        let (hi, lo) = quick_two_sum(p1, p2);
        DD { hi, lo }
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let q1 = self.hi / rhs.hi;
        let r = self.sub(rhs.mul_f64(q1));
        let q2 = r.hi / rhs.hi;
        let r2 = r.sub(rhs.mul_f64(q2));
        let q3 = r2.hi / rhs.hi;
        let (s, e) = quick_two_sum(q1, q2);
        let (hi, lo) = quick_two_sum(s, e + q3);
        DD { hi, lo }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        if self.hi <= 0.0 {
            return DD::ZERO;
        }
        let x0 = DD::from_f64(self.hi.sqrt());
        // One Newton step from 53 bits -> 106 bits
        x0.add(self.div(x0)).mul_f64(0.5)
    }

    fn exp(self) -> Self {
        if self.hi < -708.0 {
            return DD::ZERO;
        }
        if self.hi > 709.0 {
            return DD::from_f64(f64::INFINITY);
        }
        let k = (self.hi * 1.4426950408889634).round();
        let ki = k as i32;
        let r = self.sub(DD::LN2.mul_f64(k));
        // Taylor sum for exp(r), |r| <= 0.35 -> 24 terms < 1e-35
        let mut term = DD::ONE;
        let mut sum = DD::ONE;
        for n in 1..=26 {
            term = term.mul(r).div(DD::from_f64(n as f64));
            sum = sum.add(term);
            if term.hi.abs() < 1e-34 {
                break;
            }
        }
        // Scale by 2^ki
        let sc = (ki as f64).exp2();
        DD { hi: sum.hi * sc, lo: sum.lo * sc }
    }

    fn ln(self) -> Self {
        if self.hi <= 0.0 {
            return DD::from_f64(f64::NEG_INFINITY);
        }
        // Extract exponent via frexp-like decomposition so exp(-y) never overflows
        let y0 = DD::from_f64(self.hi.ln());
        // 2 Newton steps: y <- y + (x * exp(-y) - 1)
        let e1 = y0.neg().exp();
        let y1 = y0.add(self.mul(e1).sub(DD::ONE));
        let e2 = y1.neg().exp();
        y1.add(self.mul(e2).sub(DD::ONE))
    }

    #[inline(always)]
    fn log2(self) -> Self {
        self.ln().mul(DD::INV_LN2)
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> bool {
        self.hi > rhs.hi || (self.hi == rhs.hi && self.lo > rhs.lo)
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> bool {
        self.hi < rhs.hi || (self.hi == rhs.hi && self.lo < rhs.lo)
    }

    fn format_sci(self, digits: usize) -> String {
        // Print accurate high-precision decimal representation (up to ~28 digits)
        if self.hi == 0.0 && self.lo == 0.0 {
            return "+0.0e+00".to_string();
        }
        let neg = self.hi < 0.0;
        let mut v = self.abs();
        let exp10 = v.hi.log10().floor() as i32;
        // Scale v by 10^(-exp10) using DD pow10
        let ten = DD::from_f64(10.0);
        let mut p10 = DD::ONE;
        let mut base = ten;
        let mut e = exp10.unsigned_abs();
        while e > 0 {
            if e & 1 == 1 {
                p10 = p10.mul(base);
            }
            base = base.mul(base);
            e >>= 1;
        }
        v = if exp10 >= 0 { v.div(p10) } else { v.mul(p10) };
        let mut exp_adj = exp10;
        while v.hi >= 10.0 {
            v = v.div(ten);
            exp_adj += 1;
        }
        while v.hi < 1.0 {
            v = v.mul(ten);
            exp_adj -= 1;
        }
        let mut out = String::new();
        out.push(if neg { '-' } else { '+' });
        let d0 = v.hi.floor().clamp(0.0, 9.0) as u8;
        out.push((b'0' + d0) as char);
        out.push('.');
        v = v.sub(DD::from_f64(d0 as f64)).mul(ten);
        for _ in 1..digits {
            let mut d = v.hi.floor() as i32;
            if d < 0 { d = 0; }
            if d > 9 { d = 9; }
            out.push((b'0' + (d as u8)) as char);
            v = v.sub(DD::from_f64(d as f64)).mul(ten);
        }
        out.push_str(&format!("e{:+03}", exp_adj));
        out
    }
}

// ======================== Symmetric Eigen-decomposition (DD) ========================
// EISPACK tred2 + tql2 translated faithfully to DD (31-digit symmetric eigh).

fn eigh_dd(n: usize, mat: &[DD]) -> (Vec<DD>, Vec<DD>) {
    // Returns (evals[n], evecs[n*n]) where column j of evecs (evecs[i*n + j]) is eigenvector j.
    let mut z = mat.to_vec();
    let mut d = vec![DD::ZERO; n];
    let mut e = vec![DD::ZERO; n];

    if n == 0 {
        return (d, z);
    }
    if n == 1 {
        d[0] = z[0];
        z[0] = DD::ONE;
        return (d, z);
    }

    // 1. Householder tridiagonalization (tred2)
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = DD::ZERO;
        let mut scale = DD::ZERO;
        if l > 0 {
            for k in 0..=l {
                scale = scale.add(z[i * n + k].abs());
            }
            if scale.hi == 0.0 && scale.lo == 0.0 {
                e[i] = z[i * n + l];
            } else {
                for k in 0..=l {
                    z[i * n + k] = z[i * n + k].div(scale);
                    h = h.add(z[i * n + k].mul(z[i * n + k]));
                }
                let f = z[i * n + l];
                let g = if f.hi >= 0.0 { h.sqrt().neg() } else { h.sqrt() };
                e[i] = scale.mul(g);
                h = h.sub(f.mul(g));
                z[i * n + l] = f.sub(g);
                let mut f_acc = DD::ZERO;
                for j in 0..=l {
                    z[j * n + i] = z[i * n + j].div(h);
                    let mut g_acc = DD::ZERO;
                    for k in 0..=j {
                        g_acc = g_acc.add(z[j * n + k].mul(z[i * n + k]));
                    }
                    for k in (j + 1)..=l {
                        g_acc = g_acc.add(z[k * n + j].mul(z[i * n + k]));
                    }
                    e[j] = g_acc.div(h);
                    f_acc = f_acc.add(e[j].mul(z[i * n + j]));
                }
                let hh = f_acc.div(h.add(h));
                for j in 0..=l {
                    let f_j = z[i * n + j];
                    let g_j = e[j].sub(hh.mul(f_j));
                    e[j] = g_j;
                    for k in 0..=j {
                        z[j * n + k] = z[j * n + k]
                            .sub(f_j.mul(e[k]))
                            .sub(g_j.mul(z[i * n + k]));
                    }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }
    d[0] = DD::ZERO;
    e[0] = DD::ZERO;

    // Accumulate transformations
    for i in 0..n {
        if i > 0 && (d[i].hi != 0.0 || d[i].lo != 0.0) {
            for j in 0..i {
                let mut g = DD::ZERO;
                for k in 0..i {
                    g = g.add(z[i * n + k].mul(z[k * n + j]));
                }
                for k in 0..i {
                    z[k * n + j] = z[k * n + j].sub(g.mul(z[k * n + i]));
                }
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = DD::ONE;
        for j in 0..i {
            z[j * n + i] = DD::ZERO;
            z[i * n + j] = DD::ZERO;
        }
    }

    // 2. Implicit QL with shifts (tql2)
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = DD::ZERO;

    let eps_dd = DD::from_f64(1e-31);
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd_sum = d[m].abs().add(d[m + 1].abs());
                if e[m].abs().lt(eps_dd.mul(dd_sum)) || (e[m].hi == 0.0 && e[m].lo == 0.0) {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 120 {
                break;
            }
            let mut g = d[l + 1].sub(d[l]).div(e[l].mul_f64(2.0));
            let r = hypot_dd(g, DD::ONE);
            let r_signed = if g.hi >= 0.0 { r } else { r.neg() };
            g = d[m].sub(d[l]).add(e[l].div(g.add(r_signed)));
            let mut s = DD::ONE;
            let mut c = DD::ONE;
            let mut p = DD::ZERO;
            for i in (l..m).rev() {
                let f = s.mul(e[i]);
                let b = c.mul(e[i]);
                let r2 = hypot_dd(f, g);
                e[i + 1] = r2;
                if r2.hi == 0.0 && r2.lo == 0.0 {
                    d[i + 1] = d[i + 1].sub(p);
                    e[m] = DD::ZERO;
                    break;
                }
                s = f.div(r2);
                c = g.div(r2);
                g = d[i + 1].sub(p);
                let r3 = d[i].sub(g).mul(s).add(c.mul(b).mul_f64(2.0));
                p = s.mul(r3);
                d[i + 1] = g.add(p);
                g = c.mul(r3).sub(b);
                for k in 0..n {
                    let f_k = z[k * n + (i + 1)];
                    let z_ki = z[k * n + i];
                    z[k * n + (i + 1)] = s.mul(z_ki).add(c.mul(f_k));
                    z[k * n + i] = c.mul(z_ki).sub(s.mul(f_k));
                }
            }
            if iter > 0 {
                d[l] = d[l].sub(p);
                e[l] = g;
                e[m] = DD::ZERO;
            }
        }
    }

    (d, z)
}

#[inline(always)]
fn hypot_dd(a: DD, b: DD) -> DD {
    let aa = a.abs();
    let bb = b.abs();
    if aa.gt(bb) {
        if aa.hi == 0.0 && aa.lo == 0.0 {
            return DD::ZERO;
        }
        let r = bb.div(aa);
        aa.mul(DD::ONE.add(r.mul(r)).sqrt())
    } else {
        if bb.hi == 0.0 && bb.lo == 0.0 {
            return DD::ZERO;
        }
        let r = aa.div(bb);
        bb.mul(DD::ONE.add(r.mul(r)).sqrt())
    }
}

// ======================== Channel & Mod-M Comb Engine ========================

struct ChannelDD {
    p: DD,
    eta: DD,
    tau: DD,
    g_amp: DD,
    k_max: usize,
    d_cut: usize,
    log_fact: Vec<DD>,
    log_tau: DD,
    log_omt: DD,
    log_g: DD,
    log_gm1: DD,
}

impl ChannelDD {
    fn new_from_eta(eta: DD, k_max: usize, d_cut: usize) -> Self {
        let p = DD::ONE.sub(eta).mul_f64(0.75);
        let g_amp = DD::ONE.add(eta).div(eta.mul_f64(2.0));
        let tau = eta.mul(eta).mul_f64(2.0).div(DD::ONE.add(eta));
        let max_n = k_max.max(d_cut) + 4;
        let mut log_fact = vec![DD::ZERO; max_n + 1];
        for i in 1..=max_n {
            log_fact[i] = log_fact[i - 1].add(DD::from_f64(i as f64).ln());
        }
        let log_tau = tau.ln();
        let log_omt = DD::ONE.sub(tau).ln();
        let log_g = g_amp.ln();
        let log_gm1 = g_amp.sub(DD::ONE).ln();
        ChannelDD {
            p,
            eta,
            tau,
            g_amp,
            k_max,
            d_cut,
            log_fact,
            log_tau,
            log_omt,
            log_g,
            log_gm1,
        }
    }

    fn new_from_p(p: DD, k_max: usize, d_cut: usize) -> Self {
        let eta = DD::ONE.sub(p.mul_f64(4.0).div(DD::from_f64(3.0)));
        Self::new_from_eta(eta, k_max, d_cut)
    }

    #[inline(always)]
    fn log_comb(&self, n: usize, k: usize) -> DD {
        self.log_fact[n].sub(self.log_fact[k]).sub(self.log_fact[n - k])
    }

    fn kernel_slice(&self, delta: usize, n2_cols: &[usize]) -> Vec<DD> {
        // Returns row-major matrix of shape (m_len, n2_cols.len()) where m_len = d_cut + 1 - delta
        // Entry (m2, j) = K(m2 + delta, m2; n2_cols[j] + delta, n2_cols[j])
        // Uses active-band pruning at exp(-95) ~ 5.5e-42 (10 orders below DD eps 5e-32) for ~8x speedup!
        let m_len = self.d_cut + 1 - delta;
        let n_cols = n2_cols.len();
        if m_len == 0 || n_cols == 0 {
            return vec![];
        }
        let u_max = *n2_cols.iter().max().unwrap();
        let u_len = u_max + 1;

        // Build L_mat column-major: l_cols[j][u2] with active range [l_lo[j]..=l_hi[j]]
        let mut l_cols: Vec<Vec<DD>> = Vec::with_capacity(n_cols);
        let mut l_lo: Vec<usize> = vec![u_len; n_cols];
        let mut l_hi: Vec<usize> = vec![0; n_cols];
        let cutoff_log = -95.0f64;
        for (j, &n2) in n2_cols.iter().enumerate() {
            let mut col = vec![DD::ZERO; n2 + 1];
            let mut lo = n2 + 1;
            let mut hi = 0usize;
            for u2 in 0..=n2 {
                let l_idx = n2 - u2;
                let lc = self.log_comb(n2 + delta, l_idx).add(self.log_comb(n2, l_idx)).mul_f64(0.5);
                let term = lc
                    .add(self.log_tau.mul_f64((u2 as f64) + 0.5 * (delta as f64)))
                    .add(self.log_omt.mul_f64(l_idx as f64));
                if term.hi > cutoff_log {
                    col[u2] = term.exp();
                    if u2 < lo { lo = u2; }
                    if u2 > hi { hi = u2; }
                }
            }
            l_lo[j] = lo;
            l_hi[j] = hi;
            l_cols.push(col);
        }

        // Build A_mat[m2, u2] with active range [a_lo..=a_hi] and multiply on the fly
        let mut out = vec![DD::ZERO; m_len * n_cols];
        let mut a_row = vec![DD::ZERO; u_len];
        for m2 in 0..m_len {
            let u_hi_max = m2.min(u_max);
            let mut a_lo = u_hi_max + 1;
            let mut a_hi = 0usize;
            for u2 in 0..=u_hi_max {
                let k_idx = m2 - u2;
                let lc = self.log_comb(m2 + delta, k_idx).add(self.log_comb(m2, k_idx)).mul_f64(0.5);
                let term = lc
                    .add(self.log_gm1.mul_f64(k_idx as f64))
                    .sub(self.log_g.mul_f64((m2 as f64) + 0.5 * (delta as f64) + 1.0));
                if term.hi > cutoff_log {
                    a_row[u2] = term.exp();
                    if u2 < a_lo { a_lo = u2; }
                    if u2 > a_hi { a_hi = u2; }
                } else {
                    a_row[u2] = DD::ZERO;
                }
            }
            if a_lo > a_hi {
                continue;
            }
            let row_off = m2 * n_cols;
            for j in 0..n_cols {
                if l_lo[j] > l_hi[j] {
                    continue;
                }
                let u_start = a_lo.max(l_lo[j]);
                let u_end = a_hi.min(l_hi[j]);
                if u_start <= u_end {
                    let l_col = &l_cols[j];
                    let mut acc = DD::ZERO;
                    for u2 in u_start..=u_end {
                        acc = acc.add(a_row[u2].mul(l_col[u2]));
                    }
                    out[row_off + j] = acc;
                }
            }
        }
        out
    }
}

struct SynMap {
    s: usize,
    m_vals: Vec<usize>,
    i_pos: Vec<usize>,
    j_pos: Vec<usize>,
}

struct DiagEntry {
    sgn: i32,
    delta: usize,
    a_idx: Vec<usize>,
    b_idx: Vec<usize>,
    ker: Vec<DD>, // shape (d_cut + 1 - delta, a_idx.len())
    m_len: usize,
    s_maps: Vec<SynMap>,
}

struct CombModelDD {
    m_mod: usize,
    res: [usize; 2],
    d_cut: usize,
    in_idx: [Vec<usize>; 2],
    out_idx: Vec<Vec<usize>>,
    // Pair tables for (0,0), (0,1), (1,1)
    tables: [Vec<DiagEntry>; 3],
}

impl CombModelDD {
    fn new(ch: &ChannelDD, m_mod: usize, res: [usize; 2], s0_idx: Vec<usize>, s1_idx: Vec<usize>) -> Self {
        let in_idx = [s0_idx, s1_idx];
        let mut out_idx = Vec::with_capacity(m_mod);
        for q in 0..m_mod {
            let mut v = Vec::new();
            let mut m = q;
            while m <= ch.d_cut {
                v.push(m);
                m += m_mod;
            }
            out_idx.push(v);
        }

        let pairs = [(0usize, 0usize), (0, 1), (1, 1)];
        let mut tables_vec: Vec<Vec<DiagEntry>> = Vec::with_capacity(3);
        for &(r, c) in &pairs {
            let mut entries = Vec::new();
            let res_diff = (m_mod + res[r] - res[c]) % m_mod;
            // Collect all distinct deltas >= 0 that occur in (in_idx[r] - in_idx[c])
            // Map delta -> list of (a, b)
            let max_d = ch.k_max.min(ch.d_cut);
            // Positive & zero deltas: n1 - n2 = delta >= 0
            let mut d = res_diff;
            while d <= max_d {
                let mut a_idx = Vec::new();
                let mut b_idx = Vec::new();
                let mut n2_vals = Vec::new();
                for (b, &n2) in in_idx[c].iter().enumerate() {
                    let target = n2 + d;
                    if let Ok(a) = in_idx[r].binary_search(&target) {
                        a_idx.push(a);
                        b_idx.push(b);
                        n2_vals.push(n2);
                    }
                }
                if !a_idx.is_empty() {
                    let ker = ch.kernel_slice(d, &n2_vals);
                    let m_len = ch.d_cut + 1 - d;
                    let mut s_maps = Vec::new();
                    for s in 0..m_mod {
                        let q_r = (s + res[r]) % m_mod;
                        let q_c = (s + res[c]) % m_mod;
                        let mut m_vals = Vec::new();
                        let mut i_pos = Vec::new();
                        let mut j_pos = Vec::new();
                        for &m2 in &out_idx[q_c] {
                            if m2 <= ch.d_cut - d {
                                m_vals.push(m2);
                                i_pos.push((m2 + d - q_r) / m_mod);
                                j_pos.push((m2 - q_c) / m_mod);
                            }
                        }
                        if !m_vals.is_empty() {
                            s_maps.push(SynMap { s, m_vals, i_pos, j_pos });
                        }
                    }
                    entries.push(DiagEntry { sgn: 1, delta: d, a_idx, b_idx, ker, m_len, s_maps });
                }
                d += m_mod;
            }
            // Negative deltas for r != c: n2 - n1 = dp > 0
            if r != c {
                let mut dp = (m_mod - res_diff) % m_mod;
                if dp == 0 {
                    dp = m_mod;
                }
                while dp <= max_d {
                    let mut a_idx = Vec::new();
                    let mut b_idx = Vec::new();
                    let mut n1_vals = Vec::new();
                    for (a, &n1) in in_idx[r].iter().enumerate() {
                        let target = n1 + dp;
                        if let Ok(b) = in_idx[c].binary_search(&target) {
                            a_idx.push(a);
                            b_idx.push(b);
                            n1_vals.push(n1);
                        }
                    }
                    if !a_idx.is_empty() {
                        let ker = ch.kernel_slice(dp, &n1_vals);
                        let m_len = ch.d_cut + 1 - dp;
                        let mut s_maps = Vec::new();
                        for s in 0..m_mod {
                            let q_r = (s + res[r]) % m_mod;
                            let q_c = (s + res[c]) % m_mod;
                            let mut m_vals = Vec::new();
                            let mut i_pos = Vec::new();
                            let mut j_pos = Vec::new();
                            for &m1 in &out_idx[q_r] {
                                if m1 <= ch.d_cut - dp {
                                    m_vals.push(m1);
                                    i_pos.push((m1 - q_r) / m_mod);
                                    j_pos.push((m1 + dp - q_c) / m_mod);
                                }
                            }
                            if !m_vals.is_empty() {
                                s_maps.push(SynMap { s, m_vals, i_pos, j_pos });
                            }
                        }
                        entries.push(DiagEntry { sgn: -1, delta: dp, a_idx, b_idx, ker, m_len, s_maps });
                    }
                    dp += m_mod;
                }
            }
            tables_vec.push(entries);
        }
        let [t0, t1, t2]: [Vec<DiagEntry>; 3] = tables_vec.try_into().ok().unwrap();
        CombModelDD {
            m_mod,
            res,
            d_cut: ch.d_cut,
            in_idx,
            out_idx,
            tables: [t0, t1, t2],
        }
    }

    fn eval_and_grad(&self, w0: DD, c0_raw: &[DD], c1_raw: &[DD], need_grad: bool) -> (DD, DD, DD, DD, Vec<DD>, Vec<DD>) {
        // Returns (Ic, SB, SRB, grad_w0, grad_c0_raw, grad_c1_raw)
        let w = [w0, DD::ONE.sub(w0)];
        let sw = [w[0].sqrt(), w[1].sqrt()];

        let norm0 = c0_raw.iter().fold(DD::ZERO, |acc, &x| acc.add(x.mul(x))).sqrt();
        let norm1 = c1_raw.iter().fold(DD::ZERO, |acc, &x| acc.add(x.mul(x))).sqrt();
        let c0: Vec<DD> = c0_raw.iter().map(|&x| x.div(norm0)).collect();
        let c1: Vec<DD> = c1_raw.iter().map(|&x| x.div(norm1)).collect();
        let cs = [&c0, &c1];

        let m = self.m_mod;
        // Allocate syndrome blocks for (0,0), (0,1), (1,1)
        let mut blk00 = Vec::with_capacity(m);
        let mut blk01 = Vec::with_capacity(m);
        let mut blk11 = Vec::with_capacity(m);
        for s in 0..m {
            let d0 = self.out_idx[(s + self.res[0]) % m].len();
            let d1 = self.out_idx[(s + self.res[1]) % m].len();
            blk00.push(vec![DD::ZERO; d0 * d0]);
            blk01.push(vec![DD::ZERO; d0 * d1]);
            blk11.push(vec![DD::ZERO; d1 * d1]);
        }

        let mut tr_ret = [DD::ZERO; 3];
        let pairs = [(0usize, 0usize), (0, 1), (1, 1)];
        // Forward kernel applications
        for pid in 0..3 {
            let (r, c) = pairs[pid];
            let pref = sw[r].mul(sw[c]);
            for entry in &self.tables[pid] {
                let klen = entry.a_idx.len();
                let mut v = Vec::with_capacity(klen);
                for j in 0..klen {
                    v.push(cs[r][entry.a_idx[j]].mul(cs[c][entry.b_idx[j]]));
                }
                let mut out_d = vec![DD::ZERO; entry.m_len];
                for m_i in 0..entry.m_len {
                    let mut acc = DD::ZERO;
                    let row_off = m_i * klen;
                    for j in 0..klen {
                        acc = acc.add(entry.ker[row_off + j].mul(v[j]));
                    }
                    out_d[m_i] = pref.mul(acc);
                }
                if entry.sgn == 1 && entry.delta == 0 {
                    let mut tr = DD::ZERO;
                    for &val in &out_d {
                        tr = tr.add(val);
                    }
                    tr_ret[pid] = tr;
                }
                for sm in &entry.s_maps {
                    let s = sm.s;
                    let cols = self.out_idx[(s + self.res[c]) % m].len();
                    let target = match pid {
                        0 => &mut blk00[s],
                        1 => &mut blk01[s],
                        _ => &mut blk11[s],
                    };
                    for idx in 0..sm.m_vals.len() {
                        let val = out_d[sm.m_vals[idx]];
                        let ip = sm.i_pos[idx];
                        let jp = sm.j_pos[idx];
                        target[ip * cols + jp] = val;
                        if r == c && entry.delta > 0 {
                            target[jp * cols + ip] = val;
                        }
                    }
                }
            }
        }

        // Erasure flags (distinct residues => off-diagonal overlap = 0)
        let er0 = w[0].sub(tr_ret[0]);
        let er1 = w[1].sub(tr_ret[2]);

        let ent_and_grad_mat = |dim: usize, mat: &[DD], want_g: bool| -> (DD, Vec<DD>) {
            let (ev, u) = eigh_dd(dim, mat);
            let mut s_val = DD::ZERO;
            let mut gev = vec![DD::ZERO; dim];
            let thr = DD::from_f64(1e-300);
            for i in 0..dim {
                if ev[i].gt(thr) {
                    let l2 = ev[i].log2();
                    s_val = s_val.sub(ev[i].mul(l2));
                    if want_g {
                        gev[i] = l2.neg().sub(DD::INV_LN2);
                    }
                }
            }
            if !want_g {
                return (s_val, vec![]);
            }
            let mut gmat = vec![DD::ZERO; dim * dim];
            for i in 0..dim {
                for j in i..dim {
                    let mut acc = DD::ZERO;
                    for k in 0..dim {
                        acc = acc.add(u[i * dim + k].mul(gev[k]).mul(u[j * dim + k]));
                    }
                    gmat[i * dim + j] = acc;
                    gmat[j * dim + i] = acc;
                }
            }
            (s_val, gmat)
        };

        // 1. S(sigma_B) over M residue blocks + erasure flag
        let mut sb = DD::ZERO;
        let mut g_blk00: Vec<Vec<DD>> = (0..m).map(|s| vec![DD::ZERO; blk00[s].len()]).collect();
        let mut g_blk01: Vec<Vec<DD>> = (0..m).map(|s| vec![DD::ZERO; blk01[s].len()]).collect();
        let mut g_blk11: Vec<Vec<DD>> = (0..m).map(|s| vec![DD::ZERO; blk11[s].len()]).collect();

        for q in 0..m {
            let dim_q = self.out_idx[q].len();
            let s0 = (m + q - self.res[0]) % m;
            let s1 = (m + q - self.res[1]) % m;
            let mut bq = vec![DD::ZERO; dim_q * dim_q];
            for k in 0..(dim_q * dim_q) {
                bq[k] = blk00[s0][k].add(blk11[s1][k]);
            }
            let (sq, gq) = ent_and_grad_mat(dim_q, &bq, need_grad);
            sb = sb.add(sq);
            if need_grad {
                for k in 0..(dim_q * dim_q) {
                    g_blk00[s0][k] = g_blk00[s0][k].add(gq[k]);
                    g_blk11[s1][k] = g_blk11[s1][k].add(gq[k]);
                }
            }
        }
        let flag_tot = er0.add(er1);
        let mut g_er = [DD::ZERO; 2];
        let thr_er = DD::from_f64(1e-300);
        if flag_tot.gt(thr_er) {
            let l2 = flag_tot.log2();
            sb = sb.sub(flag_tot.mul(l2));
            if need_grad {
                let gf = l2.neg().sub(DD::INV_LN2);
                g_er[0] = g_er[0].add(gf);
                g_er[1] = g_er[1].add(gf);
            }
        }

        // 2. S(sigma_RB) over M syndrome blocks + diagonal erasure block (distinct residues => diagonal!)
        let mut srb = DD::ZERO;
        for s in 0..m {
            let d0 = self.out_idx[(s + self.res[0]) % m].len();
            let d1 = self.out_idx[(s + self.res[1]) % m].len();
            let dim = d0 + d1;
            let mut ms = vec![DD::ZERO; dim * dim];
            for i in 0..d0 {
                for j in 0..d0 {
                    ms[i * dim + j] = blk00[s][i * d0 + j];
                }
                for j in 0..d1 {
                    let v = blk01[s][i * d1 + j];
                    ms[i * dim + (d0 + j)] = v;
                    ms[(d0 + j) * dim + i] = v;
                }
            }
            for i in 0..d1 {
                for j in 0..d1 {
                    ms[(d0 + i) * dim + (d0 + j)] = blk11[s][i * d1 + j];
                }
            }
            let (ss, gs) = ent_and_grad_mat(dim, &ms, need_grad);
            srb = srb.add(ss);
            if need_grad {
                for i in 0..d0 {
                    for j in 0..d0 {
                        g_blk00[s][i * d0 + j] = g_blk00[s][i * d0 + j].sub(gs[i * dim + j]);
                    }
                    for j in 0..d1 {
                        // Both (i, d0+j) and (d0+j, i) contribute symmetrically -> factor 2!
                        let gij = gs[i * dim + (d0 + j)].add(gs[(d0 + j) * dim + i]);
                        g_blk01[s][i * d1 + j] = g_blk01[s][i * d1 + j].sub(gij);
                    }
                }
                for i in 0..d1 {
                    for j in 0..d1 {
                        g_blk11[s][i * d1 + j] = g_blk11[s][i * d1 + j].sub(gs[(d0 + i) * dim + (d0 + j)]);
                    }
                }
            }
        }
        for r in 0..2 {
            let er_r = if r == 0 { er0 } else { er1 };
            if er_r.gt(thr_er) {
                let l2 = er_r.log2();
                srb = srb.sub(er_r.mul(l2));
                if need_grad {
                    g_er[r] = g_er[r].sub(l2.neg().sub(DD::INV_LN2));
                }
            }
        }

        let ic = sb.sub(srb);
        if !need_grad {
            return (ic, sb, srb, DD::ZERO, vec![], vec![]);
        }

        // 3. Backprop through kernels to w and c0, c1
        let mut g_w = [g_er[0], g_er[1]];
        let mut g_c = [vec![DD::ZERO; c0.len()], vec![DD::ZERO; c1.len()]];
        for pid in 0..3 {
            let (r, c) = pairs[pid];
            let pref = sw[r].mul(sw[c]);
            let g_syn = match pid {
                0 => &g_blk00,
                1 => &g_blk01,
                _ => &g_blk11,
            };
            let ge = if r == c { g_er[r] } else { DD::ZERO };
            for entry in &self.tables[pid] {
                let klen = entry.a_idx.len();
                let mut v = Vec::with_capacity(klen);
                for j in 0..klen {
                    v.push(cs[r][entry.a_idx[j]].mul(cs[c][entry.b_idx[j]]));
                }
                let mut g_out = vec![DD::ZERO; entry.m_len];
                if entry.sgn == 1 && entry.delta == 0 {
                    for m_i in 0..entry.m_len {
                        g_out[m_i] = ge.neg();
                    }
                }
                for sm in &entry.s_maps {
                    let s = sm.s;
                    let cols = self.out_idx[(s + self.res[c]) % m].len();
                    let gs = &g_syn[s];
                    for idx in 0..sm.m_vals.len() {
                        let mv = sm.m_vals[idx];
                        let ip = sm.i_pos[idx];
                        let jp = sm.j_pos[idx];
                        if r == c && entry.delta > 0 {
                            g_out[mv] = g_out[mv].add(gs[ip * cols + jp]).add(gs[jp * cols + ip]);
                        } else {
                            g_out[mv] = g_out[mv].add(gs[ip * cols + jp]);
                        }
                    }
                }
                // out_u = ker @ v; g_pref = dot(g_out, out_u); g_v = pref * (ker^T @ g_out)
                let mut g_pref = DD::ZERO;
                let mut g_v = vec![DD::ZERO; klen];
                for m_i in 0..entry.m_len {
                    let go = g_out[m_i];
                    if go.hi == 0.0 && go.lo == 0.0 {
                        continue;
                    }
                    let row_off = m_i * klen;
                    let mut out_u = DD::ZERO;
                    for j in 0..klen {
                        let kij = entry.ker[row_off + j];
                        out_u = out_u.add(kij.mul(v[j]));
                        g_v[j] = g_v[j].add(kij.mul(go));
                    }
                    g_pref = g_pref.add(go.mul(out_u));
                }
                if r == c {
                    g_w[r] = g_w[r].add(g_pref);
                } else {
                    g_w[r] = g_w[r].add(g_pref.mul_f64(0.5).mul(sw[c]).div(sw[r]));
                    g_w[c] = g_w[c].add(g_pref.mul_f64(0.5).mul(sw[r]).div(sw[c]));
                }
                for j in 0..klen {
                    let gv = pref.mul(g_v[j]);
                    let ai = entry.a_idx[j];
                    let bi = entry.b_idx[j];
                    g_c[r][ai] = g_c[r][ai].add(gv.mul(cs[c][bi]));
                    g_c[c][bi] = g_c[c][bi].add(gv.mul(cs[r][ai]));
                }
            }
        }

        // Pullback through normalization
        let gw0 = g_w[0].sub(g_w[1]);
        let mut dot0 = DD::ZERO;
        for i in 0..c0.len() { dot0 = dot0.add(g_c[0][i].mul(c0[i])); }
        let mut dot1 = DD::ZERO;
        for i in 0..c1.len() { dot1 = dot1.add(g_c[1][i].mul(c1[i])); }
        let gr0: Vec<DD> = (0..c0.len()).map(|i| g_c[0][i].sub(dot0.mul(c0[i])).div(norm0)).collect();
        let gr1: Vec<DD> = (0..c1.len()).map(|i| g_c[1][i].sub(dot1.mul(c1[i])).div(norm1)).collect();

        (ic, sb, srb, gw0, gr0, gr1)
    }
}

// ======================== DD L-BFGS Optimizer ========================

fn lbfgs_optimize_dd(
    model: &CombModelDD,
    mut w0: DD,
    mut c0: Vec<DD>,
    mut c1: Vec<DD>,
    max_iter: usize,
    nbar_target: Option<f64>,
    tether_strength: f64,
    m_hist: usize,
    verbose: bool,
) -> (DD, DD, Vec<DD>, Vec<DD>) {
    // Parameter vector x = [logit(w0), c0..., c1...] in DD!
    // IMPORTANT: eval_and_grad is scale-invariant in c0, c1, so we DO NOT renormalize x_new
    // inside the line search! That preserves exact BFGS secant curvature (s, y) across kappa ~ 1e12!
    let l0 = c0.len();
    let l1 = c1.len();
    let dim = 1 + l0 + l1;

    let mut x = Vec::with_capacity(dim);
    let logit0 = w0.div(DD::ONE.sub(w0)).ln();
    x.push(logit0);
    x.extend_from_slice(&c0);
    x.extend_from_slice(&c1);

    // Rescale logit(w0) coordinate by w_scale so its gradient/curvature matches c0, c1!
    // (|g_w0| ~ 1e-13 while |g_c| ~ 1e-8 => scaling logit coordinate by 100x speeds w0 convergence!)
    let w_scale = DD::from_f64(10.0);
    x[0] = x[0].div(w_scale);

    let eval_obj = |xv: &[DD]| -> (DD, DD, Vec<DD>) {
        // Return (loss = -Ic + tether, true_Ic, grad_loss)
        let lg = xv[0].mul(w_scale);
        let lg_clamped = if lg.hi < -2.2 { DD::from_f64(-2.2) } else if lg.hi > 2.2 { DD::from_f64(2.2) } else { lg };
        let e_neg = lg_clamped.neg().exp();
        let w = DD::ONE.div(DD::ONE.add(e_neg));
        let (ic, _sb, _srb, gw0, gr0, gr1) = model.eval_and_grad(w, &xv[1..1 + l0], &xv[1 + l0..], true);
        let mut loss = ic.neg();
        let mut g = Vec::with_capacity(dim);
        // dw/dx0 = w_scale * w * (1 - w)
        let mut g_x0 = gw0.mul(w).mul(DD::ONE.sub(w)).mul(w_scale).neg();
        // Smooth wall outside |lg| > 2.0 to prevent pure-state collapse while keeping smooth derivatives
        if lg.hi > 2.0 {
            let ex = lg.sub(DD::from_f64(2.0));
            let wall = DD::from_f64(1e-6);
            loss = loss.add(wall.mul(ex).mul(ex));
            g_x0 = g_x0.add(wall.mul_f64(2.0).mul(ex).mul(w_scale));
        } else if lg.hi < -2.0 {
            let ex = lg.add(DD::from_f64(2.0));
            let wall = DD::from_f64(1e-6);
            loss = loss.add(wall.mul(ex).mul(ex));
            g_x0 = g_x0.add(wall.mul_f64(2.0).mul(ex).mul(w_scale));
        }
        g.push(g_x0);
        for &v in &gr0 { g.push(v.neg()); }
        for &v in &gr1 { g.push(v.neg()); }

        if let Some(nt) = nbar_target {
            if tether_strength > 0.0 {
                // Smooth tether on AVERAGE mean photon number: lam * (0.5*(nbar0 + nbar1) - nt)^2
                let norm0_sq = xv[1..1 + l0].iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z)));
                let norm1_sq = xv[1 + l0..].iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z)));
                let mut nb0 = DD::ZERO;
                for i in 0..l0 {
                    nb0 = nb0.add(DD::from_f64(model.in_idx[0][i] as f64).mul(xv[1 + i]).mul(xv[1 + i]));
                }
                nb0 = nb0.div(norm0_sq);
                let mut nb1 = DD::ZERO;
                for i in 0..l1 {
                    nb1 = nb1.add(DD::from_f64(model.in_idx[1][i] as f64).mul(xv[1 + l0 + i]).mul(xv[1 + l0 + i]));
                }
                nb1 = nb1.div(norm1_sq);
                let d_avg = nb0.add(nb1).mul_f64(0.5).sub(DD::from_f64(nt));
                let lam = DD::from_f64(tether_strength);
                loss = loss.add(lam.mul(d_avg).mul(d_avg));
                let fac0 = lam.mul_f64(2.0).mul(d_avg).div(norm0_sq);
                for i in 0..l0 {
                    let ni = DD::from_f64(model.in_idx[0][i] as f64);
                    g[1 + i] = g[1 + i].add(fac0.mul(ni.sub(nb0)).mul(xv[1 + i]));
                }
                let fac1 = lam.mul_f64(2.0).mul(d_avg).div(norm1_sq);
                for i in 0..l1 {
                    let ni = DD::from_f64(model.in_idx[1][i] as f64);
                    g[1 + l0 + i] = g[1 + l0 + i].add(fac1.mul(ni.sub(nb1)).mul(xv[1 + l0 + i]));
                }
            }
        }
        (loss, ic, g)
    };

    let dot = |a: &[DD], b: &[DD]| -> DD {
        let mut acc = DD::ZERO;
        for i in 0..a.len() { acc = acc.add(a[i].mul(b[i])); }
        acc
    };

    let (mut f, mut best_ic, mut g) = eval_obj(&x);
    let mut best_f = f;
    let mut best_x = x.clone();
    let is_tethered = nbar_target.is_some() && tether_strength > 0.0;
    let mut s_hist: Vec<Vec<DD>> = Vec::new();
    let mut y_hist: Vec<Vec<DD>> = Vec::new();
    let mut rho_hist: Vec<DD> = Vec::new();
    let mut total_evals = 1usize;

    for it in 0..max_iter {
        let gnorm = dot(&g, &g).sqrt();
        if verbose && (it % 20 == 0 || it + 1 == max_iter) {
            let lg = x[0].mul(w_scale);
            let wv = 1.0 / (1.0 + (-lg.to_f64()).exp());
            let nb0 = mean_n(&model.in_idx[0], &x[1..1 + l0]);
            let nb1 = mean_n(&model.in_idx[1], &x[1 + l0..]);
            println!(
                "    it={:3} evals={:4} Ic={} loss={} |g|={} w0={:.5} nb=({:.3},{:.3}) hist={}",
                it, total_evals, best_ic.format_sci(6), f.format_sci(5), gnorm.format_sci(3), wv, nb0, nb1, s_hist.len()
            );
        }
        if gnorm.hi < 1e-120 {
            break;
        }
        // Two-loop L-BFGS recursion in DD
        let mut q = g.clone();
        let k_len = s_hist.len();
        let mut alphas = vec![DD::ZERO; k_len];
        for i in (0..k_len).rev() {
            let a = rho_hist[i].mul(dot(&s_hist[i], &q));
            alphas[i] = a;
            for j in 0..dim {
                q[j] = q[j].sub(a.mul(y_hist[i][j]));
            }
        }
        let gamma = if k_len > 0 {
            let sy = dot(&s_hist[k_len - 1], &y_hist[k_len - 1]);
            let yy = dot(&y_hist[k_len - 1], &y_hist[k_len - 1]);
            if yy.hi > 1e-260 { sy.div(yy) } else { DD::from_f64(1e-3).div(gnorm) }
        } else {
            // Initial step scale: gentle 1e-3 norm step so we don't overshoot stiff moment valley!
            DD::from_f64(1e-3).div(gnorm)
        };
        let mut r: Vec<DD> = q.iter().map(|&v| v.mul(gamma)).collect();
        for i in 0..k_len {
            let beta = rho_hist[i].mul(dot(&y_hist[i], &r));
            let diff = alphas[i].sub(beta);
            for j in 0..dim {
                r[j] = r[j].add(s_hist[i][j].mul(diff));
            }
        }
        let mut dir: Vec<DD> = r.iter().map(|&v| v.neg()).collect();
        let mut dg = dot(&dir, &g);
        if dg.hi >= 0.0 {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            let sc = DD::from_f64(1e-3).div(gnorm);
            dir = g.iter().map(|&v| v.mul(sc).neg()).collect();
            dg = dot(&dir, &g);
        }
        // Clamp huge step norm
        let dnorm = dot(&dir, &dir).sqrt();
        if dnorm.hi > 0.25 {
            let sc = DD::from_f64(0.25).div(dnorm);
            for v in &mut dir { *v = v.mul(sc); }
            dg = dg.mul(sc);
        }

        // Backtracking Armijo line search in DD (NO renormalization inside line search!)
        let mut step = DD::ONE;
        let c1_armijo = DD::from_f64(1e-4);
        let mut accepted = false;
        let mut x_new = vec![DD::ZERO; dim];
        let mut f_new = f;
        let mut ic_new = best_ic;
        let mut g_new = g.clone();
        for _ls in 0..24 {
            for j in 0..dim {
                x_new[j] = x[j].add(step.mul(dir[j]));
            }
            let (fn_, icn, gn) = eval_obj(&x_new);
            total_evals += 1;
            if fn_.lt(f.add(c1_armijo.mul(step).mul(dg))) {
                f_new = fn_;
                ic_new = icn;
                g_new = gn;
                accepted = true;
                break;
            }
            step = step.mul_f64(0.35);
        }
        if !accepted {
            if !s_hist.is_empty() {
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                continue;
            }
            break;
        }
        let s_vec: Vec<DD> = (0..dim).map(|j| x_new[j].sub(x[j])).collect();
        let y_vec: Vec<DD> = (0..dim).map(|j| g_new[j].sub(g[j])).collect();
        let sy = dot(&s_vec, &y_vec);
        let sn = dot(&s_vec, &s_vec).sqrt();
        let yn = dot(&y_vec, &y_vec).sqrt();
        // Standard curvature guard sy > 1e-14 * ||s|| * ||y|| preserves SPD BFGS approximation!
        if sy.gt(sn.mul(yn).mul_f64(1e-14)) && sy.hi > 0.0 {
            if s_hist.len() == m_hist {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            rho_hist.push(DD::ONE.div(sy));
            s_hist.push(s_vec);
            y_hist.push(y_vec);
        }
        x = x_new;
        f = f_new;
        g = g_new;
        if is_tethered {
            if f_new.lt(best_f) {
                best_f = f_new;
                best_ic = ic_new;
                best_x = x.clone();
            }
        } else if ic_new.gt(best_ic) {
            best_ic = ic_new;
            best_f = f_new;
            best_x = x.clone();
        }
    }

    let lg_best = best_x[0].mul(w_scale);
    let lg_c = if lg_best.hi < -2.2 { DD::from_f64(-2.2) } else if lg_best.hi > 2.2 { DD::from_f64(2.2) } else { lg_best };
    w0 = DD::ONE.div(DD::ONE.add(lg_c.neg().exp()));
    c0 = best_x[1..1 + l0].to_vec();
    c1 = best_x[1 + l0..].to_vec();
    let n0 = c0.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    let n1 = c1.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    for v in &mut c0 { *v = v.div(n0); }
    for v in &mut c1 { *v = v.div(n1); }
    (best_ic, w0, c0, c1)
}

fn mean_n(idx: &[usize], c: &[DD]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&n, &a) in idx.iter().zip(c.iter()) {
        let p = a.to_f64() * a.to_f64();
        num += (n as f64) * p;
        den += p;
    }
    num / den
}

// ======================== Self-Test vs 300-digit report.json ========================

fn test_against_rabsan_report() {
    println!("=== SELF-TEST: DD ENGINE vs AHMED ET AL. 300-DIGIT report.json (eta=0.7299) ===");
    let path = r"theory\papers\rabsan_repo\2026-09-16-1307-DL-mod3_eta_0p72990_codewords.csv";
    let txt = fs::read_to_string(path).expect("read csv");
    let mut s0 = Vec::new();
    let mut s1 = Vec::new();
    let mut c0 = Vec::new();
    let mut c1 = Vec::new();
    for (i, line) in txt.lines().enumerate() {
        if i == 0 || line.trim().is_empty() { continue; }
        let parts: Vec<&str> = line.split(',').collect();
        let n: usize = parts[0].trim().parse().unwrap();
        let a0: f64 = parts[1].trim().parse().unwrap();
        let a1: f64 = parts[2].trim().parse().unwrap();
        if a0 != 0.0 { s0.push(n); c0.push(DD::from_f64(a0)); }
        if a1 != 0.0 { s1.push(n); c1.push(DD::from_f64(a1)); }
    }
    let t0 = Instant::now();
    // Exact eta = 7299/10000, prior = 9136791332976767/20000000000000000
    let eta = DD::from_ratio(7299, 10000);
    let prior = DD::from_ratio(9136791332976767i128, 20000000000000000i128);
    let ch = ChannelDD::new_from_eta(eta, 116, 217);
    let model = CombModelDD::new(&ch, 3, [0, 1], s0, s1);
    let t_setup = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let (ic, sb, srb, gw0, gr0, _gr1) = model.eval_and_grad(prior, &c0, &c1, true);
    let t_eval = t1.elapsed().as_secs_f64();
    println!("  Setup: {:.3}s, Eval+Grad (DD): {:.3}s", t_setup, t_eval);
    println!("  SB  (DD)  = {}", sb.format_sci(26));
    println!("  SRB (DD)  = {}", srb.format_sci(26));
    println!("  Ic  (DD)  = {}", ic.format_sci(22));
    println!("  Ic  (300d)= +2.527975606688409718350e-12 (exact reference from report.json)");
    // Finite-difference check of DD gradient!
    let eps = DD::from_f64(1e-12);
    let (ic_p, _, _, _, _, _) = model.eval_and_grad(prior.add(eps), &c0, &c1, false);
    let (ic_m, _, _, _, _, _) = model.eval_and_grad(prior.sub(eps), &c0, &c1, false);
    let fd_w0 = ic_p.sub(ic_m).div(eps.mul_f64(2.0));
    let mut c0p = c0.clone(); c0p[15] = c0p[15].add(eps);
    let mut c0m = c0.clone(); c0m[15] = c0m[15].sub(eps);
    let (ic_cp, _, _, _, _, _) = model.eval_and_grad(prior, &c0p, &c1, false);
    let (ic_cm, _, _, _, _, _) = model.eval_and_grad(prior, &c0m, &c1, false);
    let fd_c15 = ic_cp.sub(ic_cm).div(eps.mul_f64(2.0));
    println!("  Grad w0  : analytic={} vs fd={}", gw0.format_sci(14), fd_w0.format_sci(14));
    println!("  Grad c0[15]: analytic={} vs fd={}", gr0[15].format_sci(14), fd_c15.format_sci(14));

    // Also test eta7294452_state.csv!
    let path2 = r"theory\papers\rabsan_repo\eta7294452_state.csv";
    let txt2 = fs::read_to_string(path2).expect("read csv2");
    let mut s0_2 = Vec::new();
    let mut s1_2 = Vec::new();
    let mut c0_2 = Vec::new();
    let mut c1_2 = Vec::new();
    for (i, line) in txt2.lines().enumerate() {
        if i == 0 || line.trim().is_empty() { continue; }
        let parts: Vec<&str> = line.split(',').collect();
        let n: usize = parts[0].trim().parse().unwrap();
        let a0: f64 = parts[1].trim().parse().unwrap();
        let a1: f64 = parts[2].trim().parse().unwrap();
        if a0 != 0.0 { s0_2.push(n); c0_2.push(DD::from_f64(a0)); }
        if a1 != 0.0 { s1_2.push(n); c1_2.push(DD::from_f64(a1)); }
    }
    let eta2 = DD::from_ratio(7294452, 10000000);
    let q2 = DD::from_f64(0.4506151671134594);
    let ch2 = ChannelDD::new_from_eta(eta2, 220, 260);
    let m2 = CombModelDD::new(&ch2, 3, [0, 1], s0_2, s1_2);
    let (ic2, _, _, _, _, _) = m2.eval_and_grad(q2, &c0_2, &c1_2, false);
    println!("  Record state (p=0.2029161, D=260) DD Ic = {}", ic2.format_sci(16));
}

// ======================== Experiment 1: (M, res, nbar) Frontier ========================

fn build_comb_indices(m_mod: usize, res: usize, k_max: usize) -> Vec<usize> {
    let mut v = Vec::new();
    let mut n = res;
    while n <= k_max {
        v.push(n);
        n += m_mod;
    }
    v
}

fn init_gaussian_comb(idx: &[usize], mu: f64, sig: f64) -> Vec<DD> {
    let mut v: Vec<DD> = idx
        .iter()
        .map(|&n| {
            let u = ((n as f64) - mu) / sig;
            DD::from_f64((-0.25 * u * u).exp())
        })
        .collect();
    let nrm = v.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    for x in &mut v { *x = x.div(nrm); }
    v
}

fn init_dsv_full(k_max: usize, alpha: f64, r_sq: f64) -> Vec<DD> {
    // Exact displaced squeezed vacuum Fock amplitudes via 3-term Hermite recurrence:
    //   sqrt(n+1) psi_{n+1} = beta * psi_n - t * sqrt(n) * psi_{n-1}
    // where t = -tanh(r_sq) < 0 gives super-Poissonian sigma_n ~ e^{r_sq} * sqrt(nbar),
    // and beta = alpha * (1 + t). (r_sq = +0.324 => e^{0.324} = 1.383, matching Ahmed et al. to 99.77%!)
    let t = -r_sq.tanh();
    let beta = alpha * (1.0 + t);
    let mut psi = vec![0.0f64; k_max + 1];
    psi[0] = 1.0;
    let mut scale_exp = 0.0f64;
    if k_max >= 1 {
        psi[1] = beta;
    }
    for n in 1..k_max {
        let next = (beta * psi[n] - t * (n as f64).sqrt() * psi[n - 1]) / ((n + 1) as f64).sqrt();
        psi[n + 1] = next;
        let mx = psi[n + 1].abs().max(psi[n].abs());
        if mx > 1e100 {
            let s = 1e-100;
            for k in 0..=(n + 1) { psi[k] *= s; }
            scale_exp += 100.0;
        }
    }
    let _ = scale_exp;
    psi.into_iter().map(DD::from_f64).collect()
}

fn init_dsv_comb(s0: &[usize], s1: &[usize], nbar_tgt: f64, r_sq: f64) -> (Vec<DD>, Vec<DD>) {
    // Project exact DSV onto s0 and s1, bisecting alpha0 and alpha1 so mean_n(s0) == mean_n(s1) == nbar_tgt!
    let k_max = (*s0.last().unwrap()).max(*s1.last().unwrap());
    let sample_norm = |idx: &[usize], alpha: f64| -> Vec<DD> {
        let full = init_dsv_full(k_max, alpha, r_sq);
        let mut v: Vec<DD> = idx.iter().map(|&n| full[n]).collect();
        let nrm = v.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
        if nrm.hi > 0.0 {
            for x in &mut v { *x = x.div(nrm); }
        }
        v
    };
    let match_alpha = |idx: &[usize], target: f64| -> Vec<DD> {
        let a_guess = (target - r_sq.sinh().powi(2)).max(1.0).sqrt();
        let mut lo = (a_guess - 2.5).max(0.5);
        let mut hi = a_guess + 2.5;
        for _ in 0..45 {
            let mid = 0.5 * (lo + hi);
            let v = sample_norm(idx, mid);
            let mn = mean_n(idx, &v);
            if mn < target { lo = mid; } else { hi = mid; }
        }
        sample_norm(idx, 0.5 * (lo + hi))
    };
    let c0 = match_alpha(s0, nbar_tgt);
    let nb0 = mean_n(s0, &c0);
    let c1 = match_alpha(s1, nb0);
    (c0, c1)
}

fn init_moment_matched_comb(s0: &[usize], s1: &[usize], nbar_tgt: f64, sig: f64) -> (Vec<DD>, Vec<DD>) {
    // Gaussian in Fock number n (moment-matched): puts vacuum tail c_0 ~ exp(-nbar^2/(4*sig^2))
    // solidly INSIDE the live Ic > 0 basin (unlike pure DSV whose c_0 is 6000x too small!).
    let match_mu = |idx: &[usize], target: f64| -> Vec<DD> {
        let mut lo = target - 15.0;
        let mut hi = target + 15.0;
        for _ in 0..45 {
            let mid = 0.5 * (lo + hi);
            let v = init_gaussian_comb(idx, mid, sig);
            let mn = mean_n(idx, &v);
            if mn < target { lo = mid; } else { hi = mid; }
        }
        init_gaussian_comb(idx, 0.5 * (lo + hi), sig)
    };
    let c0 = match_mu(s0, nbar_tgt);
    let nb0 = mean_n(s0, &c0);
    let c1 = match_mu(s1, nb0);
    (c0, c1)
}

fn find_threshold_for_state(
    m_mod: usize,
    res: [usize; 2],
    s0: &[usize],
    s1: &[usize],
    w0: DD,
    c0: &[DD],
    c1: &[DD],
    k_max: usize,
    d_cut: usize,
    p_lo_init: f64,
    p_hi_init: f64,
) -> f64 {
    let eval_p = |p_val: f64| -> f64 {
        let ch = ChannelDD::new_from_p(DD::from_f64(p_val), k_max, d_cut);
        let mod_ = CombModelDD::new(&ch, m_mod, res, s0.to_vec(), s1.to_vec());
        mod_.eval_and_grad(w0, c0, c1, false).0.to_f64()
    };
    let mut lo = p_lo_init;
    let mut hi = p_hi_init;
    let mut f_lo = eval_p(lo);
    if f_lo <= 0.0 {
        let mut step = 0.003;
        while lo > 0.180 && f_lo <= 0.0 {
            hi = lo;
            lo = (lo - step).max(0.180);
            f_lo = eval_p(lo);
            step *= 1.5;
        }
        if f_lo <= 0.0 {
            return lo;
        }
    }
    let mut f_hi = eval_p(hi);
    if f_hi > 0.0 {
        let mut step = 0.002;
        while hi < 0.219 && f_hi > 0.0 {
            lo = hi;
            f_lo = f_hi;
            hi = (hi + step).min(0.219);
            f_hi = eval_p(hi);
            step *= 1.5;
        }
        if f_hi > 0.0 {
            return hi;
        }
    }
    // Safeguarded secant/bisection (converges to < 1e-7 in ~7-10 evals!)
    for it in 0..14 {
        if hi - lo < 1.5e-7 {
            break;
        }
        let mid = if it % 2 == 0 && f_lo > 0.0 && f_hi < 0.0 {
            let frac = f_lo / (f_lo - f_hi);
            let frac_c = frac.clamp(0.15, 0.85);
            lo + frac_c * (hi - lo)
        } else {
            0.5 * (lo + hi)
        };
        let f_mid = eval_p(mid);
        if f_mid > 0.0 {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
            f_hi = f_mid;
        }
    }
    0.5 * (lo + hi)
}

fn run_frontier_probe() {
    println!("\n=== EXPERIMENT 1: TRUE HIGH-PRECISION (M, res, nbar) THRESHOLD FRONTIER (DD 31-digit) ===");
    println!("(17-param Shared-Envelope Chebyshev Direct Threshold-Ratio Maximizer in 31-digit DD; zero float64 floor!)");

    // Full exact grid requested in #67 (22 points):
    // (M, res, nbar_target, K_max, D_cut)
    let tasks: Vec<(usize, [usize; 2], f64, usize, usize)> = vec![
        // M = 3, res = (0, 1)
        (3, [0, 1],  55.0, 145, 205),
        (3, [0, 1],  65.0, 165, 235),
        (3, [0, 1],  75.0, 185, 260),
        (3, [0, 1],  90.0, 215, 300),
        // M = 4, res = (0, 1)
        (4, [0, 1],  60.0, 155, 220),
        (4, [0, 1],  80.0, 195, 275),
        (4, [0, 1], 100.0, 235, 325),
        (4, [0, 1], 125.0, 280, 380),
        // M = 5, res = (0, 1)
        (5, [0, 1],  80.0, 195, 275),
        (5, [0, 1], 110.0, 250, 340),
        (5, [0, 1], 140.0, 290, 385),
        (5, [0, 1], 175.0, 300, 400),
        // M = 5, res = (0, 2)
        (5, [0, 2],  80.0, 195, 275),
        (5, [0, 2], 110.0, 250, 340),
        (5, [0, 2], 140.0, 290, 385),
        (5, [0, 2], 175.0, 300, 400),
        // M = 6, res = (0, 1)
        (6, [0, 1], 100.0, 235, 325),
        (6, [0, 1], 140.0, 290, 385),
        (6, [0, 1], 180.0, 300, 400),
        // M = 6, res = (0, 2)
        (6, [0, 2], 100.0, 235, 325),
        (6, [0, 2], 140.0, 290, 385),
        (6, [0, 2], 180.0, 300, 400),
    ];

    let n_tasks = tasks.len();
    let results: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(vec![None; n_tasks]));
    let next_idx = Arc::new(Mutex::new(0usize));
    let n_threads = 8usize;

    thread::scope(|scope| {
        for _ in 0..n_threads {
            let tasks_ref = &tasks;
            let res_ref = Arc::clone(&results);
            let idx_ref = Arc::clone(&next_idx);
            scope.spawn(move || {
                let p_ref = DD::from_ratio(2030, 10000);
                let p_rec = DD::from_ratio(2029161, 10000000);
                loop {
                    let i = {
                        let mut guard = idx_ref.lock().unwrap();
                        if *guard >= n_tasks { break; }
                        let cur = *guard;
                        *guard += 1;
                        cur
                    };
                    let (m_mod, res, nbar_tgt, k_max, d_cut) = tasks_ref[i];
                    let t0 = Instant::now();
                    let s0 = build_comb_indices(m_mod, res[0], k_max);
                    let s1 = build_comb_indices(m_mod, res[1], k_max);
                    let sig_ref = 1.38 * nbar_tgt.sqrt();
                    let k_scale = k_max as f64;
                    let mut pvec = vec![DD::ZERO; ENV_DIM];
                    pvec[0] = DD::from_f64((0.45f64 / 0.55f64).ln());

                    let t0_arr: Vec<Vec<DD>> = s0.iter().map(|&n| cheb_basis(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
                    let t1_arr: Vec<Vec<DD>> = s1.iter().map(|&n| cheb_basis(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
                    let (mut w0, mut c0, mut c1, _, _, _, _) = eval_envelope_state(&pvec, &s0, &s1, nbar_tgt, sig_ref, k_scale, &t0_arr, &t1_arr);
                    let n0 = c0.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
                    let n1 = c1.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
                    for v in &mut c0 { *v = v.div(n0); }
                    for v in &mut c1 { *v = v.div(n1); }

                    let p_init = find_threshold_for_state(m_mod, res, &s0, &s1, w0, &c0, &c1, k_max, d_cut, 0.190, 0.206);
                    let mut p_center = p_init.clamp(0.186, 0.214);

                    // 2-stage Direct Threshold-Ratio Maximizer anchored at nbar_tgt!
                    for stage in 0..2 {
                        let dp = if stage == 0 { 0.0005 } else { 0.0003 };
                        let p_hi = (p_center + 0.5 * dp).min(0.218);
                        let p_lo = (p_center - 0.5 * dp).max(0.182);
                        let ch_hi = ChannelDD::new_from_p(DD::from_f64(p_hi), k_max, d_cut);
                        let ch_lo = ChannelDD::new_from_p(DD::from_f64(p_lo), k_max, d_cut);
                        let mod_hi = CombModelDD::new(&ch_hi, m_mod, res, s0.clone(), s1.clone());
                        let mod_lo = CombModelDD::new(&ch_lo, m_mod, res, s0.clone(), s1.clone());
                        let iters = if stage == 0 { 55 } else { 50 };
                        let (_px, pv_new, wn, c0n, c1n) = lbfgs_threshold_envelope_dd(
                            &mod_hi, &mod_lo, p_hi - p_lo, pvec, nbar_tgt, sig_ref, k_scale,
                            iters, Some(nbar_tgt), 1e-4, false,
                        );
                        pvec = pv_new; w0 = wn; c0 = c0n; c1 = c1n;
                        let p_new = find_threshold_for_state(
                            m_mod, res, &s0, &s1, w0, &c0, &c1, k_max, d_cut,
                            (p_center - 0.002).max(0.181), (p_center + 0.008).min(0.218),
                        );
                        p_center = p_new.clamp(0.182, 0.217);
                    }
                    let p_th = p_center;

                    // Evaluate Ic(0.2030) and Ic(0.2029161) of this threshold-optimal state
                    let ch_ref = ChannelDD::new_from_p(p_ref, k_max, d_cut);
                    let mod_ref = CombModelDD::new(&ch_ref, m_mod, res, s0.clone(), s1.clone());
                    let (ic_2030_th, _, _, _, _, _) = mod_ref.eval_and_grad(w0, &c0, &c1, false);
                    let ch_rec = ChannelDD::new_from_p(p_rec, k_max, d_cut);
                    let mod_rec = CombModelDD::new(&ch_rec, m_mod, res, s0.clone(), s1.clone());
                    let (ic_rec_th, _, _, _, _, _) = mod_rec.eval_and_grad(w0, &c0, &c1, false);

                    // If p_th > 0.2030, also measure MAX achievable Ic(0.2030) at this nbar_tgt (35 fast iters)!
                    let ic_2030_max = if p_th > 0.20305 {
                        let tether_ic = ic_2030_th.hi.abs().max(1e-28) * 50.0;
                        let (ic_m, _, _, _, _) = lbfgs_envelope_dd(
                            &mod_ref, pvec.clone(), nbar_tgt, sig_ref, k_scale, 35, Some(nbar_tgt), tether_ic, false,
                        );
                        ic_m
                    } else {
                        ic_2030_th
                    };

                    let nb0 = mean_n(&s0, &c0);
                    let nb1 = mean_n(&s1, &c1);
                    let mark = if p_th > 0.2029161 { " *** BEATS RECORD ***" } else { "" };
                    let line = format!(
                        "  M={} res=({},{}) tgt={:5.1} actual=({:5.1},{:5.1}) K={:3} D={:3} | p_th={:.7} | Ic_th(rec)={} | Ic_max(0.2030)={} | w0={:.4} c0[0]={} ({:.1}s){}",
                        m_mod, res[0], res[1], nbar_tgt, nb0, nb1, k_max, d_cut,
                        p_th, ic_rec_th.format_sci(3), ic_2030_max.format_sci(3),
                        w0.to_f64(), c0[0].format_sci(2), t0.elapsed().as_secs_f64(), mark
                    );
                    println!("{}", line);
                    res_ref.lock().unwrap()[i] = Some(line);
                }
            });
        }
    });

    println!("\n--- ORDERED FRONTIER SUMMARY ---");
    for line in results.lock().unwrap().iter().flatten() {
        println!("{}", line);
    }
}

// ======================== Experiment 2: Sparsity vs p_th Pareto Frontier ========================

fn estimate_check_time(u: usize, d_cut: usize, nbar_supp: f64, m_mod: usize, ic_hi: f64) -> (f64, bool) {
    let t_g1 = 8.0e-6 * ((u * u) as f64) * (d_cut as f64) * nbar_supp;
    let d_blk = (2.0 * (d_cut as f64)) / (m_mod as f64);
    let g1_halfwidth = 3.0e-13 * d_blk * d_blk;
    let triggers_g2 = ic_hi < g1_halfwidth * 2.0;
    if !triggers_g2 {
        (t_g1, false)
    } else {
        let t_eigh = (m_mod as f64) * 1.125 * 1.7e-5 * d_blk * d_blk * d_blk;
        (2.2 * t_g1 + t_eigh, true)
    }
}

fn save_best_state_txt(path: &str, m_mod: usize, d_cut: usize, p_th: f64, w0: DD, s0: &[usize], c0: &[DD], s1: &[usize], c1: &[DD]) {
    let mut out = String::new();
    out.push_str(&format!("# M={} D={} p_th={:.8} w0={}\n", m_mod, d_cut, p_th, w0.format_sci(25)));
    out.push_str("# state 0\n");
    for (&n, &a) in s0.iter().zip(c0.iter()) {
        out.push_str(&format!("0 {} {}\n", n, a.format_sci(25)));
    }
    out.push_str("# state 1\n");
    for (&n, &a) in s1.iter().zip(c1.iter()) {
        out.push_str(&format!("1 {} {}\n", n, a.format_sci(25)));
    }
    let _ = fs::write(path, out);
}

fn optimize_support_crossing(
    m_mod: usize,
    s0: &[usize],
    s1: &[usize],
    d_cut: usize,
    mut w0: DD,
    mut c0: Vec<DD>,
    mut c1: Vec<DD>,
    p_schedule: &[(f64, usize)],
) -> (f64, DD, DD, Vec<DD>, Vec<DD>) {
    let k_max = (*s0.last().unwrap()).max(*s1.last().unwrap());
    for &(p_step, n_it) in p_schedule {
        let ch = ChannelDD::new_from_p(DD::from_f64(p_step), k_max, d_cut);
        let mod_ = CombModelDD::new(&ch, m_mod, [0, 1], s0.to_vec(), s1.to_vec());
        let (_, wn, c0n, c1n) = lbfgs_optimize_dd(&mod_, w0, c0, c1, n_it, None, 0.0, 100, false);
        w0 = wn; c0 = c0n; c1 = c1n;
    }
    // One extra crossing-climb polish at current p_th!
    let p1 = find_threshold_for_state(m_mod, [0, 1], s0, s1, w0, &c0, &c1, k_max, d_cut, 0.194, 0.205);
    let ch_p1 = ChannelDD::new_from_p(DD::from_f64(p1 + 0.00005), k_max, d_cut);
    let mod_p1 = CombModelDD::new(&ch_p1, m_mod, [0, 1], s0.to_vec(), s1.to_vec());
    let (_, wn, c0n, c1n) = lbfgs_optimize_dd(&mod_p1, w0, c0.clone(), c1.clone(), 140, None, 0.0, 100, false);
    let p2 = find_threshold_for_state(m_mod, [0, 1], s0, s1, wn, &c0n, &c1n, k_max, d_cut, p1 - 0.0005, p1 + 0.002);
    if p2 >= p1 {
        w0 = wn; c0 = c0n; c1 = c1n;
    }
    let p_th = p1.max(p2);
    let ch_m = ChannelDD::new_from_p(DD::from_f64(p_th - 1e-4), k_max, d_cut);
    let mod_m = CombModelDD::new(&ch_m, m_mod, [0, 1], s0.to_vec(), s1.to_vec());
    let (ic_m, _, _, _, _, _) = mod_m.eval_and_grad(w0, &c0, &c1, false);
    (p_th, ic_m, w0, c0, c1)
}

fn greedy_prune_family(
    m_mod: usize,
    k_init: usize,
    d_cut: usize,
    nbar_init: f64,
    p_eval: f64,
    targets_l: &[usize],
    seed_csv: Option<&(Vec<f64>, Vec<f64>)>,
    save_prefix: &str,
) {
    println!("\n--- SENSITIVITY-GUIDED GREEDY PRUNING: M={} (init K={}, D={}, p_eval={}) ---", m_mod, k_init, d_cut, p_eval);
    let mut s0 = build_comb_indices(m_mod, 0, k_init);
    let mut s1 = build_comb_indices(m_mod, 1, k_init);
    let l_min = s0.len().min(s1.len());
    s0.truncate(l_min);
    s1.truncate(l_min);

    let (mut c0, mut c1, mut w0) = if let Some((rec0, rec1)) = seed_csv {
        let mut v0: Vec<DD> = s0.iter().map(|&n| DD::from_f64(rec0[n].max(1e-12))).collect();
        let mut v1: Vec<DD> = s1.iter().map(|&n| DD::from_f64(rec1[n].max(1e-12))).collect();
        let n0 = v0.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
        let n1 = v1.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
        for x in &mut v0 { *x = x.div(n0); }
        for x in &mut v1 { *x = x.div(n1); }
        (v0, v1, DD::from_f64(0.4506))
    } else {
        let sig = 1.38 * nbar_init.sqrt();
        let (v0, v1) = init_moment_matched_comb(&s0, &s1, nbar_init, sig);
        (v0, v1, DD::from_f64(0.45))
    };

    // Initial optimization on full support
    let (p_full, ic_full, wf, c0f, c1f) = optimize_support_crossing(
        m_mod, &s0, &s1, d_cut, w0, c0, c1,
        &[(0.2005, 80), (p_eval, 130)],
    );
    w0 = wf; c0 = c0f; c1 = c1f;
    let u0 = s0.len() + s1.len();
    let nbs0 = (s0.iter().sum::<usize>() + s1.iter().sum::<usize>()) as f64 / (u0 as f64);
    let (t0_est, g2_0) = estimate_check_time(u0, d_cut, nbs0, m_mod, ic_full.to_f64());
    println!(
        "  [FULL] M={} U={:2} n_max={:3} D={:3} | nbar={:5.1} | p_th={:.7} | Ic(th-1e-4)={} | T_check~{:5.0}s ({})",
        m_mod, u0, s1.last().unwrap(), d_cut, mean_n(&s0, &c0), p_full, ic_full.format_sci(4), t0_est, if g2_0 { "G2" } else { "G1" }
    );

    // Iteratively drop the least-sensitive tooth pair (s0[j], s1[j]) down to each target L!
    let mut cur_s0 = s0;
    let mut cur_s1 = s1;
    let mut cur_c0 = c0;
    let mut cur_c1 = c1;
    let mut cur_w0 = w0;
    let mut cur_p = p_full;

    for &tgt_l in targets_l {
        if tgt_l >= cur_s0.len() { continue; }
        let t_stage = Instant::now();
        // Score every pair j by exact Ic loss when zeroing (c0[j], c1[j]) at current p_eval = min(cur_p - 2e-4, p_eval)
        let k_cur = (*cur_s0.last().unwrap()).max(*cur_s1.last().unwrap());
        let p_score = (cur_p - 0.0002).max(0.198);
        let ch_sc = ChannelDD::new_from_p(DD::from_f64(p_score), k_cur, d_cut);
        let mod_sc = CombModelDD::new(&ch_sc, m_mod, [0, 1], cur_s0.clone(), cur_s1.clone());
        let (ic_base, _, _, _, _, _) = mod_sc.eval_and_grad(cur_w0, &cur_c0, &cur_c1, false);

        let mut scores: Vec<(usize, f64)> = Vec::with_capacity(cur_s0.len());
        // PIN the critical vacuum-boundary teeth (first 5 pairs: n = 0,1, M,M+1, ..., 4M,4M+1)
        // because single-tooth zeroing without moment rebalancing systematically under-scores tiny-amplitude vacuum teeth!
        let n_pin = 5usize.min(tgt_l);
        for j in 0..cur_s0.len() {
            if j < n_pin {
                scores.push((j, 1e99));
                continue;
            }
            let mut t0 = cur_c0.clone();
            let mut t1 = cur_c1.clone();
            t0[j] = DD::ZERO;
            t1[j] = DD::ZERO;
            let (ic_drop, _, _, _, _, _) = mod_sc.eval_and_grad(cur_w0, &t0, &t1, false);
            // Loss = ic_base - ic_drop (smallest loss => least important tooth!)
            let loss = ic_base.sub(ic_drop).to_f64();
            scores.push((j, loss));
        }
        // Sort ascending by loss; drop the n_drop least-important pairs!
        scores.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let n_drop = cur_s0.len() - tgt_l;
        let mut drop_flags = vec![false; cur_s0.len()];
        for &(j, _) in scores.iter().take(n_drop) {
            drop_flags[j] = true;
        }
        let mut ns0 = Vec::with_capacity(tgt_l);
        let mut ns1 = Vec::with_capacity(tgt_l);
        let mut nc0 = Vec::with_capacity(tgt_l);
        let mut nc1 = Vec::with_capacity(tgt_l);
        for j in 0..cur_s0.len() {
            if !drop_flags[j] {
                ns0.push(cur_s0[j]);
                ns1.push(cur_s1[j]);
                nc0.push(cur_c0[j]);
                nc1.push(cur_c1[j]);
            }
        }
        // Renormalize & re-optimize in DD!
        let n0 = nc0.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
        let n1 = nc1.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
        for x in &mut nc0 { *x = x.div(n0); }
        for x in &mut nc1 { *x = x.div(n1); }

        let (p_th, ic_m, wn, c0n, c1n) = optimize_support_crossing(
            m_mod, &ns0, &ns1, d_cut, cur_w0, nc0, nc1,
            &[(p_score, 100), (p_eval, 130)],
        );
        cur_s0 = ns0; cur_s1 = ns1; cur_c0 = c0n; cur_c1 = c1n; cur_w0 = wn; cur_p = p_th;

        let u = cur_s0.len() + cur_s1.len();
        let nbs = (cur_s0.iter().sum::<usize>() + cur_s1.iter().sum::<usize>()) as f64 / (u as f64);
        let (t_est, g2) = estimate_check_time(u, d_cut, nbs, m_mod, ic_m.to_f64());
        let mark = if p_th > 0.2029161 { " *** BEATS RECORD ***" } else { "" };
        println!(
            "  [PRUNED] M={} U={:2} (L={:2}) D={:3} | nbar={:5.1} | p_th={:.7} | Ic(th-1e-4)={} | T_check~{:5.0}s ({}) ({:.1}s){}",
            m_mod, u, tgt_l, d_cut, mean_n(&cur_s0, &cur_c0), p_th, ic_m.format_sci(4),
            t_est, if g2 { "G2" } else { "G1" }, t_stage.elapsed().as_secs_f64(), mark
        );
        println!("    kept s0: {:?}", cur_s0);

        if p_th > 0.2029161 && u <= 52 {
            // Also test tighter D_cut values immediately on this compact winner!
            let k_cur2 = (*cur_s0.last().unwrap()).max(*cur_s1.last().unwrap());
            for &d_test in &[120usize, 135, 150, 165, 180] {
                if d_test >= d_cut || d_test <= k_cur2 { continue; }
                let p_d = find_threshold_for_state(m_mod, [0, 1], &cur_s0, &cur_s1, cur_w0, &cur_c0, &cur_c1, k_cur2, d_test, 0.2015, p_th + 0.0005);
                let ch_d = ChannelDD::new_from_p(DD::from_f64(0.2029161), k_cur2, d_test);
                let mod_d = CombModelDD::new(&ch_d, m_mod, [0, 1], cur_s0.clone(), cur_s1.clone());
                let (ic_rec_d, _, _, _, _, _) = mod_d.eval_and_grad(cur_w0, &cur_c0, &cur_c1, false);
                let (td, g2d) = estimate_check_time(u, d_test, nbs, m_mod, ic_rec_d.to_f64());
                let m2 = if p_d > 0.2029161 && td <= 155.0 { " <== UNDER 150s L3!!" } else { "" };
                println!(
                    "      D-sweep D={:3}: p_th={:.7} Ic(rec)={} T_check~{:5.0}s ({}){}",
                    d_test, p_d, ic_rec_d.format_sci(4), td, if g2d { "G2" } else { "G1" }, m2
                );
            }
            let fname = format!(r"theory\{}_U{}.txt", save_prefix, u);
            save_best_state_txt(&fname, m_mod, d_cut, p_th, cur_w0, &cur_s0, &cur_c0, &cur_s1, &cur_c1);
        }
    }
}

fn run_pareto_probe() {
    println!("\n=== EXPERIMENT 2: SPARSITY-VS-p_th PARETO FRONTIER (DIRECT THRESHOLD MAXIMIZER, T_check <= 150s!) ===");

    // Build comprehensive list of compact supports across M=3, M=4, M=5:
    // (label, save_tag, M, s0, D_cut, nbar_init)
    let mut configs: Vec<(String, String, usize, Vec<usize>, usize, f64)> = Vec::new();

    // A. M=3 contiguous from n=0: U = 24, 30, 36, 44, 52, 60 (L = 12, 15, 18, 22, 26, 30)
    for &(l_each, d_cut, nb) in &[
        (12usize, 100usize, 19.0f64),
        (15, 120, 25.0),
        (18, 135, 31.0),
        (22, 150, 39.0),
        (26, 165, 47.0),
        (30, 180, 55.0),
    ] {
        let s0: Vec<usize> = (0..l_each).map(|j| 3 * j).collect();
        configs.push((
            format!("M=3 contig U={:2} (0..{:3})", 2 * l_each, s0.last().unwrap() + 1),
            format!("m3_contig_U{}", 2 * l_each),
            3, s0, d_cut, nb,
        ));
    }

    // B. M=3 hybrid supports (vacuum tail + compact bulk window with gap, stride-6, and no-tail control!)
    configs.push((
        "M=3 tail(0..9)+bulk(24..54) U=30".to_string(), "m3_gap_U30".to_string(),
        3, vec![0,3,6,9, 24,27,30,33,36,39,42,45,48,51,54], 135, 38.0,
    ));
    configs.push((
        "M=3 tail(0..12)+bulk(30..66) U=36".to_string(), "m3_gap_U36".to_string(),
        3, vec![0,3,6,9,12, 30,33,36,39,42,45,48,51,54,57,60,63,66], 150, 48.0,
    ));
    configs.push((
        "M=3 tail(0..15)+bulk(30..75) U=44".to_string(), "m3_gap_U44".to_string(),
        3, vec![0,3,6,9,12,15, 30,33,36,39,42,45,48,51,54,57,60,63,66,69,72,75], 165, 54.0,
    ));
    configs.push((
        "M=3 tail(0..15)+stride6 U=36".to_string(), "m3_str6_U36".to_string(),
        3, vec![0,3,6,9,12,15, 18,24,30,36,42,48,54,60,66,72,78,84], 155, 48.0,
    ));
    configs.push((
        "M=3 NO-TAIL bulk(18..81) U=44".to_string(), "m3_notail_U44".to_string(),
        3, (6..28).map(|j| 3 * j).collect(), 165, 52.0,
    ));

    // C. M=4 contiguous from n=0: U = 24, 30, 36, 44, 52, 60 (1/16 Gear-2 eigh speedup!!)
    for &(l_each, d_cut, nb) in &[
        (12usize, 125usize, 26.0f64),
        (15, 150, 34.0),
        (18, 175, 42.0),
        (22, 200, 53.0),
        (26, 225, 64.0),
        (30, 250, 75.0),
    ] {
        let s0: Vec<usize> = (0..l_each).map(|j| 4 * j).collect();
        configs.push((
            format!("M=4 contig U={:2} (0..{:3})", 2 * l_each, s0.last().unwrap() + 1),
            format!("m4_contig_U{}", 2 * l_each),
            4, s0, d_cut, nb,
        ));
    }
    // M=4 hybrid tail+bulk
    configs.push((
        "M=4 tail(0..16)+bulk(40..88) U=36".to_string(), "m4_gap_U36".to_string(),
        4, vec![0,4,8,12,16, 40,44,48,52,56,60,64,68,72,76,80,84,88], 185, 62.0,
    ));
    configs.push((
        "M=4 tail(0..20)+bulk(40..100) U=44".to_string(), "m4_gap_U44".to_string(),
        4, vec![0,4,8,12,16,20, 40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100], 200, 70.0,
    ));

    // D. M=5 contiguous from n=0: U = 30, 36, 44, 52, 60 (1/25 Gear-2 eigh speedup!!)
    for &(l_each, d_cut, nb) in &[
        (15usize, 175usize, 44.0f64),
        (18, 200, 54.0),
        (22, 230, 68.0),
        (26, 260, 82.0),
        (30, 290, 96.0),
    ] {
        let s0: Vec<usize> = (0..l_each).map(|j| 5 * j).collect();
        configs.push((
            format!("M=5 contig U={:2} (0..{:3})", 2 * l_each, s0.last().unwrap() + 1),
            format!("m5_contig_U{}", 2 * l_each),
            5, s0, d_cut, nb,
        ));
    }
    configs.push((
        "M=5 tail(0..20)+bulk(50..125) U=44".to_string(), "m5_gap_U44".to_string(),
        5, vec![0,5,10,15,20, 50,55,60,65,70,75,80,85,90,95,100,105,110,115,120,125,130], 240, 88.0,
    ));

    let n_cfg = configs.len();
    let results: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(vec![None; n_cfg]));
    let next_idx = Arc::new(Mutex::new(0usize));
    let n_threads = 8usize;

    thread::scope(|scope| {
        for _ in 0..n_threads {
            let cfg_ref = &configs;
            let res_ref = Arc::clone(&results);
            let idx_ref = Arc::clone(&next_idx);
            scope.spawn(move || {
                let p_rec = 0.2029161f64;
                loop {
                    let i = {
                        let mut guard = idx_ref.lock().unwrap();
                        if *guard >= n_cfg { break; }
                        let cur = *guard;
                        *guard += 1;
                        cur
                    };
                    let (ref label, ref tag, m_mod, ref s0, d_cut, nb_init) = cfg_ref[i];
                    let s1: Vec<usize> = s0.iter().map(|&n| n + 1).collect();
                    let k_max = *s1.last().unwrap();
                    let t0 = Instant::now();
                    let sig_ref = 1.38 * nb_init.sqrt();
                    let k_scale = k_max as f64;
                    let mut pvec = vec![DD::ZERO; ENV_DIM];
                    pvec[0] = DD::from_f64((0.45f64 / 0.55f64).ln());

                    let t0_arr: Vec<Vec<DD>> = s0.iter().map(|&n| cheb_basis(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
                    let t1_arr: Vec<Vec<DD>> = s1.iter().map(|&n| cheb_basis(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
                    let (mut w0, mut c0, mut c1, _, _, _, _) = eval_envelope_state(&pvec, s0, &s1, nb_init, sig_ref, k_scale, &t0_arr, &t1_arr);
                    let n0 = c0.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
                    let n1 = c1.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
                    for v in &mut c0 { *v = v.div(n0); }
                    for v in &mut c1 { *v = v.div(n1); }

                    let p_init = find_threshold_for_state(m_mod, [0, 1], s0, &s1, w0, &c0, &c1, k_max, d_cut, 0.190, 0.205);
                    let mut p_center = p_init.clamp(0.184, 0.214);

                    // 2-stage UNTETHERED Direct Threshold-Ratio Maximizer so nbar optimizes freely inside U!
                    for stage in 0..2 {
                        let dp = if stage == 0 { 0.0005 } else { 0.0003 };
                        let p_hi = (p_center + 0.5 * dp).min(0.218);
                        let p_lo = (p_center - 0.5 * dp).max(0.182);
                        let ch_hi = ChannelDD::new_from_p(DD::from_f64(p_hi), k_max, d_cut);
                        let ch_lo = ChannelDD::new_from_p(DD::from_f64(p_lo), k_max, d_cut);
                        let mod_hi = CombModelDD::new(&ch_hi, m_mod, [0, 1], s0.clone(), s1.clone());
                        let mod_lo = CombModelDD::new(&ch_lo, m_mod, [0, 1], s0.clone(), s1.clone());
                        let iters = if stage == 0 { 60 } else { 55 };
                        let (_px, pv_new, wn, c0n, c1n) = lbfgs_threshold_envelope_dd(
                            &mod_hi, &mod_lo, p_hi - p_lo, pvec, nb_init, sig_ref, k_scale,
                            iters, None, 0.0, false,
                        );
                        pvec = pv_new; w0 = wn; c0 = c0n; c1 = c1n;
                        let p_new = find_threshold_for_state(
                            m_mod, [0, 1], s0, &s1, w0, &c0, &c1, k_max, d_cut,
                            (p_center - 0.002).max(0.181), (p_center + 0.008).min(0.218),
                        );
                        p_center = p_new.clamp(0.181, 0.217);
                    }
                    let p_th = p_center;

                    let ch_m = ChannelDD::new_from_p(DD::from_f64((p_th - 1e-4).max(0.180)), k_max, d_cut);
                    let mod_m = CombModelDD::new(&ch_m, m_mod, [0, 1], s0.clone(), s1.clone());
                    let (ic_m, _, _, _, _, _) = mod_m.eval_and_grad(w0, &c0, &c1, false);

                    let u = s0.len() + s1.len();
                    let nbs = (s0.iter().sum::<usize>() + s1.iter().sum::<usize>()) as f64 / (u as f64);
                    let (t_est, g2) = estimate_check_time(u, d_cut, nbs, m_mod, ic_m.to_f64());
                    let mark = if p_th > p_rec { " *** BEATS RECORD ***" } else { "" };

                    let mut out_block = format!(
                        "  {:34} | D={:3} | nbar={:5.1} | p_th={:.7} | Ic(th-1e-4)={} | T_check~{:5.0}s ({}) ({:.1}s){}",
                        label, d_cut, mean_n(s0, &c0), p_th, ic_m.format_sci(3),
                        t_est, if g2 { "G2" } else { "G1" }, t0.elapsed().as_secs_f64(), mark
                    );

                    // If it beats record, sweep tighter D_cut values & save witness!
                    if p_th > p_rec {
                        let mut best_d_under = d_cut;
                        let mut best_p_under = p_th;
                        for &d_t in &[100usize, 115, 130, 145, 160, 175, 190, 210, 230] {
                            if d_t >= d_cut || d_t <= k_max + 8 { continue; }
                            let p_d = find_threshold_for_state(m_mod, [0, 1], s0, &s1, w0, &c0, &c1, k_max, d_t, 0.201, p_th + 0.0005);
                            let ch_d = ChannelDD::new_from_p(DD::from_f64(p_rec), k_max, d_t);
                            let mod_d = CombModelDD::new(&ch_d, m_mod, [0, 1], s0.clone(), s1.clone());
                            let (ic_rd, _, _, _, _, _) = mod_d.eval_and_grad(w0, &c0, &c1, false);
                            let (td, g2d) = estimate_check_time(u, d_t, nbs, m_mod, ic_rd.to_f64());
                            let m2 = if p_d > p_rec && td <= 155.0 { " <== UNDER 150s L3!!" } else { "" };
                            out_block.push_str(&format!(
                                "\n      D-sweep D={:3}: p_th={:.7} Ic(rec)={} T_check~{:5.0}s ({}){}",
                                d_t, p_d, ic_rd.format_sci(3), td, if g2d { "G2" } else { "G1" }, m2
                            ));
                            if p_d > p_rec && td < estimate_check_time(u, best_d_under, nbs, m_mod, ic_m.to_f64()).0 {
                                best_d_under = d_t;
                                best_p_under = p_d;
                            }
                        }
                        let fname = format!(r"theory\pareto_{}.txt", tag);
                        save_best_state_txt(&fname, m_mod, best_d_under, best_p_under, w0, s0, &c0, &s1, &c1);
                    }
                    println!("{}", out_block);
                    res_ref.lock().unwrap()[i] = Some(out_block);
                }
            });
        }
    });

    println!("\n--- ORDERED PARETO SUMMARY ---");
    for line in results.lock().unwrap().iter().flatten() {
        println!("{}", line);
    }
}

// ======================== 17-Param Shared-Envelope Chebyshev DD-BFGS ========================
//
// Physics breakthrough: By Poisson summation, evaluating the SAME smooth function f(n) on
// n == r0 (mod M) and n == r1 (mod M) automatically matches ALL moments E[n^k]_0 == E[n^k]_1
// to O(exp(-2*pi^2*sig^2/M^2)) ~ 1e-100! This eliminates the kappa ~ 1e10 stiff moment-mismatch
// valley of raw Fock amplitudes and lets 17-parameter DD-BFGS converge superlinearly in ~40 iters!

const N_CHEB_LOG: usize = 8;  // T_1 .. T_8 in log-envelope
const N_CHEB_POLY: usize = 4; // T_1 .. T_4 in polynomial prefactor (captures Airy sign-flip!)
const N_VAC_TWEAK: usize = 4; // multiplicative exp(d) tweaks on c0[0], c0[1], c1[0], c1[1]
const ENV_DIM: usize = 1 + N_CHEB_LOG + N_CHEB_POLY + N_VAC_TWEAK; // 17 params total

fn cheb_basis(s: f64, max_k: usize) -> Vec<DD> {
    let mut t = vec![DD::ZERO; max_k + 1];
    let sd = DD::from_f64(s);
    t[0] = DD::ONE;
    if max_k >= 1 { t[1] = sd; }
    for k in 2..=max_k {
        t[k] = sd.mul_f64(2.0).mul(t[k - 1]).sub(t[k - 2]);
    }
    t
}

fn eval_envelope_state(
    pvec: &[DD],
    s0: &[usize],
    s1: &[usize],
    nbar_ref: f64,
    sig_ref: f64,
    k_scale: f64,
    t0: &[Vec<DD>],
    t1: &[Vec<DD>],
) -> (DD, Vec<DD>, Vec<DD>, Vec<DD>, Vec<DD>, Vec<DD>, Vec<DD>) {
    // Returns (w0, c0, c1, exp0, poly0, exp1, poly1)
    let lg = pvec[0];
    let lg_c = if lg.hi < -2.2 { DD::from_f64(-2.2) } else if lg.hi > 2.2 { DD::from_f64(2.2) } else { lg };
    let w0 = DD::ONE.div(DD::ONE.add(lg_c.neg().exp()));
    let _ = k_scale;

    let build_one = |idx: &[usize], ts: &[Vec<DD>], v_off: usize| -> (Vec<DD>, Vec<DD>, Vec<DD>) {
        let len = idx.len();
        let mut c = Vec::with_capacity(len);
        let mut ex = Vec::with_capacity(len);
        let mut py = Vec::with_capacity(len);
        // Compute max exponent first so exp() never overflows/underflows!
        let mut log_vals = Vec::with_capacity(len);
        let mut max_lv = -1e300f64;
        for (i, &n) in idx.iter().enumerate() {
            let u = ((n as f64) - nbar_ref) / sig_ref;
            let mut lv = DD::from_f64(-0.25 * u * u);
            for k in 1..=N_CHEB_LOG {
                lv = lv.add(pvec[k].mul(ts[i][k]));
            }
            if i == 0 {
                lv = lv.add(pvec[1 + N_CHEB_LOG + N_CHEB_POLY + v_off]);
            } else if i == 1 {
                lv = lv.add(pvec[1 + N_CHEB_LOG + N_CHEB_POLY + v_off + 1]);
            }
            if lv.hi > max_lv { max_lv = lv.hi; }
            log_vals.push(lv);
        }
        let shift = DD::from_f64(max_lv);
        for i in 0..len {
            let e_val = log_vals[i].sub(shift).exp();
            let mut p_val = DD::ONE;
            for j in 1..=N_CHEB_POLY {
                p_val = p_val.add(pvec[1 + N_CHEB_LOG + j - 1].mul(ts[i][j]));
            }
            ex.push(e_val);
            py.push(p_val);
            c.push(e_val.mul(p_val));
        }
        (c, ex, py)
    };

    let (c0, exp0, poly0) = build_one(s0, t0, 0);
    let (c1, exp1, poly1) = build_one(s1, t1, 2);
    (w0, c0, c1, exp0, poly0, exp1, poly1)
}

fn lbfgs_envelope_dd(
    model: &CombModelDD,
    mut pvec: Vec<DD>,
    nbar_ref: f64,
    sig_ref: f64,
    k_scale: f64,
    max_iter: usize,
    nbar_target: Option<f64>,
    tether_strength: f64,
    verbose: bool,
) -> (DD, Vec<DD>, DD, Vec<DD>, Vec<DD>) {
    let l0 = model.in_idx[0].len();
    let l1 = model.in_idx[1].len();
    let t0: Vec<Vec<DD>> = model.in_idx[0].iter().map(|&n| cheb_basis(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
    let t1: Vec<Vec<DD>> = model.in_idx[1].iter().map(|&n| cheb_basis(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();

    let eval_obj = |pv: &[DD]| -> (DD, DD, Vec<DD>) {
        let (w0, c0, c1, exp0, poly0, exp1, poly1) = eval_envelope_state(pv, &model.in_idx[0], &model.in_idx[1], nbar_ref, sig_ref, k_scale, &t0, &t1);
        let (ic, _sb, _srb, gw0, mut gr0, mut gr1) = model.eval_and_grad(w0, &c0, &c1, true);
        let mut loss = ic.neg();
        // Flip sign of gr0, gr1 to gradient of loss = -Ic
        for v in &mut gr0 { *v = v.neg(); }
        for v in &mut gr1 { *v = v.neg(); }

        // Optional average-energy tether
        if let Some(nt) = nbar_target {
            if tether_strength > 0.0 {
                let norm0_sq = c0.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z)));
                let norm1_sq = c1.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z)));
                let mut nb0 = DD::ZERO;
                for i in 0..l0 { nb0 = nb0.add(DD::from_f64(model.in_idx[0][i] as f64).mul(c0[i]).mul(c0[i])); }
                nb0 = nb0.div(norm0_sq);
                let mut nb1 = DD::ZERO;
                for i in 0..l1 { nb1 = nb1.add(DD::from_f64(model.in_idx[1][i] as f64).mul(c1[i]).mul(c1[i])); }
                nb1 = nb1.div(norm1_sq);
                let d_avg = nb0.add(nb1).mul_f64(0.5).sub(DD::from_f64(nt));
                let lam = DD::from_f64(tether_strength);
                loss = loss.add(lam.mul(d_avg).mul(d_avg));
                let fac0 = lam.mul_f64(2.0).mul(d_avg).div(norm0_sq);
                for i in 0..l0 {
                    let ni = DD::from_f64(model.in_idx[0][i] as f64);
                    gr0[i] = gr0[i].add(fac0.mul(ni.sub(nb0)).mul(c0[i]));
                }
                let fac1 = lam.mul_f64(2.0).mul(d_avg).div(norm1_sq);
                for i in 0..l1 {
                    let ni = DD::from_f64(model.in_idx[1][i] as f64);
                    gr1[i] = gr1[i].add(fac1.mul(ni.sub(nb1)).mul(c1[i]));
                }
            }
        }

        // Chain rule back to 17 envelope params!
        let mut g = vec![DD::ZERO; ENV_DIM];
        // w0 param
        g[0] = gw0.mul(w0).mul(DD::ONE.sub(w0)).neg();
        if pv[0].hi > 2.0 {
            let ex = pv[0].sub(DD::from_f64(2.0));
            let wall = DD::from_f64(1e-6);
            loss = loss.add(wall.mul(ex).mul(ex));
            g[0] = g[0].add(wall.mul_f64(2.0).mul(ex));
        } else if pv[0].hi < -2.0 {
            let ex = pv[0].add(DD::from_f64(2.0));
            let wall = DD::from_f64(1e-6);
            loss = loss.add(wall.mul(ex).mul(ex));
            g[0] = g[0].add(wall.mul_f64(2.0).mul(ex));
        }
        // State 0 contributions: dc0[i]/d(theta_k) = c0[i] * T_k; dc0[i]/d(beta_j) = exp0[i] * T_j
        for i in 0..l0 {
            let gc = gr0[i].mul(c0[i]);
            let ge = gr0[i].mul(exp0[i]);
            for k in 1..=N_CHEB_LOG {
                g[k] = g[k].add(gc.mul(t0[i][k]));
            }
            for j in 1..=N_CHEB_POLY {
                g[1 + N_CHEB_LOG + j - 1] = g[1 + N_CHEB_LOG + j - 1].add(ge.mul(t0[i][j]));
            }
            if i == 0 {
                g[1 + N_CHEB_LOG + N_CHEB_POLY] = g[1 + N_CHEB_LOG + N_CHEB_POLY].add(gc);
            } else if i == 1 {
                g[1 + N_CHEB_LOG + N_CHEB_POLY + 1] = g[1 + N_CHEB_LOG + N_CHEB_POLY + 1].add(gc);
            }
        }
        // State 1 contributions
        for i in 0..l1 {
            let gc = gr1[i].mul(c1[i]);
            let ge = gr1[i].mul(exp1[i]);
            for k in 1..=N_CHEB_LOG {
                g[k] = g[k].add(gc.mul(t1[i][k]));
            }
            for j in 1..=N_CHEB_POLY {
                g[1 + N_CHEB_LOG + j - 1] = g[1 + N_CHEB_LOG + j - 1].add(ge.mul(t1[i][j]));
            }
            if i == 0 {
                g[1 + N_CHEB_LOG + N_CHEB_POLY + 2] = g[1 + N_CHEB_LOG + N_CHEB_POLY + 2].add(gc);
            } else if i == 1 {
                g[1 + N_CHEB_LOG + N_CHEB_POLY + 3] = g[1 + N_CHEB_LOG + N_CHEB_POLY + 3].add(gc);
            }
        }
        let _ = (poly0, poly1);
        (loss, ic, g)
    };

    let dot = |a: &[DD], b: &[DD]| -> DD {
        let mut acc = DD::ZERO;
        for i in 0..a.len() { acc = acc.add(a[i].mul(b[i])); }
        acc
    };

    let (mut f, mut best_ic, mut g) = eval_obj(&pvec);
    let mut best_f = f;
    let mut best_p = pvec.clone();
    let is_tethered = nbar_target.is_some() && tether_strength > 0.0;
    let m_hist = 40usize;
    let mut s_hist: Vec<Vec<DD>> = Vec::new();
    let mut y_hist: Vec<Vec<DD>> = Vec::new();
    let mut rho_hist: Vec<DD> = Vec::new();
    let mut total_evals = 1usize;

    for it in 0..max_iter {
        let gnorm = dot(&g, &g).sqrt();
        if verbose && (it % 10 == 0 || it + 1 == max_iter) {
            let (wv, c0v, c1v, _, _, _, _) = eval_envelope_state(&pvec, &model.in_idx[0], &model.in_idx[1], nbar_ref, sig_ref, k_scale, &t0, &t1);
            let n0 = c0v.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
            println!(
                "    [ENV] it={:3} evals={:3} Ic={} |g|={} w0={:.5} nb=({:.3},{:.3}) c0[0]={}",
                it, total_evals, best_ic.format_sci(6), gnorm.format_sci(3), wv.to_f64(),
                mean_n(&model.in_idx[0], &c0v), mean_n(&model.in_idx[1], &c1v), c0v[0].div(n0).format_sci(3)
            );
        }
        if gnorm.hi < 1e-120 { break; }
        let mut q = g.clone();
        let k_len = s_hist.len();
        let mut alphas = vec![DD::ZERO; k_len];
        for i in (0..k_len).rev() {
            let a = rho_hist[i].mul(dot(&s_hist[i], &q));
            alphas[i] = a;
            for j in 0..ENV_DIM { q[j] = q[j].sub(a.mul(y_hist[i][j])); }
        }
        let gamma = if k_len > 0 {
            let sy = dot(&s_hist[k_len - 1], &y_hist[k_len - 1]);
            let yy = dot(&y_hist[k_len - 1], &y_hist[k_len - 1]);
            if yy.hi > 1e-260 { sy.div(yy) } else { DD::from_f64(0.05).div(gnorm) }
        } else {
            DD::from_f64(0.05).div(gnorm)
        };
        let mut r: Vec<DD> = q.iter().map(|&v| v.mul(gamma)).collect();
        for i in 0..k_len {
            let beta = rho_hist[i].mul(dot(&y_hist[i], &r));
            let diff = alphas[i].sub(beta);
            for j in 0..ENV_DIM { r[j] = r[j].add(s_hist[i][j].mul(diff)); }
        }
        let mut dir: Vec<DD> = r.iter().map(|&v| v.neg()).collect();
        let mut dg = dot(&dir, &g);
        if dg.hi >= 0.0 {
            s_hist.clear(); y_hist.clear(); rho_hist.clear();
            let sc = DD::from_f64(0.05).div(gnorm);
            dir = g.iter().map(|&v| v.mul(sc).neg()).collect();
            dg = dot(&dir, &g);
        }
        let dnorm = dot(&dir, &dir).sqrt();
        if dnorm.hi > 1.0 {
            let sc = DD::from_f64(1.0).div(dnorm);
            for v in &mut dir { *v = v.mul(sc); }
            dg = dg.mul(sc);
        }

        let mut step = DD::ONE;
        let c1_armijo = DD::from_f64(1e-4);
        let mut accepted = false;
        let mut p_new = vec![DD::ZERO; ENV_DIM];
        let mut f_new = f;
        let mut ic_new = best_ic;
        let mut g_new = g.clone();
        for _ls in 0..24 {
            for j in 0..ENV_DIM { p_new[j] = pvec[j].add(step.mul(dir[j])); }
            let (fn_, icn, gn) = eval_obj(&p_new);
            total_evals += 1;
            if fn_.lt(f.add(c1_armijo.mul(step).mul(dg))) {
                f_new = fn_; ic_new = icn; g_new = gn;
                accepted = true;
                break;
            }
            step = step.mul_f64(0.35);
        }
        if !accepted {
            if !s_hist.is_empty() {
                s_hist.clear(); y_hist.clear(); rho_hist.clear();
                continue;
            }
            break;
        }
        let s_vec: Vec<DD> = (0..ENV_DIM).map(|j| p_new[j].sub(pvec[j])).collect();
        let y_vec: Vec<DD> = (0..ENV_DIM).map(|j| g_new[j].sub(g[j])).collect();
        let sy = dot(&s_vec, &y_vec);
        let sn = dot(&s_vec, &s_vec).sqrt();
        let yn = dot(&y_vec, &y_vec).sqrt();
        if sy.gt(sn.mul(yn).mul_f64(1e-14)) && sy.hi > 0.0 {
            if s_hist.len() == m_hist {
                s_hist.remove(0); y_hist.remove(0); rho_hist.remove(0);
            }
            rho_hist.push(DD::ONE.div(sy));
            s_hist.push(s_vec);
            y_hist.push(y_vec);
        }
        pvec = p_new;
        f = f_new;
        g = g_new;
        if is_tethered {
            if f_new.lt(best_f) { best_f = f_new; best_ic = ic_new; best_p = pvec.clone(); }
        } else if ic_new.gt(best_ic) {
            best_ic = ic_new; best_f = f_new; best_p = pvec.clone();
        }
    }

    let (w0, mut c0, mut c1, _, _, _, _) = eval_envelope_state(&best_p, &model.in_idx[0], &model.in_idx[1], nbar_ref, sig_ref, k_scale, &t0, &t1);
    let n0 = c0.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    let n1 = c1.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    for v in &mut c0 { *v = v.div(n0); }
    for v in &mut c1 { *v = v.div(n1); }
    (best_ic, best_p, w0, c0, c1)
}

fn lbfgs_threshold_envelope_dd(
    model_hi: &CombModelDD,
    model_lo: &CombModelDD,
    dp: f64,
    mut pvec: Vec<DD>,
    nbar_ref: f64,
    sig_ref: f64,
    k_scale: f64,
    max_iter: usize,
    nbar_target: Option<f64>,
    tether_nbar: f64, // in units of p_th per photon^2, e.g. 1e-4 => 1 photon drift costs 1e-4 in p_th!
    verbose: bool,
) -> (DD, Vec<DD>, DD, Vec<DD>, Vec<DD>) {
    // Directly maximizes the exact scale-invariant threshold proxy:
    //   P_proxy(psi) = dp * I_hi / (I_lo - I_hi)  ~  p_th(psi) - p_hi
    // where p_lo = p_hi - dp. The exponentially tiny vacuum-overlap prefactor A(psi) CANCELS
    // identically between numerator and denominator! Immune to BOTH fat-tail trap (Ic > 0) AND
    // dead-basin collapse (Ic < 0)!
    let l0 = model_hi.in_idx[0].len();
    let l1 = model_hi.in_idx[1].len();
    let t0: Vec<Vec<DD>> = model_hi.in_idx[0].iter().map(|&n| cheb_basis(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
    let t1: Vec<Vec<DD>> = model_hi.in_idx[1].iter().map(|&n| cheb_basis(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
    let dp_dd = DD::from_f64(dp);

    let eval_obj = |pv: &[DD]| -> (DD, DD, Vec<DD>) {
        let (w0, c0, c1, exp0, _poly0, exp1, _poly1) = eval_envelope_state(pv, &model_hi.in_idx[0], &model_hi.in_idx[1], nbar_ref, sig_ref, k_scale, &t0, &t1);
        let (i_hi, _, _, gw_hi, gr0_hi, gr1_hi) = model_hi.eval_and_grad(w0, &c0, &c1, true);
        let (i_lo, _, _, gw_lo, gr0_lo, gr1_lo) = model_lo.eval_and_grad(w0, &c0, &c1, true);
        let denom = i_lo.sub(i_hi);
        // Guard against degenerate denom <= 0 (should never happen near crossing!)
        if denom.hi <= 1e-200 {
            return (DD::from_f64(1e3), DD::from_f64(-1e3), vec![DD::ZERO; ENV_DIM]);
        }
        // p_proxy = dp * i_hi / (i_lo - i_hi); loss = -p_proxy
        let p_proxy = dp_dd.mul(i_hi).div(denom);
        let mut loss = p_proxy.neg();

        // Quotient rule: d(p_proxy)/dx = dp * (i_lo * di_hi - i_hi * di_lo) / denom^2
        // So d(loss)/dx = -dp * (i_lo * di_hi - i_hi * di_lo) / denom^2
        let inv_d2 = dp_dd.div(denom.mul(denom));
        let coef_hi = i_lo.mul(inv_d2).neg();
        let coef_lo = i_hi.mul(inv_d2);

        let gw_tot = coef_hi.mul(gw_hi).add(coef_lo.mul(gw_lo));
        let mut gr0: Vec<DD> = (0..l0).map(|i| coef_hi.mul(gr0_hi[i]).add(coef_lo.mul(gr0_lo[i]))).collect();
        let mut gr1: Vec<DD> = (0..l1).map(|i| coef_hi.mul(gr1_hi[i]).add(coef_lo.mul(gr1_lo[i]))).collect();

        if let Some(nt) = nbar_target {
            if tether_nbar > 0.0 {
                let norm0_sq = c0.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z)));
                let norm1_sq = c1.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z)));
                let mut nb0 = DD::ZERO;
                for i in 0..l0 { nb0 = nb0.add(DD::from_f64(model_hi.in_idx[0][i] as f64).mul(c0[i]).mul(c0[i])); }
                nb0 = nb0.div(norm0_sq);
                let mut nb1 = DD::ZERO;
                for i in 0..l1 { nb1 = nb1.add(DD::from_f64(model_hi.in_idx[1][i] as f64).mul(c1[i]).mul(c1[i])); }
                nb1 = nb1.div(norm1_sq);
                let d_avg = nb0.add(nb1).mul_f64(0.5).sub(DD::from_f64(nt));
                let lam = DD::from_f64(tether_nbar);
                loss = loss.add(lam.mul(d_avg).mul(d_avg));
                let fac0 = lam.mul_f64(2.0).mul(d_avg).div(norm0_sq);
                for i in 0..l0 {
                    let ni = DD::from_f64(model_hi.in_idx[0][i] as f64);
                    gr0[i] = gr0[i].add(fac0.mul(ni.sub(nb0)).mul(c0[i]));
                }
                let fac1 = lam.mul_f64(2.0).mul(d_avg).div(norm1_sq);
                for i in 0..l1 {
                    let ni = DD::from_f64(model_hi.in_idx[1][i] as f64);
                    gr1[i] = gr1[i].add(fac1.mul(ni.sub(nb1)).mul(c1[i]));
                }
            }
        }

        let mut g = vec![DD::ZERO; ENV_DIM];
        g[0] = gw_tot.mul(w0).mul(DD::ONE.sub(w0));
        if pv[0].hi > 2.0 {
            let ex = pv[0].sub(DD::from_f64(2.0));
            let wall = DD::from_f64(1e-2);
            loss = loss.add(wall.mul(ex).mul(ex));
            g[0] = g[0].add(wall.mul_f64(2.0).mul(ex));
        } else if pv[0].hi < -2.0 {
            let ex = pv[0].add(DD::from_f64(2.0));
            let wall = DD::from_f64(1e-2);
            loss = loss.add(wall.mul(ex).mul(ex));
            g[0] = g[0].add(wall.mul_f64(2.0).mul(ex));
        }
        for i in 0..l0 {
            let gc = gr0[i].mul(c0[i]);
            let ge = gr0[i].mul(exp0[i]);
            for k in 1..=N_CHEB_LOG { g[k] = g[k].add(gc.mul(t0[i][k])); }
            for j in 1..=N_CHEB_POLY { g[1 + N_CHEB_LOG + j - 1] = g[1 + N_CHEB_LOG + j - 1].add(ge.mul(t0[i][j])); }
            if i == 0 { g[1 + N_CHEB_LOG + N_CHEB_POLY] = g[1 + N_CHEB_LOG + N_CHEB_POLY].add(gc); }
            else if i == 1 { g[1 + N_CHEB_LOG + N_CHEB_POLY + 1] = g[1 + N_CHEB_LOG + N_CHEB_POLY + 1].add(gc); }
        }
        for i in 0..l1 {
            let gc = gr1[i].mul(c1[i]);
            let ge = gr1[i].mul(exp1[i]);
            for k in 1..=N_CHEB_LOG { g[k] = g[k].add(gc.mul(t1[i][k])); }
            for j in 1..=N_CHEB_POLY { g[1 + N_CHEB_LOG + j - 1] = g[1 + N_CHEB_LOG + j - 1].add(ge.mul(t1[i][j])); }
            if i == 0 { g[1 + N_CHEB_LOG + N_CHEB_POLY + 2] = g[1 + N_CHEB_LOG + N_CHEB_POLY + 2].add(gc); }
            else if i == 1 { g[1 + N_CHEB_LOG + N_CHEB_POLY + 3] = g[1 + N_CHEB_LOG + N_CHEB_POLY + 3].add(gc); }
        }
        (loss, p_proxy, g)
    };

    let dot = |a: &[DD], b: &[DD]| -> DD {
        let mut acc = DD::ZERO;
        for i in 0..a.len() { acc = acc.add(a[i].mul(b[i])); }
        acc
    };

    let (mut f, mut best_proxy, mut g) = eval_obj(&pvec);
    let mut best_f = f;
    let mut best_p = pvec.clone();
    let is_tethered = nbar_target.is_some() && tether_nbar > 0.0;
    let m_hist = 40usize;
    let mut s_hist: Vec<Vec<DD>> = Vec::new();
    let mut y_hist: Vec<Vec<DD>> = Vec::new();
    let mut rho_hist: Vec<DD> = Vec::new();
    let mut total_evals = 1usize;

    for it in 0..max_iter {
        let gnorm = dot(&g, &g).sqrt();
        if verbose && (it % 10 == 0 || it + 1 == max_iter) {
            let (wv, c0v, c1v, _, _, _, _) = eval_envelope_state(&pvec, &model_hi.in_idx[0], &model_hi.in_idx[1], nbar_ref, sig_ref, k_scale, &t0, &t1);
            let n0 = c0v.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
            println!(
                "    [PTH] it={:3} evals={:3} d_pth={:+.7} |g|={} w0={:.5} nb=({:.2},{:.2}) c0[0]={}",
                it, total_evals, best_proxy.to_f64(), gnorm.format_sci(3), wv.to_f64(),
                mean_n(&model_hi.in_idx[0], &c0v), mean_n(&model_hi.in_idx[1], &c1v), c0v[0].div(n0).format_sci(3)
            );
        }
        if gnorm.hi < 1e-12 { break; }
        let mut q = g.clone();
        let k_len = s_hist.len();
        let mut alphas = vec![DD::ZERO; k_len];
        for i in (0..k_len).rev() {
            let a = rho_hist[i].mul(dot(&s_hist[i], &q));
            alphas[i] = a;
            for j in 0..ENV_DIM { q[j] = q[j].sub(a.mul(y_hist[i][j])); }
        }
        let gamma = if k_len > 0 {
            let sy = dot(&s_hist[k_len - 1], &y_hist[k_len - 1]);
            let yy = dot(&y_hist[k_len - 1], &y_hist[k_len - 1]);
            if yy.hi > 1e-200 { sy.div(yy) } else { DD::from_f64(0.05).div(gnorm) }
        } else {
            DD::from_f64(0.05).div(gnorm)
        };
        let mut r: Vec<DD> = q.iter().map(|&v| v.mul(gamma)).collect();
        for i in 0..k_len {
            let beta = rho_hist[i].mul(dot(&y_hist[i], &r));
            let diff = alphas[i].sub(beta);
            for j in 0..ENV_DIM { r[j] = r[j].add(s_hist[i][j].mul(diff)); }
        }
        let mut dir: Vec<DD> = r.iter().map(|&v| v.neg()).collect();
        let mut dg = dot(&dir, &g);
        if dg.hi >= 0.0 {
            s_hist.clear(); y_hist.clear(); rho_hist.clear();
            let sc = DD::from_f64(0.05).div(gnorm);
            dir = g.iter().map(|&v| v.mul(sc).neg()).collect();
            dg = dot(&dir, &g);
        }
        let dnorm = dot(&dir, &dir).sqrt();
        if dnorm.hi > 1.0 {
            let sc = DD::from_f64(1.0).div(dnorm);
            for v in &mut dir { *v = v.mul(sc); }
            dg = dg.mul(sc);
        }

        let mut step = DD::ONE;
        let c1_armijo = DD::from_f64(1e-4);
        let mut accepted = false;
        let mut p_new = vec![DD::ZERO; ENV_DIM];
        let mut f_new = f;
        let mut px_new = best_proxy;
        let mut g_new = g.clone();
        for _ls in 0..20 {
            for j in 0..ENV_DIM { p_new[j] = pvec[j].add(step.mul(dir[j])); }
            let (fn_, pxn, gn) = eval_obj(&p_new);
            total_evals += 1;
            if fn_.lt(f.add(c1_armijo.mul(step).mul(dg))) {
                f_new = fn_; px_new = pxn; g_new = gn;
                accepted = true;
                break;
            }
            step = step.mul_f64(0.35);
        }
        if !accepted {
            if !s_hist.is_empty() {
                s_hist.clear(); y_hist.clear(); rho_hist.clear();
                continue;
            }
            break;
        }
        let s_vec: Vec<DD> = (0..ENV_DIM).map(|j| p_new[j].sub(pvec[j])).collect();
        let y_vec: Vec<DD> = (0..ENV_DIM).map(|j| g_new[j].sub(g[j])).collect();
        let sy = dot(&s_vec, &y_vec);
        let sn = dot(&s_vec, &s_vec).sqrt();
        let yn = dot(&y_vec, &y_vec).sqrt();
        if sy.gt(sn.mul(yn).mul_f64(1e-14)) && sy.hi > 0.0 {
            if s_hist.len() == m_hist {
                s_hist.remove(0); y_hist.remove(0); rho_hist.remove(0);
            }
            rho_hist.push(DD::ONE.div(sy));
            s_hist.push(s_vec);
            y_hist.push(y_vec);
        }
        pvec = p_new;
        f = f_new;
        g = g_new;
        if is_tethered {
            if f_new.lt(best_f) { best_f = f_new; best_proxy = px_new; best_p = pvec.clone(); }
        } else if px_new.gt(best_proxy) {
            best_proxy = px_new; best_f = f_new; best_p = pvec.clone();
        }
    }

    let (w0, mut c0, mut c1, _, _, _, _) = eval_envelope_state(&best_p, &model_hi.in_idx[0], &model_hi.in_idx[1], nbar_ref, sig_ref, k_scale, &t0, &t1);
    let n0 = c0.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    let n1 = c1.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    for v in &mut c0 { *v = v.div(n0); }
    for v in &mut c1 { *v = v.div(n1); }
    (best_proxy, best_p, w0, c0, c1)
}

fn run_diag() {
    println!("=== DIAGNOSTIC: DIRECT THRESHOLD-RATIO MAXIMIZER (17-PARAM CHEBYSHEV DD-BFGS) ON M=3 nbar=56.5 ===");
    let k_max = 145usize;
    let d_cut = 200usize;
    let s0 = build_comb_indices(3, 0, k_max);
    let s1 = build_comb_indices(3, 1, k_max);
    let nbar_tgt = 56.5f64;
    let sig_ref = 1.38 * nbar_tgt.sqrt();
    let k_scale = k_max as f64;
    let mut pvec = vec![DD::ZERO; ENV_DIM];
    pvec[0] = DD::from_f64((0.45f64 / 0.55f64).ln());

    let t0 = Instant::now();
    // Re-center (p_lo, p_hi) around current crossing across 2 stages — ONLY 50+50 iters!
    let mut p_center = 0.2015;
    let mut best_w0 = DD::from_f64(0.45);
    let mut best_c0 = vec![];
    let mut best_c1 = vec![];
    for stage in 0..2 {
        let dp = 0.0004;
        let p_hi = p_center + 0.5 * dp;
        let p_lo = p_center - 0.5 * dp;
        let ch_hi = ChannelDD::new_from_p(DD::from_f64(p_hi), k_max, d_cut);
        let ch_lo = ChannelDD::new_from_p(DD::from_f64(p_lo), k_max, d_cut);
        let mod_hi = CombModelDD::new(&ch_hi, 3, [0, 1], s0.clone(), s1.clone());
        let mod_lo = CombModelDD::new(&ch_lo, 3, [0, 1], s0.clone(), s1.clone());
        println!("  --- PTH Stage {} centered at p={:.5} (dp={:.4}) ---", stage, p_center, dp);
        let (_px, pv_new, w0, c0, c1) = lbfgs_threshold_envelope_dd(
            &mod_hi, &mod_lo, dp, pvec, nbar_tgt, sig_ref, k_scale,
            60, Some(nbar_tgt), 1e-4, true,
        );
        pvec = pv_new; best_w0 = w0; best_c0 = c0; best_c1 = c1;
        let p_new = find_threshold_for_state(3, [0, 1], &s0, &s1, best_w0, &best_c0, &best_c1, k_max, d_cut, p_center - 0.001, p_center + 0.006);
        println!(
            "  PTH Stage {} DONE ({:.1}s): NEW p_th={:.7} | w0={:.5} | nb=({:.3},{:.3}) | c0[0]={}",
            stage, t0.elapsed().as_secs_f64(), p_new, best_w0.to_f64(),
            mean_n(&s0, &best_c0), mean_n(&s1, &best_c1), best_c0[0].format_sci(3)
        );
        p_center = p_new;
    }
    let ch_rec = ChannelDD::new_from_p(DD::from_f64(0.2029161), k_max, d_cut);
    let mod_rec = CombModelDD::new(&ch_rec, 3, [0, 1], s0.clone(), s1.clone());
    let (ic_rec, _, _, _, _, _) = mod_rec.eval_and_grad(best_w0, &best_c0, &best_c1, false);
    println!("  FINAL DIRECT-THRESHOLD Ic(0.2029161) = {}", ic_rec.format_sci(6));
}

fn lbfgs_threshold_free_dd(
    model_hi: &CombModelDD,
    model_lo: &CombModelDD,
    dp: f64,
    mut w0: DD,
    mut c0: Vec<DD>,
    mut c1: Vec<DD>,
    max_iter: usize,
    m_hist: usize,
) -> (DD, DD, Vec<DD>, Vec<DD>) {
    // Full free-amplitude Direct Threshold-Ratio DD-BFGS: maximizes dp * I_hi / (I_lo - I_hi)
    // over ALL (1 + L0 + L1) variables directly (perfect for truncated / gapped compact supports!).
    let l0 = c0.len();
    let l1 = c1.len();
    let dim = 1 + l0 + l1;
    let dp_dd = DD::from_f64(dp);

    let mut x = Vec::with_capacity(dim);
    let logit0 = w0.div(DD::ONE.sub(w0)).ln();
    x.push(logit0);
    x.extend_from_slice(&c0);
    x.extend_from_slice(&c1);

    let eval_obj = |xv: &[DD]| -> (DD, DD, Vec<DD>) {
        let lg = xv[0];
        let lg_c = if lg.hi < -2.2 { DD::from_f64(-2.2) } else if lg.hi > 2.2 { DD::from_f64(2.2) } else { lg };
        let w = DD::ONE.div(DD::ONE.add(lg_c.neg().exp()));
        let (i_hi, _, _, gw_hi, gr0_hi, gr1_hi) = model_hi.eval_and_grad(w, &xv[1..1 + l0], &xv[1 + l0..], true);
        let (i_lo, _, _, gw_lo, gr0_lo, gr1_lo) = model_lo.eval_and_grad(w, &xv[1..1 + l0], &xv[1 + l0..], true);
        let denom = i_lo.sub(i_hi);
        if denom.hi <= 1e-200 {
            return (DD::from_f64(1e3), DD::from_f64(-1e3), vec![DD::ZERO; dim]);
        }
        let p_proxy = dp_dd.mul(i_hi).div(denom);
        let mut loss = p_proxy.neg();
        let inv_d2 = dp_dd.div(denom.mul(denom));
        let coef_hi = i_lo.mul(inv_d2).neg();
        let coef_lo = i_hi.mul(inv_d2);

        let mut g = Vec::with_capacity(dim);
        let gw_tot = coef_hi.mul(gw_hi).add(coef_lo.mul(gw_lo));
        let mut g_x0 = gw_tot.mul(w).mul(DD::ONE.sub(w));
        if lg.hi > 2.0 {
            let ex = lg.sub(DD::from_f64(2.0));
            let wall = DD::from_f64(1e-2);
            loss = loss.add(wall.mul(ex).mul(ex));
            g_x0 = g_x0.add(wall.mul_f64(2.0).mul(ex));
        } else if lg.hi < -2.0 {
            let ex = lg.add(DD::from_f64(2.0));
            let wall = DD::from_f64(1e-2);
            loss = loss.add(wall.mul(ex).mul(ex));
            g_x0 = g_x0.add(wall.mul_f64(2.0).mul(ex));
        }
        g.push(g_x0);
        for i in 0..l0 { g.push(coef_hi.mul(gr0_hi[i]).add(coef_lo.mul(gr0_lo[i]))); }
        for i in 0..l1 { g.push(coef_hi.mul(gr1_hi[i]).add(coef_lo.mul(gr1_lo[i]))); }
        (loss, p_proxy, g)
    };

    let dot = |a: &[DD], b: &[DD]| -> DD {
        let mut acc = DD::ZERO;
        for i in 0..a.len() { acc = acc.add(a[i].mul(b[i])); }
        acc
    };

    let (mut f, mut best_proxy, mut g) = eval_obj(&x);
    let mut best_x = x.clone();
    let mut s_hist: Vec<Vec<DD>> = Vec::new();
    let mut y_hist: Vec<Vec<DD>> = Vec::new();
    let mut rho_hist: Vec<DD> = Vec::new();

    for _it in 0..max_iter {
        let gnorm = dot(&g, &g).sqrt();
        if gnorm.hi < 1e-12 { break; }
        let mut q = g.clone();
        let k_len = s_hist.len();
        let mut alphas = vec![DD::ZERO; k_len];
        for i in (0..k_len).rev() {
            let a = rho_hist[i].mul(dot(&s_hist[i], &q));
            alphas[i] = a;
            for j in 0..dim { q[j] = q[j].sub(a.mul(y_hist[i][j])); }
        }
        let gamma = if k_len > 0 {
            let sy = dot(&s_hist[k_len - 1], &y_hist[k_len - 1]);
            let yy = dot(&y_hist[k_len - 1], &y_hist[k_len - 1]);
            if yy.hi > 1e-200 { sy.div(yy) } else { DD::from_f64(0.005).div(gnorm) }
        } else {
            DD::from_f64(0.005).div(gnorm)
        };
        let mut r: Vec<DD> = q.iter().map(|&v| v.mul(gamma)).collect();
        for i in 0..k_len {
            let beta = rho_hist[i].mul(dot(&y_hist[i], &r));
            let diff = alphas[i].sub(beta);
            for j in 0..dim { r[j] = r[j].add(s_hist[i][j].mul(diff)); }
        }
        let mut dir: Vec<DD> = r.iter().map(|&v| v.neg()).collect();
        let mut dg = dot(&dir, &g);
        if dg.hi >= 0.0 {
            s_hist.clear(); y_hist.clear(); rho_hist.clear();
            let sc = DD::from_f64(0.005).div(gnorm);
            dir = g.iter().map(|&v| v.mul(sc).neg()).collect();
            dg = dot(&dir, &g);
        }
        let dnorm = dot(&dir, &dir).sqrt();
        if dnorm.hi > 0.15 {
            let sc = DD::from_f64(0.15).div(dnorm);
            for v in &mut dir { *v = v.mul(sc); }
            dg = dg.mul(sc);
        }
        let mut step = DD::ONE;
        let c1_armijo = DD::from_f64(1e-4);
        let mut accepted = false;
        let mut x_new = vec![DD::ZERO; dim];
        let mut f_new = f;
        let mut px_new = best_proxy;
        let mut g_new = g.clone();
        for _ls in 0..20 {
            for j in 0..dim { x_new[j] = x[j].add(step.mul(dir[j])); }
            let (fn_, pxn, gn) = eval_obj(&x_new);
            if fn_.lt(f.add(c1_armijo.mul(step).mul(dg))) {
                f_new = fn_; px_new = pxn; g_new = gn;
                accepted = true;
                break;
            }
            step = step.mul_f64(0.35);
        }
        if !accepted {
            if !s_hist.is_empty() {
                s_hist.clear(); y_hist.clear(); rho_hist.clear();
                continue;
            }
            break;
        }
        let s_vec: Vec<DD> = (0..dim).map(|j| x_new[j].sub(x[j])).collect();
        let y_vec: Vec<DD> = (0..dim).map(|j| g_new[j].sub(g[j])).collect();
        let sy = dot(&s_vec, &y_vec);
        let sn = dot(&s_vec, &s_vec).sqrt();
        let yn = dot(&y_vec, &y_vec).sqrt();
        if sy.gt(sn.mul(yn).mul_f64(1e-14)) && sy.hi > 0.0 {
            if s_hist.len() == m_hist {
                s_hist.remove(0); y_hist.remove(0); rho_hist.remove(0);
            }
            rho_hist.push(DD::ONE.div(sy));
            s_hist.push(s_vec);
            y_hist.push(y_vec);
        }
        x = x_new; f = f_new; g = g_new;
        if px_new.gt(best_proxy) {
            best_proxy = px_new;
            best_x = x.clone();
        }
    }

    let lg_c = if best_x[0].hi < -2.2 { DD::from_f64(-2.2) } else if best_x[0].hi > 2.2 { DD::from_f64(2.2) } else { best_x[0] };
    w0 = DD::ONE.div(DD::ONE.add(lg_c.neg().exp()));
    c0 = best_x[1..1 + l0].to_vec();
    c1 = best_x[1 + l0..].to_vec();
    let n0 = c0.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    let n1 = c1.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    for v in &mut c0 { *v = v.div(n0); }
    for v in &mut c1 { *v = v.div(n1); }
    (best_proxy, w0, c0, c1)
}

fn run_pareto2_probe() {
    println!("\n=== EXPERIMENT 2 (v2): NON-COLLAPSING FREE-AMPLITUDE SPARSITY PARETO FRONTIER ===");
    let mut configs: Vec<(String, String, usize, Vec<usize>, usize)> = Vec::new();

    // A. M=3 contiguous from n=0: U = 24, 30, 36, 44, 48, 52, 56, 60, 68!
    for &(l_each, d_cut) in &[
        (12usize, 100usize), (15, 115), (18, 130), (22, 145),
        (24, 155), (26, 165), (28, 175), (30, 180), (34, 195),
    ] {
        let s0: Vec<usize> = (0..l_each).map(|j| 3 * j).collect();
        configs.push((
            format!("M=3 contig U={:2} (0..{:3})", 2 * l_each, s0.last().unwrap() + 1),
            format!("p2_m3_cU{}", 2 * l_each), 3, s0, d_cut,
        ));
    }
    // B. M=3 hybrid (vacuum tail + dense bulk with interior gap, stride-6, and no-tail!)
    configs.push((
        "M=3 tail(0..12)+bulk(30..66) U=36".to_string(), "p2_m3_gapU36".to_string(),
        3, vec![0,3,6,9,12, 30,33,36,39,42,45,48,51,54,57,60,63,66], 150,
    ));
    configs.push((
        "M=3 tail(0..15)+bulk(30..75) U=44".to_string(), "p2_m3_gapU44".to_string(),
        3, vec![0,3,6,9,12,15, 30,33,36,39,42,45,48,51,54,57,60,63,66,69,72,75], 165,
    ));
    configs.push((
        "M=3 tail(0..12)+bulk(27..81) U=48".to_string(), "p2_m3_gapU48".to_string(),
        3, vec![0,3,6,9,12, 27,30,33,36,39,42,45,48,51,54,57,60,63,66,69,72,75,78,81], 175,
    ));
    configs.push((
        "M=3 tail(0..15)+bulk(27..84) U=52".to_string(), "p2_m3_gapU52".to_string(),
        3, vec![0,3,6,9,12,15, 27,30,33,36,39,42,45,48,51,54,57,60,63,66,69,72,75,78,81,84], 180,
    ));
    configs.push((
        "M=3 tail(0..15)+stride6 U=36".to_string(), "p2_m3_str6U36".to_string(),
        3, vec![0,3,6,9,12,15, 18,24,30,36,42,48,54,60,66,72,78,84], 155,
    ));
    configs.push((
        "M=3 NO-TAIL bulk(18..81) U=44".to_string(), "p2_m3_notailU44".to_string(),
        3, (6..28).map(|j| 3 * j).collect(), 165,
    ));

    // C. M=4 contiguous from n=0: U = 30, 36, 44, 52, 60, 68!
    for &(l_each, d_cut) in &[(15usize, 145usize), (18, 170), (22, 195), (26, 220), (30, 245), (34, 270)] {
        let s0: Vec<usize> = (0..l_each).map(|j| 4 * j).collect();
        configs.push((
            format!("M=4 contig U={:2} (0..{:3})", 2 * l_each, s0.last().unwrap() + 1),
            format!("p2_m4_cU{}", 2 * l_each), 4, s0, d_cut,
        ));
    }
    // D. M=5 contiguous from n=0: U = 36, 44, 52, 60!
    for &(l_each, d_cut) in &[(18usize, 195usize), (22, 225), (26, 255), (30, 285)] {
        let s0: Vec<usize> = (0..l_each).map(|j| 5 * j).collect();
        configs.push((
            format!("M=5 contig U={:2} (0..{:3})", 2 * l_each, s0.last().unwrap() + 1),
            format!("p2_m5_cU{}", 2 * l_each), 5, s0, d_cut,
        ));
    }

    let n_cfg = configs.len();
    let results: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(vec![None; n_cfg]));
    let next_idx = Arc::new(Mutex::new(0usize));
    let n_threads = 6usize;

    thread::scope(|scope| {
        for _ in 0..n_threads {
            let cfg_ref = &configs;
            let res_ref = Arc::clone(&results);
            let idx_ref = Arc::clone(&next_idx);
            scope.spawn(move || {
                let p_rec = 0.2029161f64;
                loop {
                    let i = {
                        let mut guard = idx_ref.lock().unwrap();
                        if *guard >= n_cfg { break; }
                        let cur = *guard;
                        *guard += 1;
                        cur
                    };
                    let (ref label, ref tag, m_mod, ref s0, d_cut) = cfg_ref[i];
                    let s1: Vec<usize> = s0.iter().map(|&n| n + 1).collect();
                    let k_max = *s1.last().unwrap();
                    let t0 = Instant::now();

                    // Pick best moment-matched Gaussian init among 3 safe interior centers!
                    let mut best_p = 0.0f64;
                    let mut best_w0 = DD::from_f64(0.45);
                    let mut best_c0 = vec![];
                    let mut best_c1 = vec![];
                    let mut best_nb = 0.45 * (k_max as f64);
                    for &frac in &[0.38f64, 0.46, 0.54] {
                        let nb = frac * (k_max as f64);
                        let sig = 1.32 * nb.sqrt();
                        let (c0_t, c1_t) = init_moment_matched_comb(s0, &s1, nb, sig);
                        let pt = find_threshold_for_state(m_mod, [0, 1], s0, &s1, DD::from_f64(0.45), &c0_t, &c1_t, k_max, d_cut, 0.188, 0.205);
                        if pt > best_p {
                            best_p = pt; best_c0 = c0_t; best_c1 = c1_t; best_nb = nb;
                        }
                    }

                    // Optional fast Stage 0 envelope jump ONLY if contiguous & improves best_p!
                    let sig_ref = 1.32 * best_nb.sqrt();
                    let k_scale = k_max as f64;
                    let mut pvec = vec![DD::ZERO; ENV_DIM];
                    pvec[0] = DD::from_f64((0.45f64 / 0.55f64).ln());
                    let p_hi0 = (best_p + 0.0003).min(0.218);
                    let p_lo0 = (best_p - 0.0003).max(0.182);
                    let ch_hi0 = ChannelDD::new_from_p(DD::from_f64(p_hi0), k_max, d_cut);
                    let ch_lo0 = ChannelDD::new_from_p(DD::from_f64(p_lo0), k_max, d_cut);
                    let mod_hi0 = CombModelDD::new(&ch_hi0, m_mod, [0, 1], s0.clone(), s1.clone());
                    let mod_lo0 = CombModelDD::new(&ch_lo0, m_mod, [0, 1], s0.clone(), s1.clone());
                    let (_, _, w_e, c0_e, c1_e) = lbfgs_threshold_envelope_dd(
                        &mod_hi0, &mod_lo0, p_hi0 - p_lo0, pvec, best_nb, sig_ref, k_scale,
                        40, None, 0.0, false,
                    );
                    let p_env = find_threshold_for_state(m_mod, [0, 1], s0, &s1, w_e, &c0_e, &c1_e, k_max, d_cut, 0.185, 0.212);
                    if p_env > best_p {
                        best_p = p_env; best_w0 = w_e; best_c0 = c0_e; best_c1 = c1_e;
                    }

                    // 2 stages of FULL FREE-AMPLITUDE Direct Threshold-Ratio DD-BFGS (rebalances gaps & boundaries!)
                    for stage in 0..2 {
                        let dp = if stage == 0 { 0.0004 } else { 0.00025 };
                        let p_hi = (best_p + 0.5 * dp).min(0.218);
                        let p_lo = (best_p - 0.5 * dp).max(0.182);
                        let ch_hi = ChannelDD::new_from_p(DD::from_f64(p_hi), k_max, d_cut);
                        let ch_lo = ChannelDD::new_from_p(DD::from_f64(p_lo), k_max, d_cut);
                        let mod_hi = CombModelDD::new(&ch_hi, m_mod, [0, 1], s0.clone(), s1.clone());
                        let mod_lo = CombModelDD::new(&ch_lo, m_mod, [0, 1], s0.clone(), s1.clone());
                        let (_, wn, c0n, c1n) = lbfgs_threshold_free_dd(
                            &mod_hi, &mod_lo, p_hi - p_lo, best_w0, best_c0.clone(), best_c1.clone(),
                            85, 90,
                        );
                        let pn = find_threshold_for_state(
                            m_mod, [0, 1], s0, &s1, wn, &c0n, &c1n, k_max, d_cut,
                            (best_p - 0.002).max(0.181), (best_p + 0.006).min(0.218),
                        );
                        if pn > best_p {
                            best_p = pn; best_w0 = wn; best_c0 = c0n; best_c1 = c1n;
                        }
                    }

                    let p_th = best_p;
                    let ch_m = ChannelDD::new_from_p(DD::from_f64((p_th - 1e-4).max(0.180)), k_max, d_cut);
                    let mod_m = CombModelDD::new(&ch_m, m_mod, [0, 1], s0.clone(), s1.clone());
                    let (ic_m, _, _, _, _, _) = mod_m.eval_and_grad(best_w0, &best_c0, &best_c1, false);

                    let u = s0.len() + s1.len();
                    let nbs = (s0.iter().sum::<usize>() + s1.iter().sum::<usize>()) as f64 / (u as f64);
                    let (t_est, g2) = estimate_check_time(u, d_cut, nbs, m_mod, ic_m.to_f64());
                    let mark = if p_th > p_rec { " *** BEATS RECORD ***" } else { "" };

                    let mut out_block = format!(
                        "  {:34} | D={:3} | nb=({:4.1},{:4.1}) | p_th={:.7} | Ic(th-1e-4)={} | T_check~{:5.0}s ({}) ({:.1}s){}",
                        label, d_cut, mean_n(s0, &best_c0), mean_n(&s1, &best_c1), p_th, ic_m.format_sci(3),
                        t_est, if g2 { "G2" } else { "G1" }, t0.elapsed().as_secs_f64(), mark
                    );

                    if p_th > p_rec {
                        let mut best_d = d_cut;
                        let mut best_pd = p_th;
                        for &d_t in &[110usize, 125, 140, 155, 170, 185, 200, 220] {
                            if d_t >= d_cut || d_t <= k_max + 8 { continue; }
                            let p_d = find_threshold_for_state(m_mod, [0, 1], s0, &s1, best_w0, &best_c0, &best_c1, k_max, d_t, 0.2015, p_th + 0.0005);
                            let ch_d = ChannelDD::new_from_p(DD::from_f64(p_rec), k_max, d_t);
                            let mod_d = CombModelDD::new(&ch_d, m_mod, [0, 1], s0.clone(), s1.clone());
                            let (ic_rd, _, _, _, _, _) = mod_d.eval_and_grad(best_w0, &best_c0, &best_c1, false);
                            let (td, g2d) = estimate_check_time(u, d_t, nbs, m_mod, ic_rd.to_f64());
                            let m2 = if p_d > p_rec && td <= 155.0 { " <== UNDER 150s L3!!" } else { "" };
                            out_block.push_str(&format!(
                                "\n      D-sweep D={:3}: p_th={:.7} Ic(rec)={} T_check~{:5.0}s ({}){}",
                                d_t, p_d, ic_rd.format_sci(3), td, if g2d { "G2" } else { "G1" }, m2
                            ));
                            if p_d > p_rec && d_t < best_d {
                                best_d = d_t; best_pd = p_d;
                            }
                        }
                        let fname = format!(r"theory\{}.txt", tag);
                        save_best_state_txt(&fname, m_mod, best_d, best_pd, best_w0, s0, &best_c0, &s1, &best_c1);
                    }
                    println!("{}", out_block);
                    res_ref.lock().unwrap()[i] = Some(out_block);
                }
            });
        }
    });

    println!("\n--- ORDERED PARETO v2 SUMMARY ---");
    for line in results.lock().unwrap().iter().flatten() {
        println!("{}", line);
    }
}

fn run_tight_probe() {
    println!("\n=== EXPERIMENT 3: TIGHT CHANNEL-CONTRACTED (U, D) L3 PARETO & M=3 HIGH-nbar CEILING ===");
    // Exploits channel photon-number contraction nbar_out = 0.729 * nbar_in + 0.186!
    // Allows D ~ 0.95*n_max to 1.15*n_max (2x-4x faster check.py!), AND high-packing nb/n_max ~ 0.58-0.63!
    // (label, tag, L_each, D_opt, nb_target_opt, is_tethered)
    let tasks: Vec<(&str, &str, usize, usize, f64, bool)> = vec![
        ("M=3 tight U=46 (n<=67)  D= 82", "t_U46_D82",  23,  82, 41.0, false),
        ("M=3 tight U=50 (n<=73)  D= 88", "t_U50_D88",  25,  88, 45.0, false),
        ("M=3 tight U=54 (n<=79)  D= 94", "t_U54_D94",  27,  94, 49.0, false),
        ("M=3 tight U=58 (n<=85)  D=100", "t_U58_D100", 29, 100, 53.0, false),
        ("M=3 tight U=62 (n<=91)  D=106", "t_U62_D106", 31, 106, 57.0, false),
        ("M=3 tight U=66 (n<=97)  D=112", "t_U66_D112", 33, 112, 61.0, false),
        ("M=3 tight U=72 (n<=106) D=122", "t_U72_D122", 36, 122, 66.0, false),
        ("M=3 tight U=80 (n<=118) D=135", "t_U80_D135", 40, 135, 73.0, false),
        // High-nbar M=3 ceiling probe inside legal K<=300!
        ("M=3 ceil nbar=110 K=244 D=220", "t_ceil_110", 82, 220, 110.0, true),
        ("M=3 ceil nbar=130 K=280 D=255", "t_ceil_130", 94, 255, 130.0, true),
    ];

    let n_t = tasks.len();
    let results: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(vec![None; n_t]));
    let next_idx = Arc::new(Mutex::new(0usize));
    let n_threads = 8usize;

    thread::scope(|scope| {
        for _ in 0..n_threads {
            let t_ref = &tasks;
            let r_ref = Arc::clone(&results);
            let i_ref = Arc::clone(&next_idx);
            scope.spawn(move || {
                let p_rec = 0.2029161f64;
                loop {
                    let i = {
                        let mut g = i_ref.lock().unwrap();
                        if *g >= n_t { break; }
                        let c = *g; *g += 1; c
                    };
                    let (label, tag, l_each, d_cut, nb_init, is_tethered) = t_ref[i];
                    let s0: Vec<usize> = (0..l_each).map(|j| 3 * j).collect();
                    let s1: Vec<usize> = (0..l_each).map(|j| 3 * j + 1).collect();
                    let k_max = *s1.last().unwrap();
                    let t0 = Instant::now();

                    // Start with moment-matched safe interior nb, then optimize with 17-param Chebyshev + free polish!
                    let sig_ref = 1.38 * nb_init.sqrt();
                    let k_scale = k_max as f64;
                    let mut pvec = vec![DD::ZERO; ENV_DIM];
                    pvec[0] = DD::from_f64((0.46f64 / 0.54f64).ln());

                    // For tight supports, start from Ahmed-like skewed envelope (quartic tail) or safe interior nb!
                    let nb_start = if is_tethered { nb_init } else { (0.50 * (k_max as f64)).min(nb_init) };
                    let (mut best_c0, mut best_c1) = init_moment_matched_comb(&s0, &s1, nb_start, 1.35 * nb_start.sqrt());
                    let mut best_w0 = DD::from_f64(0.46);
                    let mut best_p = find_threshold_for_state(3, [0, 1], &s0, &s1, best_w0, &best_c0, &best_c1, k_max, d_cut, 0.192, 0.206);

                    // Stage 0 & 1: 17-param Chebyshev Direct Threshold-Ratio Maximizer (climbs nb up to optimal packing!)
                    let mut p_center = best_p.clamp(0.188, 0.214);
                    let t_arg = if is_tethered { Some(nb_init) } else { None };
                    let t_val = if is_tethered { 1e-4 } else { 0.0 };
                    for stage in 0..2 {
                        let dp = if stage == 0 { 0.0005 } else { 0.0003 };
                        let p_hi = (p_center + 0.5 * dp).min(0.218);
                        let p_lo = (p_center - 0.5 * dp).max(0.184);
                        let ch_hi = ChannelDD::new_from_p(DD::from_f64(p_hi), k_max, d_cut);
                        let ch_lo = ChannelDD::new_from_p(DD::from_f64(p_lo), k_max, d_cut);
                        let mod_hi = CombModelDD::new(&ch_hi, 3, [0, 1], s0.clone(), s1.clone());
                        let mod_lo = CombModelDD::new(&ch_lo, 3, [0, 1], s0.clone(), s1.clone());
                        let (_, pv_new, w_e, c0_e, c1_e) = lbfgs_threshold_envelope_dd(
                            &mod_hi, &mod_lo, p_hi - p_lo, pvec.clone(), nb_start, 1.38 * nb_start.sqrt(), k_scale,
                            65, t_arg, t_val, false,
                        );
                        let p_e = find_threshold_for_state(3, [0, 1], &s0, &s1, w_e, &c0_e, &c1_e, k_max, d_cut, (p_center - 0.002).max(0.184), (p_center + 0.008).min(0.218));
                        if p_e > best_p {
                            best_p = p_e; pvec = pv_new; best_w0 = w_e; best_c0 = c0_e; best_c1 = c1_e;
                            p_center = best_p;
                        }
                    }

                    // Stage 2: For compact untethered supports (U<=80), finish with 110 iters of FREE-AMPLITUDE
                    // Direct Threshold-Ratio DD-BFGS so right-edge packing hits the EXACT global limit!
                    if !is_tethered {
                        for _r in 0..2 {
                            let dp = 0.00025;
                            let p_hi = (best_p + 0.5 * dp).min(0.218);
                            let p_lo = (best_p - 0.5 * dp).max(0.184);
                            let ch_hi = ChannelDD::new_from_p(DD::from_f64(p_hi), k_max, d_cut);
                            let ch_lo = ChannelDD::new_from_p(DD::from_f64(p_lo), k_max, d_cut);
                            let mod_hi = CombModelDD::new(&ch_hi, 3, [0, 1], s0.clone(), s1.clone());
                            let mod_lo = CombModelDD::new(&ch_lo, 3, [0, 1], s0.clone(), s1.clone());
                            let (_, wn, c0n, c1n) = lbfgs_threshold_free_dd(
                                &mod_hi, &mod_lo, p_hi - p_lo, best_w0, best_c0.clone(), best_c1.clone(),
                                90, 90,
                            );
                            let pn = find_threshold_for_state(3, [0, 1], &s0, &s1, wn, &c0n, &c1n, k_max, d_cut, (best_p - 0.001).max(0.184), (best_p + 0.005).min(0.218));
                            if pn > best_p {
                                best_p = pn; best_w0 = wn; best_c0 = c0n; best_c1 = c1n;
                            }
                        }
                    }

                    let ch_m = ChannelDD::new_from_p(DD::from_f64((best_p - 1e-4).max(0.184)), k_max, d_cut);
                    let mod_m = CombModelDD::new(&ch_m, 3, [0, 1], s0.clone(), s1.clone());
                    let (ic_m, _, _, _, _, _) = mod_m.eval_and_grad(best_w0, &best_c0, &best_c1, false);

                    let ch_r = ChannelDD::new_from_p(DD::from_f64(p_rec), k_max, d_cut);
                    let mod_r = CombModelDD::new(&ch_r, 3, [0, 1], s0.clone(), s1.clone());
                    let (ic_r, _, _, _, _, _) = mod_r.eval_and_grad(best_w0, &best_c0, &best_c1, false);

                    let u = s0.len() + s1.len();
                    let nbs = (s0.iter().sum::<usize>() + s1.iter().sum::<usize>()) as f64 / (u as f64);
                    let (t_est, g2) = estimate_check_time(u, d_cut, nbs, 3, ic_m.to_f64());
                    let mark = if best_p > p_rec { " *** BEATS RECORD ***" } else { "" };

                    let mut out_block = format!(
                        "  {:31} | nb={:5.1} | p_th={:.7} | Ic(rec)={} | Ic(th-1e-4)={} | T_check~{:4.0}s ({}) w0={:.4} ({:.1}s){}",
                        label, mean_n(&s0, &best_c0), best_p, ic_r.format_sci(3), ic_m.format_sci(3),
                        t_est, if g2 { "G2" } else { "G1" }, best_w0.to_f64(), t0.elapsed().as_secs_f64(), mark
                    );

                    // Tight D-sweep below d_cut on L3 winners!
                    if !is_tethered && best_p > p_rec {
                        for &df in &[-18isize, -12, -6, 6] {
                            let d_t = ((d_cut as isize) + df) as usize;
                            if d_t < 60 { continue; }
                            let p_d = find_threshold_for_state(3, [0, 1], &s0, &s1, best_w0, &best_c0, &best_c1, k_max, d_t, 0.201, best_p + 0.0005);
                            let ch_d = ChannelDD::new_from_p(DD::from_f64(p_rec), k_max, d_t);
                            let mod_d = CombModelDD::new(&ch_d, 3, [0, 1], s0.clone(), s1.clone());
                            let (ic_rd, _, _, _, _, _) = mod_d.eval_and_grad(best_w0, &best_c0, &best_c1, false);
                            let (td, g2d) = estimate_check_time(u, d_t, nbs, 3, ic_rd.to_f64());
                            out_block.push_str(&format!(
                                "\n      D={:3}: p_th={:.7} Ic(rec)={} T_check~{:4.0}s ({})",
                                d_t, p_d, ic_rd.format_sci(3), td, if g2d { "G2" } else { "G1" }
                            ));
                        }
                        let fname = format!(r"theory\{}.txt", tag);
                        save_best_state_txt(&fname, 3, d_cut, best_p, best_w0, &s0, &best_c0, &s1, &best_c1);
                    }
                    println!("{}", out_block);
                    r_ref.lock().unwrap()[i] = Some(out_block);
                }
            });
        }
    });

    println!("\n--- ORDERED TIGHT & CEILING SUMMARY ---");
    for line in results.lock().unwrap().iter().flatten() {
        println!("{}", line);
    }
}

fn load_state_txt(path: &str) -> (DD, Vec<usize>, Vec<DD>, Vec<usize>, Vec<DD>) {
    let txt = fs::read_to_string(path).expect("read state txt");
    let mut w0 = DD::from_f64(0.45);
    let mut s0 = Vec::new();
    let mut c0 = Vec::new();
    let mut s1 = Vec::new();
    let mut c1 = Vec::new();
    for line in txt.lines() {
        let l = line.trim();
        if l.is_empty() { continue; }
        if l.starts_with('#') {
            if let Some(pos) = l.find("w0=") {
                let s = l[pos + 3..].split_whitespace().next().unwrap();
                let v: f64 = s.parse().unwrap();
                w0 = DD::from_f64(v);
            }
            continue;
        }
        let parts: Vec<&str> = l.split_whitespace().collect();
        let st: usize = parts[0].parse().unwrap();
        let n: usize = parts[1].parse().unwrap();
        let a: f64 = parts[2].parse().unwrap();
        if st == 0 { s0.push(n); c0.push(DD::from_f64(a)); }
        else { s1.push(n); c1.push(DD::from_f64(a)); }
    }
    (w0, s0, c0, s1, c1)
}

fn run_ablate_probe() {
    println!("\n=== EXPERIMENT 4 (v2): LIVE-BASIN ABLATION CONTROL + EXACT U=59..62 CLIFF ===");
    let configs: Vec<(&str, Vec<usize>, Vec<usize>, usize, f64)> = vec![
        // 1. Exact contiguous U=59, 60, 61, 62 near the 150s L3 cliff!
        ("CONTIG U=59 (|30,29| n<=87) D=100", (0..30).map(|j| 3*j).collect(), (0..29).map(|j| 3*j+1).collect(), 100, 48.0),
        ("CONTIG U=60 (|30,30| n<=88) D=102", (0..30).map(|j| 3*j).collect(), (0..30).map(|j| 3*j+1).collect(), 102, 50.0),
        ("CONTIG U=61 (|31,30| n<=90) D=104", (0..31).map(|j| 3*j).collect(), (0..30).map(|j| 3*j+1).collect(), 104, 51.0),
        ("CONTIG U=62 (|31,31| n<=91) D=104", (0..31).map(|j| 3*j).collect(), (0..31).map(|j| 3*j+1).collect(), 104, 52.0),
        // 2. Drop ONLY n=0,1 (start at n=3,4 up to n=106, U=70!) — tests vacuum necessity!
        ("NO-VAC n>=3 (3..106) U=70 D=118",   (1..36).map(|j| 3*j).collect(), (1..36).map(|j| 3*j+1).collect(), 118, 56.0),
        // 3. Drop ONLY n=0,1,3,4 (n>=6..106, U=68!)
        ("NO-VAC n>=6 (6..106) U=68 D=118",   (2..36).map(|j| 3*j).collect(), (2..36).map(|j| 3*j+1).collect(), 118, 56.0),
        // 4. Tiny interior gap: keep 0..15 AND 24..106 (drop ONLY 18,19,21,22 -> 4 teeth, U=68!)
        ("SMALL-GAP drop 18..22 (U=68) D=118",
            (0..36).filter(|&j| j != 6 && j != 7).map(|j| 3*j).collect(),
            (0..36).filter(|&j| j != 6 && j != 7).map(|j| 3*j+1).collect(), 118, 56.0),
        // 5. Larger interior gap: keep 0..12 AND 30..106 (drop 15..28 -> 10 teeth, U=62!)
        ("MID-GAP drop 15..28 (U=62) D=118",
            (0..36).filter(|&j| j < 5 || j >= 10).map(|j| 3*j).collect(),
            (0..36).filter(|&j| j < 5 || j >= 10).map(|j| 3*j+1).collect(), 118, 56.0),
        // 6. Drop ONLY n=0 (keep n=1! asymmetric U=71!)
        ("DROP-ONLY-n0 (s0:3..105,s1:1..106) U=71",
            (1..36).map(|j| 3*j).collect(), (0..36).map(|j| 3*j+1).collect(), 118, 56.0),
    ];

    let n_c = configs.len();
    let results: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(vec![None; n_c]));
    let next_idx = Arc::new(Mutex::new(0usize));

    thread::scope(|scope| {
        for _ in 0..6 {
            let c_ref = &configs;
            let r_ref = Arc::clone(&results);
            let i_ref = Arc::clone(&next_idx);
            scope.spawn(move || {
                loop {
                    let i = {
                        let mut g = i_ref.lock().unwrap();
                        if *g >= n_c { break; }
                        let c = *g; *g += 1; c
                    };
                    let (label, ref s0, ref s1, d_cut, nb_init) = c_ref[i];
                    let k_max = (*s0.last().unwrap()).max(*s1.last().unwrap());
                    let t0 = Instant::now();

                    let sig = 1.35 * nb_init.sqrt();
                    let (mut best_c0, mut best_c1) = init_moment_matched_comb(s0, s1, nb_init, sig);
                    let mut best_w0 = DD::from_f64(0.45);
                    let mut best_p = find_threshold_for_state(3, [0, 1], s0, s1, best_w0, &best_c0, &best_c1, k_max, d_cut, 0.184, 0.205);

                    // Stage 0: 17-param shared envelope threshold max (if improves)
                    let k_scale = k_max as f64;
                    let mut pvec = vec![DD::ZERO; ENV_DIM];
                    pvec[0] = DD::from_f64((0.45f64 / 0.55f64).ln());
                    let pc0 = best_p.clamp(0.186, 0.206);
                    let ch_h0 = ChannelDD::new_from_p(DD::from_f64(pc0 + 0.0003), k_max, d_cut);
                    let ch_l0 = ChannelDD::new_from_p(DD::from_f64(pc0 - 0.0003), k_max, d_cut);
                    let mh0 = CombModelDD::new(&ch_h0, 3, [0, 1], s0.clone(), s1.clone());
                    let ml0 = CombModelDD::new(&ch_l0, 3, [0, 1], s0.clone(), s1.clone());
                    let (_, _, we, c0e, c1e) = lbfgs_threshold_envelope_dd(&mh0, &ml0, 0.0006, pvec, nb_init, sig, k_scale, 55, None, 0.0, false);
                    let pe = find_threshold_for_state(3, [0, 1], s0, s1, we, &c0e, &c1e, k_max, d_cut, 0.182, 0.207);
                    if pe > best_p { best_p = pe; best_w0 = we; best_c0 = c0e; best_c1 = c1e; }

                    // Stage 1: If still low, run live-basin Ic maximization at p=0.188!
                    if best_p < 0.195 {
                        let ch_w = ChannelDD::new_from_p(DD::from_f64(0.188), k_max, d_cut);
                        let mw = CombModelDD::new(&ch_w, 3, [0, 1], s0.clone(), s1.clone());
                        let (_, ww, c0w, c1w) = lbfgs_optimize_dd(&mw, best_w0, best_c0.clone(), best_c1.clone(), 80, None, 0.0, 90, false);
                        let pw = find_threshold_for_state(3, [0, 1], s0, s1, ww, &c0w, &c1w, k_max, d_cut, 0.182, 0.206);
                        if pw > best_p { best_p = pw; best_w0 = ww; best_c0 = c0w; best_c1 = c1w; }
                    }

                    // Stage 2 & 3: 2 rounds of 100-iter FREE-AMPLITUDE Direct Threshold-Ratio DD-BFGS!
                    for stage in 0..2 {
                        let dp = if stage == 0 { 0.0003 } else { 0.0002 };
                        let pc = best_p.clamp(0.185, 0.207);
                        let ch_h = ChannelDD::new_from_p(DD::from_f64(pc + 0.5 * dp), k_max, d_cut);
                        let ch_l = ChannelDD::new_from_p(DD::from_f64(pc - 0.5 * dp), k_max, d_cut);
                        let mh = CombModelDD::new(&ch_h, 3, [0, 1], s0.clone(), s1.clone());
                        let ml = CombModelDD::new(&ch_l, 3, [0, 1], s0.clone(), s1.clone());
                        let (_, wn, c0n, c1n) = lbfgs_threshold_free_dd(&mh, &ml, dp, best_w0, best_c0.clone(), best_c1.clone(), 100, 95);
                        let pn = find_threshold_for_state(3, [0, 1], s0, s1, wn, &c0n, &c1n, k_max, d_cut, 0.182, 0.208);
                        if pn > best_p { best_p = pn; best_w0 = wn; best_c0 = c0n; best_c1 = c1n; }
                    }

                    let u = s0.len() + s1.len();
                    let nbs = (s0.iter().sum::<usize>() + s1.iter().sum::<usize>()) as f64 / (u as f64);
                    let (t_old, _) = estimate_check_time(u, d_cut, nbs, 3, 1e-15);
                    let t_real = 0.464 * t_old;
                    let ch_r = ChannelDD::new_from_p(DD::from_f64(0.2029161), k_max, d_cut);
                    let mod_r = CombModelDD::new(&ch_r, 3, [0, 1], s0.clone(), s1.clone());
                    let (ic_r, _, _, _, _, _) = mod_r.eval_and_grad(best_w0, &best_c0, &best_c1, false);
                    let mark = if best_p > 0.2029161 { " *** BEATS RECORD ***" } else { "" };
                    let line = format!(
                        "  {:40} | U={:2} D={:3} | p_th={:.7} | Ic(rec)={} | nb=({:4.1},{:4.1}) | T_real~{:3.0}s ({:.1}s){}",
                        label, u, d_cut, best_p, ic_r.format_sci(3), mean_n(s0, &best_c0), mean_n(s1, &best_c1),
                        t_real, t0.elapsed().as_secs_f64(), mark
                    );
                    println!("{}", line);
                    r_ref.lock().unwrap()[i] = Some(line);
                }
            });
        }
    });
    println!("\n--- ORDERED ABLATION v2 SUMMARY ---");
    for l in results.lock().unwrap().iter().flatten() { println!("{}", l); }
}

fn gear2_width_est(d_cut: usize) -> f64 {
    1.0e-30 * (d_cut as f64).powf(3.52)
}

fn check_time_est_real(u: usize, d_cut: usize, nbar_supp: f64) -> f64 {
    7.7e-6 * ((u * u) as f64) * (d_cut as f64) * nbar_supp + 1.0e-5 * (d_cut as f64).powi(3)
}

fn run_flagship_dd() {
    println!("\n=== FLAGSHIP STAGE 1 (32-DIGIT DD): MAX I_c*(p) vs GEAR-2 FLOOR & nbar=100..160 CEILING ===");

    // Part 1: Direct max I_c*(p) across p = 0.2044 .. 0.2060 at tight channel-contracted D!
    // (p_num, p_den, K_max, D_cut, nb_init)
    let targets: Vec<(u64, u64, usize, usize, f64)> = vec![
        (2044, 10000, 160, 155,  80.0),
        (2046, 10000, 175, 165,  88.0),
        (2048, 10000, 190, 178,  96.0),
        (2050, 10000, 205, 190, 104.0),
        (2052, 10000, 220, 205, 112.0),
        (2054, 10000, 238, 220, 122.0),
        (2056, 10000, 256, 235, 132.0),
        (2058, 10000, 277, 255, 144.0),
        (2060, 10000, 298, 275, 158.0),
    ];

    let n_t = targets.len();
    let results: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(vec![None; n_t]));
    let next_idx = Arc::new(Mutex::new(0usize));
    let n_threads = 6usize;

    thread::scope(|scope| {
        for _ in 0..n_threads {
            let t_ref = &targets;
            let r_ref = Arc::clone(&results);
            let i_ref = Arc::clone(&next_idx);
            scope.spawn(move || {
                loop {
                    let i = {
                        let mut g = i_ref.lock().unwrap();
                        if *g >= n_t { break; }
                        let c = *g; *g += 1; c
                    };
                    let (p_num, p_den, k_max, d_cut, nb_init) = t_ref[i];
                    let p_f = (p_num as f64) / (p_den as f64);
                    let t0 = Instant::now();
                    let s0 = build_comb_indices(3, 0, k_max);
                    let s1 = build_comb_indices(3, 1, k_max);
                    let sig_ref = 1.38 * nb_init.sqrt();
                    let k_scale = k_max as f64;
                    let mut pvec = vec![DD::ZERO; ENV_DIM];
                    pvec[0] = DD::from_f64((0.46f64 / 0.54f64).ln());

                    // Step A: 2 stages of Direct Threshold-Ratio to guarantee entry well past p_target!
                    let t0_arr: Vec<Vec<DD>> = s0.iter().map(|&n| cheb_basis(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
                    let t1_arr: Vec<Vec<DD>> = s1.iter().map(|&n| cheb_basis(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
                    let (mut w_cur, mut c0_cur, mut c1_cur, _, _, _, _) = eval_envelope_state(&pvec, &s0, &s1, nb_init, sig_ref, k_scale, &t0_arr, &t1_arr);
                    let n0 = c0_cur.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
                    let n1 = c1_cur.iter().fold(DD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
                    for v in &mut c0_cur { *v = v.div(n0); }
                    for v in &mut c1_cur { *v = v.div(n1); }

                    let mut p_center = find_threshold_for_state(3, [0, 1], &s0, &s1, w_cur, &c0_cur, &c1_cur, k_max, d_cut, 0.198, 0.207).clamp(0.195, 0.214);
                    for stage in 0..2 {
                        let dp = if stage == 0 { 0.0005 } else { 0.0003 };
                        let ch_h = ChannelDD::new_from_p(DD::from_f64(p_center + 0.5 * dp), k_max, d_cut);
                        let ch_l = ChannelDD::new_from_p(DD::from_f64(p_center - 0.5 * dp), k_max, d_cut);
                        let mh = CombModelDD::new(&ch_h, 3, [0, 1], s0.clone(), s1.clone());
                        let ml = CombModelDD::new(&ch_l, 3, [0, 1], s0.clone(), s1.clone());
                        let (_, pv_n, wn, c0n, c1n) = lbfgs_threshold_envelope_dd(
                            &mh, &ml, dp, pvec.clone(), nb_init, sig_ref, k_scale,
                            60, Some(nb_init), 5e-5, false,
                        );
                        let p_n = find_threshold_for_state(3, [0, 1], &s0, &s1, wn, &c0n, &c1n, k_max, d_cut, p_center - 0.001, p_center + 0.007);
                        if p_n > p_center {
                            p_center = p_n; pvec = pv_n; w_cur = wn; c0_cur = c0n; c1_cur = c1n;
                        }
                    }
                    let p_th_env = p_center;

                    // Also test untethered Direct Threshold-Ratio (1 stage) if p_th_env <= p_f!
                    if p_th_env <= p_f + 0.00005 {
                        let dp = 0.00025;
                        let ch_h = ChannelDD::new_from_p(DD::from_f64(p_center + 0.5 * dp), k_max, d_cut);
                        let ch_l = ChannelDD::new_from_p(DD::from_f64(p_center - 0.5 * dp), k_max, d_cut);
                        let mh = CombModelDD::new(&ch_h, 3, [0, 1], s0.clone(), s1.clone());
                        let ml = CombModelDD::new(&ch_l, 3, [0, 1], s0.clone(), s1.clone());
                        let (_, pv_n, wn, c0n, c1n) = lbfgs_threshold_envelope_dd(
                            &mh, &ml, dp, pvec.clone(), nb_init, sig_ref, k_scale,
                            60, None, 0.0, false,
                        );
                        let p_n = find_threshold_for_state(3, [0, 1], &s0, &s1, wn, &c0n, &c1n, k_max, d_cut, p_center - 0.001, p_center + 0.006);
                        if p_n > p_center {
                            p_center = p_n; pvec = pv_n; w_cur = wn; c0_cur = c0n; c1_cur = c1n;
                        }
                    }
                    let p_th_max = p_center;

                    // Save max-p_th checkpoint BEFORE maximizing Ic!
                    let th_path = format!(r"theory\dd_ceil_p{}.txt", p_num);
                    save_best_state_txt(&th_path, 3, d_cut, p_th_max, w_cur, &s0, &c0_cur, &s1, &c1_cur);

                    // Step B: Directly maximize I_c(p_target) (untethered 17-param env + free-amplitude DD-BFGS)!
                    let p_exact = DD::from_ratio(p_num as i128, p_den as i128);
                    let ch_t = ChannelDD::new_from_p(p_exact, k_max, d_cut);
                    let mod_t = CombModelDD::new(&ch_t, 3, [0, 1], s0.clone(), s1.clone());
                    let (ic_pre, _, _, _, _, _) = mod_t.eval_and_grad(w_cur, &c0_cur, &c1_cur, false);
                    let (ic_fin, w_f, c0_f, c1_f) = if ic_pre.hi > 0.0 {
                        let (ic_e, _, we, c0e, c1e) = lbfgs_envelope_dd(&mod_t, pvec.clone(), nb_init, sig_ref, k_scale, 85, None, 0.0, false);
                        let (ic_fr, wfr, c0fr, c1fr) = lbfgs_optimize_dd(&mod_t, we, c0e.clone(), c1e.clone(), 90, None, 0.0, 90, false);
                        if ic_fr.gt(ic_e) { (ic_fr, wfr, c0fr, c1fr) } else { (ic_e, we, c0e, c1e) }
                    } else {
                        (ic_pre, w_cur, c0_cur.clone(), c1_cur.clone())
                    };

                    let w_g2 = gear2_width_est(d_cut);
                    let ratio_g2 = ic_fin.to_f64() / w_g2;
                    let u = s0.len() + s1.len();
                    let nbs = (s0.iter().sum::<usize>() + s1.iter().sum::<usize>()) as f64 / (u as f64);
                    let t_chk = check_time_est_real(u, d_cut, nbs);

                    if ic_fin.hi > 0.0 {
                        let fname = format!(r"theory\dd_maxic_p{}.txt", p_num);
                        save_best_state_txt(&fname, 3, d_cut, p_f, w_f, &s0, &c0_f, &s1, &c1_f);
                    }

                    let tag = if ratio_g2 >= 20.0 {
                        " *** GEAR-2 CERTIFIABLE (>=20x) ***"
                    } else if ratio_g2 >= 2.0 {
                        " * MARGINAL G2 (2-20x) *"
                    } else if ic_fin.hi > 0.0 {
                        " [80d-only]"
                    } else {
                        " [p_th < target]"
                    };

                    let line = format!(
                        "  p={:.4} K={:3} U={:3} D={:3} | p_th_max={:.7} | nb_maxIc={:5.1} | Ic*(p)={} | w_G2={:.2e} | Ic/w_G2={:8.1}x | w0={:.4} | T_chk~{:5.0}s ({:.1}s){}",
                        p_f, k_max, u, d_cut, p_th_max, mean_n(&s0, &c0_f), ic_fin.format_sci(4), w_g2, ratio_g2,
                        w_f.to_f64(), t_chk, t0.elapsed().as_secs_f64(), tag
                    );
                    println!("{}", line);
                    r_ref.lock().unwrap()[i] = Some(line);
                }
            });
        }
    });
    println!("\n--- ORDERED FLAGSHIP STAGE-1 (32-DIGIT DD) SUMMARY ---");
    for l in results.lock().unwrap().iter().flatten() { println!("{}", l); }
}

fn run_stretch_dd() {
    println!("\n=== STRETCH DD CLIMB (32-DIGIT DD, K<=298, sig=1.24*sqrt(nb), p_lo=0.192) ===");
    // (tag, k_max, d_cut, nb_init, is_tethered)
    let tasks: Vec<(&str, usize, usize, f64, bool)> = vec![
        ("130",    280, 270, 130.0, true),
        ("140",    298, 295, 140.0, true),
        ("unteth", 298, 315, 138.0, false),
        ("150",    298, 330, 148.0, true),
    ];
    let n_t = tasks.len();
    let results: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(vec![None; n_t]));
    let next_idx = Arc::new(Mutex::new(0usize));

    thread::scope(|scope| {
        for _ in 0..4 {
            let t_ref = &tasks;
            let r_ref = Arc::clone(&results);
            let i_ref = Arc::clone(&next_idx);
            scope.spawn(move || {
                loop {
                    let i = {
                        let mut g = i_ref.lock().unwrap();
                        if *g >= n_t { break; }
                        let c = *g; *g += 1; c
                    };
                    let (tag, k_max, d_cut, nb_init, is_tethered) = t_ref[i];
                    let t0 = Instant::now();
                    let s0 = build_comb_indices(3, 0, k_max);
                    let s1 = build_comb_indices(3, 1, k_max);
                    let sig_ref = 1.24 * nb_init.sqrt();
                    let k_scale = k_max as f64;
                    let mut pvec = vec![DD::ZERO; ENV_DIM];
                    pvec[0] = DD::from_f64((0.46f64 / 0.54f64).ln());

                    let (mut best_c0, mut best_c1) = init_moment_matched_comb(&s0, &s1, nb_init, sig_ref);
                    let mut best_w0 = DD::from_f64(0.46);
                    let mut best_p = find_threshold_for_state(3, [0, 1], &s0, &s1, best_w0, &best_c0, &best_c1, k_max, d_cut, 0.192, 0.207);

                    let mut p_center = best_p.clamp(0.190, 0.214);
                    let t_arg = if is_tethered { Some(nb_init) } else { None };
                    let t_val = if is_tethered { 1e-4 } else { 0.0 };
                    for stage in 0..3 {
                        let dp = if stage == 0 { 0.0005 } else if stage == 1 { 0.0003 } else { 0.0002 };
                        let p_hi = (p_center + 0.5 * dp).min(0.218);
                        let p_lo = (p_center - 0.5 * dp).max(0.188);
                        let ch_hi = ChannelDD::new_from_p(DD::from_f64(p_hi), k_max, d_cut);
                        let ch_lo = ChannelDD::new_from_p(DD::from_f64(p_lo), k_max, d_cut);
                        let mod_hi = CombModelDD::new(&ch_hi, 3, [0, 1], s0.clone(), s1.clone());
                        let mod_lo = CombModelDD::new(&ch_lo, 3, [0, 1], s0.clone(), s1.clone());
                        let (_, pv_new, w_e, c0_e, c1_e) = lbfgs_threshold_envelope_dd(
                            &mod_hi, &mod_lo, p_hi - p_lo, pvec.clone(), nb_init, sig_ref, k_scale,
                            65, t_arg, t_val, false,
                        );
                        let p_e = find_threshold_for_state(3, [0, 1], &s0, &s1, w_e, &c0_e, &c1_e, k_max, d_cut, (p_center - 0.002).max(0.188), (p_center + 0.008).min(0.218));
                        if p_e > best_p {
                            best_p = p_e; pvec = pv_new; best_w0 = w_e; best_c0 = c0_e; best_c1 = c1_e;
                            p_center = best_p;
                        }
                    }

                    // Also evaluate Ic at p_cert = floor((best_p - 0.00005)*100000)/100000
                    let p_cert_num = (((best_p - 0.00005) * 100000.0).floor() as u64).max(20500);
                    let p_cert_f = (p_cert_num as f64) / 100000.0;
                    let ch_c = ChannelDD::new_from_p(DD::from_f64(p_cert_f), k_max, d_cut);
                    let mod_c = CombModelDD::new(&ch_c, 3, [0, 1], s0.clone(), s1.clone());
                    let (ic_c, _, _, _, _, _) = mod_c.eval_and_grad(best_w0, &best_c0, &best_c1, false);

                    let fname = format!(r"theory\stretch_dd_{}.txt", tag);
                    save_best_state_txt(&fname, 3, d_cut, best_p, best_w0, &s0, &best_c0, &s1, &best_c1);

                    let line = format!(
                        "  STRETCH-DD {:6} K={:3} D={:3} | nb={:5.1} | p_th={:.7} | p_cert={:.5} | Ic(p_cert)={} | w0={:.4} ({:.1}s)",
                        tag, k_max, d_cut, mean_n(&s0, &best_c0), best_p, p_cert_f, ic_c.format_sci(4), best_w0.to_f64(), t0.elapsed().as_secs_f64()
                    );
                    println!("{}", line);
                    r_ref.lock().unwrap()[i] = Some(line);
                }
            });
        }
    });
    println!("\n--- ORDERED STRETCH-DD SUMMARY ---");
    for l in results.lock().unwrap().iter().flatten() { println!("{}", l); }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    match mode {
        "test" => test_against_rabsan_report(),
        "diag" => run_diag(),
        "frontier" => run_frontier_probe(),
        "pareto" => run_pareto_probe(),
        "pareto2" => run_pareto2_probe(),
        "tight" => run_tight_probe(),
        "ablate" => run_ablate_probe(),
        "flagship_dd" => run_flagship_dd(),
        "stretch_dd" => run_stretch_dd(),
        _ => {
            test_against_rabsan_report();
            run_frontier_probe();
            run_pareto2_probe();
        }
    }
}
