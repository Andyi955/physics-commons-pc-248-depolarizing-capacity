//! CLI & parallel experiment driver for 32-digit Double-Double (DD) PC-248 optimizer.
//!
//! Commands:
//!   test                      - Unit-test DD arithmetic, eigh_dd, exact Ahmed state, and DD finite-diff gradients
//!   mod_frontier              - Parallel 14-thread high-precision exploration across M=3,4,5,6,7,8 and high n_bar!
//!   sparsify <p> <D> <M> ...  - Greedy L0 free-support sparsification + re-optimization + non-mod-M swap test!
//!   symmetry_break            - 32-digit exact test of breaking mod-M symmetry (adding arbitrary Fock indices!)

mod channel;
mod dd;
mod eigh;
mod experiments;
mod opt;

use std::env;
use std::fs;
use std::io::Write;
use std::time::Instant;

use channel::{eval_ic_and_grad_dd, ChannelDD, SupportPlan};
use dd::DD;
use eigh::eigh_dd;
use opt::{lbfgs_maximize_dd, precond_symdiff_maximize_dd, smooth_envelope_maximize_dd, write_witness_json};

fn load_ahmed_csv() -> (Vec<Vec<usize>>, Vec<Vec<DD>>) {
    // Parse theory/ahmed_record_witness.json (simple lightweight parser, zero deps!)
    let path = r"theory\ahmed_record_witness.json";
    let text = fs::read_to_string(path).expect("failed to read ahmed_record_witness.json");
    // Extract weights
    let w_start = text.find("\"weights\"").unwrap();
    let w_lb = text[w_start..].find('[').unwrap() + w_start + 1;
    let w_rb = text[w_lb..].find(']').unwrap() + w_lb;
    let w_strs: Vec<&str> = text[w_lb..w_rb]
        .split(',')
        .map(|s| s.trim().trim_matches('"'))
        .collect();
    let w0 = DD::from_str_exact(w_strs[0]).unwrap();
    let w1 = DD::from_str_exact(w_strs[1]).unwrap();
    let sw = [w0.sqrt(), w1.sqrt()];

    // Extract states array (whitespace-tolerant)
    let st_start = text.find("\"states\"").unwrap();
    let outer_lb = text[st_start..].find('[').unwrap() + st_start + 1;
    let mut supports = vec![Vec::new(), Vec::new()];
    let mut x_vecs = vec![Vec::new(), Vec::new()];
    let mut cursor = outer_lb;
    for r in 0..2 {
        let lb = text[cursor..].find('[').unwrap() + cursor;
        let rb = text[lb..].find(']').unwrap() + lb;
        let chunk = &text[lb + 1..rb];
        for entry in chunk.split('}') {
            let Some(n_pos) = entry.find("\"n\"") else { continue };
            let colon = entry[n_pos..].find(':').unwrap() + n_pos + 1;
            let comma = entry[colon..].find(',').unwrap() + colon;
            let n: usize = entry[colon..comma].trim().parse().unwrap();

            let a_pos = entry.find("\"amp\"").unwrap();
            let a_colon = entry[a_pos..].find(':').unwrap() + a_pos + 1;
            let a_str = entry[a_colon..]
                .trim()
                .trim_end_matches(',')
                .trim()
                .trim_matches('"');
            let amp = DD::from_str_exact(a_str).unwrap();
            supports[r].push(n);
            x_vecs[r].push(amp);
        }
        // Normalize column and multiply by sqrt(w_r)
        let mut nsq = DD::ZERO;
        for &v in &x_vecs[r] {
            nsq += v.sqr();
        }
        let sc = sw[r] / nsq.sqrt();
        for v in &mut x_vecs[r] {
            *v *= sc;
        }
        cursor = rb + 1;
    }
    (supports, x_vecs)
}

fn run_tests() {
    println!("=== 1. DD Math Accuracy Test ===");
    let e1 = DD::ONE.exp();
    let ln_e1 = e1.ln();
    println!("  exp(1)        = {}", e1.to_decimal_string(31));
    println!("  ln(exp(1)) -1 = {}", (ln_e1 - DD::ONE).to_decimal_string(8));
    assert!((ln_e1 - DD::ONE).abs().hi < 1e-30);
    let sq2 = DD::TWO.sqrt();
    println!("  sqrt(2)^2 - 2 = {}", (sq2.sqr() - DD::TWO).to_decimal_string(8));
    assert!((sq2.sqr() - DD::TWO).abs().hi < 1e-30);

    println!("\n=== 2. DD eigh Residual & Orthogonality Test (n=40) ===");
    let n = 40usize;
    let mut a = vec![DD::ZERO; n * n];
    for i in 0..n {
        for j in 0..=i {
            let v = DD::from_f64((((i * 7 + j * 13 + 5) % 29) as f64 - 14.0) / 17.0);
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
        a[i * n + i] += DD::from_i64(3);
    }
    let t0 = Instant::now();
    let (evals, evecs) = eigh_dd(n, &a);
    let dt = t0.elapsed().as_secs_f64() * 1000.0;
    let mut max_orth = 0.0_f64;
    let mut max_res = 0.0_f64;
    for j in 0..n {
        for k in 0..n {
            let mut dot = DD::ZERO;
            for i in 0..n {
                dot += evecs[i * n + j] * evecs[i * n + k];
            }
            let target = if j == k { DD::ONE } else { DD::ZERO };
            max_orth = max_orth.max((dot - target).abs().hi);
        }
        for i in 0..n {
            let mut av = DD::ZERO;
            for k in 0..n {
                av += a[i * n + k] * evecs[k * n + j];
            }
            let lv = evals[j] * evecs[i * n + j];
            max_res = max_res.max((av - lv).abs().hi);
        }
    }
    println!("  n=40 eigh_dd: {:.2}ms, max_orth={:.2e}, max_res={:.2e}", dt, max_orth, max_res);
    assert!(max_orth < 1e-28 && max_res < 1e-28);

    println!("\n=== 3. Exact Ahmed Record State Verification in 32-Digit DD ===");
    let (sups, x_vecs) = load_ahmed_csv();
    let p_rec = DD::from_ratio(2029161, 10_000_000);
    let t0 = Instant::now();
    let mut chan = ChannelDD::new(p_rec, 220, 220);
    chan.ensure_columns(&sups);
    let t_pre = t0.elapsed().as_secs_f64();
    let plan = SupportPlan::new(&sups, 220);
    let t1 = Instant::now();
    let (ic, gx) = eval_ic_and_grad_dd(&chan, &plan, &x_vecs, true);
    let t_ev = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  Ahmed state (K=220, D=220, U={}): pre={:.2}s, fwd+bwd={:.1}ms",
        sups[0].len() + sups[1].len(),
        t_pre,
        t_ev
    );
    println!("  I_c(p=0.2029161) = {}", ic.to_decimal_string(24));
    println!("  comps_B lens={:?}, comps_RB lens={:?}",
        plan.comps_b.iter().map(|c| c.len()).collect::<Vec<_>>(),
        plan.comps_rb.iter().map(|c| c.len()).collect::<Vec<_>>(),
    );
    // Verify DD analytic gradient against DD central finite differences (eps = 1e-14)!
    let eps = DD::from_f64(1e-14);
    let mut max_gerr = 0.0_f64;
    for &(r, idx) in &[(0, 0), (0, 5), (0, 19), (1, 0), (1, 18), (1, 30)] {
        let mut xp = x_vecs.clone();
        let mut xm = x_vecs.clone();
        xp[r][idx] += eps;
        xm[r][idx] -= eps;
        let (ip, _) = eval_ic_and_grad_dd(&chan, &plan, &xp, false);
        let (im, _) = eval_ic_and_grad_dd(&chan, &plan, &xm, false);
        let fd = (ip - im) / (DD::TWO * eps);
        let err = (fd - gx[r][idx]).abs().hi;
        println!(
            "    grad[{}, n={}]: ana={:+.14e}, fd={:+.14e}, err={:.2e}",
            r, sups[r][idx], gx[r][idx].hi, fd.hi, err
        );
        max_gerr = max_gerr.max(err);
    }
    assert!(max_gerr < 1e-15, "DD gradient mismatch {max_gerr}");
    println!("  ALL 32-DIGIT DD UNIT TESTS PASSED! (grad err = {:.2e})", max_gerr);
}

/// Build moment-matched smooth Gaussian seed on arbitrary supports S_0, S_1.
fn gaussian_seed(supports: &[Vec<usize>], mu: f64, sigma: f64, q0: f64) -> Vec<Vec<DD>> {
    let mut out = Vec::with_capacity(supports.len());
    let ws = [q0, 1.0 - q0];
    for (r, sup) in supports.iter().enumerate() {
        let mut v: Vec<DD> = sup
            .iter()
            .map(|&n| {
                let d = (n as f64 - mu) / sigma;
                // Slightly heavier low-n tail (Gaussian + mild exp floor) to avoid vacuum death!
                let g = (-0.5 * d * d).exp();
                DD::from_f64(g.max(1e-25))
            })
            .collect();
        let mut nsq = DD::ZERO;
        for &a in &v {
            nsq += a.sqr();
        }
        let sc = DD::from_f64(ws[r]).sqrt() / nsq.sqrt();
        for a in &mut v {
            *a *= sc;
        }
        out.push(v);
    }
    out
}

/// Estimate check.py Gear-1 and Gear-2 runtimes from theory-qit's calibrated laws.
fn estimate_check_py_seconds(supports: &[Vec<usize>], d_cut: usize, n_blocks_rb: usize) -> (f64, f64) {
    let mut uniq = std::collections::HashSet::new();
    for s in supports {
        for &n in s {
            uniq.insert(n);
        }
    }
    let u = uniq.len() as f64;
    let mean_n = if uniq.is_empty() {
        0.0
    } else {
        uniq.iter().sum::<usize>() as f64 / u
    };
    let t_g1 = 8.0e-6 * u * u * (d_cut as f64) * mean_n;
    // Gear 2: 2.2 * t_g1 + sum_blocks 1.7e-5 * d^3 (approx equal blocks of size 2*D/M)
    let d_blk = (2.0 * (d_cut as f64)) / (n_blocks_rb.max(1) as f64);
    let t_eigh = (n_blocks_rb as f64) * 1.125 * 1.7e-5 * d_blk * d_blk * d_blk;
    (t_g1, 2.2 * t_g1 + t_eigh)
}

/// Frontier 1 & 2: Explore M=3,4,5,6,7,8 (and non-adjacent res=(0,2)) at high n_bar in 32-digit DD!
/// AND run parallel greedy L0 free-support sparsification!
fn run_mod_frontier() {
    println!("=== 32-Digit DD Multi-Modulus & High-n_bar Frontier Sweep (14 threads) ===");
    // Each config: (label, M, res0, res1, K, D, mu_init, sig_init, q_init, p_schedule)
    let configs: Vec<(&str, usize, usize, usize, usize, usize, f64, f64, f64, Vec<f64>)> = vec![
        // M=3 pushed to higher n_bar / higher K & D!
        ("M3_01_K150_D220_mu62", 3, 0, 1, 150, 220, 62.0, 11.2, 0.45, vec![0.2029161, 0.2032, 0.2035, 0.2038]),
        ("M3_01_K180_D260_mu72", 3, 0, 1, 180, 260, 72.0, 12.5, 0.45, vec![0.2029161, 0.2033, 0.2037, 0.2041]),
        ("M3_01_K210_D300_mu85", 3, 0, 1, 210, 300, 85.0, 14.0, 0.46, vec![0.2029161, 0.2035, 0.2040, 0.2045]),
        // M=4 (0, 1) — HUGE 1/M^2 speedup in check.py!
        ("M4_01_K160_D220_mu70", 4, 0, 1, 160, 220, 70.0, 13.0, 0.39, vec![0.2000, 0.2020, 0.2029161, 0.2035, 0.2040]),
        ("M4_01_K200_D260_mu95", 4, 0, 1, 200, 260, 95.0, 16.0, 0.41, vec![0.2020, 0.2029161, 0.2035, 0.2040, 0.2045]),
        ("M4_01_K240_D320_mu115", 4, 0, 1, 240, 320, 115.0, 18.0, 0.42, vec![0.2029161, 0.2035, 0.2042, 0.2050]),
        ("M4_01_K280_D380_mu140", 4, 0, 1, 280, 380, 140.0, 20.0, 0.43, vec![0.2029161, 0.2038, 0.2046, 0.2055]),
        // M=5 (0, 1) and (0, 2) — EVEN FASTER check.py!
        ("M5_01_K200_D270_mu95", 5, 0, 1, 200, 270, 95.0, 17.0, 0.38, vec![0.2000, 0.2020, 0.2029161, 0.2035, 0.2042]),
        ("M5_01_K260_D340_mu130", 5, 0, 1, 260, 340, 130.0, 21.0, 0.40, vec![0.2020, 0.2029161, 0.2038, 0.2046, 0.2055]),
        ("M5_01_K300_D400_mu165", 5, 0, 1, 300, 400, 165.0, 24.0, 0.41, vec![0.2029161, 0.2040, 0.2050, 0.2060]),
        ("M5_02_K220_D300_mu100", 5, 0, 2, 220, 300, 100.0, 18.0, 0.44, vec![0.2000, 0.2020, 0.2029161, 0.2035]),
        // M=6 (0, 1) and (0, 2)
        ("M6_01_K240_D330_mu130", 6, 0, 1, 240, 330, 130.0, 22.0, 0.38, vec![0.2000, 0.2020, 0.2029161, 0.2038, 0.2048]),
        ("M6_01_K300_D400_mu175", 6, 0, 1, 300, 400, 175.0, 26.0, 0.40, vec![0.2020, 0.2029161, 0.2040, 0.2052, 0.2065]),
        // M=7 (0, 1)
        ("M7_01_K300_D400_mu175", 7, 0, 1, 300, 400, 175.0, 28.0, 0.38, vec![0.2000, 0.2020, 0.2029161, 0.2040, 0.2055]),
    ];

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for cfg in &configs {
            handles.push(s.spawn(move || {
                let (label, m_mod, r0, r1, k_max, d_cut, mu, sig, q0, p_sched) = cfg;
                let t0 = Instant::now();
                let s0: Vec<usize> = (*r0..=*k_max).step_by(*m_mod).collect();
                let s1: Vec<usize> = (*r1..=*k_max).step_by(*m_mod).collect();
                let sups = vec![s0, s1];
                let plan = SupportPlan::new(&sups, *d_cut);
                let mut x = gaussian_seed(&sups, *mu, *sig, *q0);

                let mut summary = String::new();
                let mut best_p_pos = 0.0_f64;
                let mut best_ic_at_best_p = DD::ZERO;
                let mut best_x = x.clone();

                for &p_f in p_sched {
                    let p_dd = DD::from_f64(p_f);
                    let mut chan = ChannelDD::new(p_dd, *k_max, *d_cut);
                    chan.ensure_columns(&sups);
                    let res = lbfgs_maximize_dd(&chan, &plan, &x, 300, 50, 1e-24, true, false);
                    x = res.x_vecs;
                    summary.push_str(&format!(" {:.5}:{:+.2e}", p_f, res.ic.hi));
                    if res.ic.hi > 1e-26 {
                        best_p_pos = p_f;
                        best_ic_at_best_p = res.ic;
                        best_x = x.clone();
                    } else if p_f >= 0.2029 && res.ic.hi < -1e-12 {
                        break;
                    }
                }
                // Compute mean_n and w0 of best_x
                let w0 = best_x[0].iter().map(|v| v.sqr().hi).sum::<f64>();
                let w1 = best_x[1].iter().map(|v| v.sqr().hi).sum::<f64>();
                let mn = (sups[0].iter().zip(&best_x[0]).map(|(&n, v)| (n as f64) * v.sqr().hi).sum::<f64>()
                    + sups[1].iter().zip(&best_x[1]).map(|(&n, v)| (n as f64) * v.sqr().hi).sum::<f64>())
                    / (w0 + w1);
                let (tg1, tg2) = estimate_check_py_seconds(&sups, *d_cut, plan.comps_rb.len());
                println!(
                    "  [{:22}] U={:3} best_p+={:.7} (I_c={:+.3e}) w0={:.4} <n>={:5.1} est(G1={:.0}s,G2={:.0}s) ({:.1}s) |{}",
                    label,
                    sups[0].len() + sups[1].len(),
                    best_p_pos,
                    best_ic_at_best_p.hi,
                    w0 / (w0 + w1),
                    mn,
                    tg1,
                    tg2,
                    t0.elapsed().as_secs_f64(),
                    summary
                );
                if best_p_pos >= 0.2029161 {
                    let out_p = format!(
                        r"opt_general\dd_{}_p{:.5}.json",
                        label, best_p_pos
                    );
                    let p_int = (best_p_pos * 10_000_000.0).round() as i64;
                    let p_str = format!("{}/10000000", p_int);
                    let _ = write_witness_json(&out_p, &p_str, *d_cut, &sups, &best_x, 100_000_000_000_000);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}

/// 32-digit exact symmetry-breaking + free-support sparsification around Ahmed's record state!
fn run_symmetry_break() {
    println!("=== PART 1: 32-Digit Greedy Free-Support Sparsification (K=120, D=200 -> shrink U!) ===");
    let (sups_full, x_full) = load_ahmed_csv();
    let k_max = 120usize;
    let d_sp = 200usize;
    let p_rec = DD::from_ratio(2029161, 10_000_000);

    let mut s0 = Vec::new();
    let mut s1 = Vec::new();
    let mut x0 = Vec::new();
    let mut x1 = Vec::new();
    for (&n, &v) in sups_full[0].iter().zip(&x_full[0]) {
        if n <= k_max {
            s0.push(n);
            x0.push(v);
        }
    }
    for (&n, &v) in sups_full[1].iter().zip(&x_full[1]) {
        if n <= k_max {
            s1.push(n);
            x1.push(v);
        }
    }
    let sups_m3 = vec![s0.clone(), s1.clone()];
    let mut chan_sp = ChannelDD::new(p_rec, k_max, d_sp);
    chan_sp.ensure_columns(&sups_m3);
    let plan_init = SupportPlan::new(&sups_m3, d_sp);
    let r0 = lbfgs_maximize_dd(&chan_sp, &plan_init, &[x0, x1], 250, 50, 1e-26, true, false);
    let mut cur_sups = sups_m3.clone();
    let mut cur_x = r0.x_vecs.clone();
    let (tg1, tg2) = estimate_check_py_seconds(&cur_sups, d_sp, plan_init.comps_rb.len());
    println!(
        "  U={:2} | I_c={:+.6e} | nit={:3} | est_G1={:5.1}s, est_G2={:5.1}s",
        cur_sups[0].len() + cur_sups[1].len(),
        r0.ic.hi,
        r0.iters,
        tg1,
        tg2
    );

    // Iteratively drop the 2 smallest-amplitude teeth (protecting vacuum boundary n <= 18!) and re-optimize!
    while cur_sups[0].len() + cur_sups[1].len() > 26 {
        for r in 0..2 {
            if let Some((drop_i, _)) = cur_sups[r]
                .iter()
                .enumerate()
                .filter(|&(_, &n)| n > 18)
                .min_by(|&(i, _), &(j, _)| cur_x[r][i].hi.abs().total_cmp(&cur_x[r][j].hi.abs()))
            {
                cur_sups[r].remove(drop_i);
                cur_x[r].remove(drop_i);
            }
        }
        let plan_s = SupportPlan::new(&cur_sups, d_sp);
        let rs = lbfgs_maximize_dd(&chan_sp, &plan_s, &cur_x, 200, 50, 1e-26, true, false);
        cur_x = rs.x_vecs;
        let u = cur_sups[0].len() + cur_sups[1].len();
        let (tg1, tg2) = estimate_check_py_seconds(&cur_sups, d_sp, plan_s.comps_rb.len());
        println!(
            "  U={:2} (max_n={:3}) | I_c={:+.6e} | nit={:3} | est_G1={:5.1}s, est_G2={:5.1}s | s0_last5={:?}",
            u,
            cur_sups[0].last().copied().unwrap_or(0).max(cur_sups[1].last().copied().unwrap_or(0)),
            rs.ic.hi,
            rs.iters,
            tg1,
            tg2,
            &cur_sups[0][cur_sups[0].len().saturating_sub(5)..]
        );
        if rs.ic.hi > 0.0 && u <= 60 {
            let out_p = format!(
                r"opt_general\sparse_m3_U{}_D{}.json",
                u, d_sp
            );
            let _ = write_witness_json(&out_p, "2029161/10000000", d_sp, &cur_sups, &cur_x, 100_000_000_000_000);
        }
        if rs.ic.hi < -1e-10 {
            break;
        }
    }

    println!("\n=== PART 2: 32-Digit Exact Symmetry-Breaking Test (K=110, D=185, adding n = 2 mod 3) ===");
    let k_sb = 110usize;
    let d_sb = 185usize;
    let mut s0_sb = Vec::new();
    let mut s1_sb = Vec::new();
    let mut x0_sb = Vec::new();
    let mut x1_sb = Vec::new();
    for (&n, &v) in sups_m3[0].iter().zip(&r0.x_vecs[0]) {
        if n <= k_sb { s0_sb.push(n); x0_sb.push(v); }
    }
    for (&n, &v) in sups_m3[1].iter().zip(&r0.x_vecs[1]) {
        if n <= k_sb { s1_sb.push(n); x1_sb.push(v); }
    }
    let sups_sb = vec![s0_sb.clone(), s1_sb.clone()];
    let mut chan_sb = ChannelDD::new(p_rec, k_sb, d_sb);
    chan_sb.ensure_columns(&sups_sb);
    let plan_sb = SupportPlan::new(&sups_sb, d_sb);
    let res_sb = lbfgs_maximize_dd(&chan_sb, &plan_sb, &[x0_sb, x1_sb], 200, 50, 1e-26, true, false);
    println!(
        "  Baseline pure mod-3 (K={}, D={}, U={}): I_c = {}",
        k_sb, d_sb, sups_sb[0].len() + sups_sb[1].len(), res_sb.ic.to_decimal_string(18)
    );

    let sort_pair = |s: Vec<usize>, x: Vec<DD>| -> (Vec<usize>, Vec<DD>) {
        let mut p: Vec<(usize, DD)> = s.into_iter().zip(x).collect();
        p.sort_by_key(|t| t.0);
        (p.iter().map(|t| t.0).collect(), p.iter().map(|t| t.1).collect())
    };

    // Test A: Add vacuum-boundary n in {2, 5, 8} to BOTH psi0 and psi1 (60 L-BFGS iters in 32-digit DD!)
    let mut s0_a = s0_sb.clone();
    let mut s1_a = s1_sb.clone();
    let mut x0_a = res_sb.x_vecs[0].clone();
    let mut x1_a = res_sb.x_vecs[1].clone();
    for (k, &n_add) in [2usize, 5, 8].iter().enumerate() {
        s0_a.push(n_add);
        x0_a.push(DD::from_f64(1e-6 * if k % 2 == 0 { 1.0 } else { -1.0 }));
        s1_a.push(n_add);
        x1_a.push(DD::from_f64(-1e-6 * if k % 2 == 0 { 1.0 } else { -1.0 }));
    }
    let (s0_a, x0_a) = sort_pair(s0_a, x0_a);
    let (s1_a, x1_a) = sort_pair(s1_a, x1_a);
    let sups_a = vec![s0_a, s1_a];
    chan_sb.ensure_columns(&sups_a);
    let plan_a = SupportPlan::new(&sups_a, d_sb);
    let res_a = lbfgs_maximize_dd(&chan_sb, &plan_a, &[x0_a, x1_a], 60, 40, 1e-26, false, false);
    let leak0: f64 = sups_a[0].iter().zip(&res_a.x_vecs[0]).filter(|(&n, _)| n % 3 == 2).map(|(_, v)| v.hi.abs()).fold(0.0, f64::max);
    let leak1: f64 = sups_a[1].iter().zip(&res_a.x_vecs[1]).filter(|(&n, _)| n % 3 == 2).map(|(_, v)| v.hi.abs()).fold(0.0, f64::max);
    println!(
        "  Mod-3 + vacuum n={{2,5,8}}: I_c = {} (delta = {:+.3e}) | max|amp(r2)|=({:.2e}, {:.2e})",
        res_a.ic.to_decimal_string(18),
        (res_a.ic - res_sb.ic).hi,
        leak0,
        leak1
    );
}

/// Seed amplitudes on arbitrary support `sup` by smooth log-amplitude interpolation of Ahmed's profile,
/// optionally stretched by `n_scale` (so n_bar scales from 56.5 to 56.5 * n_scale!).
fn ahmed_interp_seed(
    ahmed_sups: &[Vec<usize>],
    ahmed_x: &[Vec<DD>],
    supports: &[Vec<usize>],
    n_scale: f64,
    q0_override: Option<f64>,
) -> Vec<Vec<DD>> {
    // Combine Ahmed's psi0 (0 mod 3) and psi1 (1 mod 3) normalized profiles into one smooth curve f(n)
    let w0_a: f64 = ahmed_x[0].iter().map(|v| v.sqr().hi).sum();
    let w1_a: f64 = ahmed_x[1].iter().map(|v| v.sqr().hi).sum();
    let sw0 = w0_a.sqrt();
    let sw1 = w1_a.sqrt();
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for (&n, &v) in ahmed_sups[0].iter().zip(&ahmed_x[0]) {
        pts.push((n as f64, v.hi / sw0));
    }
    for (&n, &v) in ahmed_sups[1].iter().zip(&ahmed_x[1]) {
        pts.push((n as f64, v.hi / sw1));
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));

    let eval_f = |x_pos: f64| -> f64 {
        if x_pos <= pts[0].0 {
            return pts[0].1;
        }
        if x_pos >= pts[pts.len() - 1].0 {
            return pts[pts.len() - 1].1;
        }
        let idx = pts.partition_point(|p| p.0 < x_pos);
        let (x0, y0) = pts[idx - 1];
        let (x1, y1) = pts[idx];
        let t = (x_pos - x0) / (x1 - x0);
        // Log-interpolate when both positive (preserves exact exponential low-n vacuum tail!)
        if y0 > 1e-12 && y1 > 1e-12 {
            ((1.0 - t) * y0.ln() + t * y1.ln()).exp()
        } else {
            (1.0 - t) * y0 + t * y1
        }
    };

    let q0 = q0_override.unwrap_or(w0_a / (w0_a + w1_a));
    let ws = [q0, 1.0 - q0];
    let mut out = Vec::with_capacity(2);
    for r in 0..2 {
        let mut v: Vec<DD> = supports[r]
            .iter()
            .map(|&n| DD::from_f64(eval_f((n as f64) / n_scale)))
            .collect();
        let mut nsq = DD::ZERO;
        for &a in &v {
            nsq += a.sqr();
        }
        let sc = DD::from_f64(ws[r]).sqrt() / nsq.sqrt();
        for a in &mut v {
            *a *= sc;
        }
        out.push(v);
    }
    out
}

/// Find exact zero-crossing p_th of a fixed state (supports, x_vecs) by fast DD bisection.
fn find_exact_pth(
    supports: &[Vec<usize>],
    x_vecs: &[Vec<DD>],
    k_max: usize,
    d_cut: usize,
    mut p_lo: f64,
    mut p_hi: f64,
) -> f64 {
    let plan = SupportPlan::new(supports, d_cut);
    for _ in 0..14 {
        let mid = 0.5 * (p_lo + p_hi);
        let mut ch = ChannelDD::new(DD::from_f64(mid), k_max, d_cut);
        ch.ensure_columns(supports);
        let (ic, _) = eval_ic_and_grad_dd(&ch, &plan, x_vecs, false);
        if ic.hi > 0.0 {
            p_lo = mid;
        } else {
            p_hi = mid;
        }
    }
    p_lo
}

fn run_attack() {
    println!("=== 14-Thread 32-Digit DD Full-Rank BFGS Multi-Frontier Attack ===");
    let _ = std::io::stdout().flush();
    let (ahm_sups, ahm_x) = load_ahmed_csv();

    // Helper for non-contiguous / hybrid supports
    let make_gapped = |s_res: usize, dense_lo: usize, core_lo: usize, core_hi: usize, tail_hi: usize, step_m: usize| -> Vec<usize> {
        let mut v = Vec::new();
        for n in (s_res..=tail_hi).step_by(step_m) {
            if n <= dense_lo || (n >= core_lo && n <= core_hi) || ((n - s_res) / step_m) % 2 == 0 {
                v.push(n);
            }
        }
        v
    };

    // 14 distinct high-value experiments across 14 threads!
    // (label, supports, D, n_scale_seed, q_override, p_schedule, max_iter_per_p)
    let mut jobs: Vec<(String, Vec<Vec<usize>>, usize, f64, Option<f64>, Vec<f64>, usize)> = Vec::new();

    // --- TRACK 1: Compact & Non-Contiguous Fast-check.py Mod-3 (targeting <150s!) ---
    // 1a. Compact contiguous K=90, D=160 (U=61)
    jobs.push((
        "M3_compact_K90_D160".into(),
        vec![(0..=90).step_by(3).collect(), (1..=90).step_by(3).collect()],
        160, 0.90, None, vec![0.2020, 0.2029161, 0.2031], 250,
    ));
    // 1b. Compact contiguous K=105, D=180 (U=71)
    jobs.push((
        "M3_compact_K105_D180".into(),
        vec![(0..=105).step_by(3).collect(), (1..=105).step_by(3).collect()],
        180, 0.97, None, vec![0.2029161, 0.2032, 0.2034], 250,
    ));
    // 1c. NON-CONTIGUOUS Gapped-Neck+Tail M3 (dense vac 0..18, dense core 39..78, strided neck & tail -> U~46!)
    jobs.push((
        "M3_gap_necktail_D180".into(),
        vec![make_gapped(0, 18, 39, 78, 108, 3), make_gapped(1, 19, 40, 79, 109, 3)],
        180, 1.0, None, vec![0.2020, 0.2029161, 0.2032], 250,
    ));
    // 1d. NON-CONTIGUOUS Ultra-Sparse M3 (dense vac 0..15, strided everywhere above -> U~38!)
    jobs.push((
        "M3_ultrasparse_D175".into(),
        vec![make_gapped(0, 15, 54, 60, 105, 3), make_gapped(1, 16, 55, 61, 106, 3)],
        175, 1.0, None, vec![0.2000, 0.2020, 0.2029161], 250,
    ));
    // 1e. NON-CONTIGUOUS Two-Zone Hybrid M3-vac (0..21) + M4-bulk (24..108) -> breaks mod-3!
    let mut hz0: Vec<usize> = (0..=21).step_by(3).collect();
    hz0.extend((24..=108).step_by(4));
    let mut hz1: Vec<usize> = (1..=22).step_by(3).collect();
    hz1.extend((25..=109).step_by(4));
    jobs.push((
        "Hybrid_M3vac_M4bulk".into(),
        vec![hz0, hz1],
        175, 1.0, None, vec![0.1980, 0.2010, 0.2029161], 120,
    ));

    // --- TRACK 2: Record-Crushing High-n_bar Mod-3 (0, 1) ---
    // 2a. Exact Ahmed K=150, D=230 pushed past 0.2031 -> 0.2040!
    jobs.push((
        "M3_push_K150_D230".into(),
        vec![(0..=150).step_by(3).collect(), (1..=150).step_by(3).collect()],
        230, 1.05, None, vec![0.2029161, 0.2032, 0.2035, 0.2038], 250,
    ));
    // 2b. High-n_bar M3 K=180, D=270 (n_bar ~ 70+)
    jobs.push((
        "M3_push_K180_D270".into(),
        vec![(0..=180).step_by(3).collect(), (1..=180).step_by(3).collect()],
        270, 1.25, None, vec![0.2030, 0.2034, 0.2038, 0.2042], 220,
    ));

    // --- TRACK 3: Higher-Modulus M=4, 5, 6, 7 (HUGE 1/M^2 check.py speedup!) ---
    // 3a. M=4 (0, 1) compact K=120, D=185 (U=61, fast Gear 2 eigh ~40s!)
    jobs.push((
        "M4_01_K120_D185".into(),
        vec![(0..=120).step_by(4).collect(), (1..=120).step_by(4).collect()],
        185, 1.05, Some(0.40), vec![0.2010, 0.2025, 0.2030, 0.2034], 260,
    ));
    // 3b. M=4 (0, 1) medium K=160, D=230 (U=81, n_bar ~ 75-90)
    jobs.push((
        "M4_01_K160_D230".into(),
        vec![(0..=160).step_by(4).collect(), (1..=160).step_by(4).collect()],
        230, 1.45, Some(0.41), vec![0.2020, 0.2029161, 0.2035, 0.2042], 260,
    ));
    // 3c. M=4 (0, 1) high K=220, D=300 (n_bar ~ 110)
    jobs.push((
        "M4_01_K220_D300".into(),
        vec![(0..=220).step_by(4).collect(), (1..=220).step_by(4).collect()],
        300, 1.90, Some(0.42), vec![0.2029161, 0.2036, 0.2044, 0.2052], 240,
    ));
    // 3d. M=5 (0, 1) compact K=160, D=230 (U=65, Gear 2 eigh ~38s!)
    jobs.push((
        "M5_01_K160_D230".into(),
        vec![(0..=160).step_by(5).collect(), (1..=160).step_by(5).collect()],
        230, 1.45, Some(0.38), vec![0.2010, 0.2025, 0.2032, 0.2040], 260,
    ));
    // 3e. M=5 (0, 1) high K=240, D=330 (U=97, n_bar ~ 130)
    jobs.push((
        "M5_01_K240_D330".into(),
        vec![(0..=240).step_by(5).collect(), (1..=240).step_by(5).collect()],
        330, 2.20, Some(0.40), vec![0.2025, 0.2033, 0.2042, 0.2052], 240,
    ));
    // 3f. M=6 (0, 1) K=210, D=290 (U=71, Gear 2 eigh ~44s!)
    jobs.push((
        "M6_01_K210_D290".into(),
        vec![(0..=210).step_by(6).collect(), (1..=210).step_by(6).collect()],
        290, 1.95, Some(0.38), vec![0.2010, 0.2025, 0.2035, 0.2045], 260,
    ));
    // 3g. M=4 (0, 1) NON-CONTIGUOUS Gapped (dense vac 0..20, dense core 52..92, strided else -> U~44!)
    jobs.push((
        "M4_01_gapped_D210".into(),
        vec![make_gapped(0, 20, 52, 92, 148, 4), make_gapped(1, 21, 53, 93, 149, 4)],
        210, 1.35, Some(0.41), vec![0.2010, 0.2025, 0.2030, 0.2035], 260,
    ));

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for job in &jobs {
            let ahm_s = &ahm_sups;
            let ahm_v = &ahm_x;
            handles.push(s.spawn(move || {
                let (label, sups, d_cut, n_scale, q_ovr, p_sched, max_it) = job;
                let t0 = Instant::now();
                let k_max = sups.iter().flat_map(|v| v.iter()).copied().max().unwrap_or(0);
                let plan = SupportPlan::new(sups, *d_cut);
                let mut x = ahmed_interp_seed(ahm_s, ahm_v, sups, *n_scale, *q_ovr);

                let mut summary = String::new();
                let mut best_p_pos = 0.0_f64;
                let mut best_ic = DD::ZERO;
                let mut best_x = x.clone();

                for &p_f in p_sched {
                    let p_dd = DD::from_f64(p_f);
                    let mut chan = ChannelDD::new(p_dd, k_max, *d_cut);
                    chan.ensure_columns(sups);
                    let res = lbfgs_maximize_dd(&chan, &plan, &x, *max_it, 50, 1e-26, true, false);
                    x = res.x_vecs;
                    summary.push_str(&format!(" {:.5}:{:+.2e}({})", p_f, res.ic.hi, res.iters));
                    if res.ic.hi > 0.0 {
                        best_p_pos = p_f;
                        best_ic = res.ic;
                        best_x = x.clone();
                    } else if p_f >= 0.2029 && res.ic.hi < -1e-10 {
                        break;
                    }
                }

                // If positive at any p, bisect exact p_th of best_x!
                let p_th = if best_p_pos > 0.0 {
                    find_exact_pth(sups, &best_x, k_max, *d_cut, best_p_pos, (best_p_pos + 0.004).min(0.219))
                } else {
                    0.0
                };

                let w0 = best_x[0].iter().map(|v| v.sqr().hi).sum::<f64>();
                let w1 = best_x[1].iter().map(|v| v.sqr().hi).sum::<f64>();
                let mn = (sups[0].iter().zip(&best_x[0]).map(|(&n, v)| (n as f64) * v.sqr().hi).sum::<f64>()
                    + sups[1].iter().zip(&best_x[1]).map(|(&n, v)| (n as f64) * v.sqr().hi).sum::<f64>())
                    / (w0 + w1);
                let (tg1, tg2) = estimate_check_py_seconds(sups, *d_cut, plan.comps_rb.len());
                println!(
                    "  [{:22}] U={:3} blks={:2} p_th={:.7} (best_p+={:.5} I_c={:+.2e}) w0={:.4} <n>={:5.1} est(G1={:.0}s,G2={:.0}s) ({:.1}s) |{}",
                    label,
                    sups[0].len() + sups[1].len(),
                    plan.comps_rb.len(),
                    p_th,
                    best_p_pos,
                    best_ic.hi,
                    w0 / (w0 + w1),
                    mn,
                    tg1,
                    tg2,
                    t0.elapsed().as_secs_f64(),
                    summary
                );
                let _ = std::io::stdout().flush();

                if p_th > 0.2029161 {
                    // Save witness at safe margin below p_th (e.g. floor to 1e-6 with 2e-5 margin, or best_p_pos if > 0.2029161)
                    let p_save = if best_p_pos > 0.2029161 { best_p_pos } else { ((p_th - 1e-5) * 1e7).floor() / 1e7 };
                    let p_int = (p_save * 10_000_000.0).round() as i64;
                    let p_str = format!("{}/10000000", p_int);
                    let out_p = format!(
                        r"opt_general\attack_{}_p{:.6}.json",
                        label, p_save
                    );
                    let _ = write_witness_json(&out_p, &p_str, *d_cut, sups, &best_x, 100_000_000_000_000);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}

fn run_super_attack() {
    println!("=== 14-Thread 32-Digit DD Two-Stage (C^inf Smooth -> Full-DOF BFGS) Super-Attack ===");
    let _ = std::io::stdout().flush();

    let make_gapped = |s_res: usize, dense_lo: usize, core_lo: usize, core_hi: usize, tail_hi: usize, step_m: usize| -> Vec<usize> {
        let mut v = Vec::new();
        for n in (s_res..=tail_hi).step_by(step_m) {
            if n <= dense_lo || (n >= core_lo && n <= core_hi) || ((n - s_res) / step_m) % 2 == 0 {
                v.push(n);
            }
        }
        v
    };

    // (label, supports, D, mu0, sig0, q0, p_eval_stage1, p_homotopy_list)
    let mut jobs: Vec<(String, Vec<Vec<usize>>, usize, f64, f64, f64, Vec<f64>)> = Vec::new();

    // --- GROUP A: Compact & Non-Contiguous Fast-check.py Mod-3 (targeting <150s!) ---
    jobs.push((
        "M3_K96_D165".into(),
        vec![(0..=96).step_by(3).collect(), (1..=96).step_by(3).collect()],
        165, 51.0, 9.8, 0.45, vec![0.2025, 0.2029161, 0.2031],
    ));
    jobs.push((
        "M3_K108_D180".into(),
        vec![(0..=108).step_by(3).collect(), (1..=108).step_by(3).collect()],
        180, 54.0, 10.2, 0.45, vec![0.2029161, 0.2031, 0.2033],
    ));
    jobs.push((
        "M3_gap_U46_D180".into(),
        vec![make_gapped(0, 18, 42, 72, 105, 3), make_gapped(1, 19, 43, 73, 106, 3)],
        180, 54.0, 10.2, 0.45, vec![0.2020, 0.2029161, 0.2031],
    ));
    jobs.push((
        "M3_gap_U38_D175".into(),
        vec![make_gapped(0, 15, 48, 66, 99, 3), make_gapped(1, 16, 49, 67, 100, 3)],
        175, 53.0, 10.0, 0.45, vec![0.2015, 0.2025, 0.2029161],
    ));

    // --- GROUP B: Higher-Modulus M=4, 5, 6, 7, 8 (1/M^2 check.py speedup + high p_th!) ---
    jobs.push((
        "M4_01_K140_D205".into(),
        vec![(0..=140).step_by(4).collect(), (1..=140).step_by(4).collect()],
        205, 72.0, 13.0, 0.40, vec![0.2020, 0.2029161, 0.2033, 0.2037],
    ));
    jobs.push((
        "M4_01_K180_D250".into(),
        vec![(0..=180).step_by(4).collect(), (1..=180).step_by(4).collect()],
        250, 92.0, 15.5, 0.42, vec![0.2025, 0.2029161, 0.2035, 0.2041, 0.2046],
    ));
    jobs.push((
        "M4_01_K232_D320".into(),
        vec![(0..=232).step_by(4).collect(), (1..=232).step_by(4).collect()],
        320, 118.0, 18.0, 0.43, vec![0.2029161, 0.2036, 0.2043, 0.2050],
    ));
    jobs.push((
        "M5_01_K180_D250".into(),
        vec![(0..=180).step_by(5).collect(), (1..=180).step_by(5).collect()],
        250, 95.0, 16.5, 0.39, vec![0.2020, 0.2029161, 0.2035, 0.2042],
    ));
    jobs.push((
        "M5_01_K240_D330".into(),
        vec![(0..=240).step_by(5).collect(), (1..=240).step_by(5).collect()],
        330, 128.0, 20.5, 0.41, vec![0.2029161, 0.2038, 0.2046, 0.2054],
    ));
    jobs.push((
        "M5_01_K295_D395".into(),
        vec![(0..=295).step_by(5).collect(), (1..=295).step_by(5).collect()],
        395, 160.0, 23.5, 0.42, vec![0.2035, 0.2045, 0.2055, 0.2065],
    ));
    jobs.push((
        "M6_01_K228_D310".into(),
        vec![(0..=228).step_by(6).collect(), (1..=228).step_by(6).collect()],
        310, 125.0, 21.0, 0.39, vec![0.2025, 0.2033, 0.2042, 0.2050],
    ));
    jobs.push((
        "M6_01_K294_D396".into(),
        vec![(0..=294).step_by(6).collect(), (1..=294).step_by(6).collect()],
        396, 165.0, 25.0, 0.41, vec![0.2032, 0.2042, 0.2052, 0.2062],
    ));

    // --- GROUP C: Max-p High-n_bar Mod-3 (0, 1) ---
    jobs.push((
        "M3_01_K156_D240".into(),
        vec![(0..=156).step_by(3).collect(), (1..=156).step_by(3).collect()],
        240, 66.0, 11.8, 0.45, vec![0.2029161, 0.2033, 0.2037, 0.2041],
    ));
    jobs.push((
        "M3_01_K204_D300".into(),
        vec![(0..=204).step_by(3).collect(), (1..=204).step_by(3).collect()],
        300, 84.0, 13.8, 0.46, vec![0.2032, 0.2037, 0.2042, 0.2048],
    ));

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for job in &jobs {
            handles.push(s.spawn(move || {
                let (label, sups, d_cut, mu0, sig0, q0, p_sched) = job;
                let t0 = Instant::now();
                let k_max = sups.iter().flat_map(|v| v.iter()).copied().max().unwrap_or(0);
                let plan = SupportPlan::new(sups, *d_cut);

                // Stage 1: Smooth 8-param optimization at first p in schedule (gives ~10^-18 moment match immediately!)
                let mut best_p_pos = 0.0_f64;
                let mut best_ic = DD::ZERO;
                let mut best_x: Vec<Vec<DD>> = Vec::new();
                let mut cur_x: Vec<Vec<DD>> = Vec::new();
                let mut p_warm: Option<Vec<DD>> = None;
                let mut summary = String::new();

                for (idx_p, &p_f) in p_sched.iter().enumerate() {
                    let p_dd = DD::from_f64(p_f);
                    let mut chan = ChannelDD::new(p_dd, k_max, *d_cut);
                    chan.ensure_columns(sups);

                    let (r1, p_opt) = smooth_envelope_maximize_dd(&chan, &plan, *mu0, *sig0, *q0, p_warm.as_deref(), 80, false);
                    let res = if idx_p + 1 == p_sched.len() || p_f >= 0.2029 {
                        let r2 = lbfgs_maximize_dd(&chan, &plan, &r1.x_vecs, 80, 50, 1e-28, true, false);
                        if r2.ic > r1.ic { r2 } else { r1 }
                    } else {
                        r1
                    };
                    if res.ic.hi > 0.0 {
                        p_warm = Some(p_opt);
                        best_p_pos = p_f;
                        best_ic = res.ic;
                        best_x = res.x_vecs.clone();
                    }
                    cur_x = res.x_vecs;
                    summary.push_str(&format!(" {:.5}:{:+.2e}({})", p_f, res.ic.hi, res.iters));
                }

                if best_x.is_empty() {
                    best_x = cur_x;
                }

                let p_th = if best_p_pos > 0.0 {
                    find_exact_pth(sups, &best_x, k_max, *d_cut, best_p_pos, (best_p_pos + 0.005).min(0.219))
                } else {
                    0.0
                };

                let w0 = best_x[0].iter().map(|v| v.sqr().hi).sum::<f64>();
                let w1 = best_x[1].iter().map(|v| v.sqr().hi).sum::<f64>();
                let mn = (sups[0].iter().zip(&best_x[0]).map(|(&n, v)| (n as f64) * v.sqr().hi).sum::<f64>()
                    + sups[1].iter().zip(&best_x[1]).map(|(&n, v)| (n as f64) * v.sqr().hi).sum::<f64>())
                    / (w0 + w1);
                let (tg1, tg2) = estimate_check_py_seconds(sups, *d_cut, plan.comps_rb.len());
                println!(
                    "  [{:18}] U={:3} p_th={:.7} (best_p+={:.5} I_c={:+.2e}) w0={:.4} <n>={:5.1} est(G1={:.0}s,G2={:.0}s) ({:.1}s) |{}",
                    label,
                    sups[0].len() + sups[1].len(),
                    p_th,
                    best_p_pos,
                    best_ic.hi,
                    w0 / (w0 + w1),
                    mn,
                    tg1,
                    tg2,
                    t0.elapsed().as_secs_f64(),
                    summary
                );
                let _ = std::io::stdout().flush();

                if p_th > 0.2029161 {
                    let p_save = if best_p_pos > 0.2029161 { best_p_pos } else { ((p_th - 1e-5) * 1e7).floor() / 1e7 };
                    let p_int = (p_save * 10_000_000.0).round() as i64;
                    let p_str = format!("{}/10000000", p_int);
                    let out_p = format!(
                        r"opt_general\super_{}_p{:.6}.json",
                        label, p_save
                    );
                    let _ = write_witness_json(&out_p, &p_str, *d_cut, sups, &best_x, 100_000_000_000_000);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}

fn run_quick_cheb_test() {
    println!("=== Quick Chebyshev Homotopy Test on M3 K=135, D=210 from p=0.198 -> 0.204 ===");
    let sups = vec![(0..=135).step_by(3).collect::<Vec<_>>(), (1..=135).step_by(3).collect::<Vec<_>>()];
    let plan = SupportPlan::new(&sups, 210);
    let mut p_warm: Option<Vec<DD>> = None;
    let mut last_x: Vec<Vec<DD>> = Vec::new();
    for &p_f in &[0.1980, 0.2000, 0.2015, 0.2023, 0.2029161, 0.2032, 0.2035, 0.2038] {
        let mut chan = ChannelDD::new(DD::from_f64(p_f), 135, 210);
        chan.ensure_columns(&sups);
        let (r, p_opt) = smooth_envelope_maximize_dd(&chan, &plan, 35.0, 8.5, 0.43, p_warm.as_deref(), 80, false);
        let w0: f64 = r.x_vecs[0].iter().map(|v| v.sqr().hi).sum();
        let w1: f64 = r.x_vecs[1].iter().map(|v| v.sqr().hi).sum();
        let mn = (sups[0].iter().zip(&r.x_vecs[0]).map(|(&n, v)| (n as f64) * v.sqr().hi).sum::<f64>()
            + sups[1].iter().zip(&r.x_vecs[1]).map(|(&n, v)| (n as f64) * v.sqr().hi).sum::<f64>())
            / (w0 + w1);
        println!("  p={:.7} | I_c={:+.6e} (nit={:2}) | w0={:.5} <n>={:5.2} a0={:.2e}", p_f, r.ic.hi, r.iters, w0/(w0+w1), mn, r.x_vecs[0][0].hi);
        let _ = std::io::stdout().flush();
        if r.ic.hi > 0.0 {
            p_warm = Some(p_opt);
            last_x = r.x_vecs;
        } else {
            break;
        }
    }
    if !last_x.is_empty() {
        let p_th = find_exact_pth(&sups, &last_x, 135, 210, 0.2029, 0.208);
        println!("  Exact Cheb p_th = {:.7}", p_th);
    }
}

/// Adaptive 75%-to-zero homotopy climber in 32-digit DD!
/// Starts at `p_start` where I_c > 0, finds exact zero-crossing p_zero of current state,
/// steps to p_next = p_cur + 0.72 * (p_zero - p_cur) (GUARANTEED I_c > 0 at start of every BFGS call!),
/// runs Stage 1 smooth Chebyshev (optional) + Stage 2 full-DOF DD BFGS, and repeats until converged!
fn adaptive_homotopy_climb(
    label: &str,
    sups: &[Vec<usize>],
    d_cut: usize,
    mu0: f64,
    sig0: f64,
    q0: f64,
    p_start: f64,
    use_cheb_warmup: bool,
    max_steps: usize,
    iters_per_step: usize,
    disjoint_clamp: bool,
) -> (f64, DD, Vec<Vec<DD>>) {
    let t0 = Instant::now();
    let k_max = sups.iter().flat_map(|v| v.iter()).copied().max().unwrap_or(0);
    let plan = SupportPlan::new(sups, d_cut);

    let mut p_cur = p_start;
    let mut chan = ChannelDD::new(DD::from_f64(p_cur), k_max, d_cut);
    chan.ensure_columns(sups);

    // Initial positive state at p_start (Stage 1 smooth -> Stage 2 preconditioned sym/diff!)
    let mut p_warm_cheb: Option<Vec<DD>> = None;
    let mut x_cur = if use_cheb_warmup && sups.len() == 2 {
        let (r1, pw) = smooth_envelope_maximize_dd(&chan, &plan, mu0, sig0, q0, None, 60, false);
        p_warm_cheb = Some(pw);
        let r2 = precond_symdiff_maximize_dd(&chan, &plan, &r1.x_vecs, 1e-3, iters_per_step, 1e-29, false);
        if r2.ic > r1.ic { r2.x_vecs } else { r1.x_vecs }
    } else {
        let x0 = gaussian_seed(sups, mu0, sig0, q0);
        let r = precond_symdiff_maximize_dd(&chan, &plan, &x0, 1e-3, iters_per_step, 1e-29, false);
        r.x_vecs
    };

    let (mut ic_cur, _) = eval_ic_and_grad_dd(&chan, &plan, &x_cur, false);
    if ic_cur.hi <= 0.0 {
        println!(
            "  [{:20}] FAILED start at p={:.5}: I_c={:+.3e} ({:.1}s)",
            label, p_cur, ic_cur.hi, t0.elapsed().as_secs_f64()
        );
        let _ = std::io::stdout().flush();
        return (0.0, ic_cur, x_cur);
    }

    let mut best_p_zero = p_cur;
    let mut best_x = x_cur.clone();
    let mut best_p_eval = p_cur;
    let mut best_ic_eval = ic_cur;

    for step in 0..max_steps {
        // Bracket upper bound where I_c(p_hi) <= 0
        let mut dp = 0.0004_f64;
        let mut p_hi = (p_cur + dp).min(0.2195);
        loop {
            let mut ch_hi = ChannelDD::new(DD::from_f64(p_hi), k_max, d_cut);
            ch_hi.ensure_columns(sups);
            let (ic_hi, _) = eval_ic_and_grad_dd(&ch_hi, &plan, &x_cur, false);
            if ic_hi.hi <= 0.0 || p_hi >= 0.2195 {
                break;
            }
            p_cur = p_hi;
            ic_cur = ic_hi;
            dp *= 1.8;
            p_hi = (p_cur + dp).min(0.2195);
        }
        // Bisect exact zero-crossing p_zero of current x_cur (8 iterations -> ~1e-6 accuracy, super fast!)
        let mut lo = p_cur;
        let mut hi = p_hi;
        for _ in 0..9 {
            let mid = 0.5 * (lo + hi);
            let mut ch_m = ChannelDD::new(DD::from_f64(mid), k_max, d_cut);
            ch_m.ensure_columns(sups);
            let (ic_m, _) = eval_ic_and_grad_dd(&ch_m, &plan, &x_cur, false);
            if ic_m.hi > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let p_zero = lo;
        if p_zero > best_p_zero {
            best_p_zero = p_zero;
            best_x = x_cur.clone();
            best_p_eval = p_cur;
            best_ic_eval = ic_cur;
        }

        let gap = p_zero - p_cur;
        // Stop if converged (< 1.5e-5 headroom and already past 5 steps)
        if gap < 1.2e-5 && step >= 4 {
            break;
        }
        // Step 70% of the way to p_zero (guaranteed I_c > 0!)
        let p_next = p_cur + (0.70 * gap).max(1.0e-5).min(0.0015);
        if p_next >= p_zero {
            break;
        }
        let mut ch_next = ChannelDD::new(DD::from_f64(p_next), k_max, d_cut);
        ch_next.ensure_columns(sups);
        let (ic_pre, _) = eval_ic_and_grad_dd(&ch_next, &plan, &x_cur, false);
        if ic_pre.hi <= 0.0 {
            break;
        }
        let iters_use = if p_next > 0.2025 { iters_per_step } else { (iters_per_step * 2) / 3 };
        // Also try smooth Chebyshev continuation in parallel logic (super fast, moves <n> freely!)
        let mut best_step_x = x_cur.clone();
        let mut best_step_ic = ic_pre;
        if use_cheb_warmup && sups.len() == 2 {
            let (r_ch, pw_new) = smooth_envelope_maximize_dd(&ch_next, &plan, mu0, sig0, q0, p_warm_cheb.as_deref(), 50, false);
            if r_ch.ic > best_step_ic {
                best_step_ic = r_ch.ic;
                best_step_x = r_ch.x_vecs;
                p_warm_cheb = Some(pw_new);
            }
        }
        // Full-DOF preconditioned (sym, diff) BFGS (eps_d = 1e-3 at lower p, 1e-4 near/above 0.2025!)
        let eps_d = if p_next > 0.2025 { 1e-4 } else { 1e-3 };
        let res = if disjoint_clamp && sups.len() == 2 {
            precond_symdiff_maximize_dd(&ch_next, &plan, &best_step_x, eps_d, iters_use, 1e-30, false)
        } else {
            lbfgs_maximize_dd(&ch_next, &plan, &best_step_x, iters_use, 50, 1e-29, disjoint_clamp, false)
        };
        if res.ic > best_step_ic {
            best_step_ic = res.ic;
            best_step_x = res.x_vecs;
        }
        if best_step_ic.hi > 0.0 {
            x_cur = best_step_x;
            p_cur = p_next;
            ic_cur = best_step_ic;
        } else {
            break;
        }

        // Periodic progress print & immediate save whenever we beat 0.2029161!
        if step % 3 == 0 || p_zero > 0.2029161 {
            let w0: f64 = x_cur[0].iter().map(|v| v.sqr().hi).sum();
            let w1: f64 = x_cur[1].iter().map(|v| v.sqr().hi).sum();
            let mn = (sups[0].iter().zip(&x_cur[0]).map(|(&n, v)| (n as f64) * v.sqr().hi).sum::<f64>()
                + sups[1].iter().zip(&x_cur[1]).map(|(&n, v)| (n as f64) * v.sqr().hi).sum::<f64>())
                / (w0 + w1);
            println!(
                "    [{:20}] step {:2}: p={:.7} (p_zero={:.7}) I_c={:+.3e} w0={:.4} <n>={:5.1} ({:.1}s)",
                label, step + 1, p_cur, p_zero, ic_cur.hi, w0 / (w0 + w1), mn, t0.elapsed().as_secs_f64()
            );
            let _ = std::io::stdout().flush();
        }
    }

    // Final exact bisection of best_x to 1e-7
    let p_th = find_exact_pth(sups, &best_x, k_max, d_cut, best_p_zero, (best_p_zero + 0.001).min(0.2195));
    let (tg1, tg2) = estimate_check_py_seconds(sups, d_cut, plan.comps_rb.len());
    let w0: f64 = best_x[0].iter().map(|v| v.sqr().hi).sum();
    let w1: f64 = best_x[1].iter().map(|v| v.sqr().hi).sum();
    let mn = (sups[0].iter().zip(&best_x[0]).map(|(&n, v)| (n as f64) * v.sqr().hi).sum::<f64>()
        + sups[1].iter().zip(&best_x[1]).map(|(&n, v)| (n as f64) * v.sqr().hi).sum::<f64>())
        / (w0 + w1);
    println!(
        "  ==> DONE [{:20}] U={:3} D={:3} blks={:2} | p_th={:.7} | I_c({:.6})={:+.3e} | w0={:.4} <n>={:5.1} | est(G1={:.0}s, G2={:.0}s) ({:.1}s)",
        label,
        sups[0].len() + sups[1].len(),
        d_cut,
        plan.comps_rb.len(),
        p_th,
        best_p_eval,
        best_ic_eval.hi,
        w0 / (w0 + w1),
        mn,
        tg1,
        tg2,
        t0.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    if p_th > 0.2029161 {
        let p_save = ((p_th - 1.5e-5) * 1e7).floor() / 1e7;
        let p_int = (p_save * 10_000_000.0).round() as i64;
        let p_str = format!("{}/10000000", p_int);
        let out_p = format!(
            r"opt_general\climb_{}_p{:.6}.json",
            label, p_save
        );
        let _ = write_witness_json(&out_p, &p_str, d_cut, sups, &best_x, 100_000_000_000_000);
    }
    (p_th, best_ic_eval, best_x)
}

fn run_climb_all() {
    println!("=== 14-Thread 32-Digit DD Adaptive 70%-to-Zero Homotopy Climb ===");
    let _ = std::io::stdout().flush();

    let make_gapped = |s_res: usize, dense_lo: usize, core_lo: usize, core_hi: usize, tail_hi: usize, step_m: usize| -> Vec<usize> {
        let mut v = Vec::new();
        for n in (s_res..=tail_hi).step_by(step_m) {
            if n <= dense_lo || (n >= core_lo && n <= core_hi) || ((n - s_res) / step_m) % 2 == 0 {
                v.push(n);
            }
        }
        v
    };

    let mut jobs: Vec<(String, Vec<Vec<usize>>, usize, f64, f64, f64, f64, bool, usize, usize, bool)> = Vec::new();

    // --- GROUP 1: Ultra-Fast (<120s check.py!) Compact & Non-Contiguous Sparse Champions! ---
    // Calibrated from verifier-248 #70: M=3 U=65 D=108 took 188.9s!
    // So U=55..59 D=102..112 will take ~115..140s (<180s problem.yaml cap!)!
    // And U=44..52 non-contiguous/gapped will take ~70..115s!!
    jobs.push((
        "M3_K78_D96".into(),
        vec![(0..=78).step_by(3).collect(), (1..=78).step_by(3).collect()],
        96, 26.0, 7.5, 0.44, 0.198, true, 30, 140, true,
    ));
    jobs.push((
        "M3_K84_D100".into(),
        vec![(0..=84).step_by(3).collect(), (1..=84).step_by(3).collect()],
        100, 28.0, 8.0, 0.44, 0.198, true, 32, 140, true,
    ));
    jobs.push((
        "M3_K90_D105".into(),
        vec![(0..=90).step_by(3).collect(), (1..=90).step_by(3).collect()],
        105, 30.0, 8.5, 0.44, 0.198, true, 34, 150, true,
    ));
    // Non-contiguous tail-strided M3: dense 0..66 + strided tail 72,78,84,90,96,102,108 -> U=58, D=110 (~135s!)
    let mut tg0: Vec<usize> = (0..=66).step_by(3).collect();
    tg0.extend([72, 78, 84, 90, 96, 102, 108]);
    let mut tg1: Vec<usize> = (1..=67).step_by(3).collect();
    tg1.extend([73, 79, 85, 91, 97, 103, 109]);
    jobs.push((
        "M3_tailgap58_D110".into(),
        vec![tg0, tg1],
        110, 30.0, 8.5, 0.44, 0.197, true, 34, 150, true,
    ));
    // Non-contiguous gapped-neck+tail M3: dense 0..18 + strided 24,30 + dense core 33..66 + strided tail 72,78,84,90,96 -> U=52, D=106 (~110s!)
    let mut ng0: Vec<usize> = (0..=18).step_by(3).collect();
    ng0.extend([24, 30]);
    ng0.extend((33..=66).step_by(3));
    ng0.extend([72, 78, 84, 90, 96]);
    let mut ng1: Vec<usize> = (1..=19).step_by(3).collect();
    ng1.extend([25, 31]);
    ng1.extend((34..=67).step_by(3));
    ng1.extend([73, 79, 85, 91, 97]);
    jobs.push((
        "M3_gap52_D106".into(),
        vec![ng0, ng1],
        106, 30.0, 8.5, 0.44, 0.196, true, 32, 150, true,
    ));

    // --- GROUP 2: Higher-Modulus M=4, 5, 6, 7 (HUGE 1/M^2 check.py speedup + potential HIGHER p_th!!) ---
    // M=4 K=108, D=118 (U=55, est_actual ~110s!!)
    jobs.push((
        "M4_K108_D118".into(),
        vec![(0..=108).step_by(4).collect(), (1..=108).step_by(4).collect()],
        118, 32.0, 9.0, 0.40, 0.196, true, 35, 150, true,
    ));
    // M=4 K=140, D=152 (U=71, est_actual ~220s)
    jobs.push((
        "M4_K140_D152".into(),
        vec![(0..=140).step_by(4).collect(), (1..=140).step_by(4).collect()],
        152, 40.0, 10.5, 0.40, 0.197, true, 38, 150, true,
    ));
    // M=4 K=180, D=196 (U=91, high-n_bar test!)
    jobs.push((
        "M4_K180_D196".into(),
        vec![(0..=180).step_by(4).collect(), (1..=180).step_by(4).collect()],
        196, 48.0, 12.0, 0.41, 0.197, true, 40, 150, true,
    ));
    // M=5 K=140, D=152 (U=57, est_actual ~130s!!)
    jobs.push((
        "M5_K140_D152".into(),
        vec![(0..=140).step_by(5).collect(), (1..=140).step_by(5).collect()],
        152, 38.0, 10.5, 0.38, 0.195, true, 38, 150, true,
    ));
    // M=5 K=200, D=215 (U=81, high-n_bar test!)
    jobs.push((
        "M5_K200_D215".into(),
        vec![(0..=200).step_by(5).collect(), (1..=200).step_by(5).collect()],
        215, 50.0, 13.0, 0.39, 0.196, true, 40, 150, true,
    ));
    // M=6 K=180, D=194 (U=61, est_actual ~170s)
    jobs.push((
        "M6_K180_D194".into(),
        vec![(0..=180).step_by(6).collect(), (1..=180).step_by(6).collect()],
        194, 48.0, 13.0, 0.37, 0.193, true, 38, 150, true,
    ));
    // M=6 K=240, D=258 (U=81)
    jobs.push((
        "M6_K240_D258".into(),
        vec![(0..=240).step_by(6).collect(), (1..=240).step_by(6).collect()],
        258, 60.0, 15.5, 0.38, 0.194, true, 40, 150, true,
    ));

    // --- GROUP 3: Record-Smashing M=3 High-K & True Non-Mod-M Adaptive Hybrid! ---
    // M=3 K=150, D=165 (can we smash past 0.20411?!)
    jobs.push((
        "M3_K150_D165".into(),
        vec![(0..=150).step_by(3).collect(), (1..=150).step_by(3).collect()],
        165, 36.0, 9.5, 0.45, 0.199, true, 40, 150, true,
    ));
    // TRUE NON-MOD-M ADAPTIVE HYBRID: M=3 vac (0..27) + M=4 bulk (31..95) starting at p=0.188!
    let mut hy0: Vec<usize> = (0..=27).step_by(3).collect();
    hy0.extend((31..=95).step_by(4));
    let mut hy1: Vec<usize> = (1..=28).step_by(3).collect();
    hy1.extend((32..=96).step_by(4));
    jobs.push((
        "Hybrid_M3v_M4b".into(),
        vec![hy0, hy1],
        112, 24.0, 7.5, 0.44, 0.188, false, 30, 120, true,
    ));

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for job in &jobs {
            handles.push(s.spawn(move || {
                let (label, sups, d_cut, mu0, sig0, q0, p_start, use_cheb, max_steps, iters, disj) = job;
                adaptive_homotopy_climb(
                    label, sups, *d_cut, *mu0, *sig0, *q0, *p_start, *use_cheb, *max_steps, *iters, *disj,
                );
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("test");
    match cmd {
        "test" => run_tests(),
        "test_pproxy" => experiments::run_test_pproxy(),
        "exp_higher_rank" => experiments::run_exp_higher_rank(),
        "exp_symmetry_break" => experiments::run_exp_symmetry_break(),
        "exp_adaptive_asym" => experiments::run_exp_adaptive_asym(),
        "exp_closeout" => experiments::run_exp_rigorous_closeout(),
        "asym_drop" => experiments::run_asym_drop_check(),
        "cheb_test" => run_quick_cheb_test(),
        "mod_frontier" => run_mod_frontier(),
        "symmetry_break" => run_symmetry_break(),
        "attack" => run_attack(),
        "super_attack" => run_super_attack(),
        "climb" => run_climb_all(),
        _ => eprintln!("Unknown command: {cmd}"),
    }
}
