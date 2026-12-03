//! Comprehensive 32-Digit Double-Double (DD) Direct Threshold-Ratio (`P_proxy`)
//! Non-Comb / Higher-Rank / Non-Orthogonal / Complex / Adaptive-Spacing Experimental Suite!

use std::io::Write;
use std::time::Instant;

use crate::channel::{eval_ic_and_grad_complex_dd, eval_ic_and_grad_dd, ChannelDD, SupportPlan};
use crate::dd::DD;
use crate::eigh::eigh_dd;
use crate::opt::{
    eval_p_proxy_and_grad_complex_dd, eval_p_proxy_and_grad_dd, full_dof_p_proxy_complex_dd,
    full_dof_p_proxy_dd, smooth_p_proxy_dd, write_witness_json,
};

fn dot_dd(a: &[DD], b: &[DD]) -> DD {
    let mut acc = DD::ZERO;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Exact bisection for zero-crossing p_th of a real state (supports, x_vecs).
/// Brackets automatically from p_hint so it NEVER misses whether p_th is above or below p_hint!
pub fn exact_pth_real(
    supports: &[Vec<usize>],
    x_vecs: &[Vec<DD>],
    d_cut: usize,
    p_hint: f64,
) -> (f64, DD) {
    let k_max = supports.iter().flat_map(|v| v.iter()).copied().max().unwrap_or(0);
    let plan = SupportPlan::new(supports, d_cut);

    let eval_p = |p: f64| -> DD {
        let mut ch = ChannelDD::new(DD::from_f64(p), k_max, d_cut);
        ch.ensure_columns(supports);
        eval_ic_and_grad_dd(&ch, &plan, x_vecs, false).0
    };

    let ic0 = eval_p(p_hint);
    let (mut lo, mut hi);
    if ic0.hi > 0.0 {
        lo = p_hint;
        let mut step = 0.0005;
        hi = (lo + step).min(0.2195);
        while eval_p(hi).hi > 0.0 && hi < 0.2195 {
            lo = hi;
            step *= 2.0;
            hi = (lo + step).min(0.2195);
        }
    } else {
        hi = p_hint;
        let mut step = 0.001;
        lo = (hi - step).max(0.150);
        while eval_p(lo).hi <= 0.0 && lo > 0.150 {
            hi = lo;
            step *= 2.0;
            lo = (hi - step).max(0.150);
        }
        if eval_p(lo).hi <= 0.0 {
            return (0.0, ic0);
        }
    }
    for _ in 0..18 {
        let mid = 0.5 * (lo + hi);
        if eval_p(mid).hi > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo, eval_p(lo))
}

/// Exact bisection for zero-crossing p_th of a complex state.
pub fn exact_pth_complex(
    supports: &[Vec<usize>],
    x_re: &[Vec<DD>],
    x_im: &[Vec<DD>],
    d_cut: usize,
    p_hint: f64,
) -> f64 {
    let k_max = supports.iter().flat_map(|v| v.iter()).copied().max().unwrap_or(0);
    let plan = SupportPlan::new(supports, d_cut);
    let eval_p = |p: f64| -> DD {
        let mut ch = ChannelDD::new(DD::from_f64(p), k_max, d_cut);
        ch.ensure_columns(supports);
        eval_ic_and_grad_complex_dd(&ch, &plan, x_re, x_im, false).0
    };
    let ic0 = eval_p(p_hint);
    let (mut lo, mut hi);
    if ic0.hi > 0.0 {
        lo = p_hint;
        let mut step = 0.0005;
        hi = (lo + step).min(0.2195);
        while eval_p(hi).hi > 0.0 && hi < 0.2195 {
            lo = hi;
            step *= 2.0;
            hi = (lo + step).min(0.2195);
        }
    } else {
        hi = p_hint;
        let mut step = 0.001;
        lo = (hi - step).max(0.150);
        while eval_p(lo).hi <= 0.0 && lo > 0.150 {
            hi = lo;
            step *= 2.0;
            lo = (hi - step).max(0.150);
        }
        if eval_p(lo).hi <= 0.0 {
            return 0.0;
        }
    }
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        if eval_p(mid).hi > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Multi-round automatic-recentering P_proxy optimization (Stage 1 smooth -> Stage 2 full-DOF)!
/// Works for ANY rank R >= 2 and ANY supports!
pub fn optimize_pth_two_stage(
    supports: &[Vec<usize>],
    d_cut: usize,
    mu0: f64,
    sig0: f64,
    w_init: &[f64],
    p_init_hi: f64,
    smooth_rounds: usize,
    full_rounds: usize,
    full_iters_per_round: usize,
    disjoint_softmax: bool,
) -> (f64, Vec<Vec<DD>>) {
    let k_max = supports.iter().flat_map(|v| v.iter()).copied().max().unwrap_or(0);
    let plan = SupportPlan::new(supports, d_cut);
    let dp_f = 1e-4_f64;
    let dp = DD::from_f64(dp_f);

    let mut p_hi = p_init_hi;
    let mut p_warm: Option<Vec<DD>> = None;
    let mut best_x: Vec<Vec<DD>> = Vec::new();
    let mut best_pth = 0.0_f64;

    for _ in 0..smooth_rounds {
        let mut ch_lo = ChannelDD::new(DD::from_f64(p_hi - dp_f), k_max, d_cut);
        let mut ch_hi = ChannelDD::new(DD::from_f64(p_hi), k_max, d_cut);
        ch_lo.ensure_columns(supports);
        ch_hi.ensure_columns(supports);

        let (res, p_opt) = smooth_p_proxy_dd(
            &ch_lo,
            &ch_hi,
            dp,
            &plan,
            mu0,
            sig0,
            w_init,
            p_warm.as_deref(),
            75,
            false,
        );
        let (pth, _) = exact_pth_real(supports, &res.x_vecs, d_cut, p_hi);
        if pth > best_pth {
            best_pth = pth;
            best_x = res.x_vecs;
            p_warm = Some(p_opt);
            p_hi = (pth - 5e-5).clamp(0.16, 0.219);
        } else if best_x.is_empty() {
            best_x = res.x_vecs;
            p_warm = Some(p_opt);
        }
    }

    if best_x.is_empty() {
        return (0.0, best_x);
    }

    // Stage 2: Full-DOF exact DD BFGS maximizing P_proxy with bracket recentering!
    let mut cur_x = best_x.clone();
    for rd in 0..full_rounds {
        p_hi = if best_pth > 0.16 { best_pth } else { p_init_hi };
        let mut ch_lo = ChannelDD::new(DD::from_f64(p_hi - dp_f), k_max, d_cut);
        let mut ch_hi = ChannelDD::new(DD::from_f64(p_hi), k_max, d_cut);
        ch_lo.ensure_columns(supports);
        ch_hi.ensure_columns(supports);

        let res = full_dof_p_proxy_dd(
            &ch_lo,
            &ch_hi,
            dp,
            &plan,
            &cur_x,
            full_iters_per_round,
            1e-18,
            disjoint_softmax,
            false,
        );
        let (pth, _) = exact_pth_real(supports, &res.x_vecs, d_cut, p_hi);
        if pth > best_pth {
            let gain = pth - best_pth;
            best_pth = pth;
            best_x = res.x_vecs.clone();
            cur_x = res.x_vecs;
            if gain < 2e-7 && rd >= 1 {
                break;
            }
        } else {
            break;
        }
    }
    (best_pth, best_x)
}

/// Full-DOF automatic-recentering P_proxy optimization from a given initial state `x0`.
pub fn optimize_pth_from_state(
    supports: &[Vec<usize>],
    d_cut: usize,
    x0: &[Vec<DD>],
    p_hint: f64,
    rounds: usize,
    iters_per_round: usize,
    disjoint_softmax: bool,
) -> (f64, Vec<Vec<DD>>) {
    let k_max = supports.iter().flat_map(|v| v.iter()).copied().max().unwrap_or(0);
    let plan = SupportPlan::new(supports, d_cut);
    let dp_f = 1e-4_f64;
    let dp = DD::from_f64(dp_f);

    let (mut best_pth, _) = exact_pth_real(supports, x0, d_cut, p_hint);
    let mut best_x = x0.to_vec();
    let mut cur_x = x0.to_vec();
    let mut p_hi = if best_pth > 0.16 { best_pth } else { p_hint };

    for rd in 0..rounds {
        let mut ch_lo = ChannelDD::new(DD::from_f64(p_hi - dp_f), k_max, d_cut);
        let mut ch_hi = ChannelDD::new(DD::from_f64(p_hi), k_max, d_cut);
        ch_lo.ensure_columns(supports);
        ch_hi.ensure_columns(supports);

        let res = full_dof_p_proxy_dd(
            &ch_lo,
            &ch_hi,
            dp,
            &plan,
            &cur_x,
            iters_per_round,
            1e-18,
            disjoint_softmax,
            false,
        );
        let (pth, _) = exact_pth_real(supports, &res.x_vecs, d_cut, p_hi);
        if pth > best_pth {
            let gain = pth - best_pth;
            best_pth = pth;
            best_x = res.x_vecs.clone();
            cur_x = res.x_vecs;
            p_hi = best_pth;
            if gain < 2e-7 && rd >= 1 {
                break;
            }
        } else {
            break;
        }
    }
    (best_pth, best_x)
}

fn state_stats(supports: &[Vec<usize>], x_vecs: &[Vec<DD>]) -> (Vec<f64>, f64) {
    let mut ws = Vec::with_capacity(supports.len());
    let mut tot = 0.0_f64;
    let mut mn = 0.0_f64;
    for r in 0..supports.len() {
        let wr: f64 = x_vecs[r].iter().map(|v| v.sqr().hi).sum();
        ws.push(wr);
        tot += wr;
        for (&n, &v) in supports[r].iter().zip(&x_vecs[r]) {
            mn += (n as f64) * v.sqr().hi;
        }
    }
    for w in &mut ws {
        *w /= tot;
    }
    (ws, mn / tot)
}

/// Build or reuse exact converged M=3 (0, 1) baseline at U=58 (n<=85), D=100.
fn build_m3_u58_d100_baseline() -> (Vec<Vec<usize>>, Vec<Vec<DD>>, f64) {
    let sups = vec![
        (0..=85).step_by(3).collect::<Vec<_>>(),
        (1..=85).step_by(3).collect::<Vec<_>>(),
    ];
    let (pth, x) = optimize_pth_two_stage(&sups, 100, 49.0, 9.2, &[0.46, 0.54], 0.2022, 3, 4, 180, true);
    (sups, x, pth)
}

// ============================================================================================
// UNIT TEST: P_proxy Analytic Gradient + Complex DD Evaluator + U=58 Baseline Verification!
// ============================================================================================
pub fn run_test_pproxy() {
    println!("=== 1. Unit Test: 32-Digit DD Complex Evaluator & Analytic Gradient ===");
    // Non-orthogonal R=3 complex state on overlapping non-mod-M supports!
    let sups_c = vec![vec![0, 2, 5, 8], vec![1, 2, 6, 9], vec![0, 3, 7, 10]];
    let x_re = vec![
        vec![DD::from_f64(0.35), DD::from_f64(-0.22), DD::from_f64(0.41), DD::from_f64(0.18)],
        vec![DD::from_f64(0.28), DD::from_f64(0.15), DD::from_f64(-0.33), DD::from_f64(0.25)],
        vec![DD::from_f64(0.19), DD::from_f64(-0.27), DD::from_f64(0.31), DD::from_f64(-0.14)],
    ];
    let x_im_zero: Vec<Vec<DD>> = x_re.iter().map(|v| vec![DD::ZERO; v.len()]).collect();
    let x_im = vec![
        vec![DD::from_f64(0.12), DD::from_f64(0.29), DD::from_f64(-0.17), DD::from_f64(0.23)],
        vec![DD::from_f64(-0.21), DD::from_f64(0.14), DD::from_f64(0.26), DD::from_f64(-0.19)],
        vec![DD::from_f64(0.16), DD::from_f64(-0.11), DD::from_f64(-0.24), DD::from_f64(0.22)],
    ];
    let d_c = 18usize;
    let mut ch_c = ChannelDD::new(DD::from_f64(0.185), 10, d_c);
    ch_c.ensure_columns(&sups_c);
    let plan_c = SupportPlan::new(&sups_c, d_c);

    // 1a. Zero imaginary part must match real evaluator to ~1e-30!
    let (ic_real, g_real) = eval_ic_and_grad_dd(&ch_c, &plan_c, &x_re, true);
    let (ic_cz, g_cz_re, g_cz_im) = eval_ic_and_grad_complex_dd(&ch_c, &plan_c, &x_re, &x_im_zero, true);
    let diff_z = (ic_real - ic_cz).abs().hi;
    let mut gdiff_z = 0.0_f64;
    for r in 0..3 {
        for i in 0..4 {
            gdiff_z = gdiff_z.max((g_real[r][i] - g_cz_re[r][i]).abs().hi);
            gdiff_z = gdiff_z.max(g_cz_im[r][i].abs().hi);
        }
    }
    println!("  Complex(im=0) vs Real: |dI_c|={:.2e}, |dgrad|={:.2e}", diff_z, gdiff_z);
    assert!(diff_z < 1e-28 && gdiff_z < 1e-27);

    // 1b. Phase-rotation gauge invariance e^{i * theta * n}!
    let theta = 0.731_f64;
    let mut xr_rot = x_re.clone();
    let mut xi_rot = x_im.clone();
    for r in 0..3 {
        for (i, &n) in sups_c[r].iter().enumerate() {
            let ph = theta * (n as f64);
            let c = DD::from_f64(ph.cos());
            let s = DD::from_f64(ph.sin());
            let a = x_re[r][i];
            let b = x_im[r][i];
            xr_rot[r][i] = a * c - b * s;
            xi_rot[r][i] = a * s + b * c;
        }
    }
    let (ic_c0, gc_re, gc_im) = eval_ic_and_grad_complex_dd(&ch_c, &plan_c, &x_re, &x_im, true);
    let (ic_crot, _, _) = eval_ic_and_grad_complex_dd(&ch_c, &plan_c, &xr_rot, &xi_rot, false);
    let gauge_err = (ic_c0 - ic_crot).abs().hi;
    println!("  Phase gauge e^(i*0.731*n) invariance: |dI_c|={:.2e}", gauge_err);
    assert!(gauge_err < 1e-14); // f64 cos/sin has 1e-16 precision!

    // 1c. Analytic complex gradient vs DD central finite differences (eps=1e-13)
    let eps = DD::from_f64(1e-13);
    let mut max_cerr = 0.0_f64;
    for r in 0..3 {
        for i in 0..4 {
            let mut xrp = x_re.clone();
            let mut xrm = x_re.clone();
            xrp[r][i] += eps;
            xrm[r][i] -= eps;
            let (ip, _, _) = eval_ic_and_grad_complex_dd(&ch_c, &plan_c, &xrp, &x_im, false);
            let (im, _, _) = eval_ic_and_grad_complex_dd(&ch_c, &plan_c, &xrm, &x_im, false);
            let fd_r = (ip - im) / (DD::TWO * eps);
            max_cerr = max_cerr.max((fd_r - gc_re[r][i]).abs().hi);

            let mut xip = x_im.clone();
            let mut xim = x_im.clone();
            xip[r][i] += eps;
            xim[r][i] -= eps;
            let (ip2, _, _) = eval_ic_and_grad_complex_dd(&ch_c, &plan_c, &x_re, &xip, false);
            let (im2, _, _) = eval_ic_and_grad_complex_dd(&ch_c, &plan_c, &x_re, &xim, false);
            let fd_i = (ip2 - im2) / (DD::TWO * eps);
            max_cerr = max_cerr.max((fd_i - gc_im[r][i]).abs().hi);
        }
    }
    println!("  Complex R=3 non-orthogonal analytic grad vs DD FD: max_err={:.2e}", max_cerr);
    assert!(max_cerr < 1e-15);

    println!("\n=== 2. Unit Test: 32-Digit DD P_proxy Analytic Gradient ===");
    let dp = DD::from_f64(1e-4);
    let mut ch_lo = ChannelDD::new(DD::from_f64(0.1849), 10, d_c);
    let mut ch_hi = ChannelDD::new(DD::from_f64(0.1850), 10, d_c);
    ch_lo.ensure_columns(&sups_c);
    ch_hi.ensure_columns(&sups_c);
    let (pv, gpr, gpi, ok) =
        eval_p_proxy_and_grad_complex_dd(&ch_lo, &ch_hi, dp, &plan_c, &x_re, &x_im, true);
    assert!(ok);
    let mut max_perr = 0.0_f64;
    for &(r, i) in &[(0, 0), (0, 2), (1, 1), (2, 3)] {
        let mut xrp = x_re.clone();
        let mut xrm = x_re.clone();
        xrp[r][i] += eps;
        xrm[r][i] -= eps;
        let (vp, _, _, _) = eval_p_proxy_and_grad_complex_dd(&ch_lo, &ch_hi, dp, &plan_c, &xrp, &x_im, false);
        let (vm, _, _, _) = eval_p_proxy_and_grad_complex_dd(&ch_lo, &ch_hi, dp, &plan_c, &xrm, &x_im, false);
        max_perr = max_perr.max(((vp - vm) / (DD::TWO * eps) - gpr[r][i]).abs().hi);

        let mut xip = x_im.clone();
        let mut xim = x_im.clone();
        xip[r][i] += eps;
        xim[r][i] -= eps;
        let (vp2, _, _, _) = eval_p_proxy_and_grad_complex_dd(&ch_lo, &ch_hi, dp, &plan_c, &x_re, &xip, false);
        let (vm2, _, _, _) = eval_p_proxy_and_grad_complex_dd(&ch_lo, &ch_hi, dp, &plan_c, &x_re, &xim, false);
        max_perr = max_perr.max(((vp2 - vm2) / (DD::TWO * eps) - gpi[r][i]).abs().hi);
    }
    println!("  P_proxy = {:+.8e} | analytic grad vs DD FD: max_err={:.2e}", pv.hi, max_perr);
    assert!(max_perr < 1e-13);

    println!("\n=== 3. Baseline Benchmark: M=3 (0,1), U=58 (n<=85), D=100 (Smooth vs Full-DOF P_proxy) ===");
    let t0 = Instant::now();
    let sups = vec![
        (0..=85).step_by(3).collect::<Vec<_>>(),
        (1..=85).step_by(3).collect::<Vec<_>>(),
    ];
    let (pth_sm, x_sm) = optimize_pth_two_stage(&sups, 100, 49.0, 9.2, &[0.46, 0.54], 0.2022, 3, 0, 0, true);
    let (ws_sm, mn_sm) = state_stats(&sups, &x_sm);
    println!(
        "  Stage 1 Smooth (17-param):  p_th = {:.7} | w0={:.4} <n>={:.2} ({:.1}s)",
        pth_sm, ws_sm[0], mn_sm, t0.elapsed().as_secs_f64()
    );
    let t1 = Instant::now();
    let (pth_fd, x_fd) = optimize_pth_from_state(&sups, 100, &x_sm, pth_sm, 4, 200, true);
    let (ws_fd, mn_fd) = state_stats(&sups, &x_fd);
    println!(
        "  Stage 2 Full-DOF (58-dof):  p_th = {:.7} (gain={:+.7}) | w0={:.4} <n>={:.2} ({:.1}s)",
        pth_fd, pth_fd - pth_sm, ws_fd[0], mn_fd, t1.elapsed().as_secs_f64()
    );
    println!("  ALL P_PROXY + COMPLEX DD UNIT TESTS PASSED!");
}

// ============================================================================================
// EXPERIMENT A: Comprehensive Higher-Rank R=3 & R=4 Campaign in 32-Digit DD!
// ============================================================================================
pub fn run_exp_higher_rank() {
    println!("=========================================================================");
    println!("  EXPERIMENT A: 32-Digit DD Higher-Rank R=3 & R=4 Campaign (14 threads)  ");
    println!("=========================================================================");
    let _ = std::io::stdout().flush();

    let t0 = Instant::now();
    let (sups_b, x_b, pth_b) = build_m3_u58_d100_baseline();
    let (ws_b, mn_b) = state_stats(&sups_b, &x_b);
    println!(
        "Baseline M=3 (0,1) U=58, D=100: p_th = {:.7} | w0={:.4} <n>={:.2} ({:.1}s)",
        pth_b, ws_b[0], mn_b, t0.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    // --- PART A0: Exact directional derivative d(p_th)/d(w2) at w2=0+ for ALL single-Fock |n>, n=0..85! ---
    println!("\n--- A0. Exact Rank-3 Single-Fock Addition Scan: rho' = (1-eps)*rho_base + eps*|n><n| (n=0..85) ---");
    let dp = DD::from_f64(1e-4);
    let p_hi = pth_b;
    let eps_w = DD::from_f64(1e-6); // weight w2 = 1e-6 -> amp = 1e-3
    let amp_w = eps_w.sqrt();
    let sc_base = (DD::ONE - eps_w).sqrt();
    let base_scaled = vec![
        x_b[0].iter().map(|&v| v * sc_base).collect::<Vec<_>>(),
        x_b[1].iter().map(|&v| v * sc_base).collect::<Vec<_>>(),
    ];

    // Precompute channels once for all n=0..85!
    let all_n_sup = vec![(0..=85).collect::<Vec<usize>>()];
    let mut ch_lo_all = ChannelDD::new(DD::from_f64(p_hi - 1e-4), 85, 100);
    let mut ch_hi_all = ChannelDD::new(DD::from_f64(p_hi), 85, 100);
    ch_lo_all.ensure_columns(&all_n_sup);
    ch_hi_all.ensure_columns(&all_n_sup);
    let plan_b = SupportPlan::new(&sups_b, 100);
    let (p0_proxy, _, _) = eval_p_proxy_and_grad_dd(&ch_lo_all, &ch_hi_all, dp, &plan_b, &x_b, false);

    let mut fock_results: Vec<(usize, f64)> = Vec::new();
    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for tid in 0..14 {
            let sups_r = &sups_b;
            let bsc_r = &base_scaled;
            let ch_lo_r = &ch_lo_all;
            let ch_hi_r = &ch_hi_all;
            hs.push(s.spawn(move || {
                let mut local = Vec::new();
                for n in (tid..=85).step_by(14) {
                    let s3 = vec![sups_r[0].clone(), sups_r[1].clone(), vec![n]];
                    let x3 = vec![bsc_r[0].clone(), bsc_r[1].clone(), vec![amp_w]];
                    let pl3 = SupportPlan::new(&s3, 100);
                    let (pv, _, ok) = eval_p_proxy_and_grad_dd(ch_lo_r, ch_hi_r, dp, &pl3, &x3, false);
                    let dpth = if ok { (pv - p0_proxy).hi } else { -1.0 };
                    local.push((n, dpth));
                }
                local
            }));
        }
        for h in hs {
            fock_results.extend(h.join().unwrap());
        }
    });
    fock_results.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("  Top 10 single-Fock |n><n| additions at w2=1e-6 (dp_th = P_proxy(w2) - P_proxy(0)):");
    for &(n, dpth) in fock_results.iter().take(10) {
        println!("    n={:2} (mod3={}): dp_th = {:+.6e} (d p_th / d w2 ~= {:+.4e})", n, n % 3, dpth, dpth / 1e-6);
    }
    let best_fock_dp = fock_results[0].1;
    let worst_fock_dp = fock_results.last().unwrap().1;
    println!(
        "  Summary A0: max dp_th = {:+.6e} (at n={}), min dp_th = {:+.6e} (at n={})",
        best_fock_dp,
        fock_results[0].0,
        worst_fock_dp,
        fock_results.last().unwrap().0
    );
    let _ = std::io::stdout().flush();

    // --- PARTS A1, A2, A3: 14 Parallel Full-DOF 32-Digit DD R=3 and R=4 Optimizations! ---
    println!("\n--- A1/A2/A3. 14-Thread Full-DOF 32-Digit DD P_proxy Sweep Across R=3 & R=4 Architectures ---");
    let _ = std::io::stdout().flush();

    // Helper: make Hermite-1 orthogonal mode on same support as x_r
    let make_hermite_orth = |sup: &[usize], xr: &[DD]| -> Vec<DD> {
        let nrm = dot_dd(xr, xr).sqrt();
        let u: Vec<DD> = xr.iter().map(|&v| v / nrm).collect();
        let mut mn = DD::ZERO;
        for (&n, &ui) in sup.iter().zip(&u) {
            mn += DD::from_i64(n as i64) * ui.sqr();
        }
        let mut v: Vec<DD> = sup.iter().zip(&u).map(|(&n, &ui)| (DD::from_i64(n as i64) - mn) * ui).collect();
        let proj = dot_dd(&u, &v);
        for i in 0..v.len() {
            v[i] -= proj * u[i];
        }
        let vn = dot_dd(&v, &v).sqrt();
        v.into_iter().map(|val| val / vn).collect()
    };
    let make_vac_orth = |xr: &[DD]| -> Vec<DD> {
        let nrm = dot_dd(xr, xr).sqrt();
        let u: Vec<DD> = xr.iter().map(|&v| v / nrm).collect();
        let mut v = vec![DD::ZERO; u.len()];
        v[0] = DD::ONE;
        let proj = dot_dd(&u, &v);
        for i in 0..v.len() {
            v[i] -= proj * u[i];
        }
        let vn = dot_dd(&v, &v).sqrt();
        v.into_iter().map(|val| val / vn).collect()
    };
    let make_interp_r2 = |s0: &[usize], x0: &[DD], s1: &[usize], x1: &[DD], s2: &[usize]| -> Vec<DD> {
        let w0 = dot_dd(x0, x0).sqrt().hi;
        let w1 = dot_dd(x1, x1).sqrt().hi;
        let mut pts: Vec<(f64, f64)> = Vec::new();
        for (&n, &v) in s0.iter().zip(x0) { pts.push((n as f64, v.hi / w0)); }
        for (&n, &v) in s1.iter().zip(x1) { pts.push((n as f64, v.hi / w1)); }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out: Vec<DD> = s2.iter().map(|&n| {
            let nf = n as f64;
            let idx = pts.partition_point(|p| p.0 < nf).clamp(1, pts.len() - 1);
            let (a0, y0) = pts[idx - 1];
            let (a1, y1) = pts[idx];
            let t = ((nf - a0) / (a1 - a0)).clamp(0.0, 1.0);
            DD::from_f64((1.0 - t) * y0 + t * y1)
        }).collect();
        let vn = dot_dd(&out, &out).sqrt();
        for v in &mut out { *v /= vn; }
        out
    };

    enum RankJob {
        FromState {
            label: String,
            sups: Vec<Vec<usize>>,
            d_cut: usize,
            x0: Vec<Vec<DD>>,
            p_hint: f64,
            disjoint: bool,
        },
        FromScratch {
            label: String,
            sups: Vec<Vec<usize>>,
            d_cut: usize,
            mu0: f64,
            sig0: f64,
            w_init: Vec<f64>,
            p_init: f64,
        },
    }

    let mut jobs: Vec<RankJob> = Vec::new();

    // A2-1: Same-residue R=3 on 0,1 mod 3 (U=58, D=100!): Hermite-1 mode on 0 mod 3, w2 = 1e-3 and 0.03
    let h0 = make_hermite_orth(&sups_b[0], &x_b[0]);
    let h1 = make_hermite_orth(&sups_b[1], &x_b[1]);
    let v0 = make_vac_orth(&x_b[0]);
    for &(lbl, w2) in &[("A2_R3_same_herm_1e-3", 1e-3_f64), ("A2_R3_same_herm_0.03", 0.03_f64)] {
        let sc = DD::from_f64((1.0 - w2).sqrt());
        let s2 = DD::from_f64(w2.sqrt());
        jobs.push(RankJob::FromState {
            label: lbl.into(),
            sups: vec![sups_b[0].clone(), sups_b[1].clone(), sups_b[0].clone()],
            d_cut: 100,
            x0: vec![
                x_b[0].iter().map(|&v| v * sc).collect(),
                x_b[1].iter().map(|&v| v * sc).collect(),
                h0.iter().map(|&v| v * s2).collect(),
            ],
            p_hint: pth_b,
            disjoint: false,
        });
    }
    // A2-2: Same-residue R=3 vacuum-orth mode on 0 mod 3, w2 = 1e-3
    {
        let w2 = 1e-3_f64;
        let sc = DD::from_f64((1.0 - w2).sqrt());
        let s2 = DD::from_f64(w2.sqrt());
        jobs.push(RankJob::FromState {
            label: "A2_R3_same_vac_1e-3".into(),
            sups: vec![sups_b[0].clone(), sups_b[1].clone(), sups_b[0].clone()],
            d_cut: 100,
            x0: vec![
                x_b[0].iter().map(|&v| v * sc).collect(),
                x_b[1].iter().map(|&v| v * sc).collect(),
                v0.iter().map(|&v| v * s2).collect(),
            ],
            p_hint: pth_b,
            disjoint: false,
        });
    }
    // A2-3: Same-residue R=4 on 0,1 mod 3 (U=58, D=100!): Hermite-1 modes on BOTH 0 and 1 mod 3!
    {
        let w23 = 1e-3_f64;
        let sc = DD::from_f64((1.0 - 2.0 * w23).sqrt());
        let s2 = DD::from_f64(w23.sqrt());
        jobs.push(RankJob::FromState {
            label: "A2_R4_same_herm_1e-3".into(),
            sups: vec![sups_b[0].clone(), sups_b[1].clone(), sups_b[0].clone(), sups_b[1].clone()],
            d_cut: 100,
            x0: vec![
                x_b[0].iter().map(|&v| v * sc).collect(),
                x_b[1].iter().map(|&v| v * sc).collect(),
                h0.iter().map(|&v| v * s2).collect(),
                h1.iter().map(|&v| v * s2).collect(),
            ],
            p_hint: pth_b,
            disjoint: false,
        });
    }

    // A1-1: Perturbative R=3 on M=3 (0, 1, 2) with tiny w2 = 1e-4 and 1e-2 (smooth 2 mod 3) + vacuum |2,5,8>
    let s2_m3: Vec<usize> = (2..=83).step_by(3).collect();
    let u2_m3 = make_interp_r2(&sups_b[0], &x_b[0], &sups_b[1], &x_b[1], &s2_m3);
    for &(lbl, w2) in &[("A1_R3_M3_012_w1e-4", 1e-4_f64), ("A1_R3_M3_012_w1e-2", 1e-2_f64)] {
        let sc = DD::from_f64((1.0 - w2).sqrt());
        let s2 = DD::from_f64(w2.sqrt());
        jobs.push(RankJob::FromState {
            label: lbl.into(),
            sups: vec![sups_b[0].clone(), sups_b[1].clone(), s2_m3.clone()],
            d_cut: 100,
            x0: vec![
                x_b[0].iter().map(|&v| v * sc).collect(),
                x_b[1].iter().map(|&v| v * sc).collect(),
                u2_m3.iter().map(|&v| v * s2).collect(),
            ],
            p_hint: pth_b,
            disjoint: false,
        });
    }
    // A1-2: Tiny vacuum-only 3rd state on {2, 5, 8} (adds ONLY 3 Fock indices -> U=61!)
    {
        let w2 = 1e-4_f64;
        let sc = DD::from_f64((1.0 - w2).sqrt());
        let s2 = DD::from_f64(w2.sqrt());
        let u_vac2 = vec![DD::from_f64(0.9), DD::from_f64(0.4), DD::from_f64(0.17320508)];
        jobs.push(RankJob::FromState {
            label: "A1_R3_vac258_w1e-4".into(),
            sups: vec![sups_b[0].clone(), sups_b[1].clone(), vec![2, 5, 8]],
            d_cut: 100,
            x0: vec![
                x_b[0].iter().map(|&v| v * sc).collect(),
                x_b[1].iter().map(|&v| v * sc).collect(),
                u_vac2.into_iter().map(|v| v * s2).collect(),
            ],
            p_hint: pth_b,
            disjoint: false,
        });
    }

    // A3: Multi-residue higher-rank combs from scratch!
    // M=3, R=3 (0, 1, 2) balanced from scratch (K=86, D=100)
    jobs.push(RankJob::FromScratch {
        label: "A3_M3_R3_012_K86".into(),
        sups: vec![
            (0..=86).step_by(3).collect(),
            (1..=86).step_by(3).collect(),
            (2..=86).step_by(3).collect(),
        ],
        d_cut: 100,
        mu0: 36.0,
        sig0: 8.5,
        w_init: vec![0.34, 0.33, 0.33],
        p_init: 0.190,
    });
    // M=4, R=3 (0, 1, 2) WITH EMPTY BUFFER 3 mod 4! Compact (K=78, U=60, D=96) + Medium (K=114, U=87, D=130) + High (K=154, D=172)!
    jobs.push(RankJob::FromScratch {
        label: "A3_M4_R3_012_U60_D96".into(),
        sups: vec![
            (0..=78).step_by(4).collect(),
            (1..=78).step_by(4).collect(),
            (2..=78).step_by(4).collect(),
        ],
        d_cut: 96,
        mu0: 42.0,
        sig0: 9.0,
        w_init: vec![0.30, 0.36, 0.34],
        p_init: 0.197,
    });
    jobs.push(RankJob::FromScratch {
        label: "A3_M4_R3_012_K114".into(),
        sups: vec![
            (0..=114).step_by(4).collect(),
            (1..=114).step_by(4).collect(),
            (2..=114).step_by(4).collect(),
        ],
        d_cut: 130,
        mu0: 60.0,
        sig0: 11.5,
        w_init: vec![0.30, 0.36, 0.34],
        p_init: 0.199,
    });
    jobs.push(RankJob::FromScratch {
        label: "A3_M4_R3_012_K154".into(),
        sups: vec![
            (0..=154).step_by(4).collect(),
            (1..=154).step_by(4).collect(),
            (2..=154).step_by(4).collect(),
        ],
        d_cut: 172,
        mu0: 80.0,
        sig0: 14.0,
        w_init: vec![0.30, 0.36, 0.34],
        p_init: 0.201,
    });
    // M=5, R=3 (0, 1, 2) & (0, 1, 3) (two empty buffers!)
    jobs.push(RankJob::FromScratch {
        label: "A3_M5_R3_012_K122".into(),
        sups: vec![
            (0..=122).step_by(5).collect(),
            (1..=122).step_by(5).collect(),
            (2..=122).step_by(5).collect(),
        ],
        d_cut: 138,
        mu0: 62.0,
        sig0: 12.5,
        w_init: vec![0.30, 0.36, 0.34],
        p_init: 0.195,
    });
    jobs.push(RankJob::FromScratch {
        label: "A3_M5_R3_013_K123".into(),
        sups: vec![
            (0..=123).step_by(5).collect(),
            (1..=123).step_by(5).collect(),
            (3..=123).step_by(5).collect(),
        ],
        d_cut: 138,
        mu0: 62.0,
        sig0: 12.5,
        w_init: vec![0.34, 0.34, 0.32],
        p_init: 0.195,
    });
    // M=5, R=4 (0, 1, 2, 3) WITH EMPTY BUFFER 4 mod 5!
    jobs.push(RankJob::FromScratch {
        label: "A3_M5_R4_0123_K123".into(),
        sups: vec![
            (0..=123).step_by(5).collect(),
            (1..=123).step_by(5).collect(),
            (2..=123).step_by(5).collect(),
            (3..=123).step_by(5).collect(),
        ],
        d_cut: 138,
        mu0: 62.0,
        sig0: 12.5,
        w_init: vec![0.24, 0.26, 0.26, 0.24],
        p_init: 0.195,
    });

    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for job in &jobs {
            hs.push(s.spawn(move || {
                let tj = Instant::now();
                match job {
                    RankJob::FromState { label, sups, d_cut, x0, p_hint, disjoint } => {
                        let (pth0, _) = exact_pth_real(sups, x0, *d_cut, *p_hint);
                        let (pth, xf) = optimize_pth_from_state(sups, *d_cut, x0, pth0.max(0.185), 3, 120, *disjoint);
                        let (ws, mn) = state_stats(sups, &xf);
                        let u_uniq = {
                            let mut set = std::collections::HashSet::new();
                            for sv in sups { for &n in sv { set.insert(n); } }
                            set.len()
                        };
                        println!(
                            "  [{:22}] R={} U={:3} D={:3} | init={:.7} -> p_th={:.7} (vs base {:+.7}) | w={:?} <n>={:5.1} ({:.1}s)",
                            label,
                            sups.len(),
                            u_uniq,
                            d_cut,
                            pth0,
                            pth,
                            pth - pth_b,
                            ws.iter().map(|v| (v * 1e4).round() / 1e4).collect::<Vec<_>>(),
                            mn,
                            tj.elapsed().as_secs_f64()
                        );
                        let _ = std::io::stdout().flush();
                        if pth > 0.2029161 && u_uniq <= 65 {
                            let p_save = ((pth - 1.5e-5) * 1e7).floor() / 1e7;
                            let p_int = (p_save * 10_000_000.0).round() as i64;
                            let out = format!(
                                r"opt_general\win_{}_p{:.6}.json",
                                label, p_save
                            );
                            let _ = write_witness_json(&out, &format!("{}/10000000", p_int), *d_cut, sups, &xf, 100_000_000_000_000_000_000);
                        }
                    }
                    RankJob::FromScratch { label, sups, d_cut, mu0, sig0, w_init, p_init } => {
                        let (pth, xf) = optimize_pth_two_stage(sups, *d_cut, *mu0, *sig0, w_init, *p_init, 3, 3, 120, true);
                        let (ws, mn) = state_stats(sups, &xf);
                        let u_uniq: usize = sups.iter().map(|v| v.len()).sum();
                        println!(
                            "  [{:22}] R={} U={:3} D={:3} | p_th={:.7} (vs base {:+.7}) | w={:?} <n>={:5.1} ({:.1}s)",
                            label,
                            sups.len(),
                            u_uniq,
                            d_cut,
                            pth,
                            pth - pth_b,
                            ws.iter().map(|v| (v * 1e4).round() / 1e4).collect::<Vec<_>>(),
                            mn,
                            tj.elapsed().as_secs_f64()
                        );
                        let _ = std::io::stdout().flush();
                        if pth > 0.2029161 {
                            let p_save = ((pth - 1.5e-5) * 1e7).floor() / 1e7;
                            let p_int = (p_save * 10_000_000.0).round() as i64;
                            let out = format!(
                                r"opt_general\win_{}_p{:.6}.json",
                                label, p_save
                            );
                            let _ = write_witness_json(&out, &format!("{}/10000000", p_int), *d_cut, sups, &xf, 100_000_000_000_000_000_000);
                        }
                    }
                }
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
    });
}

// ============================================================================================
// EXPERIMENT B: Exact 32-Digit Hessian Spectrum + Symmetry-Breaking + Non-Orthogonal + Complex!
// ============================================================================================
pub fn run_exp_symmetry_break() {
    println!("==================================================================================");
    println!("  EXPERIMENT B: Exact 32-Digit DD Symmetry-Breaking, Non-Orthogonal & Complex Audit");
    println!("==================================================================================");
    let _ = std::io::stdout().flush();

    let t0 = Instant::now();
    let (sups_b, x_b, pth_b) = build_m3_u58_d100_baseline();
    let (ws_b, mn_b) = state_stats(&sups_b, &x_b);
    println!(
        "Baseline M=3 (0,1) U=58, D=100: p_th = {:.7} | w0={:.4} <n>={:.2} ({:.1}s)",
        pth_b, ws_b[0], mn_b, t0.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let dp = DD::from_f64(1e-4);
    let p_hi = pth_b;

    // --- PART B1: EXACT 24x24 HESSIAN MATRIX OF P_proxy ON VACUUM FORBIDDEN DOFs (n <= 11)! ---
    // Forbidden DOFs in n <= 11:
    //   In psi0 (normally 0 mod 3): forbidden n = 1, 2, 4, 5, 7, 8, 10, 11 (8 DOFs: 4 cross-res + 4 res-2!)
    //   In psi1 (normally 1 mod 3): forbidden n = 0, 2, 3, 5, 6, 8, 9, 11  (8 DOFs: 4 cross-res + 4 res-2!)
    // Plus res-2 at n = 14, 17 in both (4 DOFs) -> 20 total vacuum forbidden DOFs!
    println!("\n--- B1. Exact 20x20 Vacuum Forbidden-DOF Gradient & Hessian Spectrum of P_proxy ---");
    let forb_list: Vec<(usize, usize)> = vec![
        (0, 1), (0, 2), (0, 4), (0, 5), (0, 7), (0, 8), (0, 10), (0, 11), (0, 14), (0, 17),
        (1, 0), (1, 2), (1, 3), (1, 5), (1, 6), (1, 8), (1, 9), (1, 11), (1, 14), (1, 17),
    ];
    let n_forb = forb_list.len();
    // Build expanded support containing baseline + all forbidden DOFs (with value 0 at baseline!)
    let mut s_exp = sups_b.clone();
    let mut x_exp = x_b.clone();
    for &(r, n) in &forb_list {
        if !s_exp[r].contains(&n) {
            s_exp[r].push(n);
            x_exp[r].push(DD::ZERO);
        }
    }
    for r in 0..2 {
        let mut pairs: Vec<(usize, DD)> = s_exp[r].iter().copied().zip(x_exp[r].iter().copied()).collect();
        pairs.sort_by_key(|t| t.0);
        s_exp[r] = pairs.iter().map(|t| t.0).collect();
        x_exp[r] = pairs.iter().map(|t| t.1).collect();
    }
    let forb_pos: Vec<(usize, usize)> = forb_list
        .iter()
        .map(|&(r, n)| (r, s_exp[r].iter().position(|&v| v == n).unwrap()))
        .collect();

    let mut ch_lo_h = ChannelDD::new(DD::from_f64(p_hi - 1e-4), 85, 100);
    let mut ch_hi_h = ChannelDD::new(DD::from_f64(p_hi), 85, 100);
    ch_lo_h.ensure_columns(&s_exp);
    ch_hi_h.ensure_columns(&s_exp);
    let plan_exp = SupportPlan::new(&s_exp, 100);

    let (p_ref, g_ref, ok_ref) = eval_p_proxy_and_grad_dd(&ch_lo_h, &ch_hi_h, dp, &plan_exp, &x_exp, true);
    assert!(ok_ref);
    let max_g_forb = forb_pos.iter().map(|&(r, idx)| g_ref[r][idx].abs().hi).fold(0.0_f64, f64::max);
    println!("  First-order grad norm on all 20 forbidden vacuum DOFs: max|g_forb| = {:.3e}", max_g_forb);

    // Exact 20x20 Hessian via central differences of exact DD analytic gradient (eps = 1e-9), max 14 threads!
    let eps_h = DD::from_f64(1e-9);
    let mut hess_cols = vec![vec![DD::ZERO; n_forb]; n_forb];
    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for tid in 0..14usize {
            let ch_lo_r = &ch_lo_h;
            let ch_hi_r = &ch_hi_h;
            let plan_r = &plan_exp;
            let x_r = &x_exp;
            let fpos_r = &forb_pos;
            hs.push(s.spawn(move || {
                let mut local = Vec::new();
                for j in (tid..n_forb).step_by(14) {
                    let (rj, idxj) = fpos_r[j];
                    let mut xp = x_r.clone();
                    let mut xm = x_r.clone();
                    xp[rj][idxj] += eps_h;
                    xm[rj][idxj] -= eps_h;
                    let (_, gp, _) = eval_p_proxy_and_grad_dd(ch_lo_r, ch_hi_r, dp, plan_r, &xp, true);
                    let (_, gm, _) = eval_p_proxy_and_grad_dd(ch_lo_r, ch_hi_r, dp, plan_r, &xm, true);
                    let col: Vec<DD> = fpos_r
                        .iter()
                        .map(|&(ri, idxi)| (gp[ri][idxi] - gm[ri][idxi]) / (DD::TWO * eps_h))
                        .collect();
                    local.push((j, col));
                }
                local
            }));
        }
        for h in hs {
            for (j, col) in h.join().unwrap() {
                hess_cols[j] = col;
            }
        }
    });
    let mut h_mat = vec![DD::ZERO; n_forb * n_forb];
    let mut max_asym = 0.0_f64;
    for i in 0..n_forb {
        for j in 0..n_forb {
            let hij = DD::HALF * (hess_cols[j][i] + hess_cols[i][j]);
            max_asym = max_asym.max((hess_cols[j][i] - hess_cols[i][j]).abs().hi);
            h_mat[i * n_forb + j] = hij;
        }
    }
    let (h_evals, h_evecs) = eigh_dd(n_forb, &h_mat);
    let mut order: Vec<usize> = (0..n_forb).collect();
    order.sort_by(|&a, &b| h_evals[b].hi.total_cmp(&h_evals[a].hi));
    println!("  Exact 20x20 Forbidden-Vacuum Hessian (symmetry err={:.2e}):", max_asym);
    println!("    Top 6 eigenvalues (largest/most-positive first):");
    for &k in order.iter().take(6) {
        let mut comp_str = String::new();
        for i in 0..n_forb {
            let v = h_evecs[i * n_forb + k].hi;
            if v.abs() > 0.12 {
                comp_str.push_str(&format!(" ({},n={}):{:+.2}", forb_list[i].0, forb_list[i].1, v));
            }
        }
        println!("      lam = {:+.6e} | top comps:{}", h_evals[k].hi, comp_str);
    }
    println!(
        "    Bottom eigenvalue: lam_min = {:+.6e} | # positive evals = {}",
        h_evals[*order.last().unwrap()].hi,
        order.iter().filter(|&&k| h_evals[k].hi > 0.0).count()
    );
    let _ = std::io::stdout().flush();

    // --- PART B1b: Exact 1D curvature across ALL forbidden bulk+tail indices n = 0..85 (finite step eps=1e-4) ---
    println!("\n--- B1b. Full-Range Single-Tooth Forbidden Perturbation Scan (eps=1e-4, n=0..85) ---");
    let mut full_scan: Vec<(usize, usize, f64)> = Vec::new();
    let all_n_sup = vec![(0..=85).collect::<Vec<usize>>()];
    let mut ch_lo_all = ChannelDD::new(DD::from_f64(p_hi - 1e-4), 85, 100);
    let mut ch_hi_all = ChannelDD::new(DD::from_f64(p_hi), 85, 100);
    ch_lo_all.ensure_columns(&all_n_sup);
    ch_hi_all.ensure_columns(&all_n_sup);

    // Sample all forbidden entries (every r=0,1 and n in 0..85 with n not in S_r, step 1 up to 25 and step 3 above)
    let mut cand_pairs: Vec<(usize, usize)> = Vec::new();
    for r in 0..2 {
        for n in 0..=85 {
            if !sups_b[r].contains(&n) && (n <= 24 || n % 3 == 2 || n == 48 || n == 49 || n == 51 || n == 52 || n == 84 || n == 85) {
                cand_pairs.push((r, n));
            }
        }
    }
    let eps_1d = DD::from_f64(1e-4);
    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for tid in 0..14 {
            let sups_r = &sups_b;
            let xb_r = &x_b;
            let cands_r = &cand_pairs;
            let ch_lo_r = &ch_lo_all;
            let ch_hi_r = &ch_hi_all;
            hs.push(s.spawn(move || {
                let mut local = Vec::new();
                for idx in (tid..cands_r.len()).step_by(14) {
                    let (r, n) = cands_r[idx];
                    let mut sc = sups_r.clone();
                    let mut xc = xb_r.clone();
                    let pos = sc[r].partition_point(|&v| v < n);
                    sc[r].insert(pos, n);
                    xc[r].insert(pos, eps_1d);
                    let pl = SupportPlan::new(&sc, 100);
                    let (vp, _, okp) = eval_p_proxy_and_grad_dd(ch_lo_r, ch_hi_r, dp, &pl, &xc, false);
                    xc[r][pos] = -eps_1d;
                    let (vm, _, okm) = eval_p_proxy_and_grad_dd(ch_lo_r, ch_hi_r, dp, &pl, &xc, false);
                    let best_d = (if okp { (vp - p_ref).hi } else { -1.0 })
                        .max(if okm { (vm - p_ref).hi } else { -1.0 });
                    local.push((r, n, best_d));
                }
                local
            }));
        }
        for h in hs {
            full_scan.extend(h.join().unwrap());
        }
    });
    full_scan.sort_by(|a, b| b.2.total_cmp(&a.2));
    println!("  Top 8 forbidden additions at |eps|=1e-4 across n=0..85:");
    for &(r, n, d) in full_scan.iter().take(8) {
        println!("    (r={}, n={:2}, mod3={}): max d(P_proxy) = {:+.6e}", r, n, n % 3, d);
    }
    let _ = std::io::stdout().flush();

    // --- PART B2: Finite-Amplitude Mixed-Residue, Non-Orthogonal, & Unconstrained Dense Optimization! ---
    println!("\n--- B2. Finite-Amplitude Mixed-Residue, Non-Orthogonal & Unconstrained Dense DD P_proxy ---");
    let _ = std::io::stdout().flush();

    let mut b2_jobs: Vec<(String, Vec<Vec<usize>>, usize, Vec<Vec<DD>>, f64)> = Vec::new();

    // B2-1: Follow top Hessian eigenvector (if positive or least negative!) on expanded support s_exp!
    {
        let top_k = order[0];
        for &(lbl, amp) in &[("B2_hess_top_1e-4", 1e-4_f64), ("B2_hess_top_1e-2", 1e-2_f64)] {
            let mut x_pert = x_exp.clone();
            for i in 0..n_forb {
                let (r, idx) = forb_pos[i];
                x_pert[r][idx] += DD::from_f64(amp) * h_evecs[i * n_forb + top_k];
            }
            b2_jobs.push((lbl.into(), s_exp.clone(), 100, x_pert, pth_b));
        }
    }
    // B2-2: Mod-3 U=58 + vacuum n={2, 5, 8} added to BOTH psi0 & psi1 (++ and +- seeds)
    for &(lbl, sgn1, amp) in &[
        ("B2_res2_vac_pp_1e-3", 1.0_f64, 1e-3_f64),
        ("B2_res2_vac_pm_1e-3", -1.0_f64, 1e-3_f64),
        ("B2_res2_vac_pm_2e-2", -1.0_f64, 2e-2_f64),
    ] {
        let mut sc = sups_b.clone();
        let mut xc = x_b.clone();
        for &n in &[2usize, 5, 8] {
            let p0 = sc[0].partition_point(|&v| v < n);
            sc[0].insert(p0, n);
            xc[0].insert(p0, DD::from_f64(amp));
            let p1 = sc[1].partition_point(|&v| v < n);
            sc[1].insert(p1, n);
            xc[1].insert(p1, DD::from_f64(sgn1 * amp));
        }
        b2_jobs.push((lbl.into(), sc, 100, xc, pth_b));
    }
    // B2-3: Mod-3 U=58 + FULL dense vacuum n=0..14 on BOTH psi0 and psi1 (non-orthogonal + all 3 residues!)
    {
        let mut sc = sups_b.clone();
        let mut xc = x_b.clone();
        for n in 0..=14 {
            for r in 0..2 {
                if !sc[r].contains(&n) {
                    let pos = sc[r].partition_point(|&v| v < n);
                    sc[r].insert(pos, n);
                    let sgn = if (r + n) % 2 == 0 { 1.0 } else { -1.0 };
                    xc[r].insert(pos, DD::from_f64(sgn * 1e-4));
                }
            }
        }
        b2_jobs.push(("B2_full_dense_vac14".into(), sc, 100, xc, pth_b));
    }
    // B2-4: Non-orthogonal overlap ONLY inside 0, 1 mod 3! (Same U=58 unique indices!)
    // Both psi0 and psi1 supported on S_union = {n <= 85 : n % 3 != 2}!
    {
        let mut s_u: Vec<usize> = sups_b[0].iter().chain(sups_b[1].iter()).copied().collect();
        s_u.sort_unstable();
        for &(lbl, theta) in &[("B2_nonorth_01_th0.02", 0.02_f64), ("B2_nonorth_01_th0.10", 0.10_f64)] {
            let ct = DD::from_f64(theta.cos());
            let st = DD::from_f64(theta.sin());
            let mut u0 = vec![DD::ZERO; s_u.len()];
            let mut u1 = vec![DD::ZERO; s_u.len()];
            for (i, &n) in s_u.iter().enumerate() {
                if let Some(p0) = sups_b[0].iter().position(|&v| v == n) {
                    u0[i] += ct * x_b[0][p0];
                    u1[i] += st * x_b[0][p0];
                }
                if let Some(p1) = sups_b[1].iter().position(|&v| v == n) {
                    u0[i] += st * x_b[1][p1];
                    u1[i] += ct * x_b[1][p1];
                }
            }
            b2_jobs.push((lbl.into(), vec![s_u.clone(), s_u.clone()], 100, vec![u0, u1], pth_b));
        }
    }
    // B2-5: Completely UNCONSTRAINED DENSE n = 0..55 (U=56, D=70) from perturbed M=3 seed AND from scratch!
    {
        let s_dense: Vec<usize> = (0..=55).collect();
        let mut x0_d = vec![DD::ZERO; 56];
        let mut x1_d = vec![DD::ZERO; 56];
        // Build smooth Gaussian on 0 mod 3 and 1 mod 3 + 2% non-mod-3 perturbation everywhere!
        for n in 0..=55 {
            let d = (n as f64 - 28.0) / 7.5;
            let g = (-0.25 * d * d).exp();
            if n % 3 == 0 { x0_d[n] = DD::from_f64(g); } else { x0_d[n] = DD::from_f64(0.01 * g * if n % 2 == 0 { 1.0 } else { -1.0 }); }
            if n % 3 == 1 { x1_d[n] = DD::from_f64(1.08 * g); } else { x1_d[n] = DD::from_f64(0.01 * g * if n % 2 == 0 { -1.0 } else { 1.0 }); }
        }
        b2_jobs.push(("B2_unconst_dense_K55".into(), vec![s_dense.clone(), s_dense], 70, vec![x0_d, x1_d], 0.2000));
    }

    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for job in &b2_jobs {
            hs.push(s.spawn(move || {
                let (label, sups, d_cut, x0, p_hint) = job;
                let tj = Instant::now();
                let (pth0, _) = exact_pth_real(sups, x0, *d_cut, *p_hint);
                let (pth, xf) = optimize_pth_from_state(sups, *d_cut, x0, pth0.max(0.180), 3, 120, false);
                // Measure leakage outside original M=3 (0,1) supports AND overlap |<psi0|psi1>|
                let n0 = dot_dd(&xf[0], &xf[0]).sqrt().hi;
                let n1 = dot_dd(&xf[1], &xf[1]).sqrt().hi;
                let mut leak_res2 = 0.0_f64;
                let mut leak_cross = 0.0_f64;
                for (&n, &v) in sups[0].iter().zip(&xf[0]) {
                    if n % 3 == 2 { leak_res2 = leak_res2.max((v.hi / n0).abs()); }
                    if n % 3 == 1 { leak_cross = leak_cross.max((v.hi / n0).abs()); }
                }
                for (&n, &v) in sups[1].iter().zip(&xf[1]) {
                    if n % 3 == 2 { leak_res2 = leak_res2.max((v.hi / n1).abs()); }
                    if n % 3 == 0 { leak_cross = leak_cross.max((v.hi / n1).abs()); }
                }
                // Compute |<u0|u1>|
                let mut ov = 0.0_f64;
                for (i, &n) in sups[0].iter().enumerate() {
                    if let Some(j) = sups[1].iter().position(|&v| v == n) {
                        ov += (xf[0][i].hi / n0) * (xf[1][j].hi / n1);
                    }
                }
                println!(
                    "  [{:22}] init={:.7} -> p_th={:.7} (vs base {:+.7}) | max|r2|={:.2e} max|cross|={:.2e} |<0|1>|={:.2e} ({:.1}s)",
                    label, pth0, pth, pth - pth_b, leak_res2, leak_cross, ov.abs(), tj.elapsed().as_secs_f64()
                );
                let _ = std::io::stdout().flush();
                if pth > 0.2029161 {
                    let p_save = ((pth - 1.5e-5) * 1e7).floor() / 1e7;
                    let p_int = (p_save * 10_000_000.0).round() as i64;
                    let out = format!(
                        r"opt_general\win_{}_p{:.6}.json",
                        label, p_save
                    );
                    let _ = write_witness_json(&out, &format!("{}/10000000", p_int), *d_cut, sups, &xf, 100_000_000_000_000_000_000);
                }
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
    });

    // --- PART B3: Exact 32-Digit Complex-Phase Perturbation & Full-DOF Complex P_proxy Test! ---
    println!("\n--- B3. Exact 32-Digit Complex-Phase Perturbations & Complex P_proxy BFGS (U=58, D=100) ---");
    let _ = std::io::stdout().flush();
    let plan_b = SupportPlan::new(&sups_b, 100);
    let mut ch_lo_b = ChannelDD::new(DD::from_f64(p_hi - 1e-4), 85, 100);
    let mut ch_hi_b = ChannelDD::new(DD::from_f64(p_hi), 85, 100);
    ch_lo_b.ensure_columns(&sups_b);
    ch_hi_b.ensure_columns(&sups_b);

    // B3-1: Kerr nonlinear phase chirp e^{i * gamma * n^2} at gamma = 1e-5, 1e-4, 1e-3, 1e-2
    for &gamma in &[1e-5_f64, 1e-4, 1e-3, 1e-2] {
        let mut xr = x_b.clone();
        let mut xi: Vec<Vec<DD>> = x_b.iter().map(|v| vec![DD::ZERO; v.len()]).collect();
        for r in 0..2 {
            for (i, &n) in sups_b[r].iter().enumerate() {
                let ph = gamma * (n as f64) * (n as f64);
                xr[r][i] = x_b[r][i] * DD::from_f64(ph.cos());
                xi[r][i] = x_b[r][i] * DD::from_f64(ph.sin());
            }
        }
        let (pv, _, _, ok) = eval_p_proxy_and_grad_complex_dd(&ch_lo_b, &ch_hi_b, dp, &plan_b, &xr, &xi, false);
        let dp_v = if ok { (pv - p_ref).hi } else { -1.0 };
        println!("  Kerr phase exp(i*{:.0e}*n^2): d(P_proxy) = {:+.6e}", gamma, dp_v);
    }

    // B3-2: Imaginary perturbation on individual low-n vacuum teeth + Full-DOF Complex P_proxy BFGS!
    let mut x_re_p = x_b.clone();
    let mut x_im_p: Vec<Vec<DD>> = x_b.iter().map(|v| vec![DD::ZERO; v.len()]).collect();
    for r in 0..2 {
        for i in 0..sups_b[r].len() {
            // Smooth nonlinear imaginary perturbation proportional to amp
            let ph = 0.02 * (((r * 7 + i * 13) % 11) as f64 - 5.0) / 5.0;
            x_re_p[r][i] = x_b[r][i] * DD::from_f64(ph.cos());
            x_im_p[r][i] = x_b[r][i] * DD::from_f64(ph.sin());
        }
    }
    let tc = Instant::now();
    let pth_c0 = exact_pth_complex(&sups_b, &x_re_p, &x_im_p, 100, pth_b);
    let (_, xrf, xif, it_c) = full_dof_p_proxy_complex_dd(
        &ch_lo_b, &ch_hi_b, dp, &plan_b, &x_re_p, &x_im_p, 80, 1e-18, false,
    );
    let pth_cf = exact_pth_complex(&sups_b, &xrf, &xif, 100, pth_b);
    let max_im = xif.iter().flat_map(|v| v.iter()).map(|v| v.abs().hi).fold(0.0_f64, f64::max);
    println!(
        "  Full-DOF Complex P_proxy BFGS (U=58, D=100, nit={}): init={:.7} -> p_th={:.7} (vs real base {:+.7}) | max|Im|={:.2e} ({:.1}s)",
        it_c, pth_c0, pth_cf, pth_cf - pth_b, max_im, tc.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();
}

// ============================================================================================
// EXPERIMENT C: Asymmetric Supports, Tail-Only Stride-6, Greedy L0, & Adaptive sqrt(n) Grids!
// ============================================================================================
pub fn run_exp_adaptive_asym() {
    println!("==================================================================================");
    println!("  EXPERIMENT C: Asymmetric, Tail-Strided, Adaptive sqrt(n) & Tooth-Shift Sweep    ");
    println!("==================================================================================");
    let _ = std::io::stdout().flush();

    let t0 = Instant::now();
    let (sups_b, x_b, pth_b) = build_m3_u58_d100_baseline();
    println!(
        "Baseline M=3 (0,1) sym (29,29) U=58, D=100: p_th = {:.7} ({:.1}s)",
        pth_b, t0.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    // Build 14 genuinely distinct support geometries targeting U=58 (and U=60)!
    let mut jobs: Vec<(String, Vec<Vec<usize>>, usize, f64, f64, Vec<f64>, f64)> = Vec::new();

    // --- C1: Asymmetric (U0, U1) splits at exact U=58, D=100, PLUS M=3 (0,2)! ---
    for &(u0, u1) in &[(30usize, 28usize), (28, 30), (31, 27), (27, 31)] {
        let s0: Vec<usize> = (0..u0).map(|k| 3 * k).collect();
        let s1: Vec<usize> = (0..u1).map(|k| 3 * k + 1).collect();
        jobs.push((format!("C1_asym_{}_{}_D100", u0, u1), vec![s0, s1], 100, 49.0, 9.2, vec![0.46, 0.54], 0.2022));
    }
    // M=3 res=(0, 2) (|1> is empty buffer!)
    jobs.push((
        "C1_M3_res02_U58_D100".into(),
        vec![(0..29).map(|k| 3 * k).collect(), (0..29).map(|k| 3 * k + 2).collect()],
        100, 49.0, 9.2, vec![0.46, 0.54], 0.198,
    ));

    // --- C2: Tail-Only Stride-6 (100% Mod-3 Block-Diagonal!) at U=58! ---
    // C2a: Contiguous 0..73 (50 teeth) + strided tail 78,79,84,85,90,91,96,97 (8 teeth -> U=58, n_max=97!)
    {
        let mut s0: Vec<usize> = (0..=72).step_by(3).collect();
        s0.extend([78, 84, 90, 96]);
        let mut s1: Vec<usize> = (1..=73).step_by(3).collect();
        s1.extend([79, 85, 91, 97]);
        jobs.push(("C2_tail6_72_97_D100".into(), vec![s0.clone(), s1.clone()], 100, 50.0, 9.5, vec![0.46, 0.54], 0.2015));
        jobs.push(("C2_tail6_72_97_D108".into(), vec![s0, s1], 108, 50.0, 9.5, vec![0.46, 0.54], 0.2015));
    }
    // C2b: Contiguous 0..64 (44 teeth) + strided tail 69..106 (14 teeth -> U=58, n_max=106!)
    {
        let mut s0: Vec<usize> = (0..=63).step_by(3).collect();
        s0.extend([69, 75, 81, 87, 93, 99, 105]);
        let mut s1: Vec<usize> = (1..=64).step_by(3).collect();
        s1.extend([70, 76, 82, 88, 94, 100, 106]);
        jobs.push(("C2_tail6_63_106_D112".into(), vec![s0, s1], 112, 50.0, 10.0, vec![0.46, 0.54], 0.2000));
    }
    // C2c: Ultra-gentle tail skip: drop ONLY 1 upper tooth pair (78,79) to add (87,88) -> U=58, n_max=88!
    {
        let mut s0: Vec<usize> = (0..=87).step_by(3).filter(|&n| n != 78).collect();
        let mut s1: Vec<usize> = (1..=88).step_by(3).filter(|&n| n != 79).collect();
        s0.sort_unstable();
        s1.sort_unstable();
        jobs.push(("C2_skip78_to88_D100".into(), vec![s0, s1], 100, 49.0, 9.2, vec![0.46, 0.54], 0.2020));
    }
    // C2d: Drop ONLY (81,82) to add (87,88) -> U=58, n_max=88!
    {
        let s0: Vec<usize> = (0..=87).step_by(3).filter(|&n| n != 81).collect();
        let s1: Vec<usize> = (1..=88).step_by(3).filter(|&n| n != 82).collect();
        jobs.push(("C2_skip81_to88_D100".into(), vec![s0, s1], 100, 49.0, 9.2, vec![0.46, 0.54], 0.2020));
    }

    // --- C3: Adaptive / Chirped sqrt(n) Non-Uniform Paired Spacing (n_{1,k} = n_{0,k} + 1, U=58!) ---
    // C3a: Contiguous M=3 up to n=55 (19 pairs), then spacing 4 for top 10 pairs -> n_max=95!
    {
        let mut s0: Vec<usize> = (0..=54).step_by(3).collect();
        for k in 1..=10 { s0.push(54 + 4 * k); }
        let s1: Vec<usize> = s0.iter().map(|&n| n + 1).collect();
        jobs.push(("C3_chirp3to4_54_95".into(), vec![s0, s1], 106, 50.0, 9.8, vec![0.46, 0.54], 0.197));
    }
    // C3b: Contiguous M=3 up to n=69 (24 pairs), then spacing 4 for top 5 pairs -> n_max=90!
    {
        let mut s0: Vec<usize> = (0..=69).step_by(3).collect();
        for k in 1..=5 { s0.push(69 + 4 * k); }
        let s1: Vec<usize> = s0.iter().map(|&n| n + 1).collect();
        jobs.push(("C3_chirp3to4_69_90".into(), vec![s0, s1], 102, 49.0, 9.4, vec![0.46, 0.54], 0.200));
    }
    // C3c: Pure smooth quadratic chirp n0[k] = round(2.5*k + 0.025*k^2) (29 pairs -> U=58, n_max=91!)
    {
        let mut s0: Vec<usize> = Vec::new();
        for k in 0..29 {
            let mut v = (2.5 * (k as f64) + 0.025 * (k as f64) * (k as f64)).round() as usize;
            if let Some(&prev) = s0.last() {
                if v < prev + 2 { v = prev + 2; }
            }
            s0.push(v);
        }
        let s1: Vec<usize> = s0.iter().map(|&n| n + 1).collect();
        jobs.push(("C3_quad_sqrtN_U58".into(), vec![s0, s1], 102, 46.0, 9.5, vec![0.46, 0.54], 0.195));
    }
    // C3d: Single-tooth top shift: move ONLY top pair (84, 85) -> (85, 86) or (86, 87) (breaks mod-3 ONLY at extreme top!)
    {
        let mut s0: Vec<usize> = (0..=81).step_by(3).collect();
        s0.push(86);
        let mut s1: Vec<usize> = (1..=82).step_by(3).collect();
        s1.push(87);
        jobs.push(("C3_topshift_86_87".into(), vec![s0, s1], 100, 49.0, 9.2, vec![0.46, 0.54], 0.2020));
    }

    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for job in &jobs {
            hs.push(s.spawn(move || {
                let (label, sups, d_cut, mu0, sig0, w_init, p_init) = job;
                let tj = Instant::now();
                let plan = SupportPlan::new(sups, *d_cut);
                let (pth, xf) = optimize_pth_two_stage(sups, *d_cut, *mu0, *sig0, w_init, *p_init, 3, 3, 140, true);
                let (ws, mn) = state_stats(sups, &xf);
                let u_cnt = sups[0].len() + sups[1].len();
                let nmax = sups.iter().flat_map(|v| v.iter()).copied().max().unwrap_or(0);
                println!(
                    "  [{:22}] U={:2} nmax={:3} D={:3} blks={:2} | p_th={:.7} (vs base {:+.7}) | w0={:.4} <n>={:5.1} ({:.1}s)",
                    label, u_cnt, nmax, d_cut, plan.comps_rb.len(), pth, pth - pth_b, ws[0], mn, tj.elapsed().as_secs_f64()
                );
                let _ = std::io::stdout().flush();
                if pth > 0.2029161 {
                    let p_save = ((pth - 1.5e-5) * 1e7).floor() / 1e7;
                    let p_int = (p_save * 10_000_000.0).round() as i64;
                    let out = format!(
                        r"opt_general\win_{}_p{:.6}.json",
                        label, p_save
                    );
                    let _ = write_witness_json(&out, &format!("{}/10000000", p_int), *d_cut, sups, &xf, 100_000_000_000_000_000_000);
                }
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
    });

    // Also run single-tooth shift tests around converged baseline x_b (e.g. moving 84->87 or 85->88)!
    println!("\n--- C4. Surgical 1-Tooth & 1-Pair Shift Ablations From Exact Baseline U=58 (p_th={:.7}) ---", pth_b);
    let shifts: Vec<(&str, usize, usize, usize)> = vec![
        ("shift_r0_84_to_87", 0, 84, 87),
        ("shift_r1_85_to_88", 1, 85, 88),
        ("shift_r0_84_to_85_ov", 0, 84, 85),
        ("shift_r0_3_to_2", 0, 3, 2),
        ("shift_r1_4_to_5", 1, 4, 5),
        ("shift_r1_1_to_2", 1, 1, 2),
    ];
    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for &(lbl, r, old_n, new_n) in &shifts {
            let sups_r = &sups_b;
            let xb_r = &x_b;
            hs.push(s.spawn(move || {
                let mut sc = sups_r.clone();
                let mut xc = xb_r.clone();
                let pos = sc[r].iter().position(|&v| v == old_n).unwrap();
                sc[r][pos] = new_n;
                let mut pairs: Vec<(usize, DD)> = sc[r].iter().copied().zip(xc[r].iter().copied()).collect();
                pairs.sort_by_key(|t| t.0);
                sc[r] = pairs.iter().map(|t| t.0).collect();
                xc[r] = pairs.iter().map(|t| t.1).collect();
                let (pth, _) = optimize_pth_from_state(&sc, 100, &xc, pth_b, 3, 120, false);
                println!("  [{:22}] p_th = {:.7} (vs base {:+.7})", lbl, pth, pth - pth_b);
                let _ = std::io::stdout().flush();
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
    });
}

// ============================================================================================
// ZERO-ARTIFACT CLOSEOUT SUITE:
//   1. Fully converged U=58 (500-iter single-Hessian Full-DOF P_proxy) + U=56 / U=54 / U=50 / U=48 live seeds
//   2. High-accuracy 20x20 Forbidden-Vacuum Hessian at eps_h = 1e-11 (fixes O(eps^3) nonlinearity!)
//   3. Exact Poisson-Matched R=3 (0,1,2) w2 -> 0+ directional derivative curve!
//   4. 14-Thread LIVE-BASIN Warm-Started Asymmetric, Tail-Skip, Tail-Stride-6, Chirped 3->4 & M=3(0,2) Sweep!
// ============================================================================================
pub fn run_exp_rigorous_closeout() {
    println!("==================================================================================");
    println!("  ZERO-ARTIFACT 32-DIGIT DD CLOSEOUT: Hessian(1e-11), R=3(w2->0+), & Live-Basin C ");
    println!("==================================================================================");
    let _ = std::io::stdout().flush();

    // Helper: fully converged symmetric M=3 (0,1) with `m_pairs` pairs (U = 2*m_pairs) at D=100
    let solve_sym_m3 = |m_pairs: usize, d_cut: usize, full_iters: usize| -> (Vec<Vec<usize>>, Vec<Vec<DD>>, Vec<DD>, f64) {
        let sups = vec![
            (0..m_pairs).map(|k| 3 * k).collect::<Vec<_>>(),
            (0..m_pairs).map(|k| 3 * k + 1).collect::<Vec<_>>(),
        ];
        let k_max = sups.iter().flat_map(|v| v.iter()).copied().max().unwrap_or(0);
        let plan = SupportPlan::new(&sups, d_cut);
        let dp = DD::from_f64(1e-4);
        let mu0 = 0.57 * (k_max as f64);
        let sig0 = 0.11 * (k_max as f64);
        let mut p_hi = if m_pairs <= 26 { 0.1980_f64 } else { 0.2010_f64 };
        let mut p_warm: Option<Vec<DD>> = None;
        let mut x_sm = Vec::new();
        let mut pth_sm = 0.0_f64;
        for _ in 0..3 {
            let mut ch_lo = ChannelDD::new(DD::from_f64(p_hi - 1e-4), k_max, d_cut);
            let mut ch_hi = ChannelDD::new(DD::from_f64(p_hi), k_max, d_cut);
            ch_lo.ensure_columns(&sups);
            ch_hi.ensure_columns(&sups);
            let (r, po) = smooth_p_proxy_dd(&ch_lo, &ch_hi, dp, &plan, mu0, sig0, &[0.45, 0.55], p_warm.as_deref(), 90, false);
            let (pth, _) = exact_pth_real(&sups, &r.x_vecs, d_cut, p_hi);
            if pth > pth_sm || x_sm.is_empty() {
                pth_sm = pth;
                x_sm = r.x_vecs;
                p_warm = Some(po);
                p_hi = pth.clamp(0.185, 0.219);
            }
        }
        // Single long Full-DOF BFGS pass (keeps full N x N inverse Hessian!) + 1 recenter polish!
        let mut x_cur = x_sm;
        let mut pth_cur = pth_sm;
        for &it_budget in &[full_iters, full_iters / 2] {
            let mut ch_lo = ChannelDD::new(DD::from_f64(pth_cur - 1e-4), k_max, d_cut);
            let mut ch_hi = ChannelDD::new(DD::from_f64(pth_cur), k_max, d_cut);
            ch_lo.ensure_columns(&sups);
            ch_hi.ensure_columns(&sups);
            let r = full_dof_p_proxy_dd(&ch_lo, &ch_hi, dp, &plan, &x_cur, it_budget, 1e-20, true, false);
            let (pth, _) = exact_pth_real(&sups, &r.x_vecs, d_cut, pth_cur);
            if pth > pth_cur {
                pth_cur = pth;
                x_cur = r.x_vecs;
            }
        }
        (sups, x_cur, p_warm.unwrap(), pth_cur)
    };

    // Build live-basin converged seeds in parallel (5 threads!)
    let t0 = Instant::now();
    let mut seeds: Vec<(usize, Vec<Vec<usize>>, Vec<Vec<DD>>, Vec<DD>, f64)> = Vec::new();
    std::thread::scope(|s| {
        let specs = [(29usize, 100usize, 450usize), (28, 100, 350), (27, 100, 300), (25, 100, 300), (24, 100, 300)];
        let mut hs = Vec::new();
        for (mp, dc, fi) in specs {
            hs.push(s.spawn(move || {
                let (su, x, pw, pth) = solve_sym_m3(mp, dc, fi);
                (mp, su, x, pw, pth)
            }));
        }
        for h in hs {
            seeds.push(h.join().unwrap());
        }
    });
    seeds.sort_by_key(|t| t.0);
    for (mp, su, x, _, pth) in &seeds {
        let (ws, mn) = state_stats(su, x);
        println!(
            "  Converged live seed ({:2},{:2}) U={:2} D=100: p_th = {:.7} | w0={:.4} <n>={:.2}",
            mp, mp, 2 * mp, pth, ws[0], mn
        );
    }
    println!("  (Seeds built in {:.1}s)", t0.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let (_, ref sups_58, ref x_58, ref pw_58, pth_58) = seeds[4];
    let (_, ref sups_56, ref x_56, _, pth_56) = seeds[3];
    let (_, ref sups_54, ref x_54, _, _) = seeds[2];
    let (_, ref sups_50, ref x_50, _, _) = seeds[1];
    let (_, ref sups_48, ref x_48, _, _) = seeds[0];

    // --- PART 1: EXACT 20x20 FORBIDDEN-VACUUM HESSIAN AT eps_h = 1e-11 ---
    println!("\n--- 1. Ultra-Clean 20x20 Forbidden-Vacuum Hessian at eps_h = 1e-11 (U=58, p_th={:.7}) ---", pth_58);
    let dp = DD::from_f64(1e-4);
    let forb_list: Vec<(usize, usize)> = vec![
        (0, 1), (0, 2), (0, 4), (0, 5), (0, 7), (0, 8), (0, 10), (0, 11), (0, 14), (0, 17),
        (1, 0), (1, 2), (1, 3), (1, 5), (1, 6), (1, 8), (1, 9), (1, 11), (1, 14), (1, 17),
    ];
    let n_forb = forb_list.len();
    let mut s_exp = sups_58.clone();
    let mut x_exp = x_58.clone();
    for &(r, n) in &forb_list {
        if !s_exp[r].contains(&n) {
            s_exp[r].push(n);
            x_exp[r].push(DD::ZERO);
        }
    }
    for r in 0..2 {
        let mut pairs: Vec<(usize, DD)> = s_exp[r].iter().copied().zip(x_exp[r].iter().copied()).collect();
        pairs.sort_by_key(|t| t.0);
        s_exp[r] = pairs.iter().map(|t| t.0).collect();
        x_exp[r] = pairs.iter().map(|t| t.1).collect();
    }
    let forb_pos: Vec<(usize, usize)> = forb_list
        .iter()
        .map(|&(r, n)| (r, s_exp[r].iter().position(|&v| v == n).unwrap()))
        .collect();
    let mut ch_lo_h = ChannelDD::new(DD::from_f64(pth_58 - 1e-4), 85, 100);
    let mut ch_hi_h = ChannelDD::new(DD::from_f64(pth_58), 85, 100);
    ch_lo_h.ensure_columns(&s_exp);
    ch_hi_h.ensure_columns(&s_exp);
    let plan_exp = SupportPlan::new(&s_exp, 100);
    let (_, g_ref, ok_ref) = eval_p_proxy_and_grad_dd(&ch_lo_h, &ch_hi_h, dp, &plan_exp, &x_exp, true);
    assert!(ok_ref);
    let max_g_forb = forb_pos.iter().map(|&(r, idx)| g_ref[r][idx].abs().hi).fold(0.0_f64, f64::max);

    let eps_h = DD::from_f64(1e-11);
    let mut hess_cols = vec![vec![DD::ZERO; n_forb]; n_forb];
    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for tid in 0..14usize {
            let ch_lo_r = &ch_lo_h;
            let ch_hi_r = &ch_hi_h;
            let plan_r = &plan_exp;
            let x_r = &x_exp;
            let fpos_r = &forb_pos;
            hs.push(s.spawn(move || {
                let mut local = Vec::new();
                for j in (tid..n_forb).step_by(14) {
                    let (rj, idxj) = fpos_r[j];
                    let mut xp = x_r.clone();
                    let mut xm = x_r.clone();
                    xp[rj][idxj] += eps_h;
                    xm[rj][idxj] -= eps_h;
                    let (_, gp, _) = eval_p_proxy_and_grad_dd(ch_lo_r, ch_hi_r, dp, plan_r, &xp, true);
                    let (_, gm, _) = eval_p_proxy_and_grad_dd(ch_lo_r, ch_hi_r, dp, plan_r, &xm, true);
                    let col: Vec<DD> = fpos_r
                        .iter()
                        .map(|&(ri, idxi)| (gp[ri][idxi] - gm[ri][idxi]) / (DD::TWO * eps_h))
                        .collect();
                    local.push((j, col));
                }
                local
            }));
        }
        for h in hs {
            for (j, col) in h.join().unwrap() {
                hess_cols[j] = col;
            }
        }
    });
    let mut h_mat = vec![DD::ZERO; n_forb * n_forb];
    let mut max_asym = 0.0_f64;
    let mut max_h = 0.0_f64;
    for i in 0..n_forb {
        for j in 0..n_forb {
            let hij = DD::HALF * (hess_cols[j][i] + hess_cols[i][j]);
            max_asym = max_asym.max((hess_cols[j][i] - hess_cols[i][j]).abs().hi);
            max_h = max_h.max(hij.abs().hi);
            h_mat[i * n_forb + j] = hij;
        }
    }
    let (h_evals, _) = eigh_dd(n_forb, &h_mat);
    let mut evals_f: Vec<f64> = h_evals.iter().map(|v| v.hi).collect();
    evals_f.sort_by(|a, b| b.total_cmp(a));
    println!(
        "  max|g_forb| = {:.3e} | H_max = {:.3e} | rel_sym_err = {:.3e} | #pos_evals = {}",
        max_g_forb,
        max_h,
        max_asym / max_h.max(1.0),
        evals_f.iter().filter(|&&v| v > 0.0).count()
    );
    println!(
        "  Top 5 evals: {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e} | lam_min = {:.4e}",
        evals_f[0], evals_f[1], evals_f[2], evals_f[3], evals_f[4], evals_f[n_forb - 1]
    );
    let _ = std::io::stdout().flush();

    // --- PART 2: EXACT POISSON-MATCHED R=3 (0,1,2) w2 -> 0+ DERIVATIVE CURVE! ---
    println!("\n--- 2. Exact Poisson-Matched Smooth R=3 (0, 1, 2) w2 -> 0+ Curve (Zero Moment Mismatch!) ---");
    // Evaluate the EXACT smooth Chebyshev+poly envelope pw_58 on 0, 1, AND 2 mod 3!
    let k_max_f = 85.0_f64;
    let eval_env = |n: usize| -> DD {
        let u = DD::from_f64((2.0 * (n as f64) - k_max_f) / k_max_f);
        let mut tk = [DD::ZERO; 8];
        tk[0] = u;
        let mut tp = DD::ONE;
        let mut tc = u;
        for k in 1..8 {
            let tn = DD::TWO * u * tc - tp;
            tk[k] = tn;
            tp = tc;
            tc = tn;
        }
        let mut qv = DD::ZERO;
        for k in 0..8 { qv += pw_58[k] * tk[k]; }
        let mut pv = DD::ONE;
        for j in 0..4 { pv += pw_58[8 + j] * tk[j]; }
        qv.exp() * pv
    };
    let s0_e: Vec<usize> = (0..=84).step_by(3).collect();
    let s1_e: Vec<usize> = (1..=85).step_by(3).collect();
    let s2_e: Vec<usize> = (2..=83).step_by(3).collect();
    let mk_unit = |sup: &[usize]| -> Vec<DD> {
        let v: Vec<DD> = sup.iter().map(|&n| eval_env(n)).collect();
        let inv = DD::ONE / dot_dd(&v, &v).sqrt();
        v.into_iter().map(|a| a * inv).collect()
    };
    let u0_e = mk_unit(&s0_e);
    let u1_e = mk_unit(&s1_e);
    let u2_e = mk_unit(&s2_e);
    let w0_base = 0.45_f64;
    let w1_base = 0.55_f64;
    let x_r2_base = vec![
        u0_e.iter().map(|&v| v * DD::from_f64(w0_base.sqrt())).collect::<Vec<_>>(),
        u1_e.iter().map(|&v| v * DD::from_f64(w1_base.sqrt())).collect::<Vec<_>>(),
    ];
    let (pth_env0, _) = exact_pth_real(&[s0_e.clone(), s1_e.clone()], &x_r2_base, 100, 0.2025);
    println!("  Smooth Poisson-matched R=2 (w2 = 0):       p_th = {:.7}", pth_env0);
    for &w2 in &[1e-10_f64, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.05] {
        let sc = (1.0 - w2).sqrt();
        let x3 = vec![
            x_r2_base[0].iter().map(|&v| v * DD::from_f64(sc)).collect::<Vec<_>>(),
            x_r2_base[1].iter().map(|&v| v * DD::from_f64(sc)).collect::<Vec<_>>(),
            u2_e.iter().map(|&v| v * DD::from_f64(w2.sqrt())).collect::<Vec<_>>(),
        ];
        let (pth3, _) = exact_pth_real(&[s0_e.clone(), s1_e.clone(), s2_e.clone()], &x3, 100, pth_env0);
        println!(
            "  Poisson-matched R=3 (w2 = {:8.1e}):       p_th = {:.7} (dp_th = {:+.7})",
            w2, pth3, pth3 - pth_env0
        );
    }
    let _ = std::io::stdout().flush();

    // --- PART 3: 14-THREAD LIVE-BASIN WARM-STARTED ASYMMETRIC, TAIL-SKIP, CHIRPED & M=3(0,2) SWEEP! ---
    println!("\n--- 3. 14-Thread LIVE-BASIN Warm-Started U=58 Geometry Sweep (Zero Init Artifacts!) ---");
    let _ = std::io::stdout().flush();

    let append_teeth = |base_s: &[Vec<usize>], base_x: &[Vec<DD>], add0: &[usize], add1: &[usize], eps: f64| -> (Vec<Vec<usize>>, Vec<Vec<DD>>) {
        let mut sc = base_s.to_vec();
        let mut xc = base_x.to_vec();
        for &n in add0 {
            if !sc[0].contains(&n) {
                let pos = sc[0].partition_point(|&v| v < n);
                sc[0].insert(pos, n);
                xc[0].insert(pos, DD::from_f64(eps));
            }
        }
        for &n in add1 {
            if !sc[1].contains(&n) {
                let pos = sc[1].partition_point(|&v| v < n);
                sc[1].insert(pos, n);
                xc[1].insert(pos, DD::from_f64(eps));
            }
        }
        (sc, xc)
    };

    enum LiveJob {
        Warm { label: String, sups: Vec<Vec<usize>>, d_cut: usize, x0: Vec<Vec<DD>>, p_hint: f64, iters: usize, disj: bool },
        Scratch { label: String, sups: Vec<Vec<usize>>, d_cut: usize, mu0: f64, sig0: f64, p_init: f64, iters: usize },
    }
    let mut jobs: Vec<LiveJob> = Vec::new();

    // 1. Symmetric (29, 29) D=100 (control from (28,28))
    {
        let (s, x) = append_teeth(sups_56, x_56, &[84], &[85], 1e-6);
        jobs.push(LiveJob::Warm { label: "L1_sym_29_29_D100".into(), sups: s, d_cut: 100, x0: x, p_hint: pth_56, iters: 350, disj: true });
    }
    // 2. Symmetric (29, 29) D=102 (tight D ceiling check at U=58!)
    {
        let (s, x) = append_teeth(sups_56, x_56, &[84], &[85], 1e-6);
        jobs.push(LiveJob::Warm { label: "L1_sym_29_29_D102".into(), sups: s, d_cut: 102, x0: x, p_hint: pth_56, iters: 400, disj: true });
    }
    // 3. Asymmetric (30, 28) D=100 (from (28,28) + [84, 87] on S0!)
    {
        let (s, x) = append_teeth(sups_56, x_56, &[84, 87], &[], 1e-6);
        jobs.push(LiveJob::Warm { label: "L1_asym_30_28_D100".into(), sups: s, d_cut: 100, x0: x, p_hint: pth_56, iters: 350, disj: true });
    }
    // 4. Asymmetric (28, 30) D=100 (from (28,28) + [85, 88] on S1!)
    {
        let (s, x) = append_teeth(sups_56, x_56, &[], &[85, 88], 1e-6);
        jobs.push(LiveJob::Warm { label: "L1_asym_28_30_D100".into(), sups: s, d_cut: 100, x0: x, p_hint: pth_56, iters: 350, disj: true });
    }
    // 5. Asymmetric (31, 27) D=100 (from (27,27) + [81,84,87,90] on S0!)
    {
        let (s, x) = append_teeth(sups_54, x_54, &[81, 84, 87, 90], &[], 1e-6);
        jobs.push(LiveJob::Warm { label: "L1_asym_31_27_D100".into(), sups: s, d_cut: 100, x0: x, p_hint: 0.2024, iters: 350, disj: true });
    }
    // 6. Asymmetric (27, 31) D=100 (from (27,27) + [82,85,88,91] on S1!)
    {
        let (s, x) = append_teeth(sups_54, x_54, &[], &[82, 85, 88, 91], 1e-6);
        jobs.push(LiveJob::Warm { label: "L1_asym_27_31_D100".into(), sups: s, d_cut: 100, x0: x, p_hint: 0.2024, iters: 350, disj: true });
    }
    // 7. Tail-Skip (84,85) -> (87,88) (mod-3 block-diagonal! from (28,28) + [87], [88])
    {
        let (s, x) = append_teeth(sups_56, x_56, &[87], &[88], 1e-6);
        jobs.push(LiveJob::Warm { label: "L2_skip84_add87_D100".into(), sups: s, d_cut: 100, x0: x, p_hint: pth_56, iters: 350, disj: true });
    }
    // 8. Tail-Skip (84,85) -> (90,91) D=104 (mod-3 block-diagonal!)
    {
        let (s, x) = append_teeth(sups_56, x_56, &[90], &[91], 1e-6);
        jobs.push(LiveJob::Warm { label: "L2_skip84_add90_D104".into(), sups: s, d_cut: 104, x0: x, p_hint: pth_56, iters: 350, disj: true });
    }
    // 9. Tail-Stride-6 from 72..97 (mod-3 block-diagonal! from (25,25) 0..73 + [78,84,90,96], [79,85,91,97])
    {
        let (s, x) = append_teeth(sups_50, x_50, &[78, 84, 90, 96], &[79, 85, 91, 97], 1e-6);
        jobs.push(LiveJob::Warm { label: "L2_tail6_72_97_D106".into(), sups: s, d_cut: 106, x0: x, p_hint: 0.2020, iters: 350, disj: true });
    }
    // 10. Non-Mod-3 Top-Shift (84,85) -> (86,87) (spacing 4 at top! blks=1)
    {
        let (s, x) = append_teeth(sups_56, x_56, &[86], &[87], 1e-6);
        jobs.push(LiveJob::Warm { label: "L3_topshift_86_87".into(), sups: s, d_cut: 100, x0: x, p_hint: pth_56, iters: 140, disj: false });
    }
    // 11. Non-Mod-3 Top-Shift (84,85) -> (85,86) (blks=1)
    {
        let (s, x) = append_teeth(sups_56, x_56, &[85], &[86], 1e-6);
        jobs.push(LiveJob::Warm { label: "L3_topshift_85_86".into(), sups: s, d_cut: 100, x0: x, p_hint: pth_56, iters: 140, disj: false });
    }
    // 12. Adaptive Chirped 3->4 Upper Wing (from (24,24) 0..70 + [73,77,81,85,89], [74,78,82,86,90], blks=1)
    {
        let (s, x) = append_teeth(sups_48, x_48, &[73, 77, 81, 85, 89], &[74, 78, 82, 86, 90], 1e-6);
        jobs.push(LiveJob::Warm { label: "L3_chirp3to4_70_90".into(), sups: s, d_cut: 102, x0: x, p_hint: 0.2019, iters: 120, disj: false });
    }
    // 13. Vacuum n=2 addition on (28, 28) -> U=57 unique (58 amps), blks=1
    {
        let (s, x) = append_teeth(sups_56, x_56, &[2], &[2], 1e-6);
        jobs.push(LiveJob::Warm { label: "L3_U56_plus_vac2".into(), sups: s, d_cut: 100, x0: x, p_hint: pth_56, iters: 140, disj: false });
    }
    // 14. M=3 res=(0, 2) (|1> empty!) from LIVE p_init = 0.188!
    jobs.push(LiveJob::Scratch {
        label: "L4_M3_res02_live".into(),
        sups: vec![(0..29).map(|k| 3 * k).collect(), (0..29).map(|k| 3 * k + 2).collect()],
        d_cut: 100,
        mu0: 36.0,
        sig0: 8.5,
        p_init: 0.188,
        iters: 350,
    });

    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for job in &jobs {
            hs.push(s.spawn(move || {
                let tj = Instant::now();
                match job {
                    LiveJob::Warm { label, sups, d_cut, x0, p_hint, iters, disj } => {
                        let plan = SupportPlan::new(sups, *d_cut);
                        let (pth, xf) = optimize_pth_from_state(sups, *d_cut, x0, *p_hint, 2, *iters, *disj);
                        let (ws, mn) = state_stats(sups, &xf);
                        let nmax = sups.iter().flat_map(|v| v.iter()).copied().max().unwrap_or(0);
                        println!(
                            "  [{:22}] D={:3} nmax={:2} blks={:2} | p_th={:.7} (vs sym58 {:+.7}) | w0={:.4} <n>={:5.1} ({:.1}s)",
                            label, d_cut, nmax, plan.comps_rb.len(), pth, pth - pth_58, ws[0], mn, tj.elapsed().as_secs_f64()
                        );
                        let _ = std::io::stdout().flush();
                        if pth > 0.2029161 {
                            let p_save = ((pth - 1.5e-5) * 1e7).floor() / 1e7;
                            let p_int = (p_save * 10_000_000.0).round() as i64;
                            let out = format!(
                                r"opt_general\win_{}_p{:.6}.json",
                                label, p_save
                            );
                            let _ = write_witness_json(&out, &format!("{}/10000000", p_int), *d_cut, sups, &xf, 100_000_000_000_000_000_000);
                        }
                    }
                    LiveJob::Scratch { label, sups, d_cut, mu0, sig0, p_init, iters } => {
                        let plan = SupportPlan::new(sups, *d_cut);
                        let (pth, xf) = optimize_pth_two_stage(sups, *d_cut, *mu0, *sig0, &[0.45, 0.55], *p_init, 3, 2, *iters, true);
                        let (ws, mn) = state_stats(sups, &xf);
                        let nmax = sups.iter().flat_map(|v| v.iter()).copied().max().unwrap_or(0);
                        println!(
                            "  [{:22}] D={:3} nmax={:2} blks={:2} | p_th={:.7} (vs sym58 {:+.7}) | w0={:.4} <n>={:5.1} ({:.1}s)",
                            label, d_cut, nmax, plan.comps_rb.len(), pth, pth - pth_58, ws[0], mn, tj.elapsed().as_secs_f64()
                        );
                        let _ = std::io::stdout().flush();
                    }
                }
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
    });
}

/// Fast 6-thread apples-to-apples U=60 -> U=58/59 asymmetric & tail-skip drop test (zero init artifacts!).
pub fn run_asym_drop_check() {
    println!("=== Apples-to-Apples U=60 (30,30) -> U=58 & U=59 Drop Test (D=102, 6 threads) ===");
    let _ = std::io::stdout().flush();
    let d_cut = 102usize;
    let s60 = vec![
        (0..30).map(|k| 3 * k).collect::<Vec<_>>(),
        (0..30).map(|k| 3 * k + 1).collect::<Vec<_>>(),
    ];
    let (pth60, x60) = optimize_pth_two_stage(&s60, d_cut, 51.0, 9.5, &[0.45, 0.55], 0.2025, 3, 2, 350, true);
    let (ws60, mn60) = state_stats(&s60, &x60);
    println!("  Parent U=60 (30,30) D=102: p_th = {:.7} | w0={:.4} <n>={:.2}", pth60, ws60[0], mn60);
    let _ = std::io::stdout().flush();

    let drop_from = |d0: &[usize], d1: &[usize]| -> (Vec<Vec<usize>>, Vec<Vec<DD>>) {
        let mut s_out = vec![Vec::new(), Vec::new()];
        let mut x_out = vec![Vec::new(), Vec::new()];
        for (&n, &v) in s60[0].iter().zip(&x60[0]) {
            if !d0.contains(&n) { s_out[0].push(n); x_out[0].push(v); }
        }
        for (&n, &v) in s60[1].iter().zip(&x60[1]) {
            if !d1.contains(&n) { s_out[1].push(n); x_out[1].push(v); }
        }
        (s_out, x_out)
    };

    let cases: Vec<(&str, Vec<usize>, Vec<usize>)> = vec![
        ("U58_sym_29_29", vec![87], vec![88]),
        ("U58_asym_30_28", vec![], vec![85, 88]),
        ("U58_asym_28_30", vec![84, 87], vec![]),
        ("U58_skip_84_85", vec![84], vec![85]),
        ("U59_asym_30_29", vec![], vec![88]),
        ("U59_asym_29_30", vec![87], vec![]),
    ];

    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for (lbl, d0, d1) in &cases {
            let (sc, xc) = drop_from(d0, d1);
            hs.push(s.spawn(move || {
                let tj = Instant::now();
                let (pth, xf) = optimize_pth_from_state(&sc, d_cut, &xc, pth60 - 0.0005, 3, 250, true);
                let (ws, mn) = state_stats(&sc, &xf);
                println!(
                    "  [{:16}] U={:2} ({:2},{:2}) D=102 | p_th = {:.7} (vs U60 {:+.7}) | w0={:.4} <n>={:.2} ({:.1}s)",
                    lbl, sc[0].len() + sc[1].len(), sc[0].len(), sc[1].len(), pth, pth - pth60, ws[0], mn, tj.elapsed().as_secs_f64()
                );
                let _ = std::io::stdout().flush();
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
    });
}


