//! Full 106-bit Double-Double dense BFGS optimizer with Wolfe / Armijo backtracking
//! line search for maximizing coherent information I_c (overcoming 10^10+ Hessian conditioning).

use crate::dd::{DD, DD_ONE, DD_ZERO};
use crate::engine::ModMEngineDD;

pub struct BfgsConfig {
    pub max_iter: usize,
    pub opt_weights: bool,
    pub theta_bound: f64, // clamp weight logits to [-theta_bound, theta_bound]
    pub grad_tol: f64,
    pub rel_f_tol: f64,
    pub verbose: bool,
}

impl Default for BfgsConfig {
    fn default() -> Self {
        Self {
            max_iter: 400,
            opt_weights: true,
            theta_bound: 4.0,
            grad_tol: 1e-24,
            rel_f_tol: 1e-24,
            verbose: false,
        }
    }
}

pub struct OptResult {
    pub ic: DD,
    pub a_list: Vec<Vec<DD>>,
    pub weights: Vec<DD>,
    pub iters: usize,
    pub evals: usize,
    pub grad_norm: f64,
}

pub fn pack_params(a_list: &[Vec<DD>], weights: &[DD], opt_weights: bool) -> Vec<DD> {
    let mut x = Vec::new();
    for a in a_list {
        x.extend_from_slice(a);
    }
    if opt_weights && weights.len() > 1 {
        let ln_w0 = weights[0].ln();
        for &w in &weights[1..] {
            x.push(w.ln() - ln_w0);
        }
    }
    x
}

pub fn unpack_params(
    x: &[DD],
    state_lens: &[usize],
    fixed_weights: &[DD],
    opt_weights: bool,
    theta_bound: f64,
) -> (Vec<Vec<DD>>, Vec<DD>, Vec<DD>) {
    let r_rank = state_lens.len();
    let mut a_list = Vec::with_capacity(r_rank);
    let mut norms = Vec::with_capacity(r_rank);
    let mut pos = 0usize;
    for &len in state_lens {
        let mut norm_sq = DD_ZERO;
        for i in 0..len {
            norm_sq += x[pos + i].sqr();
        }
        let nrm = norm_sq.sqrt();
        let inv_nrm = if nrm.hi > 1e-200 {
            DD_ONE / nrm
        } else {
            DD_ONE
        };
        let a_r: Vec<DD> = (0..len).map(|i| x[pos + i] * inv_nrm).collect();
        a_list.push(a_r);
        norms.push(if nrm.hi > 1e-200 { nrm } else { DD_ONE });
        pos += len;
    }

    let weights = if opt_weights && r_rank > 1 {
        let mut theta = vec![DD_ZERO; r_rank];
        let mut max_t = DD_ZERO;
        let bnd = DD::from_f64(theta_bound);
        for r in 1..r_rank {
            let mut tr = x[pos + r - 1];
            if tr > bnd {
                tr = bnd;
            } else if tr < -bnd {
                tr = -bnd;
            }
            theta[r] = tr;
            if tr > max_t {
                max_t = tr;
            }
        }
        let mut ex = vec![DD_ZERO; r_rank];
        let mut sum_ex = DD_ZERO;
        for r in 0..r_rank {
            ex[r] = (theta[r] - max_t).exp();
            sum_ex += ex[r];
        }
        ex.iter().map(|&v| v / sum_ex).collect()
    } else {
        let mut sum_w = DD_ZERO;
        for &w in fixed_weights {
            sum_w += w;
        }
        fixed_weights.iter().map(|&w| w / sum_w).collect()
    };

    (a_list, weights, norms)
}

pub fn project_grad_params(
    x: &[DD],
    a_list: &[Vec<DD>],
    weights: &[DD],
    norms: &[DD],
    grad_a: &[Vec<DD>],
    grad_w: &[DD],
    opt_weights: bool,
    theta_bound: f64,
) -> Vec<DD> {
    let r_rank = a_list.len();
    let mut g = Vec::with_capacity(x.len());
    for r in 0..r_rank {
        let a = &a_list[r];
        let ga = &grad_a[r];
        let mut proj = DD_ZERO;
        for i in 0..a.len() {
            proj += a[i] * ga[i];
        }
        let inv_nrm = DD_ONE / norms[r];
        for i in 0..a.len() {
            // Negate for minimization of -objective
            g.push(-((ga[i] - proj * a[i]) * inv_nrm));
        }
    }
    if opt_weights && r_rank > 1 {
        let mut mean_gw = DD_ZERO;
        for r in 0..r_rank {
            mean_gw += weights[r] * grad_w[r];
        }
        let bnd = DD::from_f64(theta_bound);
        let pos_w = x.len() - (r_rank - 1);
        for r in 1..r_rank {
            let mut g_th = -(weights[r] * (grad_w[r] - mean_gw));
            let tr = x[pos_w + r - 1];
            // Projected gradient at box boundary
            if (tr >= bnd && g_th.hi < 0.0) || (tr <= -bnd && g_th.hi > 0.0) {
                g_th = DD_ZERO;
            }
            g.push(g_th);
        }
    }
    g
}

pub fn neg_ic_and_grad(
    eng: &ModMEngineDD,
    x: &[DD],
    fixed_weights: &[DD],
    opt_weights: bool,
    theta_bound: f64,
) -> (DD, Vec<DD>) {
    let (a_list, weights, norms) =
        unpack_params(x, &eng.state_lens, fixed_weights, opt_weights, theta_bound);
    let (ic, grad_a, grad_w) = eng.eval_and_grad(&a_list, &weights, true);
    let g = project_grad_params(
        x,
        &a_list,
        &weights,
        &norms,
        &grad_a,
        &grad_w,
        opt_weights,
        theta_bound,
    );
    (-ic, g)
}

/// Exact negative linearized threshold proxy:
///   P_proxy(psi) = p_hi + (p_hi - p_lo) * I_c(p_hi) / (I_c(p_lo) - I_c(p_hi))
/// Cancels the exponential overlap scale A(psi) ~ exp(-0.26 * nbar) identically!
pub fn neg_threshold_proxy_and_grad(
    eng_lo: &ModMEngineDD,
    eng_hi: &ModMEngineDD,
    p_lo: DD,
    p_hi: DD,
    x: &[DD],
    fixed_weights: &[DD],
    opt_weights: bool,
    theta_bound: f64,
) -> (DD, Vec<DD>) {
    let (a_list, weights, norms) =
        unpack_params(x, &eng_lo.state_lens, fixed_weights, opt_weights, theta_bound);
    let (f1, ga1, gw1) = eng_lo.eval_and_grad(&a_list, &weights, true);
    let (f2, ga2, gw2) = eng_hi.eval_and_grad(&a_list, &weights, true);
    let den = f1 - f2;
    if den.hi <= 1e-29 {
        return (DD::from_f64(1e6), vec![DD_ZERO; x.len()]);
    }
    let dp = p_hi - p_lo;
    let p_proxy = p_hi + dp * (f2 / den);
    if !p_proxy.hi.is_finite() || p_proxy.hi > 0.245 || p_proxy.hi < 0.05 {
        return (DD::from_f64(1e6), vec![DD_ZERO; x.len()]);
    }
    let scale = dp / (den * den);
    let r_rank = a_list.len();
    let mut grad_a = Vec::with_capacity(r_rank);
    for r in 0..r_rank {
        let len = a_list[r].len();
        let mut gr = Vec::with_capacity(len);
        for i in 0..len {
            gr.push(scale * (f1 * ga2[r][i] - f2 * ga1[r][i]));
        }
        grad_a.push(gr);
    }
    let mut grad_w = Vec::with_capacity(r_rank);
    for r in 0..r_rank {
        grad_w.push(scale * (f1 * gw2[r] - f2 * gw1[r]));
    }
    let g = project_grad_params(
        x,
        &a_list,
        &weights,
        &norms,
        &grad_a,
        &grad_w,
        opt_weights,
        theta_bound,
    );
    (-p_proxy, g)
}

fn dot_dd(a: &[DD], b: &[DD]) -> DD {
    let mut acc = DD_ZERO;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Generic exact 106-bit dense BFGS minimizer over normalized Fock amplitudes and softmax weights.
/// `eval_fn(x)` returns `(neg_objective, grad_x)` to be minimized.
pub fn optimize_bfgs_generic_dd<F>(
    state_lens: &[usize],
    a_init: &[Vec<DD>],
    w_init: &[DD],
    cfg: &BfgsConfig,
    h_inv_opt: Option<&mut Vec<DD>>,
    mut eval_fn: F,
) -> (DD, Vec<Vec<DD>>, Vec<DD>, usize, usize, f64)
where
    F: FnMut(&[DD]) -> (DD, Vec<DD>),
{
    let r_rank = state_lens.len();
    let mut x = pack_params(a_init, w_init, cfg.opt_weights);
    let n = x.len();
    let (mut f, mut g) = eval_fn(&x);
    let mut evals = 1usize;

    // Dense inverse Hessian H (carry over if provided with matching size, else identity)
    let mut h_initialized = false;
    let mut h_inv = if let Some(ref h_prev) = h_inv_opt {
        if h_prev.len() == n * n {
            h_initialized = true;
            (*h_prev).clone()
        } else {
            let mut m = vec![DD_ZERO; n * n];
            for i in 0..n {
                m[i * n + i] = DD_ONE;
            }
            m
        }
    } else {
        let mut m = vec![DD_ZERO; n * n];
        for i in 0..n {
            m[i * n + i] = DD_ONE;
        }
        m
    };

    let c1 = DD::from_f64(1e-4);
    let c2 = DD::from_f64(0.9);
    let mut iters = 0usize;

    for iter in 0..cfg.max_iter {
        iters = iter + 1;
        let g_norm = dot_dd(&g, &g).sqrt().hi;
        if cfg.verbose && (iter % 20 == 0 || iter < 5) {
            eprintln!(
                "  [BFGS it={:4}] obj={:+.16e} |g|={:.3e} evals={}",
                iter, -f.hi, g_norm, evals
            );
        }
        if g_norm <= cfg.grad_tol {
            break;
        }

        // Compute search direction d = -H * g
        let mut d = vec![DD_ZERO; n];
        for i in 0..n {
            let off = i * n;
            let mut acc = DD_ZERO;
            for j in 0..n {
                acc += h_inv[off + j] * g[j];
            }
            d[i] = -acc;
        }

        // Enforce box bounds on weight logits
        if cfg.opt_weights && r_rank > 1 {
            let bnd = DD::from_f64(cfg.theta_bound);
            let pos_w = n - (r_rank - 1);
            for r in 0..(r_rank - 1) {
                if (x[pos_w + r] >= bnd && d[pos_w + r].hi > 0.0)
                    || (x[pos_w + r] <= -bnd && d[pos_w + r].hi < 0.0)
                {
                    d[pos_w + r] = DD_ZERO;
                }
            }
        }

        let mut dg = dot_dd(&d, &g);
        if dg.hi >= 0.0 {
            // Reset H = I and take steepest descent
            for v in &mut h_inv {
                *v = DD_ZERO;
            }
            for i in 0..n {
                h_inv[i * n + i] = DD_ONE;
                d[i] = -g[i];
            }
            h_initialized = false;
            dg = dot_dd(&d, &g);
            if dg.hi >= 0.0 {
                break;
            }
        }

        // Scale initial step length if first step so ||alpha * d|| <= 0.02
        let mut alpha = DD_ONE;
        if !h_initialized {
            let d_norm = dot_dd(&d, &d).sqrt().hi;
            if d_norm > 0.02 {
                alpha = DD::from_f64(0.02 / d_norm);
            } else if d_norm > 0.0 && d_norm < 1e-6 {
                // Tiny gradient at high n_bar: boost initial step safely!
                alpha = DD::from_f64((1e-3 / d_norm).min(1e10));
            }
        }

        // Backtracking + zoom line search (Armijo + weak/strong Wolfe check)
        let mut accepted = false;
        let mut x_new = vec![DD_ZERO; n];
        let mut f_new = f;
        let mut g_new = g.clone();
        let mut alpha_best = DD_ZERO;
        let mut f_best = f;
        let mut x_best = x.clone();
        let mut g_best = g.clone();

        for ls in 0..32 {
            for i in 0..n {
                x_new[i] = x[i] + alpha * d[i];
            }
            if cfg.opt_weights && r_rank > 1 {
                let bnd = DD::from_f64(cfg.theta_bound);
                let pos_w = n - (r_rank - 1);
                for r in 0..(r_rank - 1) {
                    if x_new[pos_w + r] > bnd {
                        x_new[pos_w + r] = bnd;
                    } else if x_new[pos_w + r] < -bnd {
                        x_new[pos_w + r] = -bnd;
                    }
                }
            }
            let (ft, gt) = eval_fn(&x_new);
            evals += 1;

            if ft < f_best {
                f_best = ft;
                alpha_best = alpha;
                x_best = x_new.clone();
                g_best = gt.clone();
            }

            let armijo = ft <= f + c1 * alpha * dg;
            let dg_new = dot_dd(&d, &gt);
            if armijo {
                if dg_new >= c2 * dg || ls >= 6 {
                    f_new = ft;
                    g_new = gt;
                    accepted = true;
                    break;
                }
                // Step satisfies Armijo and still steep downward -> expand once if ls == 0
                if ls == 0 && !h_initialized {
                    alpha = alpha * DD::from_f64(2.5);
                    continue;
                }
                f_new = ft;
                g_new = gt;
                accepted = true;
                break;
            }
            // Quadratic interpolation / halving
            let denom = DD::from_f64(2.0) * (ft - f - alpha * dg);
            let mut next_alpha = alpha * DD::from_f64(0.35);
            if denom.hi > 0.0 && ft.hi < 1e5 {
                let q_step = -(dg * alpha.sqr()) / denom;
                if q_step.hi > alpha.hi * 0.1 && q_step.hi < alpha.hi * 0.6 {
                    next_alpha = q_step;
                }
            }
            alpha = next_alpha;
            if alpha.hi < 1e-26 {
                break;
            }
        }

        if !accepted {
            if f_best < f {
                x_new = x_best;
                f_new = f_best;
                g_new = g_best;
                let _ = alpha_best;
                accepted = true;
            } else if h_initialized {
                // Reset H and retry from steepest descent
                for v in &mut h_inv {
                    *v = DD_ZERO;
                }
                for i in 0..n {
                    h_inv[i * n + i] = DD_ONE;
                }
                h_initialized = false;
                continue;
            } else {
                break;
            }
        }

        if !accepted {
            break;
        }

        let df = (f - f_new).abs();
        let s: Vec<DD> = (0..n).map(|i| x_new[i] - x[i]).collect();
        let y: Vec<DD> = (0..n).map(|i| g_new[i] - g[i]).collect();
        let sy = dot_dd(&s, &y);

        // Renormalize amplitudes gently if any state norm drifted far from 1
        let mut need_reset = false;
        let mut pos = 0usize;
        for &len in state_lens {
            let mut nsq = DD_ZERO;
            for i in 0..len {
                nsq += x_new[pos + i].sqr();
            }
            if nsq.hi < 0.1 || nsq.hi > 10.0 {
                let inv_n = DD_ONE / nsq.sqrt();
                for i in 0..len {
                    x_new[pos + i] *= inv_n;
                }
                need_reset = true;
            }
            pos += len;
        }

        x = x_new;
        f = f_new;
        g = g_new;

        if need_reset {
            let (fn2, gn2) = eval_fn(&x);
            evals += 1;
            f = fn2;
            g = gn2;
            for v in &mut h_inv {
                *v = DD_ZERO;
            }
            for i in 0..n {
                h_inv[i * n + i] = DD_ONE;
            }
            h_initialized = false;
            continue;
        }

        // Standard dense BFGS update if curvature condition sy > 1e-30 * ||s|| * ||y||
        let sn = dot_dd(&s, &s).sqrt();
        let yn = dot_dd(&y, &y).sqrt();
        if sy.hi > 1e-30 * sn.hi * yn.hi {
            if !h_initialized {
                let gamma = sy / (yn * yn);
                for v in &mut h_inv {
                    *v = DD_ZERO;
                }
                for i in 0..n {
                    h_inv[i * n + i] = gamma;
                }
                h_initialized = true;
            }
            let rho = DD_ONE / sy;
            // hy = H * y
            let mut hy = vec![DD_ZERO; n];
            for i in 0..n {
                let off = i * n;
                let mut acc = DD_ZERO;
                for j in 0..n {
                    acc += h_inv[off + j] * y[j];
                }
                hy[i] = acc;
            }
            let yhy = dot_dd(&y, &hy);
            let coef = (sy + yhy) * rho * rho;
            // H <- H + coef * s s^T - rho * (s (hy)^T + (hy) s^T)
            for i in 0..n {
                let off = i * n;
                let si = s[i];
                let hyi = hy[i];
                for j in i..n {
                    let delta_h = coef * si * s[j] - rho * (si * hy[j] + hyi * s[j]);
                    h_inv[off + j] += delta_h;
                    if j != i {
                        h_inv[j * n + i] += delta_h;
                    }
                }
            }
        }

        let scale_f = f.abs().hi.max(1e-28);
        if iter > 15 && df.hi <= cfg.rel_f_tol * scale_f && g_norm <= 1e-18 * scale_f.sqrt() {
            break;
        }
    }

    if let Some(h_out) = h_inv_opt {
        *h_out = h_inv;
    }

    let (a_opt, w_opt, _) =
        unpack_params(&x, state_lens, w_init, cfg.opt_weights, cfg.theta_bound);
    let grad_norm = dot_dd(&g, &g).sqrt().hi;
    (-f, a_opt, w_opt, iters, evals, grad_norm)
}

/// Optimize `a_list` and (optionally) `weights` using exact 106-bit dense BFGS for I_c.
pub fn optimize_bfgs_dd(
    eng: &ModMEngineDD,
    a_init: &[Vec<DD>],
    w_init: &[DD],
    cfg: &BfgsConfig,
    h_inv_opt: Option<&mut Vec<DD>>,
) -> OptResult {
    let (_obj, a_opt, w_opt, iters, evals, grad_norm) = optimize_bfgs_generic_dd(
        &eng.state_lens,
        a_init,
        w_init,
        cfg,
        h_inv_opt,
        |x| neg_ic_and_grad(eng, x, w_init, cfg.opt_weights, cfg.theta_bound),
    );
    let (ic_opt, _, _) = eng.eval_and_grad(&a_opt, &w_opt, false);
    OptResult {
        ic: ic_opt,
        a_list: a_opt,
        weights: w_opt,
        iters,
        evals,
        grad_norm,
    }
}

/// Optimize `a_list` and (optionally) `weights` using exact 106-bit Direct Threshold-Ratio BFGS.
/// Returns `OptResult` with `ic` storing the achieved `P_proxy`!
pub fn optimize_threshold_dd(
    eng_lo: &ModMEngineDD,
    eng_hi: &ModMEngineDD,
    p_lo: DD,
    p_hi: DD,
    a_init: &[Vec<DD>],
    w_init: &[DD],
    cfg: &BfgsConfig,
    h_inv_opt: Option<&mut Vec<DD>>,
) -> OptResult {
    let (p_proxy, a_opt, w_opt, iters, evals, grad_norm) = optimize_bfgs_generic_dd(
        &eng_lo.state_lens,
        a_init,
        w_init,
        cfg,
        h_inv_opt,
        |x| {
            neg_threshold_proxy_and_grad(
                eng_lo,
                eng_hi,
                p_lo,
                p_hi,
                x,
                w_init,
                cfg.opt_weights,
                cfg.theta_bound,
            )
        },
    );
    OptResult {
        ic: p_proxy,
        a_list: a_opt,
        weights: w_opt,
        iters,
        evals,
        grad_norm,
    }
}
