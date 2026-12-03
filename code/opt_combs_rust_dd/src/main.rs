mod bfgs;
mod dd;
mod eigh;
mod engine;

use std::env;
use std::fs;
use std::time::Instant;

use bfgs::{
    neg_ic_and_grad, neg_threshold_proxy_and_grad, optimize_bfgs_dd, optimize_threshold_dd,
    pack_params, BfgsConfig,
};
use dd::{DD, DD_ONE, DD_ZERO};
use eigh::eigh_dd;
use engine::ModMEngineDD;

struct StateFile {
    p: String,
    d_cut: usize,
    m_mod: usize,
    residues: Vec<usize>,
    weights: Vec<DD>,
    supports: Vec<Vec<usize>>,
    amps: Vec<Vec<DD>>,
    ic: DD,
}

fn write_state_json(path: &str, st: &StateFile) {
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!("  \"p\": \"{}\",\n", st.p));
    s.push_str(&format!("  \"cutoff_D\": {},\n", st.d_cut));
    s.push_str(&format!("  \"M\": {},\n", st.m_mod));
    let res_str: Vec<String> = st.residues.iter().map(|r| r.to_string()).collect();
    s.push_str(&format!("  \"residues\": [{}],\n", res_str.join(", ")));
    s.push_str(&format!("  \"ic_dd\": \"{}\",\n", st.ic.to_sci_string(28)));
    s.push_str(&format!("  \"ic_f64\": {:.16e},\n", st.ic.hi));
    let w_str: Vec<String> = st
        .weights
        .iter()
        .map(|w| format!("\"{}\"", w.to_sci_string(30)))
        .collect();
    s.push_str(&format!("  \"weights\": [{}],\n", w_str.join(", ")));
    s.push_str("  \"states\": [\n");
    for r in 0..st.supports.len() {
        s.push_str("    [\n");
        for (i, (&n, &a)) in st.supports[r].iter().zip(st.amps[r].iter()).enumerate() {
            let comma = if i + 1 < st.supports[r].len() { "," } else { "" };
            s.push_str(&format!(
                "      {{\"n\": {}, \"amp\": \"{}\"}}{}\n",
                n,
                a.to_sci_string(30),
                comma
            ));
        }
        let comma_r = if r + 1 < st.supports.len() { "," } else { "" };
        s.push_str(&format!("    ]{}\n", comma_r));
    }
    s.push_str("  ]\n");
    s.push_str("}\n");
    fs::write(path, s).expect("Failed to write state JSON");
}

fn extract_json_str_field(raw: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let pos = raw.find(&pat)?;
    let colon = raw[pos..].find(':')? + pos + 1;
    let rest = raw[colon..].trim_start();
    if let Some(r2) = rest.strip_prefix('"') {
        let end = r2.find('"')?;
        Some(r2[..end].to_string())
    } else {
        let end = rest.find(|c: char| c == ',' || c == '}' || c.is_whitespace()).unwrap_or(rest.len());
        Some(rest[..end].to_string())
    }
}

fn load_sparse_json(path: &str) -> (Option<String>, Option<usize>, Vec<DD>, Vec<Vec<usize>>, Vec<Vec<DD>>) {
    let raw = fs::read_to_string(path).expect("Failed to read JSON file");
    let p_opt = extract_json_str_field(&raw, "p");
    let d_opt = extract_json_str_field(&raw, "cutoff_D").and_then(|s| s.parse::<usize>().ok());

    let w_pos = raw.find("\"weights\"").expect("Missing weights");
    let w_lb = raw[w_pos..].find('[').unwrap() + w_pos;
    let w_rb = raw[w_lb..].find(']').unwrap() + w_lb;
    let w_inner = &raw[w_lb + 1..w_rb];
    let mut weights = Vec::new();
    for tok in w_inner.split(',') {
        let t = tok.trim().trim_matches('"');
        if !t.is_empty() {
            weights.push(DD::from_str_exact(t).expect("Bad weight"));
        }
    }

    let s_pos = raw.find("\"states\"").expect("Missing states");
    let s_lb = raw[s_pos..].find('[').unwrap() + s_pos;
    let bytes = raw.as_bytes();
    let mut i = s_lb + 1;
    let mut supports = Vec::new();
    let mut amps = Vec::new();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b']' {
            break;
        }
        if bytes[i] == b',' {
            i += 1;
            continue;
        }
        if bytes[i] == b'[' {
            let start = i + 1;
            let mut depth = 1usize;
            i += 1;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'[' {
                    depth += 1;
                } else if bytes[i] == b']' {
                    depth -= 1;
                }
                i += 1;
            }
            let state_slice = &raw[start..i - 1];
            let mut sup = Vec::new();
            let mut amp = Vec::new();
            let mut j = 0usize;
            while let Some(ob) = state_slice[j..].find('{') {
                let ob_abs = j + ob;
                let cb_abs = ob_abs + state_slice[ob_abs..].find('}').unwrap();
                let obj = &state_slice[ob_abs + 1..cb_abs];
                let n_idx_pos = obj.find("\"n\"").unwrap();
                let n_colon = n_idx_pos + obj[n_idx_pos..].find(':').unwrap() + 1;
                let n_end = obj[n_colon..]
                    .find(|c: char| c == ',' || c == '}')
                    .map(|k| n_colon + k)
                    .unwrap_or(obj.len());
                let n_val: usize = obj[n_colon..n_end].trim().parse().unwrap();

                let a_pos = obj.find("\"amp\"").unwrap();
                let a_colon = a_pos + obj[a_pos..].find(':').unwrap() + 1;
                let a_end = obj[a_colon..]
                    .find(|c: char| c == ',' || c == '}')
                    .map(|k| a_colon + k)
                    .unwrap_or(obj.len());
                let a_str = obj[a_colon..a_end].trim().trim_matches('"');
                let a_val = DD::from_str_exact(a_str).expect("Bad amp");

                sup.push(n_val);
                amp.push(a_val);
                j = cb_abs + 1;
            }
            let mut nsq = DD_ZERO;
            for &v in &amp {
                nsq += v.sqr();
            }
            let inv_n = DD_ONE / nsq.sqrt();
            for v in &mut amp {
                *v *= inv_n;
            }
            supports.push(sup);
            amps.push(amp);
        } else {
            i += 1;
        }
    }
    (p_opt, d_opt, weights, supports, amps)
}

fn extend_h_inv(h_small: &[DD], n_small: usize, n_big: usize) -> Vec<DD> {
    let mut h_big = vec![DD_ZERO; n_big * n_big];
    for i in 0..n_small {
        for j in 0..n_small {
            h_big[i * n_big + j] = h_small[i * n_small + j];
        }
    }
    // Diagonal scale estimate from average diagonal of h_small
    let mut diag_avg = DD_ZERO;
    for i in 0..n_small {
        diag_avg += h_small[i * n_small + i];
    }
    let d_est = if n_small > 0 && diag_avg.hi > 0.0 {
        diag_avg / DD::from_f64(n_small as f64)
    } else {
        DD_ONE
    };
    for i in n_small..n_big {
        h_big[i * n_big + i] = d_est;
    }
    h_big
}

fn make_gaussian_seed(supports: &[Vec<usize>], mu: f64, sigma: f64) -> Vec<Vec<DD>> {
    supports
        .iter()
        .map(|sup| {
            let mut v: Vec<DD> = sup
                .iter()
                .map(|&n| {
                    let z = (n as f64 - mu) / sigma;
                    DD::from_f64(-0.5 * z * z).exp()
                })
                .collect();
            let mut nsq = DD_ZERO;
            for &x in &v {
                nsq += x.sqr();
            }
            let inv = DD_ONE / nsq.sqrt();
            for x in &mut v {
                *x *= inv;
            }
            v
        })
        .collect()
}

/// Smoothly stretch a loaded single-envelope comb by `factor` (e.g. factor = 1.4 scales nbar by 1.4!)
/// using continuous piecewise-linear interpolation on the combined (n, amp) curve!
fn scale_envelope_seed(
    src_sups: &[Vec<usize>],
    src_amps: &[Vec<DD>],
    dst_sups: &[Vec<usize>],
    factor: f64,
) -> Vec<Vec<DD>> {
    // Combine all (n, amp) points from state 0 and state 1 into one sorted smooth curve f(n)
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for r in 0..src_sups.len().min(2) {
        for (&n, &a) in src_sups[r].iter().zip(src_amps[r].iter()) {
            pts.push((n as f64, a.hi));
        }
    }
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    let eval_f = |x: f64| -> f64 {
        if pts.is_empty() {
            return 0.0;
        }
        if x <= pts[0].0 {
            return pts[0].1;
        }
        let last = pts.len() - 1;
        if x >= pts[last].0 {
            return pts[last].1 * (-0.05 * (x - pts[last].0)).exp();
        }
        let mut lo = 0usize;
        let mut hi = last;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if pts[mid].0 <= x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (x0, y0) = pts[lo];
        let (x1, y1) = pts[hi];
        let t = if x1 > x0 { (x - x0) / (x1 - x0) } else { 0.0 };
        // Log-linear interpolation when both positive (preserves exponential vacuum tail!)
        if y0 > 1e-12 && y1 > 1e-12 {
            (y0.ln() * (1.0 - t) + y1.ln() * t).exp()
        } else {
            y0 * (1.0 - t) + y1 * t
        }
    };

    dst_sups
        .iter()
        .map(|sup| {
            let mut v: Vec<DD> = sup
                .iter()
                .map(|&n| DD::from_f64(eval_f((n as f64) / factor)))
                .collect();
            let mut nsq = DD_ZERO;
            for &x in &v {
                nsq += x.sqr();
            }
            let inv = DD_ONE / nsq.sqrt();
            for x in &mut v {
                *x *= inv;
            }
            v
        })
        .collect()
}

fn remap_or_interp_state(
    src_sups: &[Vec<usize>],
    src_amps: &[Vec<DD>],
    dst_sups: &[Vec<usize>],
) -> Vec<Vec<DD>> {
    // Check if exact overlap exists; if same residues, copy exact DD values and interpolate missing
    let mut out = Vec::with_capacity(dst_sups.len());
    for r in 0..dst_sups.len() {
        let mut map = std::collections::HashMap::new();
        if r < src_sups.len() {
            for (&n, &a) in src_sups[r].iter().zip(src_amps[r].iter()) {
                map.insert(n, a);
            }
        }
        let mut v = Vec::with_capacity(dst_sups[r].len());
        let mut hits = 0usize;
        for &n in &dst_sups[r] {
            if let Some(&a) = map.get(&n) {
                v.push(a);
                hits += 1;
            } else {
                v.push(DD::from_f64(1e-12));
            }
        }
        if hits < dst_sups[r].len() / 2 {
            // Different M or residues -> smoothly interpolate!
            return scale_envelope_seed(src_sups, src_amps, dst_sups, 1.0);
        }
        let mut nsq = DD_ZERO;
        for &x in &v {
            nsq += x.sqr();
        }
        let inv = DD_ONE / nsq.sqrt();
        for x in &mut v {
            *x *= inv;
        }
        out.push(v);
    }
    out
}

fn parse_csv_usize(s: &str) -> Vec<usize> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse::<usize>().expect("Bad usize"))
        .collect()
}

fn run_eval_cli(args: &[String]) {
    let path = &args[0];
    let (p_opt, d_opt, w, sups, amps) = load_sparse_json(path);
    let mut p_str = p_opt.unwrap_or_else(|| "2029161/10000000".to_string());
    let mut d_cut = d_opt.unwrap_or(220);
    let mut m_mod = 0usize;
    let mut residues: Vec<usize> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--p" => { p_str = args[i + 1].clone(); i += 2; }
            "--D" => { d_cut = args[i + 1].parse().unwrap(); i += 2; }
            "--M" => { m_mod = args[i + 1].parse().unwrap(); i += 2; }
            "--res" => { residues = parse_csv_usize(&args[i + 1]); i += 2; }
            other => panic!("Unknown --eval flag: {other}"),
        }
    }
    // Auto-detect M and residues if not provided
    if m_mod == 0 {
        let mut g = 0usize;
        for sup in &sups {
            for w2 in sup.windows(2) {
                let d = w2[1] - w2[0];
                g = gcd(g, d);
            }
        }
        m_mod = if g == 0 { 1 } else { g };
    }
    if residues.is_empty() {
        residues = sups.iter().map(|s| s[0] % m_mod).collect();
    }
    let p_dd = DD::from_str_exact(&p_str).expect("Bad p");
    let t0 = Instant::now();
    let eng = ModMEngineDD::new(p_dd, d_cut, m_mod, residues.clone(), sups.clone(), None);
    let (ic, _, _) = eng.eval_and_grad(&amps, &w, false);
    let dt = t0.elapsed().as_secs_f64();
    let u: usize = sups.iter().map(|s| s.len()).sum();
    let n_means: Vec<f64> = (0..sups.len())
        .map(|r| {
            sups[r]
                .iter()
                .zip(amps[r].iter())
                .map(|(&n, &a)| (n as f64) * a.hi * a.hi)
                .sum()
        })
        .collect();
    println!(
        "EVAL {} | p={} D={} M={} res={:?} U={} | I_c={} (f64={:+.6e}) | <n>={:?} ({:.3}s)",
        path,
        p_str,
        d_cut,
        m_mod,
        residues,
        u,
        ic.to_sci_string(24),
        ic.hi,
        n_means,
        dt
    );
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn state_n_means(supports: &[Vec<usize>], amps: &[Vec<DD>]) -> Vec<f64> {
    (0..supports.len())
        .map(|r| {
            supports[r]
                .iter()
                .zip(amps[r].iter())
                .map(|(&n, &a)| (n as f64) * a.hi * a.hi)
                .sum()
        })
        .collect()
}

fn find_root_secant(
    d_cut: usize,
    m_mod: usize,
    residues: &[usize],
    supports: &[Vec<usize>],
    amps: &[Vec<DD>],
    weights: &[DD],
    p_guess: f64,
    dp_step: f64,
) -> (f64, bool) {
    let mut p_a = (p_guess - 0.5 * dp_step).clamp(0.16, 0.24);
    let mut p_b = (p_guess + 0.5 * dp_step).clamp(0.16, 0.24);
    let eval_p = |pv: f64| -> DD {
        let eng = ModMEngineDD::new(
            DD::from_f64(pv),
            d_cut,
            m_mod,
            residues.to_vec(),
            supports.to_vec(),
            None,
        );
        eng.eval_and_grad(amps, weights, false).0
    };
    let mut fa = eval_p(p_a);
    let mut fb = eval_p(p_b);
    let mut p_est = p_guess;
    let mut valid = false;
    for _ in 0..5 {
        let den = fa - fb;
        if den.hi.abs() <= 1e-29 {
            break;
        }
        let step = (p_b - p_a) * (fb / den).hi;
        let p_next = (p_b + step.clamp(-0.004, 0.004)).clamp(0.16, 0.24);
        let fnx = eval_p(p_next);
        p_est = p_next;
        valid = true;
        if (p_next - p_b).abs() < 2e-8 {
            break;
        }
        p_a = p_b;
        fa = fb;
        p_b = p_next;
        fb = fnx;
    }
    (p_est, valid)
}

fn run_optimize_cli(args: &[String]) {
    let mut m_mod = 3usize;
    let mut residues = vec![0usize, 1usize];
    let mut d_cut = 200usize;
    let mut n_max = 120usize;
    let mut p_str = "2029161/10000000".to_string();
    let mut init_spec = "gauss:55:11".to_string();
    let mut w_init_str = "0.45,0.55".to_string();
    let mut max_iter = 600usize;
    let mut step_iter = 250usize;
    let mut homotopy = false;
    let mut max_steps = 50usize;
    let mut p_step_max = 0.001_f64;
    let mut out_path = String::new();
    let mut custom_supports: Option<Vec<Vec<usize>>> = None;
    let mut verbose = false;
    let mut fixed_w_first = true;
    let mut theta_bound = 2.5_f64;
    let mut threshold_opt = false;
    let mut thresh_rounds = 10usize;
    let mut thresh_dp = 1.0e-4_f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--M" => { m_mod = args[i + 1].parse().unwrap(); i += 2; }
            "--res" => { residues = parse_csv_usize(&args[i + 1]); i += 2; }
            "--D" => { d_cut = args[i + 1].parse().unwrap(); i += 2; }
            "--nmax" => { n_max = args[i + 1].parse().unwrap(); i += 2; }
            "--p" => { p_str = args[i + 1].clone(); i += 2; }
            "--init" => { init_spec = args[i + 1].clone(); i += 2; }
            "--weights" => { w_init_str = args[i + 1].clone(); i += 2; }
            "--maxiter" => { max_iter = args[i + 1].parse().unwrap(); i += 2; }
            "--stepiter" => { step_iter = args[i + 1].parse().unwrap(); i += 2; }
            "--homotopy" => { homotopy = true; i += 1; }
            "--threshold-opt" => { threshold_opt = true; i += 1; }
            "--rounds" => { thresh_rounds = args[i + 1].parse().unwrap(); i += 2; }
            "--dp" => { thresh_dp = args[i + 1].parse().unwrap(); i += 2; }
            "--maxsteps" => { max_steps = args[i + 1].parse().unwrap(); i += 2; }
            "--pstep" => { p_step_max = args[i + 1].parse().unwrap(); i += 2; }
            "--theta-bound" => { theta_bound = args[i + 1].parse().unwrap(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--supports" => {
                let parts: Vec<Vec<usize>> = args[i + 1]
                    .split(';')
                    .map(|p| parse_csv_usize(p))
                    .collect();
                custom_supports = Some(parts);
                i += 2;
            }
            "--verbose" => { verbose = true; i += 1; }
            "--no-fixed-w-first" => { fixed_w_first = false; i += 1; }
            other => panic!("Unknown flag: {other}"),
        }
    }

    let supports = if let Some(cs) = custom_supports {
        cs
    } else {
        residues
            .iter()
            .map(|&s| (s..=n_max).step_by(m_mod).collect::<Vec<_>>())
            .collect()
    };

    let (mut a_cur, mut w_cur) = if let Some(rest) = init_spec.strip_prefix("gauss:") {
        let parts: Vec<f64> = rest.split(':').map(|x| x.parse().unwrap()).collect();
        let a = make_gaussian_seed(&supports, parts[0], parts[1]);
        let w: Vec<DD> = w_init_str
            .split(',')
            .map(|x| DD::from_str_exact(x.trim()).unwrap())
            .collect();
        (a, w)
    } else if let Some(rest) = init_spec.strip_prefix("scale:") {
        // Format: scale:<path>:<factor> (last ':' splits factor so Windows C:\ works!)
        let idx = rest.rfind(':').expect("scale:<path>:<factor>");
        let src_path = &rest[..idx];
        let factor: f64 = rest[idx + 1..].parse().expect("Bad scale factor");
        let (_, _, w_src, sup_src, amp_src) = load_sparse_json(src_path);
        let a = scale_envelope_seed(&sup_src, &amp_src, &supports, factor);
        let w = if w_src.len() == residues.len() {
            w_src
        } else {
            w_init_str
                .split(',')
                .map(|x| DD::from_str_exact(x.trim()).unwrap())
                .collect()
        };
        (a, w)
    } else {
        let (_, _, w_src, sup_src, amp_src) = load_sparse_json(&init_spec);
        let a = remap_or_interp_state(&sup_src, &amp_src, &supports);
        let w = if w_src.len() == residues.len() {
            w_src
        } else {
            w_init_str
                .split(',')
                .map(|x| DD::from_str_exact(x.trim()).unwrap())
                .collect()
        };
        (a, w)
    };

    let p0 = DD::from_str_exact(&p_str).expect("Bad p");
    let eng0 = ModMEngineDD::new(p0, d_cut, m_mod, residues.clone(), supports.clone(), None);
    let (ic_init, _, _) = eng0.eval_and_grad(&a_cur, &w_cur, false);
    println!(
        "Start M={} res={:?} D={} |S|={:?} p={} | init I_c={:+.6e}",
        m_mod,
        residues,
        d_cut,
        supports.iter().map(|s| s.len()).collect::<Vec<_>>(),
        p_str,
        ic_init.hi
    );

    let n_amp: usize = supports.iter().map(|s| s.len()).sum();
    let n_full = n_amp + residues.len().saturating_sub(1);
    let mut h_inv: Vec<DD> = Vec::new();

    if threshold_opt {
        let (mut p_est, ok) = find_root_secant(
            d_cut,
            m_mod,
            &residues,
            &supports,
            &a_cur,
            &w_cur,
            p0.hi,
            thresh_dp,
        );
        if !ok {
            p_est = p0.hi;
        }
        println!(
            "  [Threshold-Opt] initial p_est={:.7} (rounds={}, stepiter={}, dp={:.1e})",
            p_est, thresh_rounds, step_iter, thresh_dp
        );
        let mut best_pos_p = DD_ZERO;
        let mut best_pos_p_str = String::new();
        let mut best_pos_a = a_cur.clone();
        let mut best_pos_w = w_cur.clone();
        let mut best_pos_ic = DD_ZERO;
        let mut stall_rounds = 0usize;
        let mut prev_root = p_est;

        for round in 0..thresh_rounds {
            let dp_cur = if round < 3 {
                thresh_dp
            } else {
                (thresh_dp * 0.5).max(2.0e-5)
            };
            let p_lo = DD::from_f64((p_est - 0.5 * dp_cur).clamp(0.16, 0.24));
            let p_hi = DD::from_f64((p_est + 0.5 * dp_cur).clamp(0.16, 0.24));
            let eng_lo = ModMEngineDD::new(
                p_lo,
                d_cut,
                m_mod,
                residues.clone(),
                supports.clone(),
                None,
            );
            let eng_hi = ModMEngineDD::new(
                p_hi,
                d_cut,
                m_mod,
                residues.clone(),
                supports.clone(),
                None,
            );
            if round == 0 && fixed_w_first {
                let cfg_fw = BfgsConfig {
                    max_iter: max_iter / 2,
                    opt_weights: false,
                    theta_bound,
                    verbose,
                    ..Default::default()
                };
                let rf = optimize_threshold_dd(
                    &eng_lo,
                    &eng_hi,
                    p_lo,
                    p_hi,
                    &a_cur,
                    &w_cur,
                    &cfg_fw,
                    Some(&mut h_inv),
                );
                a_cur = rf.a_list;
                if h_inv.len() == n_amp * n_amp && n_full > n_amp {
                    h_inv = extend_h_inv(&h_inv, n_amp, n_full);
                }
            }
            let cfg_th = BfgsConfig {
                max_iter: if round == 0 { max_iter } else { step_iter },
                opt_weights: true,
                theta_bound,
                verbose,
                ..Default::default()
            };
            let rr = optimize_threshold_dd(
                &eng_lo,
                &eng_hi,
                p_lo,
                p_hi,
                &a_cur,
                &w_cur,
                &cfg_th,
                Some(&mut h_inv),
            );
            a_cur = rr.a_list;
            w_cur = rr.weights;
            let p_proxy_hi = rr.ic.hi;
            let (p_root, ok_r) = find_root_secant(
                d_cut,
                m_mod,
                &residues,
                &supports,
                &a_cur,
                &w_cur,
                if p_proxy_hi > 0.16 && p_proxy_hi < 0.24 {
                    p_proxy_hi
                } else {
                    p_est
                },
                dp_cur,
            );
            if ok_r {
                p_est = p_root;
            }
            // Certify exact rational p on 1e-7 grid!
            let mut p_cert_i = ((p_est - 1.5e-7) * 1e7).floor() as i64;
            let mut cert_ic = DD_ZERO;
            let mut cert_str = String::new();
            let mut cert_dd = DD_ZERO;
            for _ in 0..12 {
                let s = format!("{}/10000000", p_cert_i);
                let pd = DD::from_str_exact(&s).unwrap();
                let eng_c = ModMEngineDD::new(
                    pd,
                    d_cut,
                    m_mod,
                    residues.clone(),
                    supports.clone(),
                    None,
                );
                let (ic_c, _, _) = eng_c.eval_and_grad(&a_cur, &w_cur, false);
                if ic_c.hi > 1e-24 {
                    cert_ic = ic_c;
                    cert_str = s;
                    cert_dd = pd;
                    // Try nudging up by +1e-7 if still positive
                    loop {
                        let s2 = format!("{}/10000000", p_cert_i + 1);
                        let pd2 = DD::from_str_exact(&s2).unwrap();
                        let eng_c2 = ModMEngineDD::new(
                            pd2,
                            d_cut,
                            m_mod,
                            residues.clone(),
                            supports.clone(),
                            None,
                        );
                        let (ic_c2, _, _) = eng_c2.eval_and_grad(&a_cur, &w_cur, false);
                        if ic_c2.hi > 1e-24 {
                            p_cert_i += 1;
                            cert_ic = ic_c2;
                            cert_str = s2;
                            cert_dd = pd2;
                        } else {
                            break;
                        }
                    }
                    break;
                }
                p_cert_i -= 2;
            }
            let n_means = state_n_means(&supports, &a_cur);
            println!(
                "  [Thresh R{:02}] proxy={:.7} root={:.7} cert={} I_c={:+.6e} (iters={}, |g|={:.2e}, w0={:.5}, <n>=[{:.2},{:.2}])",
                round,
                p_proxy_hi,
                p_est,
                if cert_str.is_empty() { "NONE" } else { &cert_str },
                cert_ic.hi,
                rr.iters,
                rr.grad_norm,
                w_cur[0].hi,
                n_means[0],
                n_means.get(1).copied().unwrap_or(0.0)
            );
            if cert_dd.hi > best_pos_p.hi
                || (cert_dd.hi == best_pos_p.hi && cert_ic.hi > best_pos_ic.hi)
            {
                best_pos_p = cert_dd;
                best_pos_p_str = cert_str.clone();
                best_pos_a = a_cur.clone();
                best_pos_w = w_cur.clone();
                best_pos_ic = cert_ic;
                if !out_path.is_empty() && best_pos_p.hi > 0.0 {
                    write_state_json(
                        &out_path,
                        &StateFile {
                            p: best_pos_p_str.clone(),
                            d_cut,
                            m_mod,
                            residues: residues.clone(),
                            weights: best_pos_w.clone(),
                            supports: supports.clone(),
                            amps: best_pos_a.clone(),
                            ic: best_pos_ic,
                        },
                    );
                }
            }
            if round > 0 && (p_est - prev_root).abs() < 3e-8 && rr.grad_norm < 1e-6 {
                stall_rounds += 1;
                if stall_rounds >= 2 {
                    break;
                }
            } else {
                stall_rounds = 0;
            }
            prev_root = p_est;
        }

        // Final fixed-p margin polish at best_pos_p!
        if best_pos_p.hi > 0.0 {
            let eng_fin = ModMEngineDD::new(
                best_pos_p,
                d_cut,
                m_mod,
                residues.clone(),
                supports.clone(),
                None,
            );
            let cfg_fin = BfgsConfig {
                max_iter: step_iter / 2,
                opt_weights: true,
                theta_bound,
                verbose: false,
                ..Default::default()
            };
            let rf = optimize_bfgs_dd(&eng_fin, &best_pos_a, &best_pos_w, &cfg_fin, None);
            if rf.ic.hi > best_pos_ic.hi {
                best_pos_a = rf.a_list;
                best_pos_w = rf.weights;
                best_pos_ic = rf.ic;
            }
            if !out_path.is_empty() {
                write_state_json(
                    &out_path,
                    &StateFile {
                        p: best_pos_p_str.clone(),
                        d_cut,
                        m_mod,
                        residues,
                        weights: best_pos_w,
                        supports,
                        amps: best_pos_a,
                        ic: best_pos_ic,
                    },
                );
                println!(
                    "Saved best threshold-opt state @ p={} (I_c={}) -> {}",
                    best_pos_p_str,
                    best_pos_ic.to_sci_string(16),
                    out_path
                );
            }
        }
        return;
    }

    if fixed_w_first {
        let cfg1 = BfgsConfig {
            max_iter: max_iter / 2,
            opt_weights: false,
            theta_bound,
            verbose,
            ..Default::default()
        };
        let r1 = optimize_bfgs_dd(&eng0, &a_cur, &w_cur, &cfg1, Some(&mut h_inv));
        a_cur = r1.a_list;
        println!(
            "  Fixed-w pass: I_c={:+.12e} (iters={}, evals={}, |g|={:.2e})",
            r1.ic.hi, r1.iters, r1.evals, r1.grad_norm
        );
        // Carry over amplitude Hessian into full (amp + weights) Hessian!
        if h_inv.len() == n_amp * n_amp && n_full > n_amp {
            h_inv = extend_h_inv(&h_inv, n_amp, n_full);
        }
    }

    let cfg_full = BfgsConfig {
        max_iter,
        opt_weights: true,
        theta_bound,
        verbose,
        ..Default::default()
    };
    let r2 = optimize_bfgs_dd(&eng0, &a_cur, &w_cur, &cfg_full, Some(&mut h_inv));
    a_cur = r2.a_list;
    w_cur = r2.weights;
    let mut ic_cur = r2.ic;
    let mut p_cur = p0;
    let mut p_cur_str = p_str.clone();
    println!(
        "  Full-DD pass @ p={}: I_c={} (iters={}, evals={}, |g|={:.2e}, w={:?}, <n>={:?})",
        p_cur_str,
        ic_cur.to_sci_string(16),
        r2.iters,
        r2.evals,
        r2.grad_norm,
        w_cur.iter().map(|w| w.hi).collect::<Vec<_>>(),
        state_n_means(&supports, &a_cur)
    );

    let mut best_pos_p = if ic_cur.hi > 0.0 { p_cur } else { DD_ZERO };
    let mut best_pos_p_str = p_cur_str.clone();
    let mut best_pos_a = a_cur.clone();
    let mut best_pos_w = w_cur.clone();
    let mut best_pos_ic = ic_cur;

    if !out_path.is_empty() && best_pos_p.hi > 0.0 {
        write_state_json(
            &out_path,
            &StateFile {
                p: best_pos_p_str.clone(),
                d_cut,
                m_mod,
                residues: residues.clone(),
                weights: best_pos_w.clone(),
                supports: supports.clone(),
                amps: best_pos_a.clone(),
                ic: best_pos_ic,
            },
        );
    }

    if homotopy && ic_cur.hi > 1e-26 {
        let cfg_step = BfgsConfig {
            max_iter: step_iter,
            opt_weights: true,
            theta_bound,
            verbose: false,
            ..Default::default()
        };

        // Estimate initial slope dI_c / dp
        let dp_probe = DD::from_f64(1e-5);
        let eng_pr = ModMEngineDD::new(
            p_cur + dp_probe,
            d_cut,
            m_mod,
            residues.clone(),
            supports.clone(),
            None,
        );
        let (ic_pr, _, _) = eng_pr.eval_and_grad(&a_cur, &w_cur, false);
        let mut slope = (ic_pr - ic_cur) / dp_probe; // negative

        let mut fail_streak = 0usize;
        for step in 0..max_steps {
            if ic_cur.hi <= 1e-26 || slope.hi >= -1e-29 {
                break;
            }
            let est_dp = (-ic_cur / slope).hi;
            let mut dp = (0.65 * est_dp).clamp(5e-6, p_step_max);
            if fail_streak > 0 {
                dp *= 0.4_f64.powi(fail_streak as i32);
            }
            if dp < 1e-6 {
                break;
            }

            // Build engine at p_next and verify we didn't wildly overshoot before optimizing
            let p_next_i = ((p_cur.hi + dp) * 1e7).round() as i64;
            let p_next_str = format!("{}/10000000", p_next_i);
            let p_next = DD::from_str_exact(&p_next_str).unwrap();
            if p_next.hi <= p_cur.hi || p_next.hi >= 0.249 {
                break;
            }

            let eng_n = ModMEngineDD::new(
                p_next,
                d_cut,
                m_mod,
                residues.clone(),
                supports.clone(),
                None,
            );
            // Try with carried-over H_inv (saved in case step fails)
            let mut h_try = h_inv.clone();
            let rn = optimize_bfgs_dd(&eng_n, &a_cur, &w_cur, &cfg_step, Some(&mut h_try));
            let n_means = state_n_means(&supports, &rn.a_list);
            println!(
                "  [Homotopy {:2}] p={:.7} -> I_c={:+.10e} (iters={}, w0={:.5}, <n>=[{:.1},{:.1}])",
                step,
                p_next.hi,
                rn.ic.hi,
                rn.iters,
                rn.weights[0].hi,
                n_means[0],
                n_means.get(1).copied().unwrap_or(0.0)
            );

            if rn.ic.hi > 1e-26 {
                let actual_dp = p_next - p_cur;
                if rn.ic < ic_cur {
                    slope = (rn.ic - ic_cur) / actual_dp;
                } else {
                    // I_c actually grew after more optimization -> re-probe slope!
                    let eng_pr2 = ModMEngineDD::new(
                        p_next + dp_probe,
                        d_cut,
                        m_mod,
                        residues.clone(),
                        supports.clone(),
                        None,
                    );
                    let (ic_pr2, _, _) = eng_pr2.eval_and_grad(&rn.a_list, &rn.weights, false);
                    slope = (ic_pr2 - rn.ic) / dp_probe;
                }
                p_cur = p_next;
                p_cur_str = p_next_str;
                a_cur = rn.a_list;
                w_cur = rn.weights;
                ic_cur = rn.ic;
                h_inv = h_try;
                fail_streak = 0;

                best_pos_p = p_cur;
                best_pos_p_str = p_cur_str.clone();
                best_pos_a = a_cur.clone();
                best_pos_w = w_cur.clone();
                best_pos_ic = ic_cur;
                if !out_path.is_empty() {
                    write_state_json(
                        &out_path,
                        &StateFile {
                            p: best_pos_p_str.clone(),
                            d_cut,
                            m_mod,
                            residues: residues.clone(),
                            weights: best_pos_w.clone(),
                            supports: supports.clone(),
                            amps: best_pos_a.clone(),
                            ic: best_pos_ic,
                        },
                    );
                }
            } else {
                // Shrink step and CONTINUE (never break prematurely!)
                fail_streak += 1;
                if fail_streak >= 5 {
                    break;
                }
            }
        }
    }

    if !out_path.is_empty() && best_pos_p.hi > 0.0 {
        write_state_json(
            &out_path,
            &StateFile {
                p: best_pos_p_str.clone(),
                d_cut,
                m_mod,
                residues,
                weights: best_pos_w,
                supports,
                amps: best_pos_a,
                ic: best_pos_ic,
            },
        );
        println!(
            "Saved best positive state @ p={} (I_c={}) -> {}",
            best_pos_p_str,
            best_pos_ic.to_sci_string(16),
            out_path
        );
    }
}

fn run_self_test() {
    println!("=== Running 106-bit DD Self-Tests ===");
    let x = DD::from_f64(2.0);
    assert!((x.sqrt().sqr() - x).abs().hi < 1e-31);
    assert!((DD_ONE.exp().ln() - DD_ONE).abs().hi < 1e-30);
    let n = 16usize;
    let mut mat = vec![DD_ZERO; n * n];
    for i in 0..n {
        for j in i..n {
            let v = DD::from_f64(1.0) / DD::from_f64((i + j + 1) as f64);
            mat[i * n + j] = v;
            mat[j * n + i] = v;
        }
    }
    let (ev, z) = eigh_dd(n, &mat, true);
    let mut max_res = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let mut av = DD_ZERO;
            for k in 0..n {
                av += mat[i * n + k] * z[k * n + j];
            }
            max_res = max_res.max((av - ev[j] * z[i * n + j]).abs().hi);
        }
    }
    println!("  eigh_dd max_res={:.3e}", max_res);
    assert!(max_res < 1e-29);

    let p_test = DD::from_str_exact("1/5").unwrap();
    let sups = vec![vec![0, 3, 6, 9, 12, 15], vec![1, 4, 7, 10, 13, 16]];
    let eng = ModMEngineDD::new(p_test, 50, 3, vec![0, 1], sups, None);
    let mut a0 = vec![
        vec!["1/5", "2/5", "1/2", "9/20", "3/10", "3/20"]
            .into_iter()
            .map(|s| DD::from_str_exact(s).unwrap())
            .collect::<Vec<_>>(),
        vec!["1/4", "21/50", "12/25", "2/5", "1/4", "3/25"]
            .into_iter()
            .map(|s| DD::from_str_exact(s).unwrap())
            .collect::<Vec<_>>(),
    ];
    for a in &mut a0 {
        let mut s = DD_ZERO;
        for &v in a.iter() {
            s += v.sqr();
        }
        let inv = DD_ONE / s.sqrt();
        for v in a.iter_mut() {
            *v *= inv;
        }
    }
    let w0 = vec![
        DD::from_str_exact("43/100").unwrap(),
        DD::from_str_exact("57/100").unwrap(),
    ];
    let x0 = pack_params(&a0, &w0, true);
    let (f0, g_ana) = neg_ic_and_grad(&eng, &x0, &w0, true, 4.0);
    let eps = DD::from_f64(1e-11);
    let mut max_g_err = 0.0_f64;
    for i in 0..x0.len() {
        let mut xp = x0.clone();
        let mut xm = x0.clone();
        xp[i] += eps;
        xm[i] -= eps;
        let (fp, _) = neg_ic_and_grad(&eng, &xp, &w0, true, 4.0);
        let (fm, _) = neg_ic_and_grad(&eng, &xm, &w0, true, 4.0);
        let g_fd = (fp - fm) / (eps + eps);
        max_g_err = max_g_err.max((g_ana[i] - g_fd).abs().hi);
    }
    println!(
        "  Exact rational I_c={} | grad_fd_err={:.3e}",
        (-f0).to_sci_string(30),
        max_g_err
    );
    assert!(max_g_err < 1e-18);

    // Also test exact analytic gradient of Direct Threshold-Ratio proxy!
    let p_lo_t = DD::from_str_exact("199/1000").unwrap();
    let p_hi_t = DD::from_str_exact("200/1000").unwrap();
    let eng_lo_t = ModMEngineDD::new(
        p_lo_t,
        50,
        3,
        vec![0, 1],
        vec![vec![0, 3, 6, 9, 12, 15], vec![1, 4, 7, 10, 13, 16]],
        None,
    );
    let (pt0, gt_ana) = neg_threshold_proxy_and_grad(&eng_lo_t, &eng, p_lo_t, p_hi_t, &x0, &w0, true, 4.0);
    let mut max_gt_err = 0.0_f64;
    for i in 0..x0.len() {
        let mut xp = x0.clone();
        let mut xm = x0.clone();
        xp[i] += eps;
        xm[i] -= eps;
        let (fp, _) = neg_threshold_proxy_and_grad(&eng_lo_t, &eng, p_lo_t, p_hi_t, &xp, &w0, true, 4.0);
        let (fm, _) = neg_threshold_proxy_and_grad(&eng_lo_t, &eng, p_lo_t, p_hi_t, &xm, &w0, true, 4.0);
        let g_fd = (fp - fm) / (eps + eps);
        max_gt_err = max_gt_err.max((gt_ana[i] - g_fd).abs().hi);
    }
    println!(
        "  Threshold-proxy p_est={:.12} | thresh_grad_fd_err={:.3e}",
        -pt0.hi,
        max_gt_err
    );
    assert!(max_gt_err < 1e-16);
    println!("=== ALL DD v3 SELF-TESTS PASSED ===");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: rust_dd --test | --eval <json> [...] | --opt [...]");
        std::process::exit(1);
    }
    match args[1].as_str() {
        "--test" => run_self_test(),
        "--eval" => run_eval_cli(&args[2..]),
        "--opt" => run_optimize_cli(&args[2..]),
        other => panic!("Unknown mode: {other}"),
    }
}
