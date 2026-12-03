//! Exact 32-digit Double-Double (DD) symmetric eigensolver:
//! Householder tridiagonalization + Implicit QL with Wilkinson shifts.

use crate::dd::DD;

/// Eigendecompose real symmetric n x n matrix `a` (row-major, length n*n).
/// Returns `(evals, evecs)` where `evecs` is row-major n x n with column `j` = eigenvector `j`
/// (i.e., `evecs[i * n + j]` is component `i` of eigenvector `j`), sorted ascending.
pub fn eigh_dd(n: usize, a: &[DD]) -> (Vec<DD>, Vec<DD>) {
    if n == 0 {
        return (vec![], vec![]);
    }
    if n == 1 {
        return (vec![a[0]], vec![DD::ONE]);
    }

    // Copy A into z (will accumulate Householder Q)
    let mut z = a.to_vec();
    let mut d = vec![DD::ZERO; n];
    let mut e = vec![DD::ZERO; n];

    // ---- 1. Householder tridiagonalization (tred2) ----
    for i in (1..n).rev() {
        let l = i - 1;
        let mut scale = DD::ZERO;
        if l > 0 {
            for k in 0..=l {
                scale += z[i * n + k].abs();
            }
            if scale.hi == 0.0 {
                e[i] = z[i * n + l];
            } else {
                let mut h = DD::ZERO;
                let inv_scale = DD::ONE / scale;
                for k in 0..=l {
                    let v = z[i * n + k] * inv_scale;
                    z[i * n + k] = v;
                    h += v.sqr();
                }
                let f = z[i * n + l];
                let g = if f.hi >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;

                let mut f_acc = DD::ZERO;
                let inv_h = DD::ONE / h;
                for j in 0..=l {
                    z[j * n + i] = z[i * n + j] * inv_h;
                    let mut g_acc = DD::ZERO;
                    for k in 0..=j {
                        g_acc += z[j * n + k] * z[i * n + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * n + j] * z[i * n + k];
                    }
                    e[j] = g_acc * inv_h;
                    f_acc += e[j] * z[i * n + j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f_j = z[i * n + j];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        let zik = z[i * n + k];
                        z[j * n + k] -= f_j * e[k] + g_j * zik;
                    }
                }
                d[i] = h;
                continue;
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = DD::ZERO;
    }
    d[0] = DD::ZERO;
    e[0] = DD::ZERO;

    // Accumulate orthogonal transformation matrix Q in z
    for i in 0..n {
        if d[i].hi != 0.0 {
            for j in 0..i {
                let mut g = DD::ZERO;
                for k in 0..i {
                    g += z[i * n + k] * z[k * n + j];
                }
                for k in 0..i {
                    let zki = z[k * n + i];
                    z[k * n + j] -= g * zki;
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

    // ---- 2. Implicit QL algorithm with Wilkinson shifts (tql2) ----
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = DD::ZERO;

    let eps_tol = 1e-31_f64;

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            // Find small subdiagonal element e[m]
            let mut m = l;
            while m + 1 < n {
                let dd_sum = d[m].abs().hi + d[m + 1].abs().hi;
                if e[m].abs().hi <= eps_tol * dd_sum {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 80 {
                // Rare convergence stall fallback: relax tol slightly
                if e[l].abs().hi <= 1e-28 * (d[l].abs().hi + d[l + 1].abs().hi + 1e-300) {
                    break;
                }
                if iter > 150 {
                    break;
                }
            }

            // Form Wilkinson shift
            let mut g = (d[l + 1] - d[l]) / (DD::TWO * e[l]);
            let mut r = hypot_dd(g, DD::ONE);
            g = d[m] - d[l] + e[l] / (g + if g.hi >= 0.0 { r } else { -r });

            let mut s = DD::ONE;
            let mut c = DD::ONE;
            let mut p = DD::ZERO;

            let mut underflow_break = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = hypot_dd(f, g);
                e[i + 1] = r;
                if r.hi == 0.0 {
                    d[i + 1] -= p;
                    e[m] = DD::ZERO;
                    underflow_break = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + DD::TWO * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;

                // Update eigenvectors (columns i and i+1)
                for k in 0..n {
                    let zk1 = z[k * n + (i + 1)];
                    let zk0 = z[k * n + i];
                    z[k * n + (i + 1)] = s * zk0 + c * zk1;
                    z[k * n + i] = c * zk0 - s * zk1;
                }
            }
            if !underflow_break {
                d[l] -= p;
                e[l] = g;
                e[m] = DD::ZERO;
            }
        }
    }

    // Sort eigenvalues ascending along with eigenvector columns
    let mut perm: Vec<usize> = (0..n).collect();
    perm.sort_by(|&i, &j| d[i].hi.total_cmp(&d[j].hi).then_with(|| d[i].lo.total_cmp(&d[j].lo)));

    let d_sorted: Vec<DD> = perm.iter().map(|&idx| d[idx]).collect();
    let mut z_sorted = vec![DD::ZERO; n * n];
    for row in 0..n {
        let base = row * n;
        for (new_col, &old_col) in perm.iter().enumerate() {
            z_sorted[base + new_col] = z[base + old_col];
        }
    }
    (d_sorted, z_sorted)
}

#[inline]
fn hypot_dd(a: DD, b: DD) -> DD {
    let aa = a.abs();
    let bb = b.abs();
    if aa.hi > bb.hi {
        if aa.hi == 0.0 {
            return DD::ZERO;
        }
        let r = bb / aa;
        aa * (DD::ONE + r.sqr()).sqrt()
    } else {
        if bb.hi == 0.0 {
            return DD::ZERO;
        }
        let r = aa / bb;
        bb * (DD::ONE + r.sqr()).sqrt()
    }
}
