//! Exact 106-bit Double-Double symmetric eigensolver:
//! Householder tridiagonalization (tred2) + implicit QL with Wilkinson shifts (tql2).
//! Computes all eigenvalues and optionally eigenvectors to ~31 decimal digits.

use crate::dd::{DD, DD_HALF, DD_ONE, DD_ZERO};

#[inline(always)]
fn hypot_dd(a: DD, b: DD) -> DD {
    let aa = a.abs();
    let bb = b.abs();
    if aa > bb {
        if aa.hi == 0.0 {
            return DD_ZERO;
        }
        let r = bb / aa;
        aa * (DD_ONE + r.sqr()).sqrt()
    } else {
        if bb.hi == 0.0 {
            return DD_ZERO;
        }
        let r = aa / bb;
        bb * (DD_ONE + r.sqr()).sqrt()
    }
}

/// Diagonalize symmetric `n x n` row-major matrix `a` (modified in-place into eigenvector columns
/// if `compute_vecs == true`, where column `j` is eigenvector `j`, i.e., `z[i * n + j]`).
/// Returns sorted eigenvalues `d` (ascending) and eigenvector matrix `z` (if `compute_vecs`).
pub fn eigh_dd(n: usize, mat: &[DD], compute_vecs: bool) -> (Vec<DD>, Vec<DD>) {
    if n == 0 {
        return (vec![], vec![]);
    }
    if n == 1 {
        return (vec![mat[0]], if compute_vecs { vec![DD_ONE] } else { vec![] });
    }
    if n == 2 {
        let a = mat[0];
        let b = mat[1];
        let c = mat[3];
        if b.hi == 0.0 && b.lo == 0.0 {
            if a <= c {
                return (
                    vec![a, c],
                    if compute_vecs { vec![DD_ONE, DD_ZERO, DD_ZERO, DD_ONE] } else { vec![] },
                );
            } else {
                return (
                    vec![c, a],
                    if compute_vecs { vec![DD_ZERO, DD_ONE, DD_ONE, DD_ZERO] } else { vec![] },
                );
            }
        }
        let tr_half = (a + c) * DD_HALF;
        let diff_half = (a - c) * DD_HALF;
        let rad = hypot_dd(diff_half, b);
        let l0 = tr_half - rad;
        let l1 = tr_half + rad;
        if !compute_vecs {
            return (vec![l0, l1], vec![]);
        }
        // Compute eigenvector for l1 (or l0) stably without cancellation
        let (c_rot, s_rot) = if diff_half.hi >= 0.0 {
            let t = diff_half + rad;
            let nrm = hypot_dd(t, b);
            (t / nrm, b / nrm)
        } else {
            let t = rad - diff_half;
            let nrm = hypot_dd(t, b);
            (b / nrm, t / nrm)
        };
        // Column 1 (eigenvalue l1): (c_rot, s_rot); Column 0 (eigenvalue l0): (-s_rot, c_rot)
        let z = vec![-s_rot, c_rot, c_rot, s_rot];
        return (vec![l0, l1], z);
    }

    let mut z = mat.to_vec();
    let mut d = vec![DD_ZERO; n];
    let mut e = vec![DD_ZERO; n];

    // --- Step 1: Householder tridiagonalization (tred2) ---
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = DD_ZERO;
        let mut scale = DD_ZERO;
        if l > 0 {
            for k in 0..=l {
                scale += z[i * n + k].abs();
            }
            if scale.hi == 0.0 {
                e[i] = z[i * n + l];
            } else {
                let inv_scale = DD_ONE / scale;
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
                let inv_h = DD_ONE / h;
                let mut f_acc = DD_ZERO;
                for j in 0..=l {
                    if compute_vecs {
                        z[j * n + i] = z[i * n + j] * inv_h;
                    }
                    let mut g_acc = DD_ZERO;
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
                        let z_ik = z[i * n + k];
                        z[j * n + k] -= f_j * e[k] + g_j * z_ik;
                    }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }

    if compute_vecs {
        d[0] = DD_ZERO;
        e[0] = DD_ZERO;
        for i in 0..n {
            if d[i].hi != 0.0 || d[i].lo != 0.0 {
                for j in 0..i {
                    let mut g = DD_ZERO;
                    for k in 0..i {
                        g += z[i * n + k] * z[k * n + j];
                    }
                    for k in 0..i {
                        let z_ki = z[k * n + i];
                        z[k * n + j] -= g * z_ki;
                    }
                }
            }
            d[i] = z[i * n + i];
            z[i * n + i] = DD_ONE;
            for j in 0..i {
                z[j * n + i] = DD_ZERO;
                z[i * n + j] = DD_ZERO;
            }
        }
    } else {
        for i in 0..n {
            d[i] = z[i * n + i];
        }
        e[0] = DD_ZERO;
    }

    // Shift e so e[i] is subdiagonal between d[i] and d[i+1], e[n-1] = 0
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = DD_ZERO;

    // --- Step 2: Implicit QL with Wilkinson shifts (tql2) ---
    let eps_dd = DD::from_f64(1e-31);
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            // Find smallest m >= l such that e[m] is negligible
            let mut m = l;
            while m + 1 < n {
                let dd_sum = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= eps_dd * dd_sum {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 100 {
                // Should never happen; relax slightly on extreme degeneracy
                if e[l].abs() <= DD::from_f64(1e-28) * (d[l].abs() + d[l + 1].abs()) {
                    e[l] = DD_ZERO;
                    break;
                }
                if iter > 200 {
                    break;
                }
            }

            // Form Wilkinson shift
            let mut g = (d[l + 1] - d[l]) / (e[l] + e[l]);
            let mut r = hypot_dd(g, DD_ONE);
            let g_shift = if g.hi >= 0.0 { g + r } else { g - r };
            g = d[m] - d[l] + e[l] / g_shift;

            let mut s = DD_ONE;
            let mut c = DD_ONE;
            let mut p = DD_ZERO;
            let mut underflow_break = false;

            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = hypot_dd(f, g);
                e[i + 1] = r;
                if r.hi == 0.0 && r.lo == 0.0 {
                    d[i + 1] -= p;
                    e[m] = DD_ZERO;
                    underflow_break = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + (c + c) * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                if compute_vecs {
                    for k in 0..n {
                        let f_k = z[k * n + i + 1];
                        let z_ki = z[k * n + i];
                        z[k * n + i + 1] = s * z_ki + c * f_k;
                        z[k * n + i] = c * z_ki - s * f_k;
                    }
                }
            }
            if !underflow_break {
                d[l] -= p;
                e[l] = g;
                e[m] = DD_ZERO;
            }
        }
    }

    // Sort eigenvalues (and columns of z) ascending
    for i in 0..(n - 1) {
        let mut min_idx = i;
        for j in (i + 1)..n {
            if d[j] < d[min_idx] {
                min_idx = j;
            }
        }
        if min_idx != i {
            d.swap(i, min_idx);
            if compute_vecs {
                for k in 0..n {
                    z.swap(k * n + i, k * n + min_idx);
                }
            }
        }
    }

    (d, if compute_vecs { z } else { vec![] })
}
