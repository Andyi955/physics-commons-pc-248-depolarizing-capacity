// Zero-dependency 212-bit Quad-Double (QD, ~63.8 decimal digits) exact evaluator,
// Householder+QL eigensolver, analytic gradient, Shared-Envelope & Free-Amplitude BFGS optimizer,
// and exact 35-digit rationalizer for PC-248 M=3 flagship campaign.
//
// Compile: rustc --edition 2021 -O -C target-cpu=native qd_flagship.rs -o qd_flagship.exe

use std::env;
use std::fs;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::Instant;

// ======================== Quad-Double (QD, 212-bit / 63.8-digit) Arithmetic ========================

#[derive(Clone, Copy, Debug, Default)]
struct QD {
    x: [f64; 4],
}

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

#[inline(always)]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

#[inline(always)]
fn three_sum(a: f64, b: f64, c: f64) -> (f64, f64, f64) {
    let (t1, t2) = two_sum(a, b);
    let (a_out, t3) = two_sum(c, t1);
    let (b_out, c_out) = two_sum(t2, t3);
    (a_out, b_out, c_out)
}

#[inline(always)]
fn three_sum2(a: f64, b: f64, c: f64) -> (f64, f64) {
    let (t1, t2) = two_sum(a, b);
    let (a_out, t3) = two_sum(c, t1);
    let b_out = t2 + t3;
    (a_out, b_out)
}

#[inline(always)]
fn renorm4(mut c0: f64, mut c1: f64, mut c2: f64, mut c3: f64) -> QD {
    let (s0, t3) = quick_two_sum(c2, c3);
    let (s0, t2) = quick_two_sum(c1, s0);
    let (t0, t1) = quick_two_sum(c0, s0);
    c0 = t0;
    c1 = t1;
    c2 = t2;
    c3 = t3;

    let mut s0 = c0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;

    let (u, v) = quick_two_sum(s0, c1);
    if v != 0.0 {
        s0 = u;
        let (u2, v2) = quick_two_sum(v, c2);
        if v2 != 0.0 {
            s1 = u2;
            let (u3, v3) = quick_two_sum(v2, c3);
            if v3 != 0.0 {
                s2 = u3;
                s3 = v3;
            } else {
                s2 = u3;
            }
        } else {
            let (u3, v3) = quick_two_sum(u2, c3);
            s1 = u3;
            s2 = v3;
        }
    } else {
        let (u2, v2) = quick_two_sum(u, c2);
        if v2 != 0.0 {
            s0 = u2;
            let (u3, v3) = quick_two_sum(v2, c3);
            s1 = u3;
            s2 = v3;
        } else {
            let (u3, v3) = quick_two_sum(u2, c3);
            s0 = u3;
            s1 = v3;
        }
    }
    QD { x: [s0, s1, s2, s3] }
}

#[inline(always)]
fn renorm5(c0: f64, c1: f64, c2: f64, c3: f64, c4: f64) -> QD {
    let (s0, t4) = quick_two_sum(c3, c4);
    let (s0, t3) = quick_two_sum(c2, s0);
    let (s0, t2) = quick_two_sum(c1, s0);
    let (t0, t1) = quick_two_sum(c0, s0);

    let mut out = [0.0f64; 4];
    let mut k = 0usize;
    let mut s = t0;
    for &t in &[t1, t2, t3, t4] {
        let (u, v) = quick_two_sum(s, t);
        if v != 0.0 {
            if k < 4 {
                out[k] = u;
                k += 1;
            }
            s = v;
        } else {
            s = u;
        }
    }
    if k < 4 {
        out[k] = s;
    }
    QD { x: out }
}

// Exact Shewchuk expansion sum + compression for arbitrary cancellation safety (full 212-bit accuracy!)
#[inline(always)]
fn qd_exact_add(a: [f64; 4], b: [f64; 4]) -> QD {
    // Merge 8 limbs in ASCENDING order of |.|
    let mut m = [0.0f64; 8];
    let mut ia = 3isize;
    let mut ib = 3isize;
    let mut im = 0usize;
    while ia >= 0 && ib >= 0 {
        let va = a[ia as usize];
        let vb = b[ib as usize];
        if va.abs() <= vb.abs() {
            m[im] = va;
            ia -= 1;
        } else {
            m[im] = vb;
            ib -= 1;
        }
        im += 1;
    }
    while ia >= 0 { m[im] = a[ia as usize]; ia -= 1; im += 1; }
    while ib >= 0 { m[im] = b[ib as usize]; ib -= 1; im += 1; }

    // Shewchuk fast_expansion_sum (Theorem 13): exact bottom-up two_sum sweep
    let mut h = [0.0f64; 8];
    let mut n = 0usize;
    let mut q = m[0];
    for i in 1..8 {
        let (q_new, err) = two_sum(q, m[i]);
        q = q_new;
        if err != 0.0 {
            h[n] = err;
            n += 1;
        }
    }
    if q != 0.0 || n == 0 {
        h[n] = q;
        n += 1;
    }

    // Shewchuk compress pass 1 (top-down): h[n-1] is largest
    let mut g = [0.0f64; 8];
    let mut bottom = n - 1;
    let mut q_top = h[bottom];
    for i in (0..n - 1).rev() {
        let (qn, err) = quick_two_sum(q_top, h[i]);
        if err != 0.0 {
            g[bottom] = qn;
            bottom -= 1;
            q_top = err;
        } else {
            q_top = qn;
        }
    }
    g[bottom] = q_top;

    // Pass 2 (bottom-up from `bottom` to `n-1`)
    let mut top = 0usize;
    let mut f = [0.0f64; 8];
    let mut q_bot = g[bottom];
    for i in (bottom + 1)..n {
        let (qn, err) = quick_two_sum(g[i], q_bot);
        if err != 0.0 {
            f[top] = err;
            top += 1;
        }
        q_bot = qn;
    }
    f[top] = q_bot;
    top += 1;

    // Top 4 limbs in descending order: f[top-1], f[top-2], ...
    let mut out = [0.0f64; 4];
    for j in 0..4 {
        if j < top {
            out[j] = f[top - 1 - j];
        }
    }
    // Final renorm4 guarantees strict non-overlapping invariant
    renorm4(out[0], out[1], out[2], out[3])
}

struct QdConsts {
    ln2: QD,
    inv_ln2: QD,
}

static QD_CONSTS: OnceLock<QdConsts> = OnceLock::new();

fn qd_consts() -> &'static QdConsts {
    QD_CONSTS.get_or_init(|| {
        // Compute ln(2) = 2 * sum_{k=0}^{95} 1 / ((2k+1) * 3^{2k+1}) to full 212-bit precision!
        let mut sum = QD::ZERO;
        let inv9 = QD::ONE.div(QD::from_f64(9.0));
        let mut p3 = QD::ONE.div(QD::from_f64(3.0));
        for k in 0..95 {
            let denom = QD::from_f64((2 * k + 1) as f64);
            let term = p3.div(denom);
            sum = sum.add(term);
            p3 = p3.mul(inv9);
        }
        let ln2 = sum.mul_f64(2.0);
        let inv_ln2 = QD::ONE.div(ln2);
        QdConsts { ln2, inv_ln2 }
    })
}

impl QD {
    const ZERO: QD = QD { x: [0.0; 4] };
    const ONE: QD = QD { x: [1.0, 0.0, 0.0, 0.0] };

    #[inline(always)]
    fn from_f64(a: f64) -> Self {
        QD { x: [a, 0.0, 0.0, 0.0] }
    }

    fn from_i128(v: i128) -> Self {
        if v == 0 { return QD::ZERO; }
        let neg = v < 0;
        let mut u: u128 = if neg { v.wrapping_neg() as u128 } else { v as u128 };
        // Split u128 into three exact 44-bit chunks
        let mask: u128 = (1u128 << 44) - 1;
        let c0 = (u & mask) as f64;
        u >>= 44;
        let c1 = (u & mask) as f64;
        u >>= 44;
        let c2 = u as f64;
        let s44 = (1u64 << 44) as f64;
        let val = QD::from_f64(c2).mul_f64(s44).add(QD::from_f64(c1)).mul_f64(s44).add(QD::from_f64(c0));
        if neg { val.neg() } else { val }
    }

    fn from_ratio(num: i128, den: i128) -> Self {
        QD::from_i128(num).div(QD::from_i128(den))
    }

    fn from_decimal_str(s: &str) -> Self {
        // Parse arbitrary-precision decimal or scientific string into exact 212-bit QD!
        let s = s.trim();
        let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
            (true, rest)
        } else if let Some(rest) = s.strip_prefix('+') {
            (false, rest)
        } else {
            (false, s)
        };
        let (mant, exp_val): (&str, i32) = if let Some(pos) = body.find(|c| c == 'e' || c == 'E') {
            (&body[..pos], body[pos + 1..].parse::<i32>().unwrap_or(0))
        } else {
            (body, 0)
        };
        let mut acc = QD::ZERO;
        let mut frac_digits = 0i32;
        let mut seen_dot = false;
        let ten = QD::from_f64(10.0);
        for ch in mant.chars() {
            if ch == '.' {
                seen_dot = true;
            } else if let Some(d) = ch.to_digit(10) {
                acc = acc.mul(ten).add(QD::from_f64(d as f64));
                if seen_dot { frac_digits += 1; }
            }
        }
        let net_exp = exp_val - frac_digits;
        let val = if net_exp != 0 {
            let p10 = QD::pow10(net_exp);
            acc.mul(p10)
        } else {
            acc
        };
        if neg { val.neg() } else { val }
    }

    fn pow10(e: i32) -> Self {
        let mut res = QD::ONE;
        let mut base = QD::from_f64(10.0);
        let mut k = e.unsigned_abs();
        while k > 0 {
            if (k & 1) == 1 { res = res.mul(base); }
            base = base.mul(base);
            k >>= 1;
        }
        if e < 0 { QD::ONE.div(res) } else { res }
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self.x[0]
    }

    #[inline(always)]
    fn neg(self) -> Self {
        QD { x: [-self.x[0], -self.x[1], -self.x[2], -self.x[3]] }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        if self.x[0] < 0.0 { self.neg() } else { self }
    }

    #[inline(always)]
    fn is_zero(self) -> bool {
        self.x[0] == 0.0 && self.x[1] == 0.0 && self.x[2] == 0.0 && self.x[3] == 0.0
    }

    #[inline(always)]
    fn gt(self, o: Self) -> bool {
        for i in 0..4 {
            if self.x[i] != o.x[i] { return self.x[i] > o.x[i]; }
        }
        false
    }

    #[inline(always)]
    fn lt(self, o: Self) -> bool {
        o.gt(self)
    }

    #[inline(always)]
    fn add(self, o: Self) -> Self {
        qd_exact_add(self.x, o.x)
    }

    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        qd_exact_add(self.x, [-o.x[0], -o.x[1], -o.x[2], -o.x[3]])
    }

    #[inline(always)]
    fn mul_f64(self, b: f64) -> Self {
        let (p0, q0) = two_prod(self.x[0], b);
        let (p1, q1) = two_prod(self.x[1], b);
        let (p2, q2) = two_prod(self.x[2], b);
        let p3 = self.x[3] * b;
        let s0 = p0;
        let (s1, s2_a) = two_sum(q0, p1);
        let (s2, t0, t1) = three_sum(s2_a, q1, p2);
        let (s3, s4) = three_sum2(t0, q2, p3);
        renorm5(s0, s1, s2, s3, s4 + t1)
    }

    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        // Hida-Li-Bailey accurate_mul (full 212-bit precision!)
        let (p0, q0) = two_prod(self.x[0], b.x[0]);

        let (p1, q1) = two_prod(self.x[0], b.x[1]);
        let (p2, q2) = two_prod(self.x[1], b.x[0]);

        let (p3, q3) = two_prod(self.x[0], b.x[2]);
        let (p4, q4) = two_prod(self.x[1], b.x[1]);
        let (p5, q5) = two_prod(self.x[2], b.x[0]);

        // Start accumulation
        let (s1, t1, t2) = three_sum(p1, p2, q0);

        // Order 2: p3, p4, p5, q1, q2, t1
        let (u1, v1, w1) = three_sum(p3, p4, p5);
        let (u2, v2, w2) = three_sum(q1, q2, t1);
        let (s2, t3, t4) = three_sum(u1, u2, t2); // wait: t2 is order 2 too!

        // Order 3: a0*b3, a1*b2, a2*b1, a3*b0, q3, q4, q5, v1, v2, t3
        let (p6, q6) = two_prod(self.x[0], b.x[3]);
        let (p7, q7) = two_prod(self.x[1], b.x[2]);
        let (p8, q8) = two_prod(self.x[2], b.x[1]);
        let (p9, q9) = two_prod(self.x[3], b.x[0]);

        let (a1, b1, c1) = three_sum(p6, p7, p8);
        let (a2, b2, c2) = three_sum(p9, q3, q4);
        let (a3, b3, c3) = three_sum(q5, v1, v2);
        let (d1, e1, f1) = three_sum(a1, a2, a3);
        let (s3, e2) = two_sum(d1, t3);

        // Order 4 tail
        let s4 = b1 + b2 + b3 + c1 + c2 + c3 + e1 + e2 + f1 + w1 + w2 + t4
            + q6 + q7 + q8 + q9
            + self.x[1] * b.x[3] + self.x[2] * b.x[2] + self.x[3] * b.x[1];

        renorm5(p0, s1, s2, s3, s4)
    }

    fn div(self, b: Self) -> Self {
        let q0 = self.x[0] / b.x[0];
        let r = self.sub(b.mul_f64(q0));
        let q1 = r.x[0] / b.x[0];
        let r = r.sub(b.mul_f64(q1));
        let q2 = r.x[0] / b.x[0];
        let r = r.sub(b.mul_f64(q2));
        let q3 = r.x[0] / b.x[0];
        let r = r.sub(b.mul_f64(q3));
        let q4 = r.x[0] / b.x[0];
        renorm5(q0, q1, q2, q3, q4)
    }

    fn sqrt(self) -> Self {
        if self.x[0] <= 0.0 {
            return QD::ZERO;
        }
        // 3 Newton steps on 1/sqrt(a): 53 -> 106 -> 212 bits!
        let mut inv = QD::from_f64(1.0 / self.x[0].sqrt());
        let half = QD::from_f64(0.5);
        for _ in 0..3 {
            let h = QD::ONE.sub(self.mul(inv).mul(inv));
            inv = inv.add(inv.mul(h).mul(half));
        }
        self.mul(inv)
    }

    fn ldexp(self, e: i32) -> Self {
        // Exact scaling by 2^e (splits if |e| > 1000)
        let mut res = self;
        let mut rem = e;
        while rem > 500 {
            let f = f64::from_bits(((500i64 + 1023) as u64) << 52);
            res = QD { x: [res.x[0] * f, res.x[1] * f, res.x[2] * f, res.x[3] * f] };
            rem -= 500;
        }
        while rem < -500 {
            let f = f64::from_bits(((-500i64 + 1023) as u64) << 52);
            res = QD { x: [res.x[0] * f, res.x[1] * f, res.x[2] * f, res.x[3] * f] };
            rem += 500;
        }
        let f = f64::from_bits((((rem as i64) + 1023) as u64) << 52);
        QD { x: [res.x[0] * f, res.x[1] * f, res.x[2] * f, res.x[3] * f] }
    }

    fn exp(self) -> Self {
        if self.x[0] < -708.0 { return QD::ZERO; }
        let c = qd_consts();
        let k = (self.x[0] / c.ln2.x[0]).round() as i32;
        let r = self.sub(c.ln2.mul_f64(k as f64));
        // Scale down by 2^6 = 64 => |u| <= 0.00542 => u^26/26! < 1e-85!
        let u = r.ldexp(-6);
        let mut sum = QD::ONE.add(u);
        let mut term = u;
        for n in 2..=28 {
            term = term.mul(u).div(QD::from_f64(n as f64));
            sum = sum.add(term);
            if term.x[0].abs() < 1e-66 { break; }
        }
        // Square 6 times
        for _ in 0..6 {
            sum = sum.mul(sum);
        }
        sum.ldexp(k)
    }

    fn ln(self) -> Self {
        if self.x[0] <= 0.0 { return QD::from_f64(f64::NEG_INFINITY); }
        let c = qd_consts();
        // Extract binary exponent of x[0]
        let bits = self.x[0].to_bits();
        let mut e = (((bits >> 52) & 0x7ff) as i32) - 1023;
        let mut m = self.ldexp(-e);
        if m.x[0] > 1.4142135623730951 {
            m = m.ldexp(-1);
            e += 1;
        }
        // Initial f64 guess + 2 Newton steps: y <- y + (m * exp(-y) - 1) -> 53 -> 106 -> 212 bits!
        let mut y = QD::from_f64(m.x[0].ln());
        for _ in 0..3 {
            let ex = y.neg().exp();
            y = y.add(m.mul(ex).sub(QD::ONE));
        }
        y.add(c.ln2.mul_f64(e as f64))
    }

    fn log2(self) -> Self {
        self.ln().mul(qd_consts().inv_ln2)
    }

    fn format_sci(self, digits: usize) -> String {
        if self.is_zero() {
            return format!("+0.{}e+00", "0".repeat(digits));
        }
        let sign = if self.x[0] < 0.0 { '-' } else { '+' };
        let mut v = self.abs();
        let mut e10 = v.x[0].log10().floor() as i32;
        v = v.mul(QD::pow10(-e10));
        while v.x[0] >= 10.0 {
            v = v.div(QD::from_f64(10.0));
            e10 += 1;
        }
        while v.x[0] < 1.0 {
            v = v.mul_f64(10.0);
            e10 -= 1;
        }
        let mut digs = String::with_capacity(digits + 2);
        let ten = QD::from_f64(10.0);
        for i in 0..=digits {
            let mut d = v.x[0].floor() as i32;
            if d < 0 { d = 0; }
            if d > 9 { d = 9; }
            digs.push((b'0' + d as u8) as char);
            if i == 0 { digs.push('.'); }
            v = v.sub(QD::from_f64(d as f64)).mul(ten);
            if v.x[0] < 0.0 { v = QD::ZERO; }
        }
        format!("{}{}e{:+03}", sign, digs, e10)
    }

    fn to_rational_str(self, dec_places: usize) -> String {
        // Exact decimal rational "num/10^dec_places" (e.g. dec_places=34 => ~113 bits, way below 1024!)
        if self.is_zero() {
            return "0/1".to_string();
        }
        let sign = if self.x[0] < 0.0 { "-" } else { "" };
        let v = self.abs();
        // Extract exact integer digits of round(v * 10^dec_places)
        let mut scaled = v.mul(QD::pow10(dec_places as i32)).add(QD::from_f64(0.5));
        if scaled.x[0] < 1.0 {
            return "0/1".to_string();
        }
        let e10 = scaled.x[0].log10().floor() as i32;
        let mut s = scaled.mul(QD::pow10(-e10));
        let mut num_str = String::with_capacity((e10 + 3).max(4) as usize);
        let ten = QD::from_f64(10.0);
        for _ in 0..=e10 {
            let mut d = s.x[0].floor() as i32;
            if d < 0 { d = 0; }
            if d > 9 { d = 9; }
            num_str.push((b'0' + d as u8) as char);
            s = s.sub(QD::from_f64(d as f64)).mul(ten);
            if s.x[0] < 0.0 { s = QD::ZERO; }
        }
        // Trim trailing zeros shared between numerator and 10^dec_places
        let mut num_bytes = num_str.into_bytes();
        let mut den_zeros = dec_places;
        while den_zeros > 0 && num_bytes.len() > 1 && *num_bytes.last().unwrap() == b'0' {
            num_bytes.pop();
            den_zeros -= 1;
        }
        let num_clean = String::from_utf8(num_bytes).unwrap();
        if den_zeros == 0 {
            format!("{}{}/1", sign, num_clean)
        } else {
            format!("{}{}/1{}", sign, num_clean, "0".repeat(den_zeros))
        }
    }
}

// ======================== Symmetric Householder + QL Eigensolver in QD ========================

fn hypot_qd(a: QD, b: QD) -> QD {
    let aa = a.abs();
    let bb = b.abs();
    if aa.gt(bb) {
        if aa.is_zero() { return QD::ZERO; }
        let r = bb.div(aa);
        aa.mul(QD::ONE.add(r.mul(r)).sqrt())
    } else {
        if bb.is_zero() { return QD::ZERO; }
        let r = aa.div(bb);
        bb.mul(QD::ONE.add(r.mul(r)).sqrt())
    }
}

fn eigh_qd(n: usize, mat: &[QD]) -> (Vec<QD>, Vec<QD>) {
    // Returns (eigenvalues[n], eigenvectors[n*n] where col k is vec k: u[i*n + k])
    if n == 0 { return (vec![], vec![]); }
    if n == 1 { return (vec![mat[0]], vec![QD::ONE]); }

    let mut z = mat.to_vec();
    let mut d = vec![QD::ZERO; n];
    let mut e = vec![QD::ZERO; n];

    // Householder tridiagonalization (TRED2)
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = QD::ZERO;
        let mut scale = QD::ZERO;
        if l > 0 {
            for k in 0..=l {
                scale = scale.add(z[i * n + k].abs());
            }
            if scale.is_zero() {
                e[i] = z[i * n + l];
            } else {
                for k in 0..=l {
                    z[i * n + k] = z[i * n + k].div(scale);
                    h = h.add(z[i * n + k].mul(z[i * n + k]));
                }
                let f = z[i * n + l];
                let g = if f.x[0] >= 0.0 { h.sqrt().neg() } else { h.sqrt() };
                e[i] = scale.mul(g);
                h = h.sub(f.mul(g));
                z[i * n + l] = f.sub(g);
                let mut f_acc = QD::ZERO;
                for j in 0..=l {
                    z[j * n + i] = z[i * n + j].div(h);
                    let mut g_acc = QD::ZERO;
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
                        z[j * n + k] = z[j * n + k].sub(f_j.mul(e[k]).add(g_j.mul(z[i * n + k])));
                    }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }
    d[0] = QD::ZERO;
    e[0] = QD::ZERO;
    for i in 0..n {
        if !d[i].is_zero() {
            for j in 0..i {
                let mut g = QD::ZERO;
                for k in 0..i {
                    g = g.add(z[i * n + k].mul(z[k * n + j]));
                }
                for k in 0..i {
                    z[k * n + j] = z[k * n + j].sub(g.mul(z[k * n + i]));
                }
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = QD::ONE;
        for j in 0..i {
            z[j * n + i] = QD::ZERO;
            z[i * n + j] = QD::ZERO;
        }
    }

    // Implicit QL with Wilkinson shift (TQL2) at 212-bit precision!
    for i in 1..n { e[i - 1] = e[i]; }
    e[n - 1] = QD::ZERO;
    let eps = QD::from_f64(1e-62);
    let mut f = QD::ZERO;
    let mut tst1 = QD::ZERO;

    for l in 0..n {
        let cur_norm = d[l].abs().add(e[l].abs());
        if cur_norm.gt(tst1) { tst1 = cur_norm; }
        let mut m = l;
        while m < n {
            if !e[m].abs().gt(eps.mul(tst1)) { break; }
            m += 1;
        }
        if m > l {
            let mut iter = 0usize;
            loop {
                iter += 1;
                if iter > 120 { break; }
                let mut g = d[l];
                let mut p = d[l + 1].sub(g).div(e[l].mul_f64(2.0));
                let mut r = hypot_qd(p, QD::ONE);
                if p.x[0] < 0.0 { r = r.neg(); }
                d[l] = e[l].div(p.add(r));
                d[l + 1] = e[l].mul(p.add(r));
                let dl1 = d[l + 1];
                let h = g.sub(d[l]);
                for i in (l + 2)..n { d[i] = d[i].sub(h); }
                f = f.add(h);

                p = d[m];
                let mut c = QD::ONE;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = QD::ZERO;
                let mut s2 = QD::ZERO;
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c.mul(e[i]);
                    let hh = c.mul(p);
                    r = hypot_qd(p, e[i]);
                    e[i + 1] = s.mul(r);
                    s = e[i].div(r);
                    c = p.div(r);
                    p = c.mul(d[i]).sub(s.mul(g));
                    d[i + 1] = hh.add(s.mul(c.mul(g).add(s.mul(d[i]))));
                    for k in 0..n {
                        let hk = z[k * n + (i + 1)];
                        z[k * n + (i + 1)] = s.mul(z[k * n + i]).add(c.mul(hk));
                        z[k * n + i] = c.mul(z[k * n + i]).sub(s.mul(hk));
                    }
                }
                p = s.neg().mul(s2).mul(c3).mul(el1).mul(e[l]).div(dl1);
                e[l] = s.mul(p);
                d[l] = c.mul(p);
                if !e[l].abs().gt(eps.mul(tst1)) { break; }
            }
        }
        d[l] = d[l].add(f);
        e[l] = QD::ZERO;
    }
    (d, z)
}

// ======================== Channel & Mod-M Comb Engine in QD ========================

struct ChannelQD {
    k_max: usize,
    d_cut: usize,
    log_fact: Vec<QD>,
    log_tau: QD,
    log_omt: QD,
    log_g: QD,
    log_gm1: QD,
}

impl ChannelQD {
    fn new_from_eta(eta: QD, k_max: usize, d_cut: usize) -> Self {
        let g_amp = QD::ONE.add(eta).div(eta.mul_f64(2.0));
        let tau = eta.mul(eta).mul_f64(2.0).div(QD::ONE.add(eta));
        let max_n = k_max.max(d_cut) + 4;
        let mut log_fact = vec![QD::ZERO; max_n + 1];
        for i in 1..=max_n {
            log_fact[i] = log_fact[i - 1].add(QD::from_f64(i as f64).ln());
        }
        ChannelQD {
            k_max,
            d_cut,
            log_fact,
            log_tau: tau.ln(),
            log_omt: QD::ONE.sub(tau).ln(),
            log_g: g_amp.ln(),
            log_gm1: g_amp.sub(QD::ONE).ln(),
        }
    }

    fn new_from_p(p: QD, k_max: usize, d_cut: usize) -> Self {
        let eta = QD::ONE.sub(p.mul_f64(4.0).div(QD::from_f64(3.0)));
        Self::new_from_eta(eta, k_max, d_cut)
    }

    #[inline(always)]
    fn log_comb(&self, n: usize, k: usize) -> QD {
        self.log_fact[n].sub(self.log_fact[k]).sub(self.log_fact[n - k])
    }

    fn kernel_slice(&self, delta: usize, n2_cols: &[usize]) -> Vec<QD> {
        // Active-band cutoff at exp(-170) ~ 1.5e-74 (10 orders below QD eps ~1e-64!)
        let m_len = self.d_cut + 1 - delta;
        let n_cols = n2_cols.len();
        if m_len == 0 || n_cols == 0 { return vec![]; }
        let u_max = *n2_cols.iter().max().unwrap();
        let u_len = u_max + 1;
        let cutoff_log = -170.0f64;

        let mut l_cols: Vec<Vec<QD>> = Vec::with_capacity(n_cols);
        let mut l_lo = vec![u_len; n_cols];
        let mut l_hi = vec![0usize; n_cols];
        for (j, &n2) in n2_cols.iter().enumerate() {
            let mut col = vec![QD::ZERO; n2 + 1];
            let mut lo = n2 + 1;
            let mut hi = 0usize;
            for u2 in 0..=n2 {
                let l_idx = n2 - u2;
                let lc = self.log_comb(n2 + delta, l_idx).add(self.log_comb(n2, l_idx)).mul_f64(0.5);
                let term = lc
                    .add(self.log_tau.mul_f64((u2 as f64) + 0.5 * (delta as f64)))
                    .add(self.log_omt.mul_f64(l_idx as f64));
                if term.x[0] > cutoff_log {
                    col[u2] = term.exp();
                    if u2 < lo { lo = u2; }
                    if u2 > hi { hi = u2; }
                }
            }
            l_lo[j] = lo; l_hi[j] = hi;
            l_cols.push(col);
        }

        let mut out = vec![QD::ZERO; m_len * n_cols];
        let mut a_row = vec![QD::ZERO; u_len];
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
                if term.x[0] > cutoff_log {
                    a_row[u2] = term.exp();
                    if u2 < a_lo { a_lo = u2; }
                    if u2 > a_hi { a_hi = u2; }
                } else {
                    a_row[u2] = QD::ZERO;
                }
            }
            if a_lo > a_hi { continue; }
            let row_off = m2 * n_cols;
            for j in 0..n_cols {
                if l_lo[j] > l_hi[j] { continue; }
                let u_start = a_lo.max(l_lo[j]);
                let u_end = a_hi.min(l_hi[j]);
                if u_start <= u_end {
                    let l_col = &l_cols[j];
                    let mut acc = QD::ZERO;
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
    ker: Vec<QD>,
    m_len: usize,
    s_maps: Vec<SynMap>,
}

struct CombModelQD {
    m_mod: usize,
    res: [usize; 2],
    in_idx: [Vec<usize>; 2],
    out_idx: Vec<Vec<usize>>,
    tables: [Vec<DiagEntry>; 3],
}

impl CombModelQD {
    fn new(ch: &ChannelQD, m_mod: usize, res: [usize; 2], s0_idx: Vec<usize>, s1_idx: Vec<usize>) -> Self {
        let in_idx = [s0_idx, s1_idx];
        let mut out_idx = Vec::with_capacity(m_mod);
        for q in 0..m_mod {
            let mut v = Vec::new();
            let mut m = q;
            while m <= ch.d_cut { v.push(m); m += m_mod; }
            out_idx.push(v);
        }
        let pairs = [(0usize, 0usize), (0, 1), (1, 1)];
        let mut tables_vec: Vec<Vec<DiagEntry>> = Vec::with_capacity(3);
        for &(r, c) in &pairs {
            let mut entries = Vec::new();
            let res_diff = (m_mod + res[r] - res[c]) % m_mod;
            let max_d = ch.k_max.min(ch.d_cut);
            let mut d = res_diff;
            while d <= max_d {
                let mut a_idx = Vec::new();
                let mut b_idx = Vec::new();
                let mut n2_vals = Vec::new();
                for (b, &n2) in in_idx[c].iter().enumerate() {
                    let target = n2 + d;
                    if let Ok(a) = in_idx[r].binary_search(&target) {
                        a_idx.push(a); b_idx.push(b); n2_vals.push(n2);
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
            if r != c {
                let mut dp = (m_mod - res_diff) % m_mod;
                if dp == 0 { dp = m_mod; }
                while dp <= max_d {
                    let mut a_idx = Vec::new();
                    let mut b_idx = Vec::new();
                    let mut n1_vals = Vec::new();
                    for (a, &n1) in in_idx[r].iter().enumerate() {
                        let target = n1 + dp;
                        if let Ok(b) = in_idx[c].binary_search(&target) {
                            a_idx.push(a); b_idx.push(b); n1_vals.push(n1);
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
        CombModelQD { m_mod, res, in_idx, out_idx, tables: [t0, t1, t2] }
    }

    fn eval_and_grad(&self, w0: QD, c0_raw: &[QD], c1_raw: &[QD], need_grad: bool) -> (QD, QD, QD, QD, Vec<QD>, Vec<QD>) {
        let inv_ln2 = qd_consts().inv_ln2;
        let w = [w0, QD::ONE.sub(w0)];
        let sw = [w[0].sqrt(), w[1].sqrt()];

        let norm0 = c0_raw.iter().fold(QD::ZERO, |acc, &x| acc.add(x.mul(x))).sqrt();
        let norm1 = c1_raw.iter().fold(QD::ZERO, |acc, &x| acc.add(x.mul(x))).sqrt();
        let c0: Vec<QD> = c0_raw.iter().map(|&x| x.div(norm0)).collect();
        let c1: Vec<QD> = c1_raw.iter().map(|&x| x.div(norm1)).collect();
        let cs = [&c0, &c1];

        let m = self.m_mod;
        let mut blk00 = Vec::with_capacity(m);
        let mut blk01 = Vec::with_capacity(m);
        let mut blk11 = Vec::with_capacity(m);
        for s in 0..m {
            let d0 = self.out_idx[(s + self.res[0]) % m].len();
            let d1 = self.out_idx[(s + self.res[1]) % m].len();
            blk00.push(vec![QD::ZERO; d0 * d0]);
            blk01.push(vec![QD::ZERO; d0 * d1]);
            blk11.push(vec![QD::ZERO; d1 * d1]);
        }

        let mut tr_ret = [QD::ZERO; 3];
        let pairs = [(0usize, 0usize), (0, 1), (1, 1)];
        for pid in 0..3 {
            let (r, c) = pairs[pid];
            let pref = sw[r].mul(sw[c]);
            for entry in &self.tables[pid] {
                let klen = entry.a_idx.len();
                let mut v = Vec::with_capacity(klen);
                for j in 0..klen {
                    v.push(cs[r][entry.a_idx[j]].mul(cs[c][entry.b_idx[j]]));
                }
                let mut out_d = vec![QD::ZERO; entry.m_len];
                for m_i in 0..entry.m_len {
                    let mut acc = QD::ZERO;
                    let row_off = m_i * klen;
                    for j in 0..klen {
                        let k = entry.ker[row_off + j];
                        if !k.is_zero() {
                            acc = acc.add(k.mul(v[j]));
                        }
                    }
                    out_d[m_i] = pref.mul(acc);
                }
                if entry.sgn == 1 && entry.delta == 0 {
                    let mut tr = QD::ZERO;
                    for &val in &out_d { tr = tr.add(val); }
                    tr_ret[pid] = tr;
                }
                for sm in &entry.s_maps {
                    let s = sm.s;
                    let cols = self.out_idx[(s + self.res[c]) % m].len();
                    let target = match pid { 0 => &mut blk00[s], 1 => &mut blk01[s], _ => &mut blk11[s] };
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

        let er0 = w[0].sub(tr_ret[0]);
        let er1 = w[1].sub(tr_ret[2]);

        let ent_and_grad_mat = |dim: usize, mat: &[QD], want_g: bool| -> (QD, Vec<QD>) {
            let (ev, u) = eigh_qd(dim, mat);
            let mut s_val = QD::ZERO;
            let mut gev = vec![QD::ZERO; dim];
            let thr = QD::from_f64(1e-300);
            for i in 0..dim {
                if ev[i].gt(thr) {
                    let l2 = ev[i].log2();
                    s_val = s_val.sub(ev[i].mul(l2));
                    if want_g {
                        gev[i] = l2.neg().sub(inv_ln2);
                    }
                }
            }
            if !want_g { return (s_val, vec![]); }
            let mut gmat = vec![QD::ZERO; dim * dim];
            for i in 0..dim {
                for j in i..dim {
                    let mut acc = QD::ZERO;
                    for k in 0..dim {
                        acc = acc.add(u[i * dim + k].mul(gev[k]).mul(u[j * dim + k]));
                    }
                    gmat[i * dim + j] = acc;
                    gmat[j * dim + i] = acc;
                }
            }
            (s_val, gmat)
        };

        let mut sb = QD::ZERO;
        let mut g_blk00: Vec<Vec<QD>> = (0..m).map(|s| vec![QD::ZERO; blk00[s].len()]).collect();
        let mut g_blk01: Vec<Vec<QD>> = (0..m).map(|s| vec![QD::ZERO; blk01[s].len()]).collect();
        let mut g_blk11: Vec<Vec<QD>> = (0..m).map(|s| vec![QD::ZERO; blk11[s].len()]).collect();

        for q in 0..m {
            let dim_q = self.out_idx[q].len();
            let s0 = (m + q - self.res[0]) % m;
            let s1 = (m + q - self.res[1]) % m;
            let mut bq = vec![QD::ZERO; dim_q * dim_q];
            for k in 0..(dim_q * dim_q) { bq[k] = blk00[s0][k].add(blk11[s1][k]); }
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
        let mut g_er = [QD::ZERO; 2];
        let thr_er = QD::from_f64(1e-300);
        if flag_tot.gt(thr_er) {
            let l2 = flag_tot.log2();
            sb = sb.sub(flag_tot.mul(l2));
            if need_grad {
                let gf = l2.neg().sub(inv_ln2);
                g_er[0] = g_er[0].add(gf);
                g_er[1] = g_er[1].add(gf);
            }
        }

        let mut srb = QD::ZERO;
        for s in 0..m {
            let d0 = self.out_idx[(s + self.res[0]) % m].len();
            let d1 = self.out_idx[(s + self.res[1]) % m].len();
            let dim = d0 + d1;
            let mut ms = vec![QD::ZERO; dim * dim];
            for i in 0..d0 {
                for j in 0..d0 { ms[i * dim + j] = blk00[s][i * d0 + j]; }
                for j in 0..d1 {
                    let v = blk01[s][i * d1 + j];
                    ms[i * dim + (d0 + j)] = v;
                    ms[(d0 + j) * dim + i] = v;
                }
            }
            for i in 0..d1 {
                for j in 0..d1 { ms[(d0 + i) * dim + (d0 + j)] = blk11[s][i * d1 + j]; }
            }
            let (ss, gs) = ent_and_grad_mat(dim, &ms, need_grad);
            srb = srb.add(ss);
            if need_grad {
                for i in 0..d0 {
                    for j in 0..d0 { g_blk00[s][i * d0 + j] = g_blk00[s][i * d0 + j].sub(gs[i * dim + j]); }
                    for j in 0..d1 {
                        let gij = gs[i * dim + (d0 + j)].add(gs[(d0 + j) * dim + i]);
                        g_blk01[s][i * d1 + j] = g_blk01[s][i * d1 + j].sub(gij);
                    }
                }
                for i in 0..d1 {
                    for j in 0..d1 { g_blk11[s][i * d1 + j] = g_blk11[s][i * d1 + j].sub(gs[(d0 + i) * dim + (d0 + j)]); }
                }
            }
        }
        for r in 0..2 {
            let er_r = if r == 0 { er0 } else { er1 };
            if er_r.gt(thr_er) {
                let l2 = er_r.log2();
                srb = srb.sub(er_r.mul(l2));
                if need_grad { g_er[r] = g_er[r].sub(l2.neg().sub(inv_ln2)); }
            }
        }

        let ic = sb.sub(srb);
        if !need_grad { return (ic, sb, srb, QD::ZERO, vec![], vec![]); }

        let mut g_w = [g_er[0], g_er[1]];
        let mut g_c = [vec![QD::ZERO; c0.len()], vec![QD::ZERO; c1.len()]];
        for pid in 0..3 {
            let (r, c) = pairs[pid];
            let pref = sw[r].mul(sw[c]);
            let g_syn = match pid { 0 => &g_blk00, 1 => &g_blk01, _ => &g_blk11 };
            let ge = if r == c { g_er[r] } else { QD::ZERO };
            for entry in &self.tables[pid] {
                let klen = entry.a_idx.len();
                let mut v = Vec::with_capacity(klen);
                for j in 0..klen { v.push(cs[r][entry.a_idx[j]].mul(cs[c][entry.b_idx[j]])); }
                let mut g_out = vec![QD::ZERO; entry.m_len];
                if entry.sgn == 1 && entry.delta == 0 {
                    for m_i in 0..entry.m_len { g_out[m_i] = ge.neg(); }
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
                let mut g_pref = QD::ZERO;
                let mut g_v = vec![QD::ZERO; klen];
                for m_i in 0..entry.m_len {
                    let go = g_out[m_i];
                    if go.is_zero() { continue; }
                    let row_off = m_i * klen;
                    let mut out_u = QD::ZERO;
                    for j in 0..klen {
                        let kij = entry.ker[row_off + j];
                        if !kij.is_zero() {
                            out_u = out_u.add(kij.mul(v[j]));
                            g_v[j] = g_v[j].add(kij.mul(go));
                        }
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

        let gw0 = g_w[0].sub(g_w[1]);
        let mut dot0 = QD::ZERO;
        for i in 0..c0.len() { dot0 = dot0.add(g_c[0][i].mul(c0[i])); }
        let mut dot1 = QD::ZERO;
        for i in 0..c1.len() { dot1 = dot1.add(g_c[1][i].mul(c1[i])); }
        let gr0: Vec<QD> = (0..c0.len()).map(|i| g_c[0][i].sub(dot0.mul(c0[i])).div(norm0)).collect();
        let gr1: Vec<QD> = (0..c1.len()).map(|i| g_c[1][i].sub(dot1.mul(c1[i])).div(norm1)).collect();

        (ic, sb, srb, gw0, gr0, gr1)
    }
}

fn mean_n(idx: &[usize], c: &[QD]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&n, &a) in idx.iter().zip(c.iter()) {
        let p = a.to_f64() * a.to_f64();
        num += (n as f64) * p;
        den += p;
    }
    num / den
}

fn build_comb_indices(m_mod: usize, res: usize, k_max: usize) -> Vec<usize> {
    let mut v = Vec::new();
    let mut n = res;
    while n <= k_max { v.push(n); n += m_mod; }
    v
}

// ======================== 19-Param Shared-Envelope Chebyshev Optimizers in QD ========================
// Uses 10 Chebyshev log-envelope modes + 4 polynomial Airy modes + 4 vacuum-edge tweaks + logit(w0) = 19 params!

const N_CHEB_LOG: usize = 10;
const N_CHEB_POLY: usize = 4;
const N_VAC_TWEAK: usize = 4;
const ENV_DIM: usize = 1 + N_CHEB_LOG + N_CHEB_POLY + N_VAC_TWEAK; // 19 params

fn cheb_basis_qd(s: f64, max_k: usize) -> Vec<QD> {
    let mut t = vec![QD::ZERO; max_k + 1];
    let sd = QD::from_f64(s);
    t[0] = QD::ONE;
    if max_k >= 1 { t[1] = sd; }
    for k in 2..=max_k {
        t[k] = sd.mul_f64(2.0).mul(t[k - 1]).sub(t[k - 2]);
    }
    t
}

fn eval_envelope_qd(
    pvec: &[QD],
    s0: &[usize],
    s1: &[usize],
    nbar_ref: f64,
    sig_ref: f64,
    t0: &[Vec<QD>],
    t1: &[Vec<QD>],
) -> (QD, Vec<QD>, Vec<QD>, Vec<QD>, Vec<QD>) {
    let lg = pvec[0];
    let lg_c = if lg.x[0] < -2.2 { QD::from_f64(-2.2) } else if lg.x[0] > 2.2 { QD::from_f64(2.2) } else { lg };
    let w0 = QD::ONE.div(QD::ONE.add(lg_c.neg().exp()));

    let build_one = |idx: &[usize], ts: &[Vec<QD>], v_off: usize| -> (Vec<QD>, Vec<QD>) {
        let len = idx.len();
        let mut c = Vec::with_capacity(len);
        let mut ex = Vec::with_capacity(len);
        let mut log_vals = Vec::with_capacity(len);
        let mut max_lv = -1e300f64;
        for (i, &n) in idx.iter().enumerate() {
            let u = ((n as f64) - nbar_ref) / sig_ref;
            let mut lv = QD::from_f64(-0.25 * u * u);
            for k in 1..=N_CHEB_LOG { lv = lv.add(pvec[k].mul(ts[i][k])); }
            if i == 0 { lv = lv.add(pvec[1 + N_CHEB_LOG + N_CHEB_POLY + v_off]); }
            else if i == 1 { lv = lv.add(pvec[1 + N_CHEB_LOG + N_CHEB_POLY + v_off + 1]); }
            if lv.x[0] > max_lv { max_lv = lv.x[0]; }
            log_vals.push(lv);
        }
        let shift = QD::from_f64(max_lv);
        for i in 0..len {
            let e_val = log_vals[i].sub(shift).exp();
            let mut p_val = QD::ONE;
            for j in 1..=N_CHEB_POLY {
                p_val = p_val.add(pvec[1 + N_CHEB_LOG + j - 1].mul(ts[i][j]));
            }
            ex.push(e_val);
            c.push(e_val.mul(p_val));
        }
        (c, ex)
    };
    let (c0, exp0) = build_one(s0, t0, 0);
    let (c1, exp1) = build_one(s1, t1, 2);
    (w0, c0, c1, exp0, exp1)
}

fn qd_dot(a: &[QD], b: &[QD]) -> QD {
    let mut acc = QD::ZERO;
    for i in 0..a.len() { acc = acc.add(a[i].mul(b[i])); }
    acc
}

fn find_threshold_qd(
    s0: &[usize], s1: &[usize], w0: QD, c0: &[QD], c1: &[QD],
    k_max: usize, d_cut: usize, p_lo_init: f64, p_hi_init: f64,
) -> f64 {
    let eval_p = |p_val: f64| -> f64 {
        let ch = ChannelQD::new_from_p(QD::from_f64(p_val), k_max, d_cut);
        let mod_ = CombModelQD::new(&ch, 3, [0, 1], s0.to_vec(), s1.to_vec());
        mod_.eval_and_grad(w0, c0, c1, false).0.to_f64()
    };
    let mut lo = p_lo_init;
    let mut hi = p_hi_init;
    let mut f_lo = eval_p(lo);
    if f_lo <= 0.0 {
        let mut step = 0.002;
        while lo > 0.184 && f_lo <= 0.0 {
            hi = lo;
            lo = (lo - step).max(0.184);
            f_lo = eval_p(lo);
            step *= 1.6;
        }
        if f_lo <= 0.0 { return lo; }
    }
    let mut f_hi = eval_p(hi);
    if f_hi > 0.0 {
        let mut step = 0.002;
        while hi < 0.219 && f_hi > 0.0 {
            lo = hi; f_lo = f_hi;
            hi = (hi + step).min(0.219);
            f_hi = eval_p(hi);
            step *= 1.6;
        }
        if f_hi > 0.0 { return hi; }
    }
    for it in 0..14 {
        if hi - lo < 1.0e-7 { break; }
        let mid = if it % 2 == 0 && f_lo > 0.0 && f_hi < 0.0 {
            let frac = (f_lo / (f_lo - f_hi)).clamp(0.15, 0.85);
            lo + frac * (hi - lo)
        } else {
            0.5 * (lo + hi)
        };
        let fm = eval_p(mid);
        if fm > 0.0 { lo = mid; f_lo = fm; } else { hi = mid; f_hi = fm; }
    }
    0.5 * (lo + hi)
}

fn lbfgs_threshold_env_qd(
    model_hi: &CombModelQD,
    model_lo: &CombModelQD,
    dp: f64,
    mut pvec: Vec<QD>,
    nbar_ref: f64,
    sig_ref: f64,
    k_scale: f64,
    max_iter: usize,
    nbar_target: Option<f64>,
    tether_nbar: f64,
    verbose: bool,
) -> (QD, Vec<QD>, QD, Vec<QD>, Vec<QD>) {
    let l0 = model_hi.in_idx[0].len();
    let l1 = model_hi.in_idx[1].len();
    let t0: Vec<Vec<QD>> = model_hi.in_idx[0].iter().map(|&n| cheb_basis_qd(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
    let t1: Vec<Vec<QD>> = model_hi.in_idx[1].iter().map(|&n| cheb_basis_qd(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
    let dp_qd = QD::from_f64(dp);

    let eval_obj = |pv: &[QD]| -> (QD, QD, Vec<QD>) {
        let (w0, c0, c1, exp0, exp1) = eval_envelope_qd(pv, &model_hi.in_idx[0], &model_hi.in_idx[1], nbar_ref, sig_ref, &t0, &t1);
        let (i_hi, _, _, gw_hi, gr0_hi, gr1_hi) = model_hi.eval_and_grad(w0, &c0, &c1, true);
        let (i_lo, _, _, gw_lo, gr0_lo, gr1_lo) = model_lo.eval_and_grad(w0, &c0, &c1, true);
        let denom = i_lo.sub(i_hi);
        if denom.x[0] <= 1e-250 {
            return (QD::from_f64(1e3), QD::from_f64(-1e3), vec![QD::ZERO; ENV_DIM]);
        }
        let p_proxy = dp_qd.mul(i_hi).div(denom);
        let mut loss = p_proxy.neg();
        let inv_d2 = dp_qd.div(denom.mul(denom));
        let coef_hi = i_lo.mul(inv_d2).neg();
        let coef_lo = i_hi.mul(inv_d2);

        let gw_tot = coef_hi.mul(gw_hi).add(coef_lo.mul(gw_lo));
        let mut gr0: Vec<QD> = (0..l0).map(|i| coef_hi.mul(gr0_hi[i]).add(coef_lo.mul(gr0_lo[i]))).collect();
        let mut gr1: Vec<QD> = (0..l1).map(|i| coef_hi.mul(gr1_hi[i]).add(coef_lo.mul(gr1_lo[i]))).collect();

        if let Some(nt) = nbar_target {
            if tether_nbar > 0.0 {
                let n0_sq = c0.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z)));
                let n1_sq = c1.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z)));
                let mut nb0 = QD::ZERO;
                for i in 0..l0 { nb0 = nb0.add(QD::from_f64(model_hi.in_idx[0][i] as f64).mul(c0[i]).mul(c0[i])); }
                nb0 = nb0.div(n0_sq);
                let mut nb1 = QD::ZERO;
                for i in 0..l1 { nb1 = nb1.add(QD::from_f64(model_hi.in_idx[1][i] as f64).mul(c1[i]).mul(c1[i])); }
                nb1 = nb1.div(n1_sq);
                let d_avg = nb0.add(nb1).mul_f64(0.5).sub(QD::from_f64(nt));
                let lam = QD::from_f64(tether_nbar);
                loss = loss.add(lam.mul(d_avg).mul(d_avg));
                let fac0 = lam.mul_f64(2.0).mul(d_avg).div(n0_sq);
                for i in 0..l0 { gr0[i] = gr0[i].add(fac0.mul(QD::from_f64(model_hi.in_idx[0][i] as f64).sub(nb0)).mul(c0[i])); }
                let fac1 = lam.mul_f64(2.0).mul(d_avg).div(n1_sq);
                for i in 0..l1 { gr1[i] = gr1[i].add(fac1.mul(QD::from_f64(model_hi.in_idx[1][i] as f64).sub(nb1)).mul(c1[i])); }
            }
        }

        let mut g = vec![QD::ZERO; ENV_DIM];
        g[0] = gw_tot.mul(w0).mul(QD::ONE.sub(w0));
        if pv[0].x[0] > 2.0 {
            let ex = pv[0].sub(QD::from_f64(2.0));
            let wall = QD::from_f64(1e-2);
            loss = loss.add(wall.mul(ex).mul(ex));
            g[0] = g[0].add(wall.mul_f64(2.0).mul(ex));
        } else if pv[0].x[0] < -2.0 {
            let ex = pv[0].add(QD::from_f64(2.0));
            let wall = QD::from_f64(1e-2);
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

    let (mut f, mut best_proxy, mut g) = eval_obj(&pvec);
    let mut best_f = f;
    let mut best_p = pvec.clone();
    let is_tethered = nbar_target.is_some() && tether_nbar > 0.0;
    let m_hist = 45usize;
    let mut s_hist: Vec<Vec<QD>> = Vec::new();
    let mut y_hist: Vec<Vec<QD>> = Vec::new();
    let mut rho_hist: Vec<QD> = Vec::new();

    for it in 0..max_iter {
        let gnorm = qd_dot(&g, &g).sqrt();
        if verbose && (it % 10 == 0 || it + 1 == max_iter) {
            let (wv, c0v, c1v, _, _) = eval_envelope_qd(&pvec, &model_hi.in_idx[0], &model_hi.in_idx[1], nbar_ref, sig_ref, &t0, &t1);
            println!(
                "    [QD-PTH] it={:3} d_pth={:+.7} |g|={} w0={:.5} nb=({:.2},{:.2})",
                it, best_proxy.to_f64(), gnorm.format_sci(3), wv.to_f64(),
                mean_n(&model_hi.in_idx[0], &c0v), mean_n(&model_hi.in_idx[1], &c1v)
            );
        }
        if gnorm.x[0] < 1e-14 { break; }
        let mut q = g.clone();
        let k_len = s_hist.len();
        let mut alphas = vec![QD::ZERO; k_len];
        for i in (0..k_len).rev() {
            let a = rho_hist[i].mul(qd_dot(&s_hist[i], &q));
            alphas[i] = a;
            for j in 0..ENV_DIM { q[j] = q[j].sub(a.mul(y_hist[i][j])); }
        }
        let gamma = if k_len > 0 {
            let sy = qd_dot(&s_hist[k_len - 1], &y_hist[k_len - 1]);
            let yy = qd_dot(&y_hist[k_len - 1], &y_hist[k_len - 1]);
            if yy.x[0] > 1e-260 { sy.div(yy) } else { QD::from_f64(0.05).div(gnorm) }
        } else {
            QD::from_f64(0.05).div(gnorm)
        };
        let mut r: Vec<QD> = q.iter().map(|&v| v.mul(gamma)).collect();
        for i in 0..k_len {
            let beta = rho_hist[i].mul(qd_dot(&y_hist[i], &r));
            let diff = alphas[i].sub(beta);
            for j in 0..ENV_DIM { r[j] = r[j].add(s_hist[i][j].mul(diff)); }
        }
        let mut dir: Vec<QD> = r.iter().map(|&v| v.neg()).collect();
        let mut dg = qd_dot(&dir, &g);
        if dg.x[0] >= 0.0 {
            s_hist.clear(); y_hist.clear(); rho_hist.clear();
            let sc = QD::from_f64(0.05).div(gnorm);
            dir = g.iter().map(|&v| v.mul(sc).neg()).collect();
            dg = qd_dot(&dir, &g);
        }
        let dnorm = qd_dot(&dir, &dir).sqrt();
        if dnorm.x[0] > 0.8 {
            let sc = QD::from_f64(0.8).div(dnorm);
            for v in &mut dir { *v = v.mul(sc); }
            dg = dg.mul(sc);
        }
        let mut step = QD::ONE;
        let c1_armijo = QD::from_f64(1e-4);
        let mut accepted = false;
        let mut p_new = vec![QD::ZERO; ENV_DIM];
        let mut f_new = f;
        let mut px_new = best_proxy;
        let mut g_new = g.clone();
        for _ls in 0..20 {
            for j in 0..ENV_DIM { p_new[j] = pvec[j].add(step.mul(dir[j])); }
            let (fn_, pxn, gn) = eval_obj(&p_new);
            if fn_.lt(f.add(c1_armijo.mul(step).mul(dg))) {
                f_new = fn_; px_new = pxn; g_new = gn;
                accepted = true;
                break;
            }
            step = step.mul_f64(0.35);
        }
        if !accepted {
            if !s_hist.is_empty() { s_hist.clear(); y_hist.clear(); rho_hist.clear(); continue; }
            break;
        }
        let s_vec: Vec<QD> = (0..ENV_DIM).map(|j| p_new[j].sub(pvec[j])).collect();
        let y_vec: Vec<QD> = (0..ENV_DIM).map(|j| g_new[j].sub(g[j])).collect();
        let sy = qd_dot(&s_vec, &y_vec);
        let sn = qd_dot(&s_vec, &s_vec).sqrt();
        let yn = qd_dot(&y_vec, &y_vec).sqrt();
        if sy.gt(sn.mul(yn).mul_f64(1e-20)) && sy.x[0] > 0.0 {
            if s_hist.len() == m_hist { s_hist.remove(0); y_hist.remove(0); rho_hist.remove(0); }
            rho_hist.push(QD::ONE.div(sy));
            s_hist.push(s_vec); y_hist.push(y_vec);
        }
        pvec = p_new; f = f_new; g = g_new;
        if is_tethered {
            if f_new.lt(best_f) { best_f = f_new; best_proxy = px_new; best_p = pvec.clone(); }
        } else if px_new.gt(best_proxy) {
            best_proxy = px_new; best_f = f_new; best_p = pvec.clone();
        }
    }

    let (w0, mut c0, mut c1, _, _) = eval_envelope_qd(&best_p, &model_hi.in_idx[0], &model_hi.in_idx[1], nbar_ref, sig_ref, &t0, &t1);
    let n0 = c0.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    let n1 = c1.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    for v in &mut c0 { *v = v.div(n0); }
    for v in &mut c1 { *v = v.div(n1); }
    (best_proxy, best_p, w0, c0, c1)
}

fn lbfgs_max_ic_env_qd(
    model: &CombModelQD,
    mut pvec: Vec<QD>,
    nbar_ref: f64,
    sig_ref: f64,
    k_scale: f64,
    max_iter: usize,
    verbose: bool,
) -> (QD, Vec<QD>, QD, Vec<QD>, Vec<QD>) {
    // Directly maximizes I_c(p_target; psi) over the 19-param shared Chebyshev envelope (untethered!)
    // Finds the EXACT optimal nbar AND vacuum tail c0[0] that maximizes I_c at fixed p_target!
    let l0 = model.in_idx[0].len();
    let l1 = model.in_idx[1].len();
    let t0: Vec<Vec<QD>> = model.in_idx[0].iter().map(|&n| cheb_basis_qd(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
    let t1: Vec<Vec<QD>> = model.in_idx[1].iter().map(|&n| cheb_basis_qd(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();

    let eval_obj = |pv: &[QD]| -> (QD, QD, Vec<QD>) {
        let (w0, c0, c1, exp0, exp1) = eval_envelope_qd(pv, &model.in_idx[0], &model.in_idx[1], nbar_ref, sig_ref, &t0, &t1);
        let (ic, _, _, gw0, gr0, gr1) = model.eval_and_grad(w0, &c0, &c1, true);
        let mut loss = ic.neg();
        let mut g = vec![QD::ZERO; ENV_DIM];
        g[0] = gw0.mul(w0).mul(QD::ONE.sub(w0)).neg();
        if pv[0].x[0] > 2.0 {
            let ex = pv[0].sub(QD::from_f64(2.0));
            let wall = QD::from_f64(1e-18);
            loss = loss.add(wall.mul(ex).mul(ex));
            g[0] = g[0].add(wall.mul_f64(2.0).mul(ex));
        } else if pv[0].x[0] < -2.0 {
            let ex = pv[0].add(QD::from_f64(2.0));
            let wall = QD::from_f64(1e-18);
            loss = loss.add(wall.mul(ex).mul(ex));
            g[0] = g[0].add(wall.mul_f64(2.0).mul(ex));
        }
        for i in 0..l0 {
            let gc = gr0[i].neg().mul(c0[i]);
            let ge = gr0[i].neg().mul(exp0[i]);
            for k in 1..=N_CHEB_LOG { g[k] = g[k].add(gc.mul(t0[i][k])); }
            for j in 1..=N_CHEB_POLY { g[1 + N_CHEB_LOG + j - 1] = g[1 + N_CHEB_LOG + j - 1].add(ge.mul(t0[i][j])); }
            if i == 0 { g[1 + N_CHEB_LOG + N_CHEB_POLY] = g[1 + N_CHEB_LOG + N_CHEB_POLY].add(gc); }
            else if i == 1 { g[1 + N_CHEB_LOG + N_CHEB_POLY + 1] = g[1 + N_CHEB_LOG + N_CHEB_POLY + 1].add(gc); }
        }
        for i in 0..l1 {
            let gc = gr1[i].neg().mul(c1[i]);
            let ge = gr1[i].neg().mul(exp1[i]);
            for k in 1..=N_CHEB_LOG { g[k] = g[k].add(gc.mul(t1[i][k])); }
            for j in 1..=N_CHEB_POLY { g[1 + N_CHEB_LOG + j - 1] = g[1 + N_CHEB_LOG + j - 1].add(ge.mul(t1[i][j])); }
            if i == 0 { g[1 + N_CHEB_LOG + N_CHEB_POLY + 2] = g[1 + N_CHEB_LOG + N_CHEB_POLY + 2].add(gc); }
            else if i == 1 { g[1 + N_CHEB_LOG + N_CHEB_POLY + 3] = g[1 + N_CHEB_LOG + N_CHEB_POLY + 3].add(gc); }
        }
        (loss, ic, g)
    };

    let (mut f, mut best_ic, mut g) = eval_obj(&pvec);
    let mut best_p = pvec.clone();
    let m_hist = 45usize;
    let mut s_hist: Vec<Vec<QD>> = Vec::new();
    let mut y_hist: Vec<Vec<QD>> = Vec::new();
    let mut rho_hist: Vec<QD> = Vec::new();

    for it in 0..max_iter {
        let gnorm = qd_dot(&g, &g).sqrt();
        if verbose && (it % 10 == 0 || it + 1 == max_iter) {
            let (wv, c0v, c1v, _, _) = eval_envelope_qd(&pvec, &model.in_idx[0], &model.in_idx[1], nbar_ref, sig_ref, &t0, &t1);
            let n0 = c0v.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
            println!(
                "    [QD-MAXIC] it={:3} Ic={} |g|={} w0={:.5} nb=({:.2},{:.2}) c0[0]={}",
                it, best_ic.format_sci(5), gnorm.format_sci(3), wv.to_f64(),
                mean_n(&model.in_idx[0], &c0v), mean_n(&model.in_idx[1], &c1v), c0v[0].div(n0).format_sci(2)
            );
        }
        if gnorm.x[0] < 1e-180 { break; }
        let mut q = g.clone();
        let k_len = s_hist.len();
        let mut alphas = vec![QD::ZERO; k_len];
        for i in (0..k_len).rev() {
            let a = rho_hist[i].mul(qd_dot(&s_hist[i], &q));
            alphas[i] = a;
            for j in 0..ENV_DIM { q[j] = q[j].sub(a.mul(y_hist[i][j])); }
        }
        let gamma = if k_len > 0 {
            let sy = qd_dot(&s_hist[k_len - 1], &y_hist[k_len - 1]);
            let yy = qd_dot(&y_hist[k_len - 1], &y_hist[k_len - 1]);
            if yy.x[0] > 1e-260 { sy.div(yy) } else { QD::from_f64(0.05).div(gnorm) }
        } else {
            QD::from_f64(0.05).div(gnorm)
        };
        let mut r: Vec<QD> = q.iter().map(|&v| v.mul(gamma)).collect();
        for i in 0..k_len {
            let beta = rho_hist[i].mul(qd_dot(&y_hist[i], &r));
            let diff = alphas[i].sub(beta);
            for j in 0..ENV_DIM { r[j] = r[j].add(s_hist[i][j].mul(diff)); }
        }
        let mut dir: Vec<QD> = r.iter().map(|&v| v.neg()).collect();
        let mut dg = qd_dot(&dir, &g);
        if dg.x[0] >= 0.0 {
            s_hist.clear(); y_hist.clear(); rho_hist.clear();
            let sc = QD::from_f64(0.05).div(gnorm);
            dir = g.iter().map(|&v| v.mul(sc).neg()).collect();
            dg = qd_dot(&dir, &g);
        }
        let dnorm = qd_dot(&dir, &dir).sqrt();
        if dnorm.x[0] > 0.6 {
            let sc = QD::from_f64(0.6).div(dnorm);
            for v in &mut dir { *v = v.mul(sc); }
            dg = dg.mul(sc);
        }
        let mut step = QD::ONE;
        let c1_armijo = QD::from_f64(1e-4);
        let mut accepted = false;
        let mut p_new = vec![QD::ZERO; ENV_DIM];
        let mut f_new = f;
        let mut ic_new = best_ic;
        let mut g_new = g.clone();
        for _ls in 0..22 {
            for j in 0..ENV_DIM { p_new[j] = pvec[j].add(step.mul(dir[j])); }
            let (fn_, icn, gn) = eval_obj(&p_new);
            if fn_.lt(f.add(c1_armijo.mul(step).mul(dg))) {
                f_new = fn_; ic_new = icn; g_new = gn;
                accepted = true;
                break;
            }
            step = step.mul_f64(0.35);
        }
        if !accepted {
            if !s_hist.is_empty() { s_hist.clear(); y_hist.clear(); rho_hist.clear(); continue; }
            break;
        }
        let s_vec: Vec<QD> = (0..ENV_DIM).map(|j| p_new[j].sub(pvec[j])).collect();
        let y_vec: Vec<QD> = (0..ENV_DIM).map(|j| g_new[j].sub(g[j])).collect();
        let sy = qd_dot(&s_vec, &y_vec);
        let sn = qd_dot(&s_vec, &s_vec).sqrt();
        let yn = qd_dot(&y_vec, &y_vec).sqrt();
        if sy.gt(sn.mul(yn).mul_f64(1e-20)) && sy.x[0] > 0.0 {
            if s_hist.len() == m_hist { s_hist.remove(0); y_hist.remove(0); rho_hist.remove(0); }
            rho_hist.push(QD::ONE.div(sy));
            s_hist.push(s_vec); y_hist.push(y_vec);
        }
        pvec = p_new; f = f_new; g = g_new;
        if ic_new.gt(best_ic) { best_ic = ic_new; best_p = pvec.clone(); }
    }

    let (w0, mut c0, mut c1, _, _) = eval_envelope_qd(&best_p, &model.in_idx[0], &model.in_idx[1], nbar_ref, sig_ref, &t0, &t1);
    let n0 = c0.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    let n1 = c1.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    for v in &mut c0 { *v = v.div(n0); }
    for v in &mut c1 { *v = v.div(n1); }
    (best_ic, best_p, w0, c0, c1)
}

fn lbfgs_max_ic_free_qd(
    model: &CombModelQD,
    mut w0: QD,
    mut c0: Vec<QD>,
    mut c1: Vec<QD>,
    max_iter: usize,
    verbose: bool,
) -> (QD, QD, Vec<QD>, Vec<QD>) {
    // Full free-amplitude 64-digit QD-BFGS maximizing I_c(p_target) directly!
    let l0 = c0.len();
    let l1 = c1.len();
    let dim = 1 + l0 + l1;
    let mut x = Vec::with_capacity(dim);
    x.push(w0.div(QD::ONE.sub(w0)).ln());
    x.extend_from_slice(&c0);
    x.extend_from_slice(&c1);

    let eval_obj = |xv: &[QD]| -> (QD, QD, Vec<QD>) {
        let lg = xv[0];
        let lg_c = if lg.x[0] < -2.2 { QD::from_f64(-2.2) } else if lg.x[0] > 2.2 { QD::from_f64(2.2) } else { lg };
        let w = QD::ONE.div(QD::ONE.add(lg_c.neg().exp()));
        let (ic, _, _, gw0, gr0, gr1) = model.eval_and_grad(w, &xv[1..1 + l0], &xv[1 + l0..], true);
        let mut g = Vec::with_capacity(dim);
        g.push(gw0.mul(w).mul(QD::ONE.sub(w)).neg());
        for &v in &gr0 { g.push(v.neg()); }
        for &v in &gr1 { g.push(v.neg()); }
        (ic.neg(), ic, g)
    };

    let (mut f, mut best_ic, mut g) = eval_obj(&x);
    let mut best_x = x.clone();
    let m_hist = 60usize;
    let mut s_hist: Vec<Vec<QD>> = Vec::new();
    let mut y_hist: Vec<Vec<QD>> = Vec::new();
    let mut rho_hist: Vec<QD> = Vec::new();

    for it in 0..max_iter {
        let gnorm = qd_dot(&g, &g).sqrt();
        if verbose && (it % 10 == 0 || it + 1 == max_iter) {
            let wv = 1.0 / (1.0 + (-x[0].to_f64()).exp());
            println!(
                "    [QD-FREE] it={:3} Ic={} |g|={} w0={:.5} nb=({:.2},{:.2})",
                it, best_ic.format_sci(5), gnorm.format_sci(3), wv,
                mean_n(&model.in_idx[0], &x[1..1 + l0]), mean_n(&model.in_idx[1], &x[1 + l0..])
            );
        }
        if gnorm.x[0] < 1e-180 { break; }
        let mut q = g.clone();
        let k_len = s_hist.len();
        let mut alphas = vec![QD::ZERO; k_len];
        for i in (0..k_len).rev() {
            let a = rho_hist[i].mul(qd_dot(&s_hist[i], &q));
            alphas[i] = a;
            for j in 0..dim { q[j] = q[j].sub(a.mul(y_hist[i][j])); }
        }
        let gamma = if k_len > 0 {
            let sy = qd_dot(&s_hist[k_len - 1], &y_hist[k_len - 1]);
            let yy = qd_dot(&y_hist[k_len - 1], &y_hist[k_len - 1]);
            if yy.x[0] > 1e-260 { sy.div(yy) } else { QD::from_f64(1e-4).div(gnorm) }
        } else {
            QD::from_f64(1e-4).div(gnorm)
        };
        let mut r: Vec<QD> = q.iter().map(|&v| v.mul(gamma)).collect();
        for i in 0..k_len {
            let beta = rho_hist[i].mul(qd_dot(&y_hist[i], &r));
            let diff = alphas[i].sub(beta);
            for j in 0..dim { r[j] = r[j].add(s_hist[i][j].mul(diff)); }
        }
        let mut dir: Vec<QD> = r.iter().map(|&v| v.neg()).collect();
        let mut dg = qd_dot(&dir, &g);
        if dg.x[0] >= 0.0 {
            s_hist.clear(); y_hist.clear(); rho_hist.clear();
            let sc = QD::from_f64(1e-4).div(gnorm);
            dir = g.iter().map(|&v| v.mul(sc).neg()).collect();
            dg = qd_dot(&dir, &g);
        }
        let dnorm = qd_dot(&dir, &dir).sqrt();
        if dnorm.x[0] > 0.1 {
            let sc = QD::from_f64(0.1).div(dnorm);
            for v in &mut dir { *v = v.mul(sc); }
            dg = dg.mul(sc);
        }
        let mut step = QD::ONE;
        let c1_armijo = QD::from_f64(1e-4);
        let mut accepted = false;
        let mut x_new = vec![QD::ZERO; dim];
        let mut f_new = f;
        let mut ic_new = best_ic;
        let mut g_new = g.clone();
        for _ls in 0..22 {
            for j in 0..dim { x_new[j] = x[j].add(step.mul(dir[j])); }
            let (fn_, icn, gn) = eval_obj(&x_new);
            if fn_.lt(f.add(c1_armijo.mul(step).mul(dg))) {
                f_new = fn_; ic_new = icn; g_new = gn;
                accepted = true;
                break;
            }
            step = step.mul_f64(0.35);
        }
        if !accepted {
            if !s_hist.is_empty() { s_hist.clear(); y_hist.clear(); rho_hist.clear(); continue; }
            break;
        }
        let s_vec: Vec<QD> = (0..dim).map(|j| x_new[j].sub(x[j])).collect();
        let y_vec: Vec<QD> = (0..dim).map(|j| g_new[j].sub(g[j])).collect();
        let sy = qd_dot(&s_vec, &y_vec);
        let sn = qd_dot(&s_vec, &s_vec).sqrt();
        let yn = qd_dot(&y_vec, &y_vec).sqrt();
        if sy.gt(sn.mul(yn).mul_f64(1e-20)) && sy.x[0] > 0.0 {
            if s_hist.len() == m_hist { s_hist.remove(0); y_hist.remove(0); rho_hist.remove(0); }
            rho_hist.push(QD::ONE.div(sy));
            s_hist.push(s_vec); y_hist.push(y_vec);
        }
        x = x_new; f = f_new; g = g_new;
        if ic_new.gt(best_ic) { best_ic = ic_new; best_x = x.clone(); }
    }

    let lg_c = if best_x[0].x[0] < -2.2 { QD::from_f64(-2.2) } else if best_x[0].x[0] > 2.2 { QD::from_f64(2.2) } else { best_x[0] };
    w0 = QD::ONE.div(QD::ONE.add(lg_c.neg().exp()));
    c0 = best_x[1..1 + l0].to_vec();
    c1 = best_x[1 + l0..].to_vec();
    let n0 = c0.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    let n1 = c1.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    for v in &mut c0 { *v = v.div(n0); }
    for v in &mut c1 { *v = v.div(n1); }
    (best_ic, w0, c0, c1)
}

fn export_witness_json(
    path: &str,
    p_num: u64,
    p_den: u64,
    d_cut: usize,
    w0: QD,
    s0: &[usize],
    c0: &[QD],
    s1: &[usize],
    c1: &[QD],
    dec_places: usize,
) {
    // Rationalize w0 cleanly so w0_q + w1_q == 1 EXACTLY!
    // Use fixed power-of-10 denominator 10^18 for weights (60 bits) and 10^dec_places (~114 bits) for amps!
    let w_scale = 1_000_000_000_000_000_000u128; // 10^18
    let w0_int = (w0.mul(QD::from_i128(w_scale as i128)).add(QD::from_f64(0.5))).to_f64() as u128;
    let w1_int = w_scale - w0_int;

    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!("  \"p\": \"{}/{}\",\n", p_num, p_den));
    out.push_str("  \"mode\": \"gaussian_limit\",\n");
    out.push_str(&format!("  \"cutoff_D\": {},\n", d_cut));
    out.push_str(&format!("  \"weights\": [\"{}/{}\", \"{}/{}\"],\n", w0_int, w_scale, w1_int, w_scale));
    out.push_str("  \"states\": [\n    [\n");
    for (i, (&n, &a)) in s0.iter().zip(c0.iter()).enumerate() {
        let comma = if i + 1 < s0.len() { "," } else { "" };
        out.push_str(&format!("      {{\"n\": {}, \"amp\": \"{}\"}}{}\n", n, a.to_rational_str(dec_places), comma));
    }
    out.push_str("    ],\n    [\n");
    for (i, (&n, &a)) in s1.iter().zip(c1.iter()).enumerate() {
        let comma = if i + 1 < s1.len() { "," } else { "" };
        out.push_str(&format!("      {{\"n\": {}, \"amp\": \"{}\"}}{}\n", n, a.to_rational_str(dec_places), comma));
    }
    out.push_str("    ]\n  ]\n}\n");
    fs::write(path, out).expect("write witness json");
}

// ======================== Self-Test vs 300-Digit report.json ========================

fn run_self_test() {
    println!("=== SELF-TEST: 212-BIT QUAD-DOUBLE ENGINE vs AHMED ET AL. 300-DIGIT report.json ===");
    let c = qd_consts();
    let x = QD::from_f64(2.3456789);
    let err_exp = x.exp().ln().sub(x).abs();
    let err_sq = x.sqrt().mul(x.sqrt()).sub(x).abs();
    println!("  ln2 (QD)        = {}", c.ln2.format_sci(62));
    println!("  |ln(exp(x))-x|  = {}", err_exp.format_sci(5));
    println!("  |sqrt(x)^2 - x| = {}", err_sq.format_sci(5));

    // Read exact rational amplitudes from report.json? Use exact f64 from CSV (exact same float64 values as report.json!)
    let path = r"theory\papers\rabsan_repo\2026-09-16-1307-DL-mod3_eta_0p72990_codewords.csv";
    let txt = fs::read_to_string(path).expect("read csv");
    let mut s0 = Vec::new(); let mut s1 = Vec::new();
    let mut c0 = Vec::new(); let mut c1 = Vec::new();
    for (i, line) in txt.lines().enumerate() {
        if i == 0 || line.trim().is_empty() { continue; }
        let parts: Vec<&str> = line.split(',').collect();
        let n: usize = parts[0].trim().parse().unwrap();
        let a0: f64 = parts[1].trim().parse().unwrap();
        let a1: f64 = parts[2].trim().parse().unwrap();
        if a0 != 0.0 { s0.push(n); c0.push(QD::from_f64(a0)); }
        if a1 != 0.0 { s1.push(n); c1.push(QD::from_f64(a1)); }
    }
    let t0 = Instant::now();
    let eta = QD::from_ratio(7299, 10000);
    let prior = QD::from_ratio(9136791332976767i128, 20000000000000000i128);
    let ch = ChannelQD::new_from_eta(eta, 116, 217);
    let model = CombModelQD::new(&ch, 3, [0, 1], s0, s1);
    let t_setup = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let (ic, sb, srb, gw0, gr0, _gr1) = model.eval_and_grad(prior, &c0, &c1, true);
    let t_eval = t1.elapsed().as_secs_f64();
    println!("  Setup: {:.3}s, Eval+Grad (QD): {:.3}s", t_setup, t_eval);
    println!("  SB  (QD)  = {}", sb.format_sci(60));
    println!("  SB  (300d)= +2.426373895799091307802602230280983281280884168329202237082853e+00");
    println!("  Ic  (QD)  = {}", ic.format_sci(52));
    println!("  Ic  (300d)= +2.5279756066884097183499715981164281371157143461952711e-12");

    // 25-digit finite-difference gradient check (eps = 1e-20)
    let eps = QD::from_f64(1e-20);
    let (ic_p, _, _, _, _, _) = model.eval_and_grad(prior.add(eps), &c0, &c1, false);
    let (ic_m, _, _, _, _, _) = model.eval_and_grad(prior.sub(eps), &c0, &c1, false);
    let fd_w0 = ic_p.sub(ic_m).div(eps.mul_f64(2.0));
    let mut c0p = c0.clone(); c0p[15] = c0p[15].add(eps);
    let mut c0m = c0.clone(); c0m[15] = c0m[15].sub(eps);
    let (ic_cp, _, _, _, _, _) = model.eval_and_grad(prior, &c0p, &c1, false);
    let (ic_cm, _, _, _, _, _) = model.eval_and_grad(prior, &c0m, &c1, false);
    let fd_c15 = ic_cp.sub(ic_cm).div(eps.mul_f64(2.0));
    println!("  Grad w0   : analytic={} vs fd={}", gw0.format_sci(24), fd_w0.format_sci(24));
    println!("  Grad c0[15]: analytic={} vs fd={}", gr0[15].format_sci(24), fd_c15.format_sci(24));
    let _ = srb;
}

// ======================== Gear-2 Width Law (Calibrated in calibrate_gear2.py) ========================

fn gear2_width_est(d_cut: usize) -> f64 {
    // Exact fit to calibrate_gear2.py: D=108->1.20e-23, 150->4.99e-23, 180->7.90e-23, 220->1.28e-22, 260->3.16e-22, 300->4.46e-22
    1.0e-30 * (d_cut as f64).powf(3.52)
}

fn check_time_est_real(u: usize, d_cut: usize, nbar_supp: f64) -> f64 {
    // Anchored to verifier-248 #70 (U=65, D=108 -> 188.94s) + calibrate_gear2.py exact eigh times!
    7.7e-6 * ((u * u) as f64) * (d_cut as f64) * nbar_supp + 1.0e-5 * (d_cut as f64).powi(3)
}

// ======================== Experiment A: High-nbar Sweep in 64-Digit QD ========================

fn run_sweep() {
    println!("\n=== FLAGSHIP SWEEP: 64-DIGIT QUAD-DOUBLE M=3 FRONTIER (nbar=100..160, n<=300) ===");
    println!("(Measures BOTH max p_th AND max achievable I_c*(p) vs Gear-2 20*w_G2(D) certifiability floor!)");

    // (nbar_tgt, K_max, D_cut)
    let tasks: Vec<(f64, usize, usize)> = vec![
        (100.0, 211, 195),
        (115.0, 238, 215),
        (130.0, 265, 235),
        (145.0, 286, 255),
        (160.0, 298, 275),
    ];

    let n_t = tasks.len();
    let results: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(vec![None; n_t]));
    let next_idx = Arc::new(Mutex::new(0usize));
    let n_threads = 5usize;

    thread::scope(|scope| {
        for _ in 0..n_threads {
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
                    let (nbar_tgt, k_max, d_cut) = t_ref[i];
                    let t0 = Instant::now();
                    let s0 = build_comb_indices(3, 0, k_max);
                    let s1 = build_comb_indices(3, 1, k_max);
                    let sig_ref = 1.38 * nbar_tgt.sqrt();
                    let k_scale = k_max as f64;
                    let mut pvec = vec![QD::ZERO; ENV_DIM];
                    pvec[0] = QD::from_f64((0.46f64 / 0.54f64).ln());

                    let t0_arr: Vec<Vec<QD>> = s0.iter().map(|&n| cheb_basis_qd(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
                    let t1_arr: Vec<Vec<QD>> = s1.iter().map(|&n| cheb_basis_qd(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
                    let (mut w0, mut c0, mut c1, _, _) = eval_envelope_qd(&pvec, &s0, &s1, nbar_tgt, sig_ref, &t0_arr, &t1_arr);
                    let n0 = c0.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
                    let n1 = c1.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
                    for v in &mut c0 { *v = v.div(n0); }
                    for v in &mut c1 { *v = v.div(n1); }

                    let p_init = find_threshold_qd(&s0, &s1, w0, &c0, &c1, k_max, d_cut, 0.200, 0.206);
                    let mut p_center = p_init.clamp(0.195, 0.214);

                    for stage in 0..2 {
                        let dp = if stage == 0 { 0.0004 } else { 0.00025 };
                        let p_hi = (p_center + 0.5 * dp).min(0.218);
                        let p_lo = (p_center - 0.5 * dp).max(0.190);
                        let ch_hi = ChannelQD::new_from_p(QD::from_f64(p_hi), k_max, d_cut);
                        let ch_lo = ChannelQD::new_from_p(QD::from_f64(p_lo), k_max, d_cut);
                        let mod_hi = CombModelQD::new(&ch_hi, 3, [0, 1], s0.clone(), s1.clone());
                        let mod_lo = CombModelQD::new(&ch_lo, 3, [0, 1], s0.clone(), s1.clone());
                        let iters = if stage == 0 { 50 } else { 45 };
                        let (_, pv_n, wn, c0n, c1n) = lbfgs_threshold_env_qd(
                            &mod_hi, &mod_lo, p_hi - p_lo, pvec.clone(), nbar_tgt, sig_ref, k_scale,
                            iters, Some(nbar_tgt), 1e-4, false,
                        );
                        pvec = pv_n; w0 = wn; c0 = c0n; c1 = c1n;
                        p_center = find_threshold_qd(&s0, &s1, w0, &c0, &c1, k_max, d_cut, p_center - 0.001, p_center + 0.006);
                    }
                    let p_th = p_center;
                    let w_g2 = gear2_width_est(d_cut);
                    let ch_m = ChannelQD::new_from_p(QD::from_f64(p_th - 0.0002), k_max, d_cut);
                    let mod_m = CombModelQD::new(&ch_m, 3, [0, 1], s0.clone(), s1.clone());
                    let (ic_m, _, _, _, _, _) = mod_m.eval_and_grad(w0, &c0, &c1, false);
                    let u = s0.len() + s1.len();
                    let nbs = (s0.iter().sum::<usize>() + s1.iter().sum::<usize>()) as f64 / (u as f64);
                    let t_chk = check_time_est_real(u, d_cut, nbs);

                    // Save checkpoint state for flagship stage!
                    let save_path = format!(r"theory\qd_sweep_nb{}.txt", nbar_tgt as usize);
                    let mut stxt = format!("# nbar={:.2} K={} D={} p_th={:.8} w0={}\n", mean_n(&s0, &c0), k_max, d_cut, p_th, w0.format_sci(40));
                    for (&n, &a) in s0.iter().zip(c0.iter()) { stxt.push_str(&format!("0 {} {}\n", n, a.format_sci(40))); }
                    for (&n, &a) in s1.iter().zip(c1.iter()) { stxt.push_str(&format!("1 {} {}\n", n, a.format_sci(40))); }
                    let _ = fs::write(&save_path, stxt);

                    let line = format!(
                        "  nbar_tgt={:5.1} actual={:5.1} K={:3} U={:3} D={:3} | p_th={:.7} | Ic(th-2e-4)={} | 20*w_G2={:.2e} | T_chk~{:5.0}s ({:.1}s)",
                        nbar_tgt, mean_n(&s0, &c0), k_max, u, d_cut, p_th, ic_m.format_sci(3), 20.0 * w_g2, t_chk, t0.elapsed().as_secs_f64()
                    );
                    println!("{}", line);
                    r_ref.lock().unwrap()[i] = Some(line);
                }
            });
        }
    });
    println!("\n--- ORDERED 64-DIGIT SWEEP SUMMARY ---");
    for l in results.lock().unwrap().iter().flatten() { println!("{}", l); }
}

// ======================== Experiment B: Direct max I_c*(p) Frontier vs 20*w_G2(D) ========================

fn run_max_ic_frontier() {
    println!("\n=== MAX ACHIEVABLE I_c*(p) vs GEAR-2 CERTIFIABILITY FLOOR (20 * w_G2(D)) ===");
    println!("(Directly maximizes I_c(p_target) in 64-digit QD — untethered nbar — to find the EXACT max Gear-2-certifiable p!)");

    // Test target p values: 0.2046, 0.2048, 0.2050, 0.2052, 0.2054, 0.2056, 0.2058!
    // (p_num, p_den, K_max, D_cut, nb_init)
    let targets: Vec<(u64, u64, usize, usize, f64)> = vec![
        (2046, 10000, 175, 165,  88.0),
        (2048, 10000, 187, 175,  94.0),
        (2050, 10000, 202, 188, 102.0),
        (2052, 10000, 217, 200, 110.0),
        (2054, 10000, 232, 215, 118.0),
        (2056, 10000, 250, 230, 128.0),
        (2058, 10000, 271, 250, 140.0),
    ];

    let n_t = targets.len();
    let results: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(vec![None; n_t]));
    let next_idx = Arc::new(Mutex::new(0usize));
    let n_threads = 7usize;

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
                    let mut pvec = vec![QD::ZERO; ENV_DIM];
                    pvec[0] = QD::from_f64((0.46f64 / 0.54f64).ln());

                    // Step 1: Quick Direct Threshold-Ratio stage (45 iters) to GUARANTEE entry into the live Ic(p_target) > 0 basin!
                    let p_start = (p_f - 0.0020).max(0.2015);
                    let ch_h0 = ChannelQD::new_from_p(QD::from_f64(p_start + 0.0002), k_max, d_cut);
                    let ch_l0 = ChannelQD::new_from_p(QD::from_f64(p_start - 0.0002), k_max, d_cut);
                    let mh0 = CombModelQD::new(&ch_h0, 3, [0, 1], s0.clone(), s1.clone());
                    let ml0 = CombModelQD::new(&ch_l0, 3, [0, 1], s0.clone(), s1.clone());
                    let (_, pv1, w1, c0_1, c1_1) = lbfgs_threshold_env_qd(&mh0, &ml0, 0.0004, pvec, nb_init, sig_ref, k_scale, 45, Some(nb_init), 5e-5, false);
                    let p_cur = find_threshold_qd(&s0, &s1, w1, &c0_1, &c1_1, k_max, d_cut, p_start - 0.001, p_f + 0.003);

                    // If p_cur <= p_f, run one more Direct Threshold-Ratio climb centered at p_cur!
                    let pv_live = if p_cur <= p_f + 0.00005 {
                        let ch_h1 = ChannelQD::new_from_p(QD::from_f64(p_cur + 0.00015), k_max, d_cut);
                        let ch_l1 = ChannelQD::new_from_p(QD::from_f64(p_cur - 0.00015), k_max, d_cut);
                        let mh1 = CombModelQD::new(&ch_h1, 3, [0, 1], s0.clone(), s1.clone());
                        let ml1 = CombModelQD::new(&ch_l1, 3, [0, 1], s0.clone(), s1.clone());
                        let (_, pv2, _, _, _) = lbfgs_threshold_env_qd(&mh1, &ml1, 0.0003, pv1, nb_init, sig_ref, k_scale, 45, None, 0.0, false);
                        pv2
                    } else {
                        pv1
                    };

                    // Step 2: Directly MAXIMIZE I_c(p_target) (untethered 19-param QD-BFGS, 80 iters) so nbar & c0[0] maximize I_c!
                    let p_exact = QD::from_ratio(p_num as i128, p_den as i128);
                    let ch_t = ChannelQD::new_from_p(p_exact, k_max, d_cut);
                    let mod_t = CombModelQD::new(&ch_t, 3, [0, 1], s0.clone(), s1.clone());
                    let (ic_env, _, w_e, c0_e, c1_e) = lbfgs_max_ic_env_qd(&mod_t, pv_live, nb_init, sig_ref, k_scale, 80, false);

                    // Step 3: Free-amplitude QD-BFGS polish (50 iters) to squeeze final extra Ic!
                    let (ic_fin, w_f, c0_f, c1_f) = if ic_env.x[0] > 0.0 {
                        lbfgs_max_ic_free_qd(&mod_t, w_e, c0_e, c1_e, 50, false)
                    } else {
                        (ic_env, w_e, c0_e, c1_e)
                    };

                    let w_g2 = gear2_width_est(d_cut);
                    let ratio_g2 = ic_fin.to_f64() / w_g2;
                    let u = s0.len() + s1.len();
                    let nbs = (s0.iter().sum::<usize>() + s1.iter().sum::<usize>()) as f64 / (u as f64);
                    let t_chk = check_time_est_real(u, d_cut, nbs);

                    // Export exact 34-digit rational JSON whenever ratio_g2 >= 10.0!
                    let tag = if ratio_g2 >= 20.0 {
                        let jpath = format!(r"theory\flagship_p{}.json", p_num);
                        export_witness_json(&jpath, p_num, p_den, d_cut, w_f, &s0, &c0_f, &s1, &c1_f, 34);
                        " *** GEAR-2 CERTIFIABLE (>=20x) ***"
                    } else if ratio_g2 >= 2.0 {
                        let jpath = format!(r"theory\flagship_p{}.json", p_num);
                        export_witness_json(&jpath, p_num, p_den, d_cut, w_f, &s0, &c0_f, &s1, &c1_f, 34);
                        " * MARGINAL G2 (2-20x) *"
                    } else {
                        ""
                    };
                    let line = format!(
                        "  p={:.4} K={:3} U={:3} D={:3} nb={:5.1} | Ic*(p)={} | w_G2={:.2e} | Ic/w_G2={:7.1}x | w0={:.4} | T_chk~{:5.0}s ({:.1}s){}",
                        p_f, k_max, u, d_cut, mean_n(&s0, &c0_f), ic_fin.format_sci(4), w_g2, ratio_g2, w_f.to_f64(), t_chk, t0.elapsed().as_secs_f64(), tag
                    );
                    println!("{}", line);
                    r_ref.lock().unwrap()[i] = Some(line);
                }
            });
        }
    });
    println!("\n--- ORDERED MAX-Ic*(p) vs GEAR-2 FLOOR SUMMARY ---");
    for l in results.lock().unwrap().iter().flatten() { println!("{}", l); }
}

fn load_state_txt_qd(path: &str) -> (QD, Vec<usize>, Vec<QD>, Vec<usize>, Vec<QD>) {
    let txt = fs::read_to_string(path).expect("read state txt");
    let mut w0 = QD::from_f64(0.46);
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
                w0 = QD::from_decimal_str(s);
            }
            continue;
        }
        let parts: Vec<&str> = l.split_whitespace().collect();
        let st: usize = parts[0].parse().unwrap();
        let n: usize = parts[1].parse().unwrap();
        let a = QD::from_decimal_str(parts[2]);
        if st == 0 { s0.push(n); c0.push(a); } else { s1.push(n); c1.push(a); }
    }
    (w0, s0, c0, s1, c1)
}

fn run_polish_g2() {
    println!("\n=== FLAGSHIP STAGE 2 (64-DIGIT QUAD-DOUBLE): FULL FREE-AMPLITUDE POLISH ABOVE ERASURE CLIFF ===");
    // UNTRIMMED seeds (k_trim=300) + lossless D >= D_seed so Ic_pre starts STRICTLY POSITIVE!
    // (p_num, p_den, seed_file, k_trim, d_opt, n_iters)
    let jobs: Vec<(u64, u64, &str, usize, usize, usize)> = vec![
        (20500, 100000, r"theory\dd_maxic_p2050.txt", 300, 192, 40),
        (20505, 100000, r"theory\dd_maxic_p2050.txt", 300, 194, 40),
        (20510, 100000, r"theory\dd_maxic_p2052.txt", 300, 206, 40),
        (20515, 100000, r"theory\dd_maxic_p2052.txt", 300, 206, 45),
        (20520, 100000, r"theory\dd_maxic_p2052.txt", 300, 208, 50),
        (20525, 100000, r"theory\dd_maxic_p2054.txt", 300, 222, 50),
    ];

    let n_j = jobs.len();
    let results: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(vec![None; n_j]));
    let next_idx = Arc::new(Mutex::new(0usize));

    thread::scope(|scope| {
        for _ in 0..6 {
            let j_ref = &jobs;
            let r_ref = Arc::clone(&results);
            let i_ref = Arc::clone(&next_idx);
            scope.spawn(move || {
                loop {
                    let i = {
                        let mut g = i_ref.lock().unwrap();
                        if *g >= n_j { break; }
                        let c = *g; *g += 1; c
                    };
                    let (p_num, p_den, seed_path, k_trim, d_opt, n_it) = j_ref[i];
                    let p_f = (p_num as f64) / (p_den as f64);
                    let t0 = Instant::now();
                    let (w_in, s0_all, c0_all, s1_all, c1_all) = load_state_txt_qd(seed_path);
                    // Trim strictly negligible upper tail above k_trim to cut check.py time by ~35%!
                    let mut s0 = Vec::new(); let mut c0_in = Vec::new();
                    let mut s1 = Vec::new(); let mut c1_in = Vec::new();
                    for (&n, &a) in s0_all.iter().zip(c0_all.iter()) { if n <= k_trim { s0.push(n); c0_in.push(a); } }
                    for (&n, &a) in s1_all.iter().zip(c1_all.iter()) { if n <= k_trim { s1.push(n); c1_in.push(a); } }
                    let n0 = c0_in.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
                    let n1 = c1_in.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
                    for v in &mut c0_in { *v = v.div(n0); }
                    for v in &mut c1_in { *v = v.div(n1); }

                    let k_max = (*s0.last().unwrap()).max(*s1.last().unwrap());
                    let p_exact = QD::from_ratio(p_num as i128, p_den as i128);
                    let ch = ChannelQD::new_from_p(p_exact, k_max, d_opt);
                    let model = CombModelQD::new(&ch, 3, [0, 1], s0.clone(), s1.clone());
                    let (ic_pre, _, _, _, _, _) = model.eval_and_grad(w_in, &c0_in, &c1_in, false);

                    // Full free-amplitude 64-digit QD-BFGS maximizing I_c(p) directly!
                    let (ic_opt, w_opt, c0_opt, c1_opt) = lbfgs_max_ic_free_qd(&model, w_in, c0_in, c1_in, n_it, false);

                    // Check D in [d_opt - 4, d_opt, d_opt + 6] to verify zero erasure penalty & max Ic/w_G2!
                    let u = s0.len() + s1.len();
                    let nbs = (s0.iter().sum::<usize>() + s1.iter().sum::<usize>()) as f64 / (u as f64);
                    let mut best_d = d_opt;
                    let mut best_ic = ic_opt;
                    let mut best_ratio = ic_opt.to_f64() / gear2_width_est(d_opt);
                    let mut sweep_str = String::new();
                    for &dd in &[-4isize, 0, 6] {
                        let dt = ((d_opt as isize) + dd) as usize;
                        let ic_d = if dt == d_opt {
                            ic_opt
                        } else {
                            let ch_d = ChannelQD::new_from_p(p_exact, k_max, dt);
                            let mod_d = CombModelQD::new(&ch_d, 3, [0, 1], s0.clone(), s1.clone());
                            mod_d.eval_and_grad(w_opt, &c0_opt, &c1_opt, false).0
                        };
                        let wg = gear2_width_est(dt);
                        let rat = ic_d.to_f64() / wg;
                        let tc = check_time_est_real(u, dt, nbs);
                        sweep_str.push_str(&format!(
                            "\n      D={:3}: Ic={} w_G2={:.2e} Ic/w_G2={:6.1}x T_chk~{:4.0}s",
                            dt, ic_d.format_sci(4), wg, rat, tc
                        ));
                        if rat > best_ratio {
                            best_ratio = rat; best_d = dt; best_ic = ic_d;
                        }
                    }

                    // Export exact 34-digit rational witness JSON at best_d!
                    let jpath = format!(r"theory\flagship_g2_p{}.json", p_num);
                    if best_ic.x[0] > 0.0 {
                        export_witness_json(&jpath, p_num, p_den, best_d, w_opt, &s0, &c0_opt, &s1, &c1_opt, 34);
                    }
                    let tc_best = check_time_est_real(u, best_d, nbs);
                    let line = format!(
                        "  p={:.5} K={:3} U={:3} best_D={:3} nb={:5.1} | Ic_pre={} -> Ic_QD={} | Ic/w_G2={:6.1}x | w0={:.5} | T_chk~{:4.0}s ({:.1}s){}",
                        p_f, k_max, u, best_d, mean_n(&s0, &c0_opt), ic_pre.format_sci(3), best_ic.format_sci(4),
                        best_ratio, w_opt.to_f64(), tc_best, t0.elapsed().as_secs_f64(), sweep_str
                    );
                    println!("{}", line);
                    r_ref.lock().unwrap()[i] = Some(line);
                }
            });
        }
    });
    println!("\n--- ORDERED 64-DIGIT GEAR-2 POLISH SUMMARY ---");
    for l in results.lock().unwrap().iter().flatten() { println!("{}", l); }
}

fn run_stretch_qd() {
    println!("\n=== FLAGSHIP STRETCH (64-DIGIT QUAD-DOUBLE): TRUE PHYSICAL LIMIT INSIDE n <= 300 ===");
    // Resolves nbar = 140, 155, 170 with safe lossless D >= 2.0 * nbar (zero erasure!) in 64-digit QD!
    let tasks: Vec<(f64, usize, usize)> = vec![
        (140.0, 277, 280),
        (155.0, 292, 305),
        (170.0, 298, 330),
    ];
    let n_t = tasks.len();
    let results: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(vec![None; n_t]));
    let next_idx = Arc::new(Mutex::new(0usize));

    thread::scope(|scope| {
        for _ in 0..3 {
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
                    let (nbar_tgt, k_max, d_cut) = t_ref[i];
                    let t0 = Instant::now();
                    let s0 = build_comb_indices(3, 0, k_max);
                    let s1 = build_comb_indices(3, 1, k_max);
                    let sig_ref = 1.38 * nbar_tgt.sqrt();
                    let k_scale = k_max as f64;
                    let mut pvec = vec![QD::ZERO; ENV_DIM];
                    pvec[0] = QD::from_f64((0.46f64 / 0.54f64).ln());

                    let t0_arr: Vec<Vec<QD>> = s0.iter().map(|&n| cheb_basis_qd(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
                    let t1_arr: Vec<Vec<QD>> = s1.iter().map(|&n| cheb_basis_qd(2.0 * (n as f64) / k_scale - 1.0, N_CHEB_LOG)).collect();
                    let (mut w0, mut c0, mut c1, _, _) = eval_envelope_qd(&pvec, &s0, &s1, nbar_tgt, sig_ref, &t0_arr, &t1_arr);
                    let n0 = c0.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
                    let n1 = c1.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
                    for v in &mut c0 { *v = v.div(n0); }
                    for v in &mut c1 { *v = v.div(n1); }

                    let mut p_center = find_threshold_qd(&s0, &s1, w0, &c0, &c1, k_max, d_cut, 0.203, 0.208).clamp(0.201, 0.215);
                    for stage in 0..2 {
                        let dp = if stage == 0 { 0.0004 } else { 0.00025 };
                        let ch_h = ChannelQD::new_from_p(QD::from_f64(p_center + 0.5 * dp), k_max, d_cut);
                        let ch_l = ChannelQD::new_from_p(QD::from_f64(p_center - 0.5 * dp), k_max, d_cut);
                        let mh = CombModelQD::new(&ch_h, 3, [0, 1], s0.clone(), s1.clone());
                        let ml = CombModelQD::new(&ch_l, 3, [0, 1], s0.clone(), s1.clone());
                        let (_, pv_n, wn, c0n, c1n) = lbfgs_threshold_env_qd(
                            &mh, &ml, dp, pvec.clone(), nbar_tgt, sig_ref, k_scale,
                            40, Some(nbar_tgt), 1e-4, false,
                        );
                        pvec = pv_n; w0 = wn; c0 = c0n; c1 = c1n;
                        p_center = find_threshold_qd(&s0, &s1, w0, &c0, &c1, k_max, d_cut, p_center - 0.001, p_center + 0.005);
                    }
                    let p_th = p_center;
                    // Certifiable p = floor((p_th - 0.00005) * 100000) / 100000
                    let p_cert_num = (((p_th - 0.00005) * 100000.0).floor() as u64).max(20500);
                    let ch_c = ChannelQD::new_from_p(QD::from_ratio(p_cert_num as i128, 100000), k_max, d_cut);
                    let mod_c = CombModelQD::new(&ch_c, 3, [0, 1], s0.clone(), s1.clone());
                    let (ic_c, _, _, _, _, _) = mod_c.eval_and_grad(w0, &c0, &c1, false);
                    let jpath = format!(r"theory\flagship_stretch_nb{}_p{}.json", nbar_tgt as usize, p_cert_num);
                    if ic_c.x[0] > 0.0 {
                        export_witness_json(&jpath, p_cert_num, 100000, d_cut, w0, &s0, &c0, &s1, &c1, 44);
                    }
                    let line = format!(
                        "  STRETCH nb_tgt={:5.1} actual={:5.1} K={:3} D={:3} | p_th={:.7} | p_cert={:.5} | Ic(p_cert)={} | w0={:.4} ({:.1}s)",
                        nbar_tgt, mean_n(&s0, &c0), k_max, d_cut, p_th, (p_cert_num as f64) / 100000.0,
                        ic_c.format_sci(4), w0.to_f64(), t0.elapsed().as_secs_f64()
                    );
                    println!("{}", line);
                    r_ref.lock().unwrap()[i] = Some(line);
                }
            });
        }
    });
    println!("\n--- ORDERED 64-DIGIT STRETCH SUMMARY ---");
    for l in results.lock().unwrap().iter().flatten() { println!("{}", l); }
}

fn run_export_stretch(args: &[String]) {
    // Usage: qd_flagship export_stretch <txt_path> <p_num> <p_den> <d_cut> <iters> <out_json>
    let txt_path = &args[2];
    let p_num: u64 = args[3].parse().unwrap();
    let p_den: u64 = args[4].parse().unwrap();
    let d_cut: usize = args[5].parse().unwrap();
    let n_it: usize = args[6].parse().unwrap();
    let out_json = &args[7];

    let t0 = Instant::now();
    let (w_in, s0, mut c0_in, s1, mut c1_in) = load_state_txt_qd(txt_path);
    let n0 = c0_in.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    let n1 = c1_in.iter().fold(QD::ZERO, |a, &z| a.add(z.mul(z))).sqrt();
    for v in &mut c0_in { *v = v.div(n0); }
    for v in &mut c1_in { *v = v.div(n1); }
    let k_max = (*s0.last().unwrap()).max(*s1.last().unwrap());
    let p_exact = QD::from_ratio(p_num as i128, p_den as i128);
    let ch = ChannelQD::new_from_p(p_exact, k_max, d_cut);
    let model = CombModelQD::new(&ch, 3, [0, 1], s0.clone(), s1.clone());
    let (ic_pre, _, _, _, _, _) = model.eval_and_grad(w_in, &c0_in, &c1_in, false);
    println!("  [QD-STRETCH] loaded {} (K={}, U={}, D={}, nb={:.2}) at p={}/{} ({:.7}): Ic_pre={} ({:.1}s)",
        txt_path, k_max, s0.len() + s1.len(), d_cut, mean_n(&s0, &c0_in), p_num, p_den, (p_num as f64)/(p_den as f64),
        ic_pre.format_sci(6), t0.elapsed().as_secs_f64());

    let (ic_opt, w_opt, c0_opt, c1_opt) = if n_it > 0 {
        lbfgs_max_ic_free_qd(&model, w_in, c0_in, c1_in, n_it, true)
    } else {
        (ic_pre, w_in, c0_in, c1_in)
    };
    println!("  [QD-STRETCH] final Ic_QD={} | nb={:.2} | w0={:.6} ({:.1}s)",
        ic_opt.format_sci(6), mean_n(&s0, &c0_opt), w_opt.to_f64(), t0.elapsed().as_secs_f64());
    if ic_opt.x[0] > 0.0 {
        export_witness_json(out_json, p_num, p_den, d_cut, w_opt, &s0, &c0_opt, &s1, &c1_opt, 44);
        println!("  [QD-STRETCH] exported exact 44-digit rational witness to {}", out_json);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("test");
    match mode {
        "test" => run_self_test(),
        "sweep" => run_sweep(),
        "maxic" => run_max_ic_frontier(),
        "polish_g2" => run_polish_g2(),
        "stretch" => run_stretch_qd(),
        "export_stretch" => run_export_stretch(&args),
        _ => {
            run_self_test();
            run_polish_g2();
        }
    }
}
