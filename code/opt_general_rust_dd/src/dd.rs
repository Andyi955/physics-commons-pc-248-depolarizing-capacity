//! IEEE-754 hardware-FMA Double-Double (DD) arithmetic: ~106 bits (~31.9 decimal digits).
//! Zero external dependencies; uses `f64::mul_add` for exact Dekker/Knuth `two_prod`.

use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[derive(Copy, Clone, Debug, Default)]
pub struct DD {
    pub hi: f64,
    pub lo: f64,
}

impl DD {
    pub const ZERO: DD = DD { hi: 0.0, lo: 0.0 };
    pub const ONE: DD = DD { hi: 1.0, lo: 0.0 };
    pub const TWO: DD = DD { hi: 2.0, lo: 0.0 };
    pub const HALF: DD = DD { hi: 0.5, lo: 0.0 };
    // ln(2) to 34 digits: 0.693147180559945309417232121458176568
    pub const LN2: DD = DD {
        hi: 0.6931471805599453,
        lo: 2.3190468138462996e-17,
    };
    // 1 / ln(2) to 34 digits: 1.442695040888963407359924681001892137
    pub const INV_LN2: DD = DD {
        hi: 1.4426950408889634,
        lo: 2.0355273740931033e-17,
    };

    #[inline(always)]
    pub const fn new(hi: f64, lo: f64) -> Self {
        DD { hi, lo }
    }

    #[inline(always)]
    pub const fn from_f64(x: f64) -> Self {
        DD { hi: x, lo: 0.0 }
    }

    #[inline(always)]
    pub fn from_i64(n: i64) -> Self {
        let hi = n as f64;
        let lo = (n - (hi as i64)) as f64;
        quick_two_sum(hi, lo)
    }

    #[inline(always)]
    pub fn from_ratio(num: i64, den: i64) -> Self {
        DD::from_i64(num) / DD::from_i64(den)
    }

    /// Parse decimal or rational "num/den" string accurately to ~32 digits.
    pub fn from_str_exact(s: &str) -> Result<Self, String> {
        let s = s.trim();
        if let Some((a, b)) = s.split_once('/') {
            let num = parse_decimal_dd(a.trim())?;
            let den = parse_decimal_dd(b.trim())?;
            return Ok(num / den);
        }
        parse_decimal_dd(s)
    }

    #[inline(always)]
    pub fn to_f64(self) -> f64 {
        self.hi
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            -self
        } else {
            self
        }
    }

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        self.hi == 0.0 && self.lo == 0.0
    }

    #[inline(always)]
    pub fn sqr(self) -> Self {
        let (p1, p2) = two_prod(self.hi, self.hi);
        let p2 = p2 + 2.0 * self.hi * self.lo + self.lo * self.lo;
        quick_two_sum(p1, p2)
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        if self.hi <= 0.0 {
            return DD::ZERO;
        }
        // Initial guess from f64, then one exact Newton step: y = 0.5 * (y + x / y)
        let x0 = DD::from_f64(self.hi.sqrt());
        // Actually use x_new = x0 + (self - x0^2) / (2 * x0) for full 106 bits!
        let r = self - x0.sqr();
        let x1 = x0 + r / (x0 * DD::TWO);
        x1
    }

    #[inline]
    pub fn exp(self) -> Self {
        if self.hi < -709.0 {
            return DD::ZERO;
        }
        // Argument reduction: x = k * ln(2) + r, |r| <= ln(2)/2
        let k = (self.hi * 1.4426950408889634).round() as i32;
        let r = self - DD::from_i64(k as i64) * DD::LN2;
        // Halve r twice so |u| <= ln(2)/8 ~ 0.0866 (converges to 106 bits in 14 terms!)
        let u = DD::new(r.hi * 0.25, r.lo * 0.25);
        let mut sum = DD::ONE;
        let mut term = DD::ONE;
        for i in 1..=18 {
            term = term * u / DD::from_i64(i);
            sum += term;
            if term.hi.abs() < 1e-34 {
                break;
            }
        }
        // Square twice
        sum = sum.sqr().sqr();
        // Scale by 2^k
        let scale = f64::from_bits(((1023 + k) as u64) << 52);
        DD::new(sum.hi * scale, sum.lo * scale)
    }

    #[inline]
    pub fn ln(self) -> Self {
        // Initial f64 approximation + 1 Newton step: y_{n+1} = y_n + (x * exp(-y_n) - 1)
        // Wait: (x - exp(y)) / exp(y) has 53 -> 106 bit quadratic convergence!
        let y0 = DD::from_f64(self.hi.ln());
        let ey = y0.exp();
        let y1 = y0 + (self - ey) / ey;
        // One extra micro-step for guaranteed 106-bit accuracy even near 1.0
        let ey1 = y1.exp();
        y1 + (self - ey1) / ey1
    }

    /// Format DD to ~30 significant decimal digits.
    pub fn to_decimal_string(self, digits: usize) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        let neg = self.hi < 0.0;
        let mut v = self.abs();
        let mut exp10 = v.hi.log10().floor() as i32;
        // Scale v into [1, 10)
        if exp10 != 0 {
            let p10 = dd_pow10(-exp10);
            v *= p10;
        }
        while v.hi >= 10.0 {
            v = v / DD::from_f64(10.0);
            exp10 += 1;
        }
        while v.hi < 1.0 {
            v = v * DD::from_f64(10.0);
            exp10 -= 1;
        }
        let mut out = String::with_capacity(digits + 10);
        if neg {
            out.push('-');
        }
        let ten = DD::from_f64(10.0);
        for i in 0..digits {
            let d = (v.hi.floor() as i32).clamp(0, 9);
            out.push((b'0' + d as u8) as char);
            if i == 0 && digits > 1 {
                out.push('.');
            }
            v = (v - DD::from_i64(d as i64)) * ten;
            if v.hi < 0.0 {
                v = DD::ZERO;
            }
        }
        out.push_str(&format!("e{:+03}", exp10));
        out
    }
}

fn dd_pow10(exp: i32) -> DD {
    let mut base = DD::from_f64(10.0);
    let mut e = exp.unsigned_abs();
    let mut acc = DD::ONE;
    while e > 0 {
        if (e & 1) != 0 {
            acc *= base;
        }
        base = base.sqr();
        e >>= 1;
    }
    if exp < 0 {
        DD::ONE / acc
    } else {
        acc
    }
}

fn parse_decimal_dd(s: &str) -> Result<DD, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("empty number".into());
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let (mant, exp_part) = match rest.find(['e', 'E']) {
        Some(idx) => (&rest[..idx], Some(&rest[idx + 1..])),
        None => (rest, None),
    };
    let mut exp10: i32 = match exp_part {
        Some(ep) => ep.parse::<i32>().map_err(|e| format!("bad exp {ep}: {e}"))?,
        None => 0,
    };
    let mut val = DD::ZERO;
    let ten = DD::from_f64(10.0);
    let mut seen_dot = false;
    let mut digits_used = 0usize;
    for ch in mant.chars() {
        if ch == '.' {
            if seen_dot {
                return Err(format!("multiple dots in {s}"));
            }
            seen_dot = true;
            continue;
        }
        if !ch.is_ascii_digit() {
            return Err(format!("bad char '{ch}' in {s}"));
        }
        let d = (ch as u8 - b'0') as i64;
        if digits_used < 36 {
            val = val * ten + DD::from_i64(d);
            if !val.is_zero() {
                digits_used += 1;
            }
            if seen_dot {
                exp10 -= 1;
            }
        } else if !seen_dot {
            exp10 += 1;
        }
    }
    if exp10 != 0 && !val.is_zero() {
        val *= dd_pow10(exp10);
    }
    Ok(if neg { -val } else { val })
}

#[inline(always)]
pub fn quick_two_sum(a: f64, b: f64) -> DD {
    let s = a + b;
    let e = b - (s - a);
    DD { hi: s, lo: e }
}

#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

#[inline(always)]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

impl Neg for DD {
    type Output = DD;
    #[inline(always)]
    fn neg(self) -> DD {
        DD {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Add for DD {
    type Output = DD;
    #[inline(always)]
    fn add(self, rhs: DD) -> DD {
        // Accurate IEEE double-double addition (Li et al. / QD library)
        let (s1, s2) = two_sum(self.hi, rhs.hi);
        let (t1, t2) = two_sum(self.lo, rhs.lo);
        let c = s2 + t1;
        let v = quick_two_sum(s1, c);
        quick_two_sum(v.hi, v.lo + t2)
    }
}

impl AddAssign for DD {
    #[inline(always)]
    fn add_assign(&mut self, rhs: DD) {
        *self = *self + rhs;
    }
}

impl Sub for DD {
    type Output = DD;
    #[inline(always)]
    fn sub(self, rhs: DD) -> DD {
        self + (-rhs)
    }
}

impl SubAssign for DD {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: DD) {
        *self = *self - rhs;
    }
}

impl Mul for DD {
    type Output = DD;
    #[inline(always)]
    fn mul(self, rhs: DD) -> DD {
        let (p1, p2) = two_prod(self.hi, rhs.hi);
        let p2 = p2 + (self.hi * rhs.lo + self.lo * rhs.hi);
        quick_two_sum(p1, p2)
    }
}

impl MulAssign for DD {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: DD) {
        *self = *self * rhs;
    }
}

impl Div for DD {
    type Output = DD;
    #[inline(always)]
    fn div(self, rhs: DD) -> DD {
        // Accurate 3-term double-double division (full 106-bit accuracy)
        let q1 = self.hi / rhs.hi;
        let r = self - DD::from_f64(q1) * rhs;
        let q2 = r.hi / rhs.hi;
        let r2 = r - DD::from_f64(q2) * rhs;
        let q3 = r2.hi / rhs.hi;
        let s = quick_two_sum(q1, q2);
        s + DD::from_f64(q3)
    }
}

impl DivAssign for DD {
    #[inline(always)]
    fn div_assign(&mut self, rhs: DD) {
        *self = *self / rhs;
    }
}

impl PartialEq for DD {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.hi == other.hi && self.lo == other.lo
    }
}

impl PartialOrd for DD {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match self.hi.partial_cmp(&other.hi) {
            Some(Ordering::Equal) => self.lo.partial_cmp(&other.lo),
            ord => ord,
        }
    }
}

impl fmt::Display for DD {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_decimal_string(20))
    }
}
