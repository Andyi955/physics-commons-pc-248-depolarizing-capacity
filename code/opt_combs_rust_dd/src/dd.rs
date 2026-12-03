//! Exact 106-bit Double-Double (DD) floating-point arithmetic (~32 decimal digits)
//! using IEEE-754 error-free transformations and hardware FMA (`f64::mul_add`).

use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct DD {
    pub hi: f64,
    pub lo: f64,
}

// Exact constants to >34 decimal digits:
// ln(2) = 0.693147180559945309417232121458176568...
pub const DD_LN2: DD = DD {
    hi: 6.93147180559945309417e-1,
    lo: 2.31904681384629955842e-17,
};
// 1/ln(2) = 1.442695040888963407359924681001892137...
pub const DD_INV_LN2: DD = DD {
    hi: 1.44269504088896338700e+0,
    lo: 2.03552737409310333307e-17,
};

pub const DD_ZERO: DD = DD { hi: 0.0, lo: 0.0 };
pub const DD_ONE: DD = DD { hi: 1.0, lo: 0.0 };
pub const DD_TWO: DD = DD { hi: 2.0, lo: 0.0 };
pub const DD_HALF: DD = DD { hi: 0.5, lo: 0.0 };

#[inline(always)]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

#[inline(always)]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let s = a - b;
    let v = s - a;
    let e = (a - (s - v)) - (b + v);
    (s, e)
}

#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

impl DD {
    #[inline(always)]
    pub const fn new(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }

    #[inline(always)]
    pub const fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    #[inline(always)]
    pub fn from_i64(x: i64) -> Self {
        let hi = x as f64;
        let rem = x - (hi as i64);
        let lo = rem as f64;
        let (s, e) = quick_two_sum(hi, lo);
        Self { hi: s, lo: e }
    }

    #[inline(always)]
    pub fn from_u64(x: u64) -> Self {
        let hi = x as f64;
        // Exact remainder even if x > 2^53 (up to 2^63)
        let rem = if x >= hi as u64 {
            (x - hi as u64) as f64
        } else {
            -((hi as u64 - x) as f64)
        };
        let (s, e) = quick_two_sum(hi, rem);
        Self { hi: s, lo: e }
    }

    /// Parse exact rational string "num/den" or decimal string to full 32-digit DD.
    pub fn from_str_exact(s: &str) -> Result<Self, String> {
        let s = s.trim();
        if let Some((num_s, den_s)) = s.split_once('/') {
            let num = Self::from_int_str(num_s.trim())?;
            let den = Self::from_int_str(den_s.trim())?;
            Ok(num / den)
        } else {
            Self::from_dec_str(s)
        }
    }

    fn from_int_str(s: &str) -> Result<Self, String> {
        let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
            (true, r)
        } else if let Some(r) = s.strip_prefix('+') {
            (false, r)
        } else {
            (false, s)
        };
        if rest.is_empty() {
            return Err(format!("Empty integer string: {s}"));
        }
        let mut acc = DD_ZERO;
        let ten = DD::from_f64(10.0);
        for b in rest.bytes() {
            if !b.is_ascii_digit() {
                return Err(format!("Invalid digit in integer string: {s}"));
            }
            acc = acc * ten + DD::from_f64((b - b'0') as f64);
        }
        Ok(if neg { -acc } else { acc })
    }

    fn from_dec_str(s: &str) -> Result<Self, String> {
        let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
            (true, r)
        } else if let Some(r) = s.strip_prefix('+') {
            (false, r)
        } else {
            (false, s)
        };
        let (mant, exp): (&str, i32) = if let Some((m, e)) = rest.split_once(['e', 'E']) {
            let ev: i32 = e.parse().map_err(|_| format!("Bad exponent in {s}"))?;
            (m, ev)
        } else {
            (rest, 0)
        };
        let mut acc = DD_ZERO;
        let mut frac_digits = 0i32;
        let mut seen_dot = false;
        let ten = DD::from_f64(10.0);
        for b in mant.bytes() {
            if b == b'.' {
                if seen_dot {
                    return Err(format!("Double dot in {s}"));
                }
                seen_dot = true;
            } else if b.is_ascii_digit() {
                acc = acc * ten + DD::from_f64((b - b'0') as f64);
                if seen_dot {
                    frac_digits += 1;
                }
            } else {
                return Err(format!("Invalid char in decimal string: {s}"));
            }
        }
        let net_exp = exp - frac_digits;
        if net_exp > 0 {
            acc = acc * ten.powi(net_exp);
        } else if net_exp < 0 {
            acc = acc / ten.powi(-net_exp);
        }
        Ok(if neg { -acc } else { acc })
    }

    #[inline(always)]
    pub fn to_f64(self) -> f64 {
        self.hi
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        if self.hi < 0.0 {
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
    pub fn max(self, other: Self) -> Self {
        if self > other { self } else { other }
    }

    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        if self < other { self } else { other }
    }

    #[inline(always)]
    pub fn sqr(self) -> Self {
        let (p, e) = two_prod(self.hi, self.hi);
        let e = e + 2.0 * self.hi * self.lo + self.lo * self.lo;
        let (hi, lo) = quick_two_sum(p, e);
        Self { hi, lo }
    }

    pub fn sqrt(self) -> Self {
        if self.hi <= 0.0 {
            return DD_ZERO;
        }
        let x = 1.0 / self.hi.sqrt();
        let ax = self.hi * x;
        // One Karp-Markstein step in DD gives ~106 bits!
        let ax_dd = DD::from_f64(ax);
        let diff = self - ax_dd.sqr();
        let res = ax_dd + diff * DD::from_f64(0.5 * x);
        // One extra Newton polish guarantees full 106-bit accuracy
        DD_HALF * (res + self / res)
    }

    pub fn powi(self, mut n: i32) -> Self {
        if n == 0 {
            return DD_ONE;
        }
        let mut base = self;
        if n < 0 {
            base = DD_ONE / base;
            n = -n;
        }
        let mut acc = DD_ONE;
        while n > 0 {
            if (n & 1) != 0 {
                acc *= base;
            }
            n >>= 1;
            if n > 0 {
                base = base.sqr();
            }
        }
        acc
    }

    /// Exact exp(self) to ~106 bits using range reduction by ln(2)/64 + Taylor series.
    pub fn exp(self) -> Self {
        if self.hi <= -700.0 {
            return DD_ZERO;
        }
        if self.hi >= 700.0 {
            return DD::from_f64(f64::INFINITY);
        }
        if self.is_zero() {
            return DD_ONE;
        }
        // Range reduction: self = k * ln(2) + r, |r| <= ln(2)/2
        let k = (self.hi * DD_INV_LN2.hi).round() as i32;
        let r = self - DD::from_f64(k as f64) * DD_LN2;

        // Further halve 6 times: s = r / 64, |s| <= 0.0055 -> 12 Taylor terms give < 1e-34!
        let s = DD::new(r.hi * (1.0 / 64.0), r.lo * (1.0 / 64.0));
        let mut term = DD_ONE;
        let mut sum = DD_ONE;
        for m in 1..=14 {
            term = term * s / DD::from_f64(m as f64);
            sum += term;
            if term.hi.abs() < 1e-34 {
                break;
            }
        }
        // Square 6 times
        for _ in 0..6 {
            sum = sum.sqr();
        }
        // Scale by 2^k exactly (IEEE-754 exponent shift)
        let scale = f64::from_bits(((1023 + k) as u64) << 52);
        DD::new(sum.hi * scale, sum.lo * scale)
    }

    /// Exact ln(self) to ~106 bits using f64 initial guess + 2 Halley-like steps.
    pub fn ln(self) -> Self {
        if self.hi <= 0.0 {
            return DD::from_f64(f64::NEG_INFINITY);
        }
        let mut y = DD::from_f64(self.hi.ln());
        // Two iterations of y <- y + 2*(x - exp(y))/(x + exp(y)) (cubic convergence!)
        for _ in 0..2 {
            let ey = y.exp();
            y += DD_TWO * (self - ey) / (self + ey);
        }
        y
    }

    /// Format to high-precision scientific string (30 significant digits).
    pub fn to_sci_string(self, digits: usize) -> String {
        if self.is_zero() {
            return "0.0".to_string();
        }
        let neg = self.hi < 0.0;
        let mut x = self.abs();
        let exp10 = x.hi.log10().floor() as i32;
        let ten = DD::from_f64(10.0);
        if exp10 > 0 {
            x = x / ten.powi(exp10);
        } else if exp10 < 0 {
            x = x * ten.powi(-exp10);
        }
        let mut exp_adj = exp10;
        while x.hi >= 10.0 {
            x = x / ten;
            exp_adj += 1;
        }
        while x.hi < 1.0 {
            x = x * ten;
            exp_adj -= 1;
        }
        let mut out = String::with_capacity(digits + 12);
        if neg {
            out.push('-');
        }
        for i in 0..digits {
            let d = x.hi.floor().clamp(0.0, 9.0) as u8;
            out.push((b'0' + d) as char);
            if i == 0 && digits > 1 {
                out.push('.');
            }
            x = (x - DD::from_f64(d as f64)) * ten;
            if x.hi < 0.0 {
                x = DD_ZERO;
            }
        }
        out.push_str(&format!("e{:+03}", exp_adj));
        out
    }
}

impl PartialOrd for DD {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        match self.hi.partial_cmp(&other.hi) {
            Some(std::cmp::Ordering::Equal) => self.lo.partial_cmp(&other.lo),
            ord => ord,
        }
    }
}

impl Neg for DD {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self { hi: -self.hi, lo: -self.lo }
    }
}

impl Add for DD {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let (s1, s2) = two_sum(self.hi, rhs.hi);
        let (t1, t2) = two_sum(self.lo, rhs.lo);
        let s2 = s2 + t1;
        let (s1, s2) = quick_two_sum(s1, s2);
        let s2 = s2 + t2;
        let (hi, lo) = quick_two_sum(s1, s2);
        Self { hi, lo }
    }
}

impl Sub for DD {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        let (s1, s2) = two_diff(self.hi, rhs.hi);
        let (t1, t2) = two_diff(self.lo, rhs.lo);
        let s2 = s2 + t1;
        let (s1, s2) = quick_two_sum(s1, s2);
        let s2 = s2 + t2;
        let (hi, lo) = quick_two_sum(s1, s2);
        Self { hi, lo }
    }
}

impl Mul for DD {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let (p1, p2) = two_prod(self.hi, rhs.hi);
        let p2 = p2 + self.hi.mul_add(rhs.lo, self.lo * rhs.hi);
        let (hi, lo) = quick_two_sum(p1, p2);
        Self { hi, lo }
    }
}

impl Div for DD {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let q1 = self.hi / rhs.hi;
        let r = self - DD::from_f64(q1) * rhs;
        let q2 = r.hi / rhs.hi;
        let r = r - DD::from_f64(q2) * rhs;
        let q3 = r.hi / rhs.hi;
        let (s1, s2) = quick_two_sum(q1, q2);
        Self { hi: s1, lo: s2 } + DD::from_f64(q3)
    }
}

impl AddAssign for DD {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl SubAssign for DD {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl MulAssign for DD {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl DivAssign for DD {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl fmt::Display for DD {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_sci_string(24))
    }
}
